"""BIDS run discovery, local and Slurm execution, and cohort respiratory QC."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from functools import partial
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from tempfile import NamedTemporaryFile
import time
from urllib.parse import quote
import warnings

import pandas as pd

REQUIRED = {
    "extract": ("respiration.csv", "breaths.tsv", "summary.json", "metadata.json"),
    "belt": ("respiration.csv", "breaths.tsv", "summary.json", "metadata.json"),
    "extract-fuse": ("fused_breaths.tsv", "summary.json"),
    "denoise": ("confounds.tsv", "respiration.csv"),
}
WORKFLOWS = tuple(REQUIRED)
MODES = ("auto", "multiband_stack", "whole_volume", "single_band_2d", "interleaved_2pass")
ENTITIES = {"sub": "subject", "ses": "session", "task": "task", "acq": "acq", "dir": "dir", "run": "run"}
IDENTITY = ["run_id", *ENTITIES.values()]
MANIFEST = IDENTITY + ["bold_path", "physio_path", "out_dir", "workflow"]
METRICS = ("dominant_rate_bpm cycle_rate_median_bpm duration_cv duration_rmssd_s innov_sd_ar1_s "
           "amp_lsd amp_log_sd depth_valid coverage_frac fused_coverage_frac stillness_fraction spike_fraction spectral_snr_db "
           "fraction_power_above_volume_nyquist belt_share mri_share n_sensor_switches polarity_known").split()


def _entities(stem):
    return dict(token.split("-", 1) for token in stem.split("_") if "-" in token)


def _identity(run_id):
    entities = _entities(run_id)
    return {"run_id": run_id, **{name: entities.get(key, "") for key, name in ENTITIES.items()}}


def _respiratory_physio(path):
    from .belt import _physio_metadata

    path = Path(path)
    recording = _entities(path.name).get("recording", "").lower()
    if recording in {"cardiac", "ppg", "ecg", "pulse"}:
        return False
    columns = _physio_metadata(path, None).get("Columns")
    if columns is None:
        # Headerless single-channel data may have no channel label. A named
        # single channel must still be respiratory to use the belt CLI.
        first = pd.read_csv(path, sep=r"\s+", header=None, nrows=1).iloc[0]
        if not pd.to_numeric(first, errors="coerce").isna().all() or first.isna().all():
            return True
        columns = first
    return any("resp" in str(c).lower() or "belt" in str(c).lower() for c in columns)


def discover_bids_runs(bids_dir, *, subjects=None, sessions=None, tasks=None, acqs=None,
                       runs=None, workflow="extract") -> pd.DataFrame:
    """Discover raw functional runs. Input paths are absolute, output paths relative to --out."""
    root = Path(bids_dir).expanduser().resolve()
    if not root.is_dir() or workflow not in WORKFLOWS:
        raise ValueError("Expected a BIDS directory and a supported workflow")
    filters = {}
    for key, values in zip(("sub", "ses", "task", "acq", "run"), (subjects, sessions, tasks, acqs, runs)):
        if values is not None:
            if isinstance(values, (str, int)):
                values = [values]
            filters[key] = {str(v).removeprefix(key + "-") for v in values}
    rows = []
    for directory in sorted([*root.glob("sub-*/func"), *root.glob("sub-*/ses-*/func")]):
        bolds, belts = defaultdict(list), defaultdict(list)
        for path in sorted(directory.iterdir()):
            suffix = next((s for s in ("_bold.nii.gz", "_bold.nii", "_physio.tsv.gz", "_physio.tsv")
                           if path.name.endswith(s)), None)
            if not suffix or path.name.startswith("."):
                continue
            tokens = path.name.removesuffix(suffix).split("_")
            ent = _entities("_".join(tokens))
            if not ent.get("sub") or any(ent.get(k) not in vals for k, vals in filters.items()):
                continue
            # A separate belt recording may carry recording-resp or recording-cardiac.
            if ent.get("part", "mag") != "mag":
                continue
            run_id = "_".join(t for t in tokens if not t.startswith(("echo-", "recording-", "part-")))
            if suffix.startswith("_bold"):
                bolds[run_id].append((ent.get("echo", "1").lstrip("0"), path))
            else:
                try:
                    if not _respiratory_physio(path):
                        continue
                except (OSError, ValueError):
                    # Preserve a corrupt input for per-run error reporting.
                    pass
                belts[run_id].append(path)
        for base in sorted(belts if workflow == "belt" else bolds):
            first = [p for echo, p in bolds[base] if echo == "1"]
            labelled = [p for p in first if _entities(p.name).get("part") == "mag"]
            candidates = labelled or first
            bold = candidates[0] if len(candidates) == 1 else None
            if not bold and workflow != "belt":
                warnings.warn(f"Skipping {base}: no unique first echo or single-echo image", stacklevel=2)
                continue
            recordings = belts[base]
            if workflow != "belt" and len(recordings) > 1:
                respiratory = [p for p in recordings if _entities(p.name).get("recording") in
                               ("resp", "respiration", "respiratory", "belt")]
                if len(respiratory) != 1:
                    warnings.warn(f"{base}: ambiguous physio recordings, leaving belt unpaired", stacklevel=2)
                recordings = respiratory if len(respiratory) == 1 else []
            for physio in recordings or [None]:
                run_id = base
                if workflow == "belt" and physio and "recording-" in physio.name:
                    run_id = base + "_recording-" + _entities(physio.name)["recording"]
                relative = directory.relative_to(root) / run_id
                rows.append({**_identity(run_id), "bold_path": str(bold or ""), "physio_path": str(physio or ""),
                             "out_dir": str(relative), "workflow": workflow})
    frame = pd.DataFrame(rows, columns=MANIFEST).sort_values("run_id", ignore_index=True)
    if frame.run_id.duplicated().any():
        raise ValueError("Duplicate logical run IDs in the BIDS tree")
    return frame


def _table(manifest):
    if isinstance(manifest, pd.DataFrame):
        return manifest.fillna("")
    return pd.read_csv(manifest, sep="\t", dtype=str, keep_default_na=False)


def _json(path):
    return json.loads(path.read_text()) if path.is_file() else {}


@contextmanager
def _atomic_output(path):
    f = NamedTemporaryFile(mode="w", dir=path.parent, delete=False)
    try:
        with f:
            yield f
        Path(f.name).replace(path)
    finally:
        Path(f.name).unlink(missing_ok=True)


def _save_json(path, data):
    with _atomic_output(path) as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def _ensure_dataset_description(root):
    """Create derivative provenance once, preserving any existing description."""
    from . import __version__

    try:
        with (root / "dataset_description.json").open("x") as f:
            json.dump({"Name": "NeuroResp derivatives", "BIDSVersion": "1.11.2",
                       "DatasetType": "derivative",
                       "GeneratedBy": [{"Name": "neuroresp", "Version": __version__}]}, f, indent=2)
            f.write("\n")
    except FileExistsError:
        pass


def _fallback(root, row):
    return root / "_run_status" / (quote(row["run_id"], safe="") + ".json")


def _missing(folder, workflow):
    return [name for name in REQUIRED[workflow] if not (folder / name).is_file()]


def _command(*args):
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    result = subprocess.run([sys.executable, "-m", "neuroresp.cli", *map(str, args)],
                            capture_output=True, text=True, env=env)
    if result.returncode:
        raise ValueError(result.stderr.strip() or f"{args[0]} exited with code {result.returncode}")


def _hybrid_qc(summary, mri, belt):
    """Preserve source sample coverage and the worst contributing source grade."""
    belt = dict(belt)
    coverage = belt.get("coverage_frac")
    if coverage is not None and not belt.get("status"):
        # The belt exporter supplies coverage without an overall grade. Apply
        # the same 75% / 90% coverage cutoffs as the MRI QC screen.
        belt["status"] = "fail" if coverage < 0.75 else "warn" if coverage < 0.90 else "pass"
    contributors = [(share, qc) for share, qc in ((summary.get("belt_share", 0), belt),
                    (summary.get("mri_share", 0), mri)) if share > 0]
    qc = dict(contributors[0][1]) if len(contributors) == 1 else {}
    grades = [q.get("status") for _, q in contributors]
    if not grades:
        qc.update(status="fail", flags=["No retained cycles"])
    else:
        order = ("pass", "warn", "fail")
        qc["status"] = max(grades, key=order.index) if all(g in order for g in grades) else None
        qc["flags"] = list(dict.fromkeys(flag for _, q in contributors for flag in q.get("flags", [])))
        if all(q.get("coverage_frac") is not None for _, q in contributors):
            # This is source sample coverage, weighted by contributing cycle
            # share. Fused temporal coverage remains a separate summary metric.
            qc["coverage_frac"] = sum(w * q["coverage_frac"] for w, q in contributors)
    return {"qc": qc, "mri_qc_status": mri.get("status"), "belt_qc_status": belt.get("status")}


def _header_args(pe_direction, slice_direction, trust_sidecar_tr):
    args = ["--pe-direction", pe_direction] if pe_direction is not None else []
    if slice_direction is not None:
        args.extend(["--slice-direction", slice_direction])
    if trust_sidecar_tr:
        args.append("--trust-sidecar-tr")
    return args


def run_manifest_row(row, out_dir, *, workflow=None, jobs=2, backend="python2d", mode="auto",
                     skip_existing=True, plot=True, pe_direction=None, slice_direction=None, trust_sidecar_tr=False):
    """Process one manifest row, retaining an error record even if its directory is blocked."""
    root = Path(out_dir).resolve()
    dest = (root / row["out_dir"]).resolve()
    workflow = workflow or row.get("workflow") or "extract"
    status_path = dest / "run_status.json"
    fallback = _fallback(root, row)
    started = time.monotonic()
    stage = "prepare"
    inputs = {"bold_path": str(row.get("bold_path", "")), "physio_path": str(row.get("physio_path", "")),
              "backend": backend, "mode": mode}
    if pe_direction is not None:
        inputs["pe_direction"] = pe_direction
    if slice_direction is not None:
        inputs["slice_direction"] = slice_direction
    if trust_sidecar_tr:
        inputs["trust_sidecar_tr"] = True
    writable = False
    try:
        if not dest.is_relative_to(root) or dest == root:
            raise ValueError("Run output must be a subdirectory of the batch output root")
        dest.mkdir(parents=True, exist_ok=True)
        writable = True
        previous = {}
        if skip_existing and not fallback.exists():
            try:
                previous = _json(status_path)
            except (ValueError, UnicodeDecodeError):
                pass
        paired = bool(inputs["physio_path"])
        if workflow in ("belt", "extract-fuse") and paired and not _respiratory_physio(inputs["physio_path"]):
            raise ValueError(f"No respiratory belt channel in {inputs['physio_path']}")
        if workflow != "belt" and _entities(Path(inputs["bold_path"]).name).get("part", "mag") != "mag":
            raise ValueError("MRI extraction requires a magnitude BOLD image")
        # Legacy status files without inputs can only represent default header handling.
        matching = (previous["inputs"] == inputs if "inputs" in previous
                    else pe_direction is None and slice_direction is None and not trust_sidecar_tr)
        if (previous.get("workflow") == workflow and previous.get("status") == "ok"
                and matching and not _missing(dest, workflow)):
            return previous
        _save_json(status_path, {"workflow": workflow, "status": "error", "error": "Run interrupted", "elapsed_s": 0})
        mri = dest / "mri" if workflow == "extract-fuse" else dest
        belt = dest / "belt" if workflow == "extract-fuse" else dest
        plot_args = [] if plot else ["--no-plot"]
        if workflow not in WORKFLOWS:
            raise ValueError(f"Unknown batch workflow: {workflow}")
        if workflow != "belt":
            stage = "extract"
            reuse = (workflow == "denoise" and matching and previous.get("workflow") in ("extract", "denoise")
                     and (previous.get("status") == "ok" or previous.get("stage") == "denoise")
                     and not _missing(mri, "extract"))
            if not reuse:
                _command("extract", row["bold_path"], "--out", mri, "--mode", mode, "--backend", backend,
                         "--jobs", jobs, *_header_args(pe_direction, slice_direction, trust_sidecar_tr), *plot_args)
        if workflow == "belt" or (workflow == "extract-fuse" and paired):
            stage = "belt"
            _command("belt", row["physio_path"], "--out", belt, *plot_args)
        if workflow == "extract-fuse":
            stage = "fuse"
            if paired:
                _command("fuse", belt, mri, "--out", dest, *plot_args)
                summary = _json(dest / "summary.json")
            else:
                shutil.copyfile(mri / "breaths.tsv", dest / "fused_breaths.tsv")
                summary = _json(mri / "summary.json")
                from .fuse import _recording_support, _union_coverage

                window, mri_coverage = _recording_support(mri / "breaths.tsv")
                cycles = pd.read_csv(dest / "fused_breaths.tsv", sep="\t")
                summary.update(belt_share=0.0, mri_share=float(bool(summary["n_breaths"])), n_sensor_switches=0,
                               belt_coverage_frac=None, mri_coverage_frac=mri_coverage,
                               fused_coverage_frac=_union_coverage(cycles, window))
                _save_json(dest / "summary.json", summary)
                if plot:
                    from .report import save_fuse_qc_figure

                    save_fuse_qc_figure(cycles, summary, dest / "qc.png")
            meta = _json(mri / "metadata.json")
            belt_qc = _json(belt / "metadata.json").get("qc", {}) if paired else {}
            meta.update(_hybrid_qc(summary, meta.get("qc", {}), belt_qc))
            meta["fusion_source"] = "belt+mri" if paired else "mri_only"
            _save_json(dest / "metadata.json", meta)
        if workflow == "denoise":
            stage = "denoise"
            _command("denoise", mri / "respiration.csv", "--out-confounds", dest / "confounds.tsv")
        missing = _missing(dest, workflow)
        if missing:
            raise ValueError(f"Missing {workflow} outputs: {', '.join(missing)}")
        status = {"status": "ok", "error": None}
    except Exception as exc:
        status = {"status": "error", "error": str(exc)}
    status.update(workflow=workflow, inputs=inputs, stage=stage, elapsed_s=round(time.monotonic() - started, 3))
    if writable:
        try:
            _save_json(status_path, status)
            fallback.unlink(missing_ok=True)
            return status
        except OSError as exc:
            status.update(status="error", error=f"{status['error'] or 'Cannot record completion'}: {exc}")
    try:
        fallback.parent.mkdir(parents=True, exist_ok=True)
        _save_json(fallback, {**status, "run_id": row["run_id"], "out_dir": str(row["out_dir"])})
    except OSError as exc:
        status["error"] += f" (fallback status unavailable: {exc})"
    return status


def _worker_init():
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")


def run_batch(manifest, out_dir, *, workflow=None, workers=1, jobs=2, backend="python2d",
              mode="auto", skip_existing=True, array_index=None, plot=True, aggregate=True,
              pe_direction=None, slice_direction=None, trust_sidecar_tr=False):
    frame = _table(manifest)
    if workers < 1 or jobs < 1 or frame.out_dir.duplicated().any():
        raise ValueError("Expected positive worker/job counts and unique run directories")
    frame["workflow"] = workflow or frame.get("workflow", "extract")
    frame["workflow"] = frame.workflow.replace("", "extract")
    if not frame.workflow.isin(WORKFLOWS).all() or frame.run_id.duplicated().any():
        raise ValueError("Expected supported workflows and distinct run IDs")
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    _ensure_dataset_description(root)
    # Snapshot the entire effective plan atomically, including pending array rows.
    with _atomic_output(root / "manifest.tsv") as f:
        frame.to_csv(f, sep="\t", index=False)
    if array_index is not None:
        index = os.environ.get("SLURM_ARRAY_TASK_ID") if array_index == "slurm" else array_index
        if index is None or not 0 <= int(index) < len(frame):
            raise ValueError("Array index outside manifest or SLURM_ARRAY_TASK_ID missing")
        frame = frame.iloc[[int(index)]]
    worker = partial(run_manifest_row, out_dir=out_dir, workflow=workflow, jobs=jobs, backend=backend,
                     mode=mode, skip_existing=skip_existing, plot=plot,
                     pe_direction=pe_direction, slice_direction=slice_direction,
                     trust_sidecar_tr=trust_sidecar_tr)
    rows = frame.to_dict("records")
    if workers > 1 and len(rows) > 1:
        with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init) as pool:
            results = list(pool.map(worker, rows))
    else:
        results = list(map(worker, rows))
    if aggregate and array_index is None:
        errors = {row["run_id"]: s for row, s in zip(rows, results) if s["status"] == "error"}
        aggregate_cohort(out_dir, manifest=frame, plot=plot, _errors=errors)
    return results


def write_slurm_script(manifest_path, out_dir, sbatch_path, workflow=None, *, jobs=2,
                       backend="python2d", mode="auto", skip_existing=True, plot=True,
                       pe_direction=None, slice_direction=None, trust_sidecar_tr=False):
    n = len(_table(manifest_path))
    if n == 0 or jobs < 1:
        raise ValueError("A Slurm array needs a non-empty manifest and positive CPU count")
    command = ["neuroresp", "batch", "run", str(Path(manifest_path).resolve()), "--out",
               str(Path(out_dir).resolve()), "--array-index", "slurm", "--jobs", str(jobs),
               "--mode", mode, "--backend", backend, "--no-aggregate"]
    command += _header_args(pe_direction, slice_direction, trust_sidecar_tr)
    if workflow:
        command += ["--workflow", workflow]
    if skip_existing:
        command.append("--skip-existing")
    if not plot:
        command.append("--no-plot")
    path = Path(sbatch_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!/bin/bash\n#SBATCH --array=0-{n-1}\n#SBATCH --cpus-per-task={jobs}\n"
                    "set -eu\nexport OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1\n" + shlex.join(command) + "\n")
    return path


def _scan(root):
    rows = []
    for pattern in ("sub-*/func/*", "sub-*/ses-*/func/*"):
        for dest in sorted(root.glob(pattern)):
            if any((dest / name).is_file() for name in ("metadata.json", "summary.json", "run_status.json")):
                rows.append({**_identity(dest.name), "out_dir": str(dest.relative_to(root))})
    for path in (root / "_run_status").glob("*.json"):
        state = _json(path)
        rows.append({**_identity(state["run_id"]), "out_dir": state["out_dir"]})
    return pd.DataFrame(rows, columns=IDENTITY + ["out_dir"]).drop_duplicates("run_id")


def _cohort_row(root, row, counts, errors):
    folder = root / row["out_dir"]
    record = {k: row.get(k, "") for k in IDENTITY}
    record.update(workflow=row.get("workflow", ""), run_status="pending")
    try:
        state = errors.get(row["run_id"]) or _json(_fallback(root, row)) or _json(folder / "run_status.json")
        if record["workflow"] and state.get("workflow") != record["workflow"]:
            return record
        record.update(workflow=record["workflow"] or state.get("workflow", ""), error=state.get("error"))
        if state.get("status") == "error":
            return {**record, "run_status": "error"}
        if record["workflow"]:
            if state.get("status") != "ok":
                return record
            missing = _missing(folder, record["workflow"])
            if missing:
                raise ValueError("Completed run is missing " + ", ".join(missing))
        elif not all((folder / f).is_file() for f in ("summary.json", "metadata.json")):
            return record
        meta, summary = _json(folder / "metadata.json"), _json(folder / "summary.json")
        hybrid = record["workflow"] == "extract-fuse" or "fusion_source" in meta
        if hybrid and "mri_qc_status" not in meta:
            mri = _json(folder / "mri" / "metadata.json").get("qc", meta.get("qc", {}))
            belt = _json(folder / "belt" / "metadata.json").get("qc", {})
            meta.update(_hybrid_qc(summary, mri, belt))
        qc = meta.get("qc", {})
        if hybrid:
            record.update(mri_qc_status=meta.get("mri_qc_status"), belt_qc_status=meta.get("belt_qc_status"))
        elif meta.get("source") == "belt" or record["workflow"] == "belt":
            record["belt_qc_status"] = qc.get("status")
        else:
            record["mri_qc_status"] = qc.get("status")
        acq = meta.get("acquisition", {})
        flags = qc.get("flags", [])
        record.update({k: summary.get(k) if summary.get(k) is not None else qc.get(k) for k in METRICS})
        if hybrid:
            record["coverage_frac"] = qc.get("coverage_frac")
        record.update(run_status="ok", mode=acq.get("mode", meta.get("source")), tr_s=acq.get("tr_s"),
                      qc_status=qc.get("status"), qc_flags=" | ".join(flags))
        if not record["workflow"]:
            record["workflow"] = ("extract-fuse" if "fusion_source" in meta else
                                  "belt" if meta.get("source") == "belt" else
                                  "denoise" if (folder / "confounds.tsv").exists() else "extract")
        counts.update(set(flags))
    except (ValueError, OSError, TypeError, AttributeError) as exc:
        record.update(run_status="error", error=str(exc))
    return record


def aggregate_cohort(out_dir, manifest=None, *, plot=True, _errors=None) -> dict:
    """Summarise every planned run, retaining failed/pending rows and missing measurements."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    _ensure_dataset_description(root)
    if manifest is None and (root / "manifest.tsv").exists():
        manifest = root / "manifest.tsv"
    frame = _table(manifest) if manifest is not None else _scan(root)
    flags = Counter()
    columns = IDENTITY + ["workflow", "run_status", "qc_status", "mri_qc_status", "belt_qc_status",
                          "qc_flags", "mode", "tr_s", *METRICS, "error"]
    runs = pd.DataFrame([_cohort_row(root, r, flags, _errors or {}) for r in frame.to_dict("records")], columns=columns)
    runs.to_csv(root / "cohort_runs.tsv", sep="\t", index=False, na_rep="n/a")
    grouped = runs.assign(n_ok=runs.run_status.eq("ok"), n_error=runs.run_status.eq("error"))
    for label in ("pass", "warn", "fail"):
        grouped["n_qc_" + label] = runs.qc_status.eq(label)
    counts = ["n_ok", "n_error", "n_qc_pass", "n_qc_warn", "n_qc_fail"]
    aggregations = {"n_runs": ("run_id", "size"), **{k: (k, "sum") for k in counts}}
    for metric in ("cycle_rate_median_bpm", "duration_cv", "duration_rmssd_s", "innov_sd_ar1_s",
                   "coverage_frac", "spectral_snr_db"):
        method = "mean" if metric in ("coverage_frac", "spectral_snr_db") else "median"
        grouped[metric] = pd.to_numeric(grouped[metric], errors="coerce")
        aggregations[f"{method}_{metric}"] = (metric, method)
    grouped.groupby("subject").agg(**aggregations).to_csv(root / "participants_summary.tsv", sep="\t", na_rep="n/a")
    power = runs.fraction_power_above_volume_nyquist.dropna()
    result = {"n_runs": len(runs), **{k: int(grouped[k].sum()) for k in counts},
              "n_pending": int(runs.run_status.eq("pending").sum()),
              "top_qc_flags": dict(sorted(flags.items(), key=lambda item: (-item[1], item[0]))),
              "n_with_nyquist_estimate": len(power),
              "fraction_runs_above_20pct_nyquist": float((power > 0.20).mean()) if len(power) else None}
    _save_json(root / "cohort_qc.json", result)
    if result["n_ok"] == 0:
        (root / "cohort_qc.png").unlink(missing_ok=True)
    elif plot:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        fig = Figure(figsize=(10, 7), layout="constrained")
        FigureCanvasAgg(fig)
        a, b, c, d = fig.subplots(2, 2).flat
        labels = ["pass", "warn", "fail"]
        a.bar(labels, [result["n_qc_" + k] for k in labels])
        a.set(title="Run QC", ylabel="Runs")
        b.hist(grouped.cycle_rate_median_bpm.dropna(), color="steelblue")
        b.set(xlabel="Median breathing rate (breaths/min)", ylabel="Runs")
        c.scatter(grouped.coverage_frac, grouped.spectral_snr_db, alpha=0.7)
        c.set(xlabel="Observed fraction", ylabel="Spectral SNR (dB)")
        top = list(result["top_qc_flags"].items())[:3]
        d.axis("off")
        lines = [f"{int((power > .20).sum())}/{len(power)} measured runs exceed 20% above Nyquist", "",
                 "Most frequent QC flags", *[f"{count}  {flag}" for flag, count in top]]
        d.text(0, 0.95, "\n".join(lines), va="top", transform=d.transAxes, wrap=True)
        fig.savefig(root / "cohort_qc.png", dpi=120)
    return result


def cli_run(argv=None):
    from .cli import _add_header_options

    parser = argparse.ArgumentParser(prog="neuroresp batch", description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    plan = sub.add_parser("plan", help="Discover runs and write a manifest")
    run = sub.add_parser("run", help="Process runs locally or execute one manifest row")
    for p in (plan, run):
        p.add_argument("input", type=Path, nargs=None if p is plan else "?", help="BIDS directory" if p is plan else "BIDS directory or manifest TSV")
        p.add_argument("--out", required=True, type=Path)
        p.add_argument("--workflow", choices=WORKFLOWS)
        for flag, dest in (("participant-label", "subjects"), ("session-label", "sessions"), ("task", "tasks"),
                           ("acq", "acqs"), ("run", "runs")):
            p.add_argument("--" + flag, dest=dest, nargs="+")
        p.add_argument("--jobs", type=int, default=2)
        p.add_argument("--backend", choices=("python2d", "afni"), default="python2d")
        p.add_argument("--mode", choices=MODES, default="auto")
        _add_header_options(p)
        p.add_argument("--no-plot", action="store_true")
    plan.add_argument("--write-slurm", type=Path)
    run.add_argument("--manifest", type=Path, help="Run an external manifest TSV")
    run.add_argument("--workers", type=int, default=1)
    run.add_argument("--array-index")
    run.add_argument("--skip-existing", action="store_true")
    run.add_argument("--no-aggregate", action="store_true")
    agg = sub.add_parser("aggregate", help="Rebuild cohort QC from run outputs")
    agg.add_argument("out", type=Path)
    agg.add_argument("--manifest", type=Path)
    agg.add_argument("--no-plot", action="store_true")
    args = parser.parse_args(argv)
    if args.action == "aggregate":
        print(json.dumps(aggregate_cohort(args.out, args.manifest, plot=not args.no_plot)))
        return 0
    options = dict(workflow=args.workflow, jobs=args.jobs, backend=args.backend, mode=args.mode, plot=not args.no_plot,
                   pe_direction=args.pe_direction, slice_direction=args.slice_direction,
                   trust_sidecar_tr=args.trust_sidecar_tr)
    filters = {k: getattr(args, k) for k in ("subjects", "sessions", "tasks", "acqs", "runs")}
    manifest = getattr(args, "manifest", None) or args.input
    if manifest is None or (getattr(args, "manifest", None) and args.input and not args.input.is_dir()):
        parser.error("Supply a BIDS directory or a single manifest TSV")
    if manifest.is_dir():
        if getattr(args, "array_index", None) is not None:
            raise ValueError("--array-index requires a planned manifest TSV")
        frame = discover_bids_runs(args.input, **filters, workflow=args.workflow or "extract")
        args.out.mkdir(parents=True, exist_ok=True)
        _ensure_dataset_description(args.out)
        manifest = args.out / "manifest.tsv"
        frame.to_csv(manifest, sep="\t", index=False)
    elif args.action == "plan" or any(filters.values()):
        raise ValueError("Discovery and BIDS filters require a BIDS directory")
    if args.action == "plan":
        if args.write_slurm:
            write_slurm_script(manifest, args.out, args.write_slurm, **options)
        print(manifest)
        return 0
    results = run_batch(manifest, args.out, **options, workers=args.workers, array_index=args.array_index,
                        skip_existing=args.skip_existing, aggregate=not args.no_aggregate)
    failures = sum(s["status"] == "error" for s in results)
    print(f"{len(results)} run(s), {failures} error(s)")
    return int(bool(failures))
