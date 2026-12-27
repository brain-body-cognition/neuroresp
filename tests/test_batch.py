"""Batch discovery, execution, resumption and cohort QC on local BIDS fixtures."""

import gzip
import json
import os
import shlex
from pathlib import Path
import subprocess

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from neuroresp import aggregate_cohort, discover_bids_runs
from neuroresp.batch import cli_run, run_batch
from neuroresp.cli import main


def make_belt(folder, stem):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (stem + "_physio.tsv.gz")
    with gzip.open(path, "wt") as f:
        np.savetxt(f, np.sin(2 * np.pi * 0.27 * np.arange(3200) / 25))
    (folder / (stem + "_physio.json")).write_text(json.dumps({
        "SamplingFrequency": 25, "StartTime": 0, "Columns": ["respiratory"]}))
    return path


@pytest.fixture
def cohort(tmp_path, synthetic_multiband_scan):
    root = tmp_path / "bids"
    image, meta, _ = synthetic_multiband_scan
    folder = root / "sub-01/ses-A/func"
    stem = "sub-01_ses-A_task-rest_acq-fast_dir-AP_run-01"
    make_belt(folder, stem)
    nib.save(image, folder / (stem + "_echo-1_bold.nii.gz"))
    (folder / (stem + "_echo-1_bold.json")).write_text(json.dumps(meta))
    (folder / (stem + "_echo-2_bold.nii.gz")).touch()
    bad = root / "sub-02/func"
    bad.mkdir(parents=True)
    (bad / "sub-02_task-rest_run-02_bold.nii.gz").write_bytes(b"broken image")
    make_belt(root / "sub-03/func", "sub-03_task-rest")
    for ignored in ("derivatives", "sourcedata", ".hidden"):
        make_belt(root / ignored / "sub-99/func", "sub-99_task-rest")
    return root


def test_discovery_and_filters(cohort):
    df = discover_bids_runs(cohort)
    assert list(df.subject) == ["01", "02"]
    assert df.iloc[0].dir == "AP"
    assert df.iloc[0].run == "01" and df.iloc[0].bold_path.endswith("echo-1_bold.nii.gz")
    assert df.iloc[0].physio_path.endswith("run-01_physio.tsv.gz")
    assert Path(df.iloc[0].out_dir) == Path("sub-01/ses-A/func") / df.iloc[0].run_id
    assert df.iloc[1].physio_path == ""
    for subject in ("01", "sub-01"):
        match = discover_bids_runs(cohort, subjects=subject, sessions=["ses-A"], tasks="rest",
                                   acqs="fast", runs=["run-01"])
        assert match.run_id.tolist() == [df.run_id[0]]
    belts = discover_bids_runs(cohort, workflow="belt")
    assert list(belts.subject) == ["01", "03"] and belts.bold_path.iloc[1] == ""
    (cohort / "sub-02/func/sub-02_task-other_echo-2_bold.nii").touch()
    with pytest.warns(UserWarning, match="no unique first echo"):
        assert len(discover_bids_runs(cohort)) == 2


def test_parallel_extract_failure_resume_and_denoise(cohort, tmp_path):
    out = tmp_path / "results"
    assert main(["batch", "run", str(cohort), "--out", str(out), "--workers", "2", "--no-plot"]) == 1
    manifest = pd.read_csv(out / "manifest.tsv", sep="\t", dtype=str, keep_default_na=False)
    good, bad = (out / p for p in manifest.out_dir)
    states = [json.loads((d / "run_status.json").read_text()) for d in (good, bad)]
    assert [s["status"] for s in states] == ["ok", "error"]
    assert states[1]["error"] and states[1]["elapsed_s"] >= 0
    report = json.loads((out / "cohort_qc.json").read_text())
    assert (report["n_ok"], report["n_error"]) == (1, 1)
    stamp = (good / "respiration.csv").stat().st_mtime_ns
    status_stamp = (good / "run_status.json").stat().st_mtime_ns
    run_batch(manifest.iloc[:1], out, skip_existing=True, aggregate=False)
    assert (good / "run_status.json").stat().st_mtime_ns == status_stamp
    result = run_batch(manifest.iloc[:1], out, workflow="denoise", skip_existing=True, aggregate=False)
    assert result[0]["status"] == "ok", result
    assert (good / "respiration.csv").stat().st_mtime_ns == stamp
    assert pd.read_csv(good / "confounds.tsv", sep="\t").shape == (80, 6)
    assert cli_run(["aggregate", str(out)]) == 0
    assert (out / "cohort_qc.png").read_bytes().startswith(b"\x89PNG")


def test_planned_array_and_belt_only(cohort, tmp_path, monkeypatch):
    out = tmp_path / "array with spaces"
    script = tmp_path / "belt.sbatch"
    assert cli_run(["plan", str(cohort), "--workflow", "belt", "--out", str(out),
                    "--write-slurm", str(script), "--no-plot"]) == 0
    assert "#SBATCH --array=0-1" in script.read_text()
    subprocess.run(["bash", "-n", script], check=True)
    manifest = out / "manifest.tsv"
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "1")
    assert cli_run(["run", str(manifest), "--out", str(out), "--array-index", "slurm"]) == 0
    assert not (out / "sub-01").exists() and not (out / "cohort_qc.json").exists()
    assert aggregate_cohort(out, plot=False)["n_pending"] == 1
    rows = pd.read_csv(out / "cohort_runs.tsv", sep="\t")
    assert list(rows.run_status) == ["pending", "ok"]
    assert rows.workflow.iloc[1] == "belt"
    with pytest.raises(ValueError, match="Array index"):
        cli_run(["run", str(manifest), "--out", str(out), "--array-index", "2"])


def test_fusion_with_and_without_belt(cohort, tmp_path):
    out = tmp_path / "hybrid"
    row = discover_bids_runs(cohort, subjects="01", workflow="extract-fuse")
    for paired in (True, False):
        if not paired:
            row.loc[:, "physio_path"] = ""
        status = run_batch(row, out, plot=False)
        assert status[0]["status"] == "ok", status
        dest = out / row.out_dir.iloc[0]
        source = json.loads((dest / "metadata.json").read_text())["fusion_source"]
        summary = json.loads((dest / "summary.json").read_text())
        assert source == ("belt+mri" if paired else "mri_only")
        assert (dest / "fused_breaths.tsv").is_file()
        if not paired:
            assert summary["mri_share"] == 1 and summary["belt_share"] == 0
            assert set(pd.read_csv(dest / "fused_breaths.tsv", sep="\t").source) == {"mri"}


def test_scan_aggregation_and_nyquist_denominator(tmp_path):
    for i, (qc, power) in enumerate([("pass", 0.2), ("warn", 0.21), ("fail", None)]):
        d = tmp_path / "sub-01/func" / f"sub-01_task-rest_run-{i+1}"
        d.mkdir(parents=True)
        meta = {"qc": {"status": qc, "flags": [] if qc == "pass" else ["low coverage"],
                       "coverage_frac": 0.7 + 0.1*i, "spectral_snr_db": 3*i,
                       "fraction_power_above_volume_nyquist": power}, "acquisition": {"tr_s": 2}}
        (d / "metadata.json").write_text(json.dumps(meta))
        (d / "summary.json").write_text(json.dumps({"cycle_rate_median_bpm": 12 + i, "amp_lsd": 0.1,
                                                    "amp_log_sd": 0.9, "duration_cv": i}))
    result = aggregate_cohort(tmp_path, plot=False)
    assert result["n_ok"] == 3 and result["top_qc_flags"] == {"low coverage": 2}
    assert result["n_with_nyquist_estimate"] == 2
    assert result["fraction_runs_above_20pct_nyquist"] == 0.5
    p = pd.read_csv(tmp_path / "participants_summary.tsv", sep="\t").iloc[0]
    assert p.n_qc_pass == p.n_qc_warn == p.n_qc_fail == 1
    assert p.median_cycle_rate_median_bpm == 13 and p.mean_coverage_frac == pytest.approx(0.8)
    assert p.mean_spectral_snr_db == 3
    runs = pd.read_csv(tmp_path / "cohort_runs.tsv", sep="\t")
    assert (runs.amp_lsd == 0.1).all() and (runs.amp_log_sd == 0.9).all()


@pytest.mark.realdata
def test_reading_brain_manifest_pairs_uncompressed_physio():
    data = Path(os.environ.get("DATA_ROOT", Path.home() / "projects/brain-body-cognition-data"))
    root = data / "reading_brain_l1/raw"
    stem = "sub-01_task-rest_acq-singleband"
    folder = root / "sub-01/func"
    if not all((folder / (stem + suffix)).is_file() for suffix in ("_bold.nii.gz", "_physio.tsv")):
        pytest.skip("Paired Reading Brain scan and belt are not staged locally")
    frame = discover_bids_runs(root, subjects="sub-01", tasks="rest", acqs="singleband")
    assert frame.run_id.tolist() == [stem]
    assert Path(frame.bold_path.iloc[0]).is_file()
    assert Path(frame.physio_path.iloc[0]) == folder / (stem + "_physio.tsv")


def test_magnitude_parts_collapse_to_one_first_echo(tmp_path):
    folder = tmp_path / "sub-01/func"
    stem = "sub-01_task-rest"
    belt = make_belt(folder, stem)
    for echo in (1, 2):
        for part in ("mag", "phase", "real", "imag"):
            (folder / f"{stem}_echo-{echo}_part-{part}_bold.nii.gz").touch()
    (folder / f"{stem}_echo-1_bold.nii.gz").touch()
    (folder / "sub-01_task-other_part-phase_bold.nii.gz").touch()
    frame = discover_bids_runs(tmp_path, workflow="extract-fuse")
    assert frame.run_id.tolist() == [stem]
    assert Path(frame.bold_path[0]).name == f"{stem}_echo-1_part-mag_bold.nii.gz"
    assert frame.physio_path[0] == str(belt)


@pytest.mark.parametrize("label", ["cardiac", "ecg", "ppg", "pulse", None])
def test_batch_rejects_nonrespiratory_recordings(tmp_path, label):
    folder = tmp_path / "bids/sub-01/func"
    stem = "sub-01_task-rest"
    physio = make_belt(folder, stem + (f"_recording-{label}" if label else ""))
    (folder / f"{stem}_bold.nii").touch()
    if label is None:
        # Explicit Columns inherited from the dataset override the single-channel default.
        physio.with_suffix("").with_suffix(".json").unlink()
        (tmp_path / "bids/task-rest_physio.json").write_text(json.dumps({
            "Columns": ["cardiac"], "SamplingFrequency": 25}))
    assert discover_bids_runs(tmp_path / "bids", workflow="belt").empty
    manifest = discover_bids_runs(tmp_path / "bids")
    assert manifest.physio_path.tolist() == [""]
    manifest["physio_path"] = str(physio)  # An older or hand-written manifest also needs validation.
    status, = run_batch(manifest, tmp_path / "out", workflow="belt", plot=False)
    assert status["status"] == "error" and "respiratory" in status["error"]


@pytest.mark.parametrize(("workflow", "missing"), [
    ("extract", "breaths.tsv"), ("belt", "respiration.csv"),
    ("extract-fuse", "fused_breaths.tsv"), ("denoise", "respiration.csv"),
    ("extract", "run_status.json"),
])
def test_skip_requires_committed_workflow_and_complete_outputs(tmp_path, monkeypatch, workflow, missing):
    from neuroresp import batch
    row = {"run_id": "sub-01_task-rest", "out_dir": "sub-01/func/sub-01_task-rest",
           "workflow": workflow, "bold_path": "image.nii", "physio_path": ""}
    dest = tmp_path / row["out_dir"]
    dest.mkdir(parents=True)
    for name in set(batch.REQUIRED[workflow]) | {"summary.json", "metadata.json", "run_status.json"}:
        if name != missing:
            (dest / name).write_text(json.dumps({"workflow": workflow, "status": "ok"}))
    calls = []
    def command(*args):
        calls.append(args[0])
        raise ValueError("attempted repair")
    monkeypatch.setattr(batch, "_command", command)
    status = batch.run_manifest_row(row, tmp_path)
    assert calls and status["status"] == "error"


@pytest.mark.parametrize("blocked", ["directory", "status", "final_status"])
def test_blocked_run_status_survives_aggregation_and_retry(cohort, tmp_path, monkeypatch, blocked):
    from neuroresp import batch
    frame = discover_bids_runs(cohort, workflow="belt")
    root = tmp_path / "out"
    dest = root / frame.out_dir[0]
    if blocked == "directory":
        dest.parent.mkdir(parents=True)
        dest.touch()
    elif blocked == "status":
        (dest / "run_status.json").mkdir(parents=True)
    else:
        write = batch._save_json
        def deny_final(path, data):
            if path == dest / "run_status.json" and data["status"] == "ok":
                raise PermissionError("status write denied")
            write(path, data)
        monkeypatch.setattr(batch, "_save_json", deny_final)
    results = run_batch(frame, root, plot=False)
    assert [s["status"] for s in results] == ["error", "ok"]
    assert len(list((root / "_run_status").glob("*.json"))) == 1
    assert aggregate_cohort(root, plot=False)["n_error"] == 1
    if blocked == "directory":
        dest.unlink()
    elif blocked == "status":
        (dest / "run_status.json").rmdir()
    else:
        monkeypatch.undo()
    assert run_batch(frame, root, plot=False)[0]["status"] == "ok"
    assert not list((root / "_run_status").glob("*.json"))
    assert aggregate_cohort(root, plot=False)["n_ok"] == 2


def test_external_array_manifest_workflow_override_and_pending_rows(cohort, tmp_path):
    frame = discover_bids_runs(cohort)
    external, root = tmp_path / "plan.tsv", tmp_path / "out"
    frame.to_csv(external, sep="\t", index=False)
    # The unexecuted row already has an old extract success.
    dest = root / frame.out_dir.iloc[1]
    dest.mkdir(parents=True)
    (dest / "run_status.json").write_text('{"workflow":"extract","status":"ok"}')
    for f in ("respiration.csv", "confounds.tsv"):
        (dest / f).touch()
    assert cli_run(["run", "--manifest", str(external), "--workflow", "denoise", "--out", str(root),
                    "--array-index", "0", "--no-plot"]) == 0
    effective = pd.read_csv(root / "manifest.tsv", sep="\t")
    assert list(effective.workflow) == ["denoise", "denoise"]
    assert list(pd.read_csv(external, sep="\t").workflow) == ["extract", "extract"]
    assert aggregate_cohort(root, plot=False)["n_pending"] == 1
    rows = pd.read_csv(root / "cohort_runs.tsv", sep="\t")
    assert list(rows.run_status) == ["ok", "pending"]
    assert list(rows.workflow) == ["denoise", "denoise"]
    (root / frame.out_dir.iloc[0] / "confounds.tsv").unlink()
    (root / "cohort_qc.png").write_bytes(b"previous plot")
    result = aggregate_cohort(root, plot=False)
    assert result["n_ok"] == 0 and result["n_error"] == 1
    assert not (root / "cohort_qc.png").exists()


@pytest.mark.parametrize(("belt_share", "grade", "coverage", "fused_coverage"),
                         [(1, "pass", 1, .9), (.5, "fail", .8, .95), (0, "fail", .6, .55)])
def test_fusion_attributes_qc_to_contributing_sensors(cohort, tmp_path, monkeypatch,
                                                     belt_share, grade, coverage, fused_coverage):
    from neuroresp import batch
    frame = discover_bids_runs(cohort, subjects="01", workflow="extract-fuse")
    root = tmp_path / "out"
    def command(name, *args):
        dest = Path(args[args.index("--out") + 1])
        dest.mkdir(parents=True, exist_ok=True)
        if name == "fuse":
            (dest / "summary.json").write_text(json.dumps({"belt_share": belt_share, "mri_share": 1-belt_share, "fused_coverage_frac": fused_coverage}))
            (dest / "fused_breaths.tsv").touch()
        else:
            qc = ({"status": "fail", "coverage_frac": .6, "flags": ["MRI coverage"]}
                  if name == "extract" else {"coverage_frac": 1.0})
            (dest / "metadata.json").write_text(json.dumps({"qc": qc}))
    monkeypatch.setattr(batch, "_command", command)
    assert run_batch(frame, root, plot=False)[0]["status"] == "ok"
    row = pd.read_csv(root / "cohort_runs.tsv", sep="\t").iloc[0]
    assert (row.qc_status, row.belt_qc_status, row.mri_qc_status) == (grade, "pass", "fail")
    assert row.coverage_frac == pytest.approx(coverage)
    assert row.fused_coverage_frac == pytest.approx(fused_coverage)
    assert ("MRI coverage" in str(row.qc_flags)) == (belt_share < 1)


def test_all_failed_rerun_removes_previous_plot(cohort, tmp_path):
    manifest = discover_bids_runs(cohort, subjects="02")
    root = tmp_path / "out"
    root.mkdir()
    plot = root / "cohort_qc.png"
    plot.write_bytes(b"previous successful cohort")
    status, = run_batch(manifest, root)
    assert status["status"] == "error" and not plot.exists()


def test_batch_writes_bids_derivative_description_and_preserves_edits(cohort, tmp_path):
    from neuroresp import __version__

    out = tmp_path / "derivatives"
    cli_run(["plan", str(cohort), "--out", str(out), "--workflow", "belt"])
    path = out / "dataset_description.json"
    desc = json.loads(path.read_text())
    assert desc["Name"] and desc["BIDSVersion"] == "1.11.2"
    assert desc["DatasetType"] == "derivative"
    assert desc["GeneratedBy"] == [{"Name": "neuroresp", "Version": __version__}]
    desc["Name"] = "User-edited provenance"
    path.write_text(json.dumps(desc))
    before = path.read_bytes()
    frame = discover_bids_runs(cohort, subjects="03", workflow="belt")
    assert run_batch(frame, out, plot=False)[0]["status"] == "ok"
    assert path.read_bytes() == before
    # Running an external manifest into a new root also initialises provenance.
    fresh = tmp_path / "fresh"
    assert run_batch(frame, fresh, plot=False)[0]["status"] == "ok"
    assert json.loads((fresh / "dataset_description.json").read_text())["GeneratedBy"] == desc["GeneratedBy"]


def test_batch_header_options_and_cache(cohort, tmp_path, monkeypatch):
    out = tmp_path / "out"
    script = tmp_path / "extract.sbatch"
    assert main(["batch", "plan", str(cohort), "--participant-label", "01", "--out", str(out),
                 "--write-slurm", str(script), "--no-plot", "--pe-direction", "j-",
                 "--slice-direction", "k-", "--trust-sidecar-tr"]) == 0
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "0")
    command = shlex.split(script.read_text().splitlines()[-1])
    assert main(command[1:]) == 0
    dest = out / discover_bids_runs(cohort).iloc[0].out_dir
    inputs = json.loads((dest / "run_status.json").read_text())["inputs"]
    assert inputs["pe_direction"] == "j-" and inputs["trust_sidecar_tr"] is True
    meta = json.loads((dest / "metadata.json").read_text())["extraction_metadata"]
    assert inputs["slice_direction"] == meta["slice_direction_override"] == "k-"
    assert meta["pe_direction_override"] == "j-" and meta["trust_sidecar_tr"] is True

    calls = []
    monkeypatch.setattr("neuroresp.batch._command", lambda *args: calls.append(args))
    assert main(command[1:]) == 0
    assert not calls
    command.remove("--trust-sidecar-tr")
    assert main(command[1:]) == 0
    assert len(calls) == 1
    command[command.index("--pe-direction") + 1] = "j"
    assert main(command[1:]) == 0
    assert len(calls) == 2
    command[command.index("--slice-direction") + 1] = "k"
    assert main(command[1:]) == 0
    assert len(calls) == 3
