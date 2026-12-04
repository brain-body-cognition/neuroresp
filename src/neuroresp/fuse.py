"""Combine complete belt and MRI breath cycles measured on a common clock."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .breaths import COLUMNS, summarize_respiration


def clipped_cycles(breaths_df, sample_mask, fs, *, start_time=0.0) -> np.ndarray:
    """Flag cycles touching a bad sample (including either trough) or missing coverage."""
    mask = np.asarray(sample_mask, dtype=bool)
    if mask.ndim != 1 or not np.isfinite(fs) or fs <= 0 or not np.isfinite(start_time):
        raise ValueError("Expected a 1D bad-sample mask, positive rate and finite start time")
    starts = (breaths_df["start_s"].to_numpy(float) - start_time) * fs
    ends = (breaths_df["end_s"].to_numpy(float) - start_time) * fs
    if not np.isfinite(starts).all() or not np.isfinite(ends).all() or np.any(ends <= starts):
        raise ValueError("Expected finite, ordered cycle endpoints")
    tol = 1e-7  # Round-off at a sample exactly on a cycle boundary.
    left = np.ceil(starts - tol).astype(int)
    right = np.floor(ends + tol).astype(int)
    counts = np.r_[0, np.cumsum(mask)]
    bad = counts[np.clip(right + 1, 0, len(mask))] > counts[np.clip(left, 0, len(mask))]
    return bad | (starts < -tol) | (ends > len(mask) - 1 + tol) | (right < left)


def _ordered_cycles(breaths, source):
    frame = pd.DataFrame(columns=COLUMNS) if breaths is None else breaths.copy()
    if not {"start_s", "end_s"}.issubset(frame):
        raise ValueError(f"{source} table requires start_s and end_s")
    frame = frame.assign(source=source).sort_values("start_s", kind="stable")
    if "segment" not in frame:
        frame["segment"] = 0
    if "clipped" not in frame:
        frame["clipped"] = False
    starts, ends = frame.start_s.to_numpy(float), frame.end_s.to_numpy(float)
    if (not np.isfinite(starts).all() or not np.isfinite(ends).all()
            or np.any(ends <= starts) or np.any(starts[1:] < ends[:-1])):
        raise ValueError(f"{source} cycles must have finite endpoints and be non-overlapping")
    return frame


def fuse_cycles(belt_breaths, mri_breaths, *, belt_bad=None, window=None,
                pad_bad=True, max_gap_s=0.20) -> pd.DataFrame:
    """Prefer good belt cycles and fill uncovered intervals with complete MRI cycles.

    Flags follow the original order of belt rows. By default the neighbouring
    belt cycle on either side of a flagged cycle is also excluded within a bout.
    """
    lo, hi = (-np.inf, np.inf) if window is None else window
    if not lo < hi or not np.isfinite(max_gap_s) or max_gap_s < 0:
        raise ValueError("Expected an ordered time window and finite non-negative gap limit")
    belt = pd.DataFrame(columns=COLUMNS) if belt_breaths is None else belt_breaths
    bad = np.zeros(len(belt), bool) if belt_bad is None else np.asarray(belt_bad, bool)
    if bad.shape != (len(belt),):
        raise ValueError("Supply one belt quality flag per cycle")
    belt = _ordered_cycles(belt.assign(_bad=bad), "belt")
    bad = belt.pop("_bad").to_numpy(dtype=bool, copy=True)
    bad |= belt.clipped.eq(True).to_numpy()
    if pad_bad and len(belt) > 1:
        adjacent = ((belt.segment.to_numpy()[1:] == belt.segment.to_numpy()[:-1])
                    & (belt.start_s.to_numpy()[1:] - belt.end_s.to_numpy()[:-1] <= max_gap_s))
        original = bad.copy()
        bad[1:] |= adjacent & original[:-1]
        bad[:-1] |= adjacent & original[1:]
    # Allow for round-off when clocks represent the same trough or window boundary.
    eps = 1e-6  # seconds
    # Padding on the full run keeps flagged neighbours just outside the window effective.
    good = belt.loc[~bad & (belt.start_s >= lo - eps) & (belt.end_s <= hi + eps)]
    mri = _ordered_cycles(mri_breaths, "mri")
    mri = mri.loc[(mri.start_s >= lo - eps) & (mri.end_s <= hi + eps)]
    next_belt = np.searchsorted(good.end_s.to_numpy(float) - eps, mri.start_s.to_numpy(float), side="right")
    next_start = np.r_[good.start_s.to_numpy(float), np.inf][next_belt]
    mri = mri.loc[mri.end_s.to_numpy(float) <= next_start + eps]
    rows = [frame for frame in (good, mri) if len(frame)]
    if rows:
        fused = pd.concat(rows, ignore_index=True).sort_values("start_s", ignore_index=True)
        source, segment = fused.source.to_numpy(), fused.segment.to_numpy()
        breaks = ((source[1:] != source[:-1]) | (segment[1:] != segment[:-1])
                  | (fused.start_s.to_numpy()[1:] - fused.end_s.to_numpy()[:-1] > max_gap_s + 1e-12))
        fused["segment"] = np.r_[0, np.cumsum(breaks)]
    else:
        fused = pd.DataFrame(columns=[*COLUMNS, "clipped"])
    # Quality-rejected cycles no longer appear in the retained table. Preserve
    # their censoring status for summary inference, even with no MRI replacement.
    fused.attrs["belt_cycles_dropped"] = bool(bad.any())
    return fused


def _union_coverage(cycles, window):
    """Length of the union of retained intervals within the acquisition window."""
    if window is None:
        return None
    lo, hi = window
    if not np.isfinite([lo, hi]).all() or hi <= lo:
        raise ValueError("Coverage requires a finite, positive scan window")
    exposure, end = 0.0, lo
    for start, stop in cycles[["start_s", "end_s"]].sort_values("start_s").to_numpy(float):
        start, stop = max(start, lo, end), min(stop, hi)
        if stop > start:
            exposure += stop - start
            end = stop
    return float(exposure / (hi - lo))


def summarize_fused(fused_df, *, belt_clip_fraction=None, clip_depth_thresh=0.05,
                    window=None, belt_coverage_frac=None, mri_coverage_frac=None,
                    belt_sigh_censored=False) -> dict:
    """Summarise complete cycle timing. Depth and inspiratory shape require a single sensor."""
    sources = fused_df.sort_values("start_s").source.to_numpy()
    if not set(sources) <= {"belt", "mri"}:
        raise ValueError("Expected fused rows labelled belt or mri")
    mixed = len(set(sources)) == 2
    belt_share = float(np.mean(sources == "belt")) if len(sources) else 0.0
    polarity = "false"
    if len(sources) and not mixed and "polarity_known" in fused_df:
        values = fused_df.polarity_known.astype(str).str.lower().unique()
        if len(values) == 1:
            polarity = values[0]
    summary = summarize_respiration(
        fused_df, mixed_units=mixed, polarity_known=polarity,
        clip_fraction=belt_clip_fraction if belt_share > 0 else None,
        clip_depth_thresh=clip_depth_thresh,
    )
    if (belt_sigh_censored or fused_df.attrs.get("belt_cycles_dropped")
            or (belt_clip_fraction is not None and belt_clip_fraction > 0)):
        summary.update(sigh_rate_censored=True, sigh_rate_per_min=None)
    summary.update(fused_coverage_frac=_union_coverage(fused_df, window),
                   belt_coverage_frac=belt_coverage_frac, mri_coverage_frac=mri_coverage_frac,
                   belt_share=belt_share,
                   mri_share=float(np.mean(sources == "mri")) if len(sources) else 0.0,
                   n_sensor_switches=int(np.count_nonzero(sources[1:] != sources[:-1])))
    return summary


def clipping_bias(features, clean, *, recovered=None) -> dict:
    """Compare selected and eligible run means, excluding missing values per feature."""
    x = np.asarray(features, dtype=float)
    clean = np.asarray(clean, dtype=bool)
    recovered = np.zeros_like(clean) if recovered is None else np.asarray(recovered, dtype=bool)
    if x.ndim not in (1, 2) or not len(x) or clean.shape != (len(x),) or recovered.shape != clean.shape:
        raise ValueError("Expected one clean/recovered flag per eligible run")

    def mean(mask):
        selected = x[mask]
        finite = np.isfinite(selected)
        count = finite.sum(axis=0)
        return np.divide(np.where(finite, selected, 0).sum(axis=0), count,
                         out=np.full(x.shape[1:], np.nan), where=count > 0)

    eligible = mean(np.ones(len(x), bool))
    hybrid = clean | recovered
    return dict(clean_fraction=float(clean.mean()), hybrid_fraction=float(hybrid.mean()),
                clean_shift=mean(clean) - eligible, hybrid_shift=mean(hybrid) - eligible)


def _read_breaths(path):
    frame = pd.read_csv(path, sep="\t")
    missing = set(COLUMNS) - set(frame)
    if missing:
        raise ValueError(f"{path} lacks breath columns: {', '.join(sorted(missing))}")
    return frame


def _recording_support(breath_path):
    """Read source coverage and its recording clock when derivative metadata exists."""
    if breath_path.name != "breaths.tsv":
        return None, None
    metadata_path = breath_path.with_name("metadata.json")
    meta = json.loads(metadata_path.read_text()) if metadata_path.is_file() else {}
    coverage = meta.get("qc", {}).get("coverage_frac")
    acquisition = meta.get("acquisition", {})
    if acquisition.get("n_frames") and acquisition.get("tr_s"):
        window = (0.0, acquisition["n_frames"] * acquisition["tr_s"])
    else:
        window = None
    path = breath_path.with_name("respiration.csv")
    if path.is_file():
        table = pd.read_csv(path)
        if len(table) >= 2:
            t = table.time_s.to_numpy(float)
            if window is None:
                window = (float(t[0]), float(t[-1] + np.median(np.diff(t))))
            if coverage is None and "observed_mask" in table:
                coverage = float(table.observed_mask.mean())
    return window, coverage


def cli_run(argv=None):
    parser = argparse.ArgumentParser(prog="neuroresp fuse", description=__doc__)
    parser.add_argument("belt", type=Path, help="Belt output directory or breath TSV")
    parser.add_argument("mri", type=Path, help="MRI output directory or breath TSV")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--no-plot", action="store_true", help="Skip the QC figure")
    args = parser.parse_args(argv)
    belt_path = args.belt / "breaths.tsv" if args.belt.is_dir() else args.belt
    mri_path = args.mri / "breaths.tsv" if args.mri.is_dir() else args.mri
    from .io import check_output_collisions
    protected = [belt_path, mri_path]
    for src_dir in (args.belt, args.mri):
        if src_dir.is_dir():
            protected.extend(src_dir / name for name in ("summary.json", "qc.png", "overlay_qc.png", "fused_breaths.tsv"))
    planned = [args.out / "fused_breaths.tsv", args.out / "summary.json"]
    if not args.no_plot:
        planned.extend([args.out / "qc.png", args.out / "overlay_qc.png"])
    check_output_collisions(protected, planned)
    belt, mri = _read_breaths(belt_path), _read_breaths(mri_path)
    bad = np.zeros(len(belt), bool)
    if "belt_bad" in belt:
        if not belt.belt_bad.isin([False, True]).all():
            raise ValueError("belt_bad must be boolean or 0/1")
        bad |= belt.belt_bad.to_numpy(bool)
    belt_window, belt_coverage = _recording_support(belt_path)
    mri_window, mri_coverage = _recording_support(mri_path)
    clip_fraction = None
    belt_sigh_censored = False
    if belt_path.name == "breaths.tsv":
        belt_summary_path = belt_path.with_name("summary.json")
        if belt_summary_path.is_file():
            belt_meta_summary = json.loads(belt_summary_path.read_text())
            belt_sigh_censored |= bool(belt_meta_summary.get("sigh_rate_censored"))
        sidecars = list(belt_path.parent.glob("*_desc-belt_physio.json"))
        if len(sidecars) > 1:
            raise ValueError("Multiple belt runs in directory. Supply one run per directory.")
        if sidecars:
            meta = json.loads(sidecars[0].read_text())
            flags = ["rail_clipped", "loose_belt", "observed"]
            data = pd.read_csv(sidecars[0].with_suffix(".tsv.gz"), sep="\t", header=None,
                               names=meta["Columns"], usecols=flags)
            if not data.isin([0, 1]).all().all():
                raise ValueError("Belt sample masks must contain 0 or 1")
            observed = data.observed.to_numpy(bool)
            rail = data.rail_clipped.to_numpy(bool)
            belt_sigh_censored |= bool(rail.any())
            belt_coverage = float(observed.mean())
            if belt_window is None:
                start = meta["StartTime"]
                belt_window = (start, start + len(data) / meta["SamplingFrequency"])
            sample_bad = rail | data.loose_belt.to_numpy(bool) | ~observed
            bad |= clipped_cycles(belt, sample_bad, meta["SamplingFrequency"], start_time=meta["StartTime"])
            if observed.any():
                clip_fraction = float((rail & observed).sum() / observed.sum())
    fused = fuse_cycles(belt, mri, belt_bad=bad, window=mri_window)
    # Prefer the MRI acquisition clock for the scan denominator. Without source
    # clocks (standalone TSVs) coverage is unknown rather than inferred from cycles.
    summary = summarize_fused(fused, belt_clip_fraction=clip_fraction,
                              window=mri_window or belt_window, belt_coverage_frac=belt_coverage,
                              mri_coverage_frac=mri_coverage, belt_sigh_censored=belt_sigh_censored)
    args.out.mkdir(parents=True, exist_ok=True)
    fused.to_csv(args.out / "fused_breaths.tsv", sep="\t", index=False, na_rep="n/a")
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    if not args.no_plot:
        from .report import save_comparison_figure, save_fuse_qc_figure

        save_fuse_qc_figure(fused, summary, args.out / "qc.png")
        b_csv = args.belt / "respiration.csv" if args.belt.is_dir() else None
        m_csv = args.mri / "respiration.csv" if args.mri.is_dir() else None
        if b_csv and b_csv.is_file() and m_csv and m_csv.is_file():
            bt = pd.read_csv(b_csv)
            mt = pd.read_csv(m_csv)
            if {"time_s", "respiration_mm"}.issubset(bt) and {"time_s", "respiration_mm"}.issubset(mt):
                clip_m = bt["rail_clipped"].to_numpy(bool) if "rail_clipped" in bt else None
                try:
                    save_comparison_figure(
                        mt["time_s"], mt["respiration_mm"], bt["time_s"], bt["respiration_mm"],
                        args.out / "overlay_qc.png", primary_label="MRI", reference_label="Belt",
                        highlight_mask=clip_m, highlight_label="Belt clipping",
                        title="Belt vs MRI respiratory alignment",
                    )
                except ValueError:
                    pass
    return 0
