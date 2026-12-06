"""Combine belt, MRI, and ECG breath cycles or continuous waveforms on a common clock."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal

from . import __version__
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
    return {"clean_fraction": float(clean.mean()), "hybrid_fraction": float(hybrid.mean()),
            "clean_shift": mean(clean) - eligible, "hybrid_shift": mean(hybrid) - eligible}


def _normalize_aux_traces(aux_traces) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    if isinstance(aux_traces, Mapping):
        items = list(aux_traces.items())
    elif isinstance(aux_traces, tuple) and len(aux_traces) == 2:
        items = [("aux", aux_traces)]
    else:
        raise ValueError("aux_traces must be a (time_s, signal) tuple or a mapping of name -> (time_s, signal)")
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, pair in items:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError(f"Auxiliary trace {name!r} must be a (time_s, signal) pair")
        t_a = np.asarray(pair[0], dtype=float)
        y_a = np.asarray(pair[1], dtype=float)
        if t_a.ndim != 1 or y_a.ndim != 1 or len(t_a) != len(y_a) or len(t_a) < 4:
            raise ValueError(f"Auxiliary trace {name!r} requires matching 1D arrays with at least 4 samples")
        if not np.isfinite(t_a).all() or np.any(np.diff(t_a) <= 0.0):
            raise ValueError(f"Auxiliary trace {name!r} time_s must be finite and strictly increasing")
        out[str(name)] = (t_a, y_a)
    return out


def _best_lag_and_fit(
    t_belt: np.ndarray,
    y_belt: np.ndarray,
    clean_mask: np.ndarray,
    t_aux: np.ndarray,
    y_aux: np.ndarray,
    max_lag_s: float,
) -> tuple[float, float, float, np.ndarray, np.ndarray] | None:
    """Find optimal clock/physiological lag and linear map from aux onto clean belt flanks."""
    finite_a = np.isfinite(y_aux)
    if finite_a.sum() < 8:
        return None
    step_s = max(0.04, min(0.10, max_lag_s / 8.0)) if max_lag_s > 0.0 else 0.05
    grid = np.arange(-max_lag_s, max_lag_s + 1e-9, step_s) if max_lag_s > 0.0 else np.array([0.0])

    def aligned(lag):
        # Interpolation requires two observed anchors, so internal gaps remain unavailable.
        return np.interp(t_belt - lag, t_aux, y_aux, left=np.nan, right=np.nan)

    def _corr_at(lag: float) -> float:
        shifted = aligned(lag)
        fit = clean_mask & np.isfinite(shifted)
        if fit.sum() < 12:
            return 0.0
        ya = shifted[fit]
        yb = y_belt[fit]
        ya -= ya.mean()
        yb -= yb.mean()
        denom = np.linalg.norm(ya) * np.linalg.norm(yb)
        return float(np.dot(ya, yb) / denom) if denom > 1e-12 else 0.0

    best_lag = float(grid[int(np.argmax([abs(_corr_at(float(L))) for L in grid]))])
    if max_lag_s > 0.0:
        fine = np.linspace(max(-max_lag_s, best_lag - step_s), min(max_lag_s, best_lag + step_s), 9)
        best_lag = float(fine[int(np.argmax([abs(_corr_at(float(L))) for L in fine]))])

    y_shifted = aligned(best_lag)
    in_span = np.isfinite(y_shifted)
    fit_mask = clean_mask & in_span
    if fit_mask.sum() < 12:
        return None
    yb = y_belt[fit_mask]
    ya_fit = y_shifted[fit_mask]
    var_a = float(np.var(ya_fit))
    if var_a < 1e-12:
        return None
    slope = float(np.cov(ya_fit, yb, ddof=0)[0, 1] / var_a)
    intercept = float(np.mean(yb) - slope * np.mean(ya_fit))
    y_mapped = slope * y_shifted + intercept
    corr = abs(_corr_at(best_lag))
    resid_sd = float(np.std(yb - y_mapped[fit_mask], ddof=1))
    return best_lag, corr, resid_sd, y_mapped, in_span


def fuse_waveforms(
    belt_time_s,
    belt_signal,
    belt_bad_mask,
    aux_traces,
    *,
    max_lag_s: float = 0.75,
    transition_s: float = 0.25,
    min_aux_corr: float = 0.20,
    n_draws: int = 0,
    seed: int = 0,
) -> dict:
    """Repair clipped or dropped belt segments using MRI B0, ECG, or both together.

    Aligns each auxiliary sensor on the unflagged belt flanks, discards sensors
    below min_aux_corr, combines usable sensors by inverse-variance precision
    weighting, and returns a continuous waveform with pointwise 90% credible bands
    that stay exact on clean flanks and widen honestly across repaired spans.
    """
    t = np.asarray(belt_time_s, dtype=float)
    y = np.asarray(belt_signal, dtype=float)
    bad = np.asarray(belt_bad_mask, dtype=bool)
    if t.ndim != 1 or y.shape != t.shape or bad.shape != t.shape or len(t) < 8:
        raise ValueError("Expected matching 1D belt_time_s, belt_signal, and belt_bad_mask with >= 8 samples")
    if not np.isfinite(t).all() or np.any(np.diff(t) <= 0.0):
        raise ValueError("belt_time_s must be finite and strictly increasing")
    if not np.isfinite(max_lag_s) or max_lag_s < 0.0 or not np.isfinite(transition_s) or transition_s < 0.0:
        raise ValueError("max_lag_s and transition_s must be finite and nonnegative")
    if not 0.0 <= min_aux_corr < 1.0:
        raise ValueError("min_aux_corr must lie in [0, 1)")
    if not isinstance(n_draws, (int, np.integer)) or isinstance(n_draws, bool) or n_draws < 0:
        raise ValueError("n_draws must be a nonnegative integer")

    aux_map = _normalize_aux_traces(aux_traces)
    clean = np.isfinite(y) & ~bad
    fs = float(1.0 / np.median(np.diff(t)))

    aux_corr: dict[str, float] = {}
    aux_lags_s: dict[str, float] = {}
    aux_sd_map: dict[str, float] = {}
    usable: list[tuple[str, float, np.ndarray, np.ndarray]] = []
    for name, (t_a, y_a) in aux_map.items():
        fit = _best_lag_and_fit(t, y, clean, t_a, y_a, float(max_lag_s))
        if fit is None:
            aux_corr[name] = float("nan")
            aux_lags_s[name] = float("nan")
            continue
        lag, corr, rsd, y_mapped, in_span = fit
        aux_corr[name] = float(corr)
        aux_lags_s[name] = float(lag)
        aux_sd_map[name] = float(rsd)
        if corr >= min_aux_corr and np.isfinite(rsd) and rsd > 1e-9:
            usable.append((name, 1.0 / (rsd * rsd), y_mapped, in_span))

    n = len(t)
    if not usable or not np.any(bad):
        fused = y.copy()
        fused_sd = np.zeros(n, dtype=float)
        weights = {name: 0.0 for name in aux_map}
        out = {
            "time_s": t,
            "fused": fused,
            "fused_sd": fused_sd,
            "fused_p05": fused.copy(),
            "fused_p95": fused.copy(),
            "belt_bad_mask": bad,
            "aux_weights": weights,
            "aux_corr": aux_corr,
            "aux_lags_s": aux_lags_s,
            "aux_resid_sd": aux_sd_map,
            "rescued_fraction": 0.0,
        }
        if n_draws > 0:
            out["draws"] = np.repeat(fused[None, :], int(n_draws), axis=0)
        return out

    prec_sum = np.zeros(n, dtype=float)
    val_sum = np.zeros(n, dtype=float)
    total_prec_scalar = sum(p for _, p, _, _ in usable)
    aux_weights = {name: 0.0 for name in aux_map}
    for name, prec, y_mapped, in_span in usable:
        aux_weights[name] = float(prec / total_prec_scalar)
        ok = in_span & np.isfinite(y_mapped)
        prec_sum[ok] += prec
        val_sum[ok] += prec * y_mapped[ok]

    has_aux = prec_sum > 0.0
    aux_mean = np.where(has_aux, val_sum / np.where(has_aux, prec_sum, 1.0), y)
    aux_sd = np.where(has_aux, 1.0 / np.sqrt(np.where(has_aux, prec_sum, 1.0)), 0.0)

    # Smoothly feather exterior edges of bad windows while keeping bad interiors at weight 1.0.
    effective_bad = bad & has_aux
    w_bad = effective_bad.astype(float)
    win_n = max(1, round(float(transition_s) * fs))
    if win_n >= 3 and np.any(effective_bad):
        kernel = np.hanning(2 * win_n + 1)
        kernel /= float(np.sum(kernel))
        smoothed = np.convolve(w_bad, kernel, mode="same")
        w_bad = np.where(has_aux, np.maximum(w_bad, smoothed), 0.0)

    y_safe = np.where(np.isfinite(y), y, aux_mean)
    fused = (1.0 - w_bad) * y_safe + w_bad * aux_mean
    fused_sd = w_bad * aux_sd
    z90 = 1.6448536269514722
    out = {
        "time_s": t,
        "fused": fused,
        "fused_sd": fused_sd,
        "fused_p05": fused - z90 * fused_sd,
        "fused_p95": fused + z90 * fused_sd,
        "belt_bad_mask": bad,
        "aux_weights": aux_weights,
        "aux_corr": aux_corr,
        "aux_lags_s": aux_lags_s,
        "aux_resid_sd": aux_sd_map,
        "rescued_fraction": float(effective_bad.mean()),
    }
    if n_draws > 0:
        rng = np.random.default_rng(seed)
        draws = np.empty((int(n_draws), n), dtype=float)
        hi_hz = min(0.80, 0.45 * fs)
        use_bp = n > 24 and hi_hz > 0.08
        sos = signal.butter(2, (0.05, hi_hz), btype="bandpass", fs=fs, output="sos") if use_bp else None
        for k in range(int(n_draws)):
            eps = rng.standard_normal(n)
            if sos is not None:
                eps = signal.sosfiltfilt(sos, eps)
                eps /= max(1e-9, float(np.std(eps)))
            draws[k] = fused + fused_sd * eps
        out["draws"] = draws
    return out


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
    parser.add_argument("--ecg", type=Path, help="Optional ECG output directory (from neuroresp meg) or respiration CSV for joint belt+MRI+ECG waveform rescue")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--no-plot", action="store_true", help="Skip the QC figure")
    args = parser.parse_args(argv)
    belt_path = args.belt / "breaths.tsv" if args.belt.is_dir() else args.belt
    mri_path = args.mri / "breaths.tsv" if args.mri.is_dir() else args.mri
    from .io import check_output_collisions
    protected = [belt_path, mri_path]
    if args.ecg:
        protected.append(args.ecg)
    for src_dir in (args.belt, args.mri, args.ecg):
        if src_dir and src_dir.is_dir():
            protected.extend(src_dir / name for name in ("summary.json", "qc.png", "overlay_qc.png", "fused_breaths.tsv", "fused_respiration.csv"))
    planned = [args.out / "fused_breaths.tsv", args.out / "summary.json", args.out / "fused_respiration.csv"]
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
    sample_bad = None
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

    # When source waveforms exist, also write a precision-weighted continuous rescued trace.
    b_csv = args.belt / "respiration.csv" if args.belt.is_dir() else None
    m_csv = args.mri / "respiration.csv" if args.mri.is_dir() else None
    e_csv = (args.ecg / "respiration.csv" if args.ecg.is_dir() else args.ecg) if args.ecg else None
    have_waves = b_csv and b_csv.is_file() and m_csv and m_csv.is_file()
    if have_waves:
        bt = pd.read_csv(b_csv)
        mt = pd.read_csv(m_csv)
        required = {"time_s", "respiration"}
        have_waves = required.issubset(bt) and required.issubset(mt)
    if e_csv and not have_waves:
        raise ValueError("--ecg requires belt and MRI respiration.csv files with time_s and respiration")
    if have_waves:
        bad_w = np.zeros(len(bt), dtype=bool)
        if sample_bad is not None:
            index = np.rint((bt.time_s.to_numpy() - meta["StartTime"]) * meta["SamplingFrequency"]).astype(int)
            covered = (index >= 0) & (index < len(sample_bad))
            bad_w = ~covered
            bad_w[covered] = sample_bad[index[covered]]
        for flag_col in ("rail_clipped", "loose_belt"):
            if flag_col in bt:
                bad_w |= bt[flag_col].to_numpy(bool)
        if "observed_mask" in bt:
            bad_w |= ~bt["observed_mask"].to_numpy(bool)
        aux_dict = {"mri": (mt["time_s"].to_numpy(float), mt["respiration"].to_numpy(float))}
        if e_csv:
            try:
                et = pd.read_csv(e_csv)
                column = "respiration_z" if "respiration_z" in et else "respiration"
                wave = et[column].to_numpy(float, copy=True)
                for flag in ("valid", "observed_mask", "observed"):
                    if flag in et:
                        if not et[flag].isin([True, False]).all():
                            raise ValueError(f"Invalid boolean mask in {flag}")
                        wave[~et[flag].to_numpy(bool)] = np.nan
                aux_dict["ecg"] = (et["time_s"].to_numpy(float), wave)
            except (OSError, KeyError, ValueError) as exc:
                raise ValueError(f"Cannot read --ecg waveform from {e_csv}: {exc}. "
                                 "Expected time_s and respiration_z or respiration.") from exc
        wf = fuse_waveforms(
            bt["time_s"].to_numpy(float), bt["respiration"].to_numpy(float), bad_w, aux_dict,
        )
        pd.DataFrame({
            "time_s": wf["time_s"],
            "respiration": wf["fused"],
            "respiration_sd": wf["fused_sd"],
            "p05": wf["fused_p05"],
            "p95": wf["fused_p95"],
            "belt_bad": wf["belt_bad_mask"].astype(int),
        }).to_csv(args.out / "fused_respiration.csv", index=False)
        summary["waveform_rescue"] = {
            "rescued_fraction": wf["rescued_fraction"],
            "aux_weights": wf["aux_weights"],
            "aux_corr": {k: (None if not np.isfinite(v) else float(v)) for k, v in wf["aux_corr"].items()},
            "aux_lags_s": {k: (None if not np.isfinite(v) else float(v)) for k, v in wf["aux_lags_s"].items()},
        }

    if "waveform_rescue" in summary or (summary["belt_share"] > 0 and summary["mri_share"] == 0):
        belt_meta = args.belt / "metadata.json" if args.belt.is_dir() else None
        units = json.loads(belt_meta.read_text()).get("units", "a.u.") if belt_meta and belt_meta.is_file() else "a.u."
    elif summary["mri_share"] > 0 and summary["belt_share"] == 0:
        units = "mm"
    else:
        units = "a.u."
    summary["units"] = units
    summary["neuroresp_version"] = __version__
    fused.to_csv(args.out / "fused_breaths.tsv", sep="\t", index=False, na_rep="n/a")
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    if not args.no_plot:
        from .report import save_comparison_figure, save_fuse_qc_figure

        save_fuse_qc_figure(fused, summary, args.out / "qc.png")
        if have_waves:
            try:
                save_comparison_figure(
                    mt["time_s"], mt["respiration"], bt["time_s"], bt["respiration"],
                    args.out / "overlay_qc.png", primary_label="MRI", reference_label="Belt",
                    highlight_mask=bad_w, highlight_label="Clipped or unavailable belt",
                    title="Belt vs MRI respiratory alignment",
                )
            except ValueError:
                pass
    return 0
