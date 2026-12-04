"""Breath events and within-segment respiratory descriptives."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import find_peaks, periodogram

COLUMNS = ["start_s", "mid_turning_s", "end_s", "duration_s", "inst_rate_bpm",
           "excursion", "rise_fraction", "source", "segment", "polarity_known"]


def _segments(x, t, fs, quiet, spikes, observed, max_gap_s):
    if x.ndim != 1 or t.shape != x.shape or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("Expected one waveform and a strictly increasing finite sample clock")
    if not np.isfinite(fs) or fs <= 0 or max_gap_s < 0:
        raise ValueError("Expected a positive sampling rate and non-negative gap limit")
    valid = np.isfinite(x)
    for mask, exclude in ((quiet, True), (spikes, True), (observed, False)):
        if mask is not None:
            mask = np.asarray(mask, dtype=bool)
            if mask.shape != x.shape:
                raise ValueError("Event masks must match the waveform")
            valid &= ~mask if exclude else mask
    indices = np.flatnonzero(valid)
    if indices.size:
        # A regular slow acquisition has no gap between consecutive samples.
        limit = max(max_gap_s, 1 / fs) + 1e-9
        breaks = (np.diff(indices) > 1) | (np.diff(t[indices]) > limit)
        for run in np.split(indices, np.flatnonzero(breaks) + 1):
            yield run[0], run[-1] + 1


def detect_turning_points(x, time_s, fs, *, min_distance_s=1.5, quiet=None, spikes=None,
                          observed=None, max_gap_s=0.20) -> tuple[np.ndarray, np.ndarray]:
    """Find peaks and troughs independently within each usable stretch."""
    x, t = np.asarray(x, dtype=float), np.asarray(time_s, dtype=float)
    if not np.isfinite(min_distance_s) or min_distance_s <= 0:
        raise ValueError("Minimum turning-point distance must be positive")
    peaks, troughs = [], []
    for a, b in _segments(x, t, fs, quiet, spikes, observed, max_gap_s):
        y = x[a:b]
        prominence = max(0.10 * np.ptp(np.percentile(y, [10, 90])), np.finfo(float).eps)
        distance = max(1, round(min_distance_s * fs))
        peaks.extend(a + find_peaks(y, distance=distance, prominence=prominence)[0])
        troughs.extend(a + find_peaks(-y, distance=distance, prominence=prominence)[0])
    return np.asarray(peaks, dtype=int), np.asarray(troughs, dtype=int)


def segment_breaths(x, time_s, fs, *, source="unknown", polarity_known="false", quiet=None,
                    spikes=None, observed=None, min_distance_s=1.5, max_gap_s=0.20,
                    lowpass_waveform=None, turning_points=None, compute_shape=False) -> pd.DataFrame:
    """Return complete trough–peak–trough cycles on the timing waveform.

    Precomputed turning points must use the same waveform, masks and sample grid.
    Low-pass extrema refine excursion within those cycles. Rise fraction requires
    known polarity and a volume-like waveform (e.g. integrated airflow). For
    signed airway flow use analyse_airflow. Set compute_shape=True to measure
    rise/fall asymmetry in a belt or another volume-like respiratory signal.
    """
    x, t = np.asarray(x, dtype=float), np.asarray(time_s, dtype=float)
    shape = None if lowpass_waveform is None else np.asarray(lowpass_waveform, dtype=float)
    if shape is not None and shape.shape != x.shape:
        raise ValueError("The low-pass waveform must use the same sample grid")
    if turning_points is None:
        turning_points = detect_turning_points(x, t, fs, quiet=quiet, spikes=spikes,
                                              observed=observed, min_distance_s=min_distance_s,
                                              max_gap_s=max_gap_s)
    peaks, troughs = turning_points
    measure_rise = polarity_known == "true" and (source == "airflow" or compute_shape)
    rows = []
    for segment, (a, b) in enumerate(_segments(x, t, fs, quiet, spikes, observed, max_gap_s)):
        lows = troughs[troughs.searchsorted(a):troughs.searchsorted(b)]
        highs = peaks[peaks.searchsorted(a):peaks.searchsorted(b)]
        for left, right in zip(lows[:-1], lows[1:]):
            k, end = highs.searchsorted([left, right])
            if end != k + 1:
                continue
            mid = highs[k]
            duration = t[right] - t[left]
            excursion = x[mid] - (x[left] + x[right]) / 2
            rise = np.nan
            if shape is not None:
                # Locate the unsymmetrised extrema around this event triplet.
                lo = highs[k - 1] if k else a
                hi = highs[end] if end < len(highs) else b - 1
                if np.isfinite(shape[lo:hi + 1]).all():
                    top = left + np.argmax(shape[left:right + 1])
                    onset = lo + np.argmin(shape[lo:top + 1])
                    finish = top + np.argmin(shape[top:hi + 1])
                    excursion = shape[top] - (shape[onset] + shape[finish]) / 2
                    if measure_rise and onset < top < finish:
                        rise = (t[top] - t[onset]) / (t[finish] - t[onset])
            rows.append((t[left], t[mid], t[right], duration, 60 / duration, excursion,
                         rise, source, segment, polarity_known))
    return pd.DataFrame.from_records(rows, columns=COLUMNS)


def _slow_share(groups, column):
    """Duration-weighted band/total variance on each segment's interval clock."""
    slow = total = 0.0
    for group in groups:
        t = group["start_s"].to_numpy(float)
        y = group[column].to_numpy(float)
        if len(t) < 4 or t[-1] - t[0] < 100 or not np.isfinite(y).all():
            continue
        if np.ptp(y) <= 1e-12 * max(1.0, np.max(np.abs(y))):
            continue
        dt = np.median(np.diff(t))
        grid = np.arange(t[0], t[-1], dt)
        f, p = periodogram(np.interp(grid, t, y), fs=1 / dt, window="hann")
        weight = (t[-1] - t[0]) * (f[1] - f[0])
        slow += weight * p[(f >= 0.01) & (f <= 0.05)].sum()
        total += weight * p[f > 0].sum()
    return float(slow / total) if total > 0 else None


def summarize_respiration(breaths, *, waveform=None, fs=None, time_s=None, observed_mask=None,
                          stillness_mask=None, polarity_known="false", clip_fraction=None,
                          clip_depth_thresh=0.05, mixed_units=False, compute_shape=False) -> dict:
    """Pool complete cycles. Lagged measures use contiguous cycles of the same source.

    Duration SD and log-excursion SD use the sample denominator. Spectral shares
    require 100 s of contiguous intervals to resolve 0.01 Hz. AR(1) has a common
    slope and a separate intercept for each contiguous segment. Only direct
    airflow contributes to rise fraction and I:E unless compute_shape is set.
    """
    ordered = breaths.sort_values("start_s", kind="stable").reset_index(drop=True)
    duration = ordered["duration_s"].to_numpy(float)
    if not np.isfinite(duration).all() or np.any(duration <= 0):
        raise ValueError("Expected positive finite breath durations")
    changes = ordered["segment"].ne(ordered["segment"].shift())
    if "source" in ordered:
        changes |= ordered.source.ne(ordered.source.shift())
    if len(ordered) > 1:
        changes.iloc[1:] |= ~np.isclose(ordered.start_s.iloc[1:], ordered.end_s.iloc[:-1],
                                        atol=1e-7, rtol=0)
    groups = [g for _, g in ordered.groupby(changes.cumsum(), sort=False)]
    n = len(duration)
    sd = float(duration.std(ddof=1)) if n >= 2 else None
    pairs = [(d[:-1], d[1:]) for g in groups if len(d := g.duration_s.to_numpy(float)) > 1]
    rmssd = innov = None
    if pairs:
        delta = np.concatenate([y - x for x, y in pairs])
        rmssd = float(np.sqrt(np.mean(delta**2)))
        x = np.concatenate([x - x.mean() for x, _ in pairs])
        y = np.concatenate([y - y.mean() for _, y in pairs])
        dof = len(x) - len(pairs) - int(np.any(x))
        if dof > 0:
            residual = y - (np.dot(x, y) / np.dot(x, x)) * x if np.any(x) else y
            innov = float(np.linalg.norm(residual) / np.sqrt(dof))

    exposure = duration.sum()
    bouts = fraction = None
    if any(v is not None for v in (observed_mask, waveform, time_s, stillness_mask)):
        template = next(v for v in (observed_mask, waveform, time_s, stillness_mask) if v is not None)
        observed = np.ones(len(template), bool) if observed_mask is None else np.asarray(observed_mask, bool)
        if waveform is not None:
            observed = observed & np.isfinite(waveform)
        t = np.asarray(time_s, float) if time_s is not None else None
        if fs is None and t is not None and len(t) > 1:
            fs = 1 / np.median(np.diff(t))
        if fs is not None:
            exposure = observed.sum() / fs
        if stillness_mask is not None:
            quiet = np.asarray(stillness_mask, bool) & observed
            starts = quiet & ~np.r_[False, quiet[:-1]] if quiet.size else quiet.copy()
            if t is not None and fs and len(t) > 1:
                starts[1:] |= quiet[1:] & (np.diff(t) > max(0.20, 1/fs) + 1e-9)
            bouts = int(starts.sum())
            fraction = float(quiet.sum() / observed.sum()) if observed.any() else None

    # Keep censored cycles for timing, but never use their observed excursion
    # as a measurement of true depth or bridge amplitude pairs across them.
    clipped = (ordered["clipped"].eq(True).to_numpy() if "clipped" in ordered
               else np.zeros(n, bool))
    n_clipped = int(clipped.sum())
    depth_rows = ordered.assign(excursion=ordered.excursion.mask(clipped))
    depth = depth_rows.excursion.to_numpy(float)
    depth = depth[np.isfinite(depth) & (depth > 0)]
    depth_valid = (not mixed_units and len(depth) > 0
                   and (clip_fraction is None or clip_fraction <= clip_depth_thresh))
    summary = dict(n_breaths=n, n_segments=len(groups),
                   cycle_rate_mean_bpm=float(np.mean(60 / duration)) if n else None,
                   cycle_rate_median_bpm=float(np.median(60 / duration)) if n else None,
                   duration_mean_s=float(duration.mean()) if n else None, duration_sd_s=sd,
                   duration_iqr_s=float(np.ptp(np.percentile(duration, [25, 75]))) if n else None,
                   duration_cv=float(sd / duration.mean()) if sd is not None else None,
                   duration_rmssd_s=rmssd, innov_sd_ar1_s=innov,
                   slow_interval_share=_slow_share(groups, "duration_s"), stillness_bouts=bouts,
                   stillness_fraction=fraction, polarity_known=polarity_known, depth_valid=bool(depth_valid),
                   n_clipped_cycles=n_clipped, clipped_cycle_fraction=float(n_clipped / n) if n else 0.0,
                   sigh_rate_censored=bool(n_clipped),
                   excursion_median=None, amp_lsd=None, amp_log_sd=None, sigh_rate_per_min=None,
                   slow_depth_share=None, ie_ratio_median=None, rise_fraction_median=None)
    if depth_valid:
        median = float(np.median(depth))
        lsd_pairs = []
        depth_groups = [g for _, g in depth_rows.groupby(changes.cumsum(), sort=False)]
        for group in depth_groups:
            gd = group.excursion.to_numpy(float)
            if len(gd) > 1:
                valid_pair = np.isfinite(gd[:-1]) & np.isfinite(gd[1:]) & (gd[:-1] > 0) & (gd[1:] > 0)
                if valid_pair.any():
                    lsd_pairs.append(np.abs(np.log(gd[1:][valid_pair] / gd[:-1][valid_pair])))
        amp_lsd = float(np.median(np.concatenate(lsd_pairs))) if lsd_pairs else None
        summary.update(excursion_median=median,
                       amp_lsd=amp_lsd,
                       amp_log_sd=float(np.std(np.log(depth), ddof=1)) if len(depth) > 1 else None,
                       sigh_rate_per_min=float((depth >= 2 * median).sum() * 60 / exposure) if exposure and not n_clipped else None,
                       slow_depth_share=_slow_share(depth_groups, "excursion"))
    shape_rows = ordered
    if not compute_shape:
        shape_rows = ordered.loc[ordered["source"].eq("airflow")] if "source" in ordered else ordered.iloc[:0]
    if "polarity_known" in shape_rows:
        shape_rows = shape_rows.loc[shape_rows.polarity_known.astype(str).str.lower().eq("true")]
    rise = shape_rows.rise_fraction.to_numpy(float)
    rise = rise[np.isfinite(rise) & (rise > 0) & (rise < 1)]
    if polarity_known == "true" and len(rise):
        summary.update(ie_ratio_median=float(np.median(rise / (1 - rise))),
                       rise_fraction_median=float(np.median(rise)))
    return summary
