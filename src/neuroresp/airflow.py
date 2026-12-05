"""Breath timing, flow contour and ventilation from direct airway recordings."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid, trapezoid
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import brentq
from scipy.signal import butter, sosfiltfilt

from . import __version__
from .belt import _physio_metadata, detect_loose_belt, load_bids_physio
from .breaths import summarize_respiration
from .io import check_output_collisions, respiration_table
from .signal import _runs, glover_phase
from .types import RespSeries


SHAPE = ("duty_cycle", "ie_ratio", "tptif_ti", "tptef_te", "peak_timing_asym",
         "flatness_in", "flatness_ex", "log_peak_flow_ratio")
COLUMNS = ("start_s", "insp_peak_s", "insp_end_s", "exp_start_s", "exp_peak_s",
           "exp_end_s", "end_s", "duration_s", "inst_rate_bpm", "ti_s", "te_active_s",
           "inh_pause_s", "exp_pause_s", *SHAPE, "q_peak_in", "q_peak_ex", "vt_l",
           "vt_ti_l_s", "source", "segment", "polarity_known", "clipped")


@dataclass
class _Lobe:
    start: float       # Fractional sample at the relative flow threshold
    end: float
    peak: int
    height: float
    flatness: float
    area: float        # Full area between zero crossings, in flow units * seconds


def _rolling(x, width, statistic):
    window = pd.Series(x).rolling(width, center=True)
    return window.agg(statistic).bfill().ffill().to_numpy()


def _remove_baseline(x, fs, seconds, mode, sensor):
    if mode == "none":
        return x
    width = min(len(x), max(1, round(seconds * fs)))
    if mode == "median":
        return x - _rolling(x, width, "median")
    if sensor == "flow":
        return x - _rolling(x, width, "mean")

    # Balancing pressure itself would overweight the higher-flow phase.
    # Solve in normalised pressure units to keep root accuracy gain-independent.
    step = max(1, min(round(5 * fs), width // 2))
    starts = np.unique(np.r_[np.arange(0, len(x)-width+1, step), len(x)-width])
    roots = []
    for a in starts:
        window = x[a:a+width]
        low, high = window.min(), window.max()
        if high == low:
            roots.append(low)
            continue
        scaled = (window-low) / (high-low)

        def net_flow(c, arr=scaled):
            delta = arr - c
            return np.mean(np.sign(delta) * np.sqrt(np.abs(delta)))

        roots.append(low + (high-low) * brentq(net_flow, 0., 1., xtol=1e-15))
    baseline = np.interp(np.arange(len(x)), starts + (width-1)/2, roots)
    return x - baseline


def _flatline_mask(raw, fs, rail, seconds, mode, sensor):
    """An off-zero flat sensor loses coverage. A zero-flow hold retains it."""
    flat = np.zeros(len(raw), bool)
    for a, b in _runs(np.isfinite(raw) & ~rail):
        x = raw[a:b]
        for i, j in _runs(detect_loose_belt(x, fs, rel_thresh=0, min_s=4)):
            level = np.median(x[i:j])
            radius = max(1, round(seconds * fs / 2))
            neighbours = np.r_[x[max(0, i-radius):i], x[j:min(len(x), j+radius)]]
            zero = scale = 0.
            if neighbours.size:
                scale = np.ptp(np.percentile(neighbours, [2, 98]))
                if mode != "none":
                    # Estimate the local zero from the breathing either side.
                    residual = _remove_baseline(neighbours, fs, len(neighbours)/fs, mode, sensor)
                    zero = neighbours[0] - residual[0]
            if abs(level-zero) > .05 * scale:
                flat[a+i:a+j] = True
    return flat


def _smooth_pressure(p, fs):
    # A positive Gaussian kernel damps pressure noise before the square root
    # can amplify it. Retain true constant ADC plateaus at their native knots.
    if len(p) < 5:
        return p
    # Fourth differences give a robust native pressure noise estimate. Bound
    # the adjustment by that noise to preserve clean asymmetric zero crossings.
    noise = np.median(np.abs(np.diff(p, n=4))) / (.67449 * np.sqrt(70))
    sigma = .075 * fs
    filtered = gaussian_filter1d(p, sigma=sigma, mode="nearest")
    smooth = p + np.clip(filtered-p, -4*noise, 4*noise)
    # Pressure below two smoothed noise SDs cannot resolve flow direction.
    kernel = np.arange(-round(4*sigma), round(4*sigma)+1)
    weights = np.exp(-.5*(kernel/sigma)**2)
    noise_out = noise * np.linalg.norm(weights) / weights.sum()
    smooth[np.abs(smooth) <= 2*noise_out] = 0
    equal = np.diff(p) == 0
    plateau = np.r_[False, equal] | np.r_[equal, False]
    smooth[plateau] = p[plateau]
    return smooth


def _crossings(q, fs):
    """Pair the last negative and first positive sample across each zero plateau."""
    nz = np.flatnonzero(q)
    before, after = nz[:-1], nz[1:]
    rising = (q[before] < 0) & (q[after] > 0)
    # Two inspirations can be separated by a long zero hold with no
    # measurable expiration. Give each its own edges; only score complete pairs.
    hold = after-before-1 >= max(2, .15*fs)
    restarts = hold & (q[before] > 0) & (q[after] > 0)
    stops = hold & (q[before] < 0) & (q[after] < 0)
    left = np.r_[before[rising], after[restarts]-1, before[stops]]
    right = np.r_[after[rising], after[restarts], before[stops]+1]
    order = np.argsort(left)
    left, right = left[order], right[order]
    if len(nz) and nz[0] > 0 and q[nz[0]] > 0:
        left, right = np.r_[0, left], np.r_[nz[0], right]
    if len(nz) and nz[-1] < len(q)-1 and q[nz[-1]] < 0:
        left, right = np.r_[left, nz[-1]], np.r_[right, len(q)-1]
    return (left + right) / 2, left, right


def _nearest(edges, sample):
    i = edges.searchsorted(sample)
    if i == len(edges) or (i and sample - edges[i-1] <= edges[i] - sample):
        return i - 1
    return i


def _lobes(q, guide, rising, falling, fs, fraction, floor):
    """Use the slow contour for bracketing and measured flow for landmarks."""
    rising_times, _, onsets = rising
    falling_times, offsets, _ = falling
    if not rising_times.size or not falling_times.size:
        return []
    lobes = []
    for left, right in _runs(guide > 0):
        if right - left < .15 * fs:
            continue
        top = left + np.argmax(guide[left:right])
        if guide[top] <= floor[top]:
            continue
        # Use matching raw crossings nearest the guide edges. In a quantised
        # phase, brief raw sign flicker between these boundaries is common.
        a = onsets[_nearest(rising_times, left)]
        b = offsets[_nearest(falling_times, right)] + 1
        if a == 0 or b <= a or right == len(q) or b <= left or a >= right:
            continue
        values = np.maximum(q[a:b], 0)
        peak = a + values.argmax()
        height = q[peak]
        if height <= floor[peak]:
            continue
        level = fraction * height
        active = np.flatnonzero(values > level) + a
        left, right = active[0], active[-1]
        # Linear interpolation gives sub-sample threshold times and areas.
        lead = (q[left] - level) / (q[left] - q[left - 1])
        tail = (q[right] - level) / (q[right] - q[right + 1])
        start, end = left - lead, right + tail
        active_area = (trapezoid(values[left - a:right - a + 1]) + lead * (level + q[left]) / 2
                       + tail * (level + q[right]) / 2)
        area = (trapezoid(values) + 0.5 * values[0]**2 / (values[0] - q[a - 1])
                + 0.5 * values[-1]**2 / (values[-1] - q[b])) / fs
        lobes.append(_Lobe(start, end, peak, height, active_area / ((end - start) * height), area))
    return lobes


def _cycles(q, fs, offset, fraction, minimum, maximum):
    # The Breathalyse 2 Hz low-pass stabilises phase brackets in quantised
    # flow and near the zero-pressure crossings of a nasal cannula.
    guide = q
    if fs > 4 and len(q) > 12:
        guide = sosfiltfilt(butter(3, 2., fs=fs, output="sos"), q)
    rising, falling = _crossings(q, fs), _crossings(-q, fs)
    # Use the quieter flank at gain steps so the high-gain half cannot hide
    # genuine low-gain breaths for half a window. Both windows stay in-span.
    width = min(len(q), max(1, round(30 * fs)))
    amp = pd.Series(np.abs(guide))
    left = amp.rolling(width, min_periods=1).quantile(.95).to_numpy()
    right = amp[::-1].rolling(width, min_periods=1).quantile(.95).to_numpy()[::-1]
    floor = .15 * np.minimum(left, right)
    inspirations = _lobes(q, guide, rising, falling, fs, fraction, floor)
    expirations = _lobes(-q, -guide, falling, rising, fs, fraction, floor)
    ex_peaks = np.array([lobe.peak for lobe in expirations])
    for inhale, following in zip(inspirations, inspirations[1:]):
        duration = (following.start - inhale.start) / fs
        if not minimum <= duration <= maximum:
            continue
        lo, hi = ex_peaks.searchsorted([inhale.peak, following.peak])
        if hi != lo + 1:
            continue
        exhale = expirations[lo]
        if inhale.end > exhale.start or exhale.end > following.start:
            continue
        ti, te = (inhale.end - inhale.start) / fs, (exhale.end - exhale.start) / fs
        tpi = (inhale.peak - inhale.start) / (inhale.end - inhale.start)
        tpe = (exhale.peak - exhale.start) / (exhale.end - exhale.start)
        marks = np.array([inhale.start, inhale.peak, inhale.end, exhale.start,
                          exhale.peak, exhale.end, following.start]) / fs + offset
        yield dict(zip(COLUMNS[:7], marks),
            duration_s=duration, inst_rate_bpm=60 / duration, ti_s=ti, te_active_s=te,
            inh_pause_s=(exhale.start - inhale.end) / fs, exp_pause_s=(following.start - exhale.end) / fs,
            duty_cycle=ti / duration, ie_ratio=ti / te, tptif_ti=tpi, tptef_te=tpe,
            peak_timing_asym=tpi - tpe, flatness_in=inhale.flatness, flatness_ex=exhale.flatness,
            log_peak_flow_ratio=np.log(inhale.height / exhale.height),
            q_peak_in=inhale.height, q_peak_ex=exhale.height), inhale.area


def _median(values):
    return float(np.median(values)) if len(values) else None


def _summary(breaths, areas, calibrated, clip_fraction, observed_exposure_s, observed_inspired_area):
    # The shared interval and log-amplitude statistics take a relative depth
    # proxy. Only the ventilation fields below require that area be in litres.
    common = summarize_respiration(breaths.assign(excursion=areas, rise_fraction=np.nan),
                                   clip_fraction=clip_fraction)
    keys = ("n_breaths", "n_segments", "cycle_rate_mean_bpm", "cycle_rate_median_bpm",
            "duration_sd_s", "duration_cv", "duration_rmssd_s", "innov_sd_ar1_s",
            "slow_interval_share", "amp_lsd", "amp_log_sd", "slow_depth_share",
            "n_clipped_cycles", "clipped_cycle_fraction")
    summary = {key: common[key] for key in keys}
    for name in SHAPE:
        summary[name + "_median"] = _median(breaths[name])
    for name in ("exp_pause", "inh_pause"):
        summary[name + "_frac_median"] = _median(breaths[name + "_s"] / breaths.duration_s)
    clean = breaths.loc[~breaths.clipped.astype(bool)]
    valid = bool(calibrated and common["depth_valid"] and len(clean))
    # Rail samples split observed spans, so a clipped breath can be absent
    # altogether from the complete-cycle table. Any rail loss censors sighs.
    censored = bool(clip_fraction > 0 or common["sigh_rate_censored"])
    accepted_exposure_s = float(breaths.duration_s.sum())
    summary.update(calibrated=bool(calibrated), depth_valid=valid, clip_fraction=clip_fraction,
                   units="L" if calibrated else "a.u.", accepted_cycle_exposure_s=accepted_exposure_s,
                   observed_exposure_s=observed_exposure_s,
                   vt_median_l=None, ve_l_min=None, ve_complete_cycles_l_min=None, ve_observed_l_min=None,
                   ve_observed_flow_l_min=None,
                   vt_ti_median_l_s=None, sigh_rate_per_min=None, sigh_rate_censored=censored)
    if valid:
        vt = clean.vt_l.to_numpy(float)
        exposure_min = clean.duration_s.sum() / 60
        median = float(np.median(vt))
        summary.update(vt_median_l=median, vt_ti_median_l_s=_median(clean.vt_ti_l_s),
                       sigh_rate_per_min=float((vt > 1.75 * median).sum() / exposure_min) if not censored else None)
        # Complete-cycle volumes must all be available to report either
        # ventilation estimand. The observed denominator also includes holds.
        if len(clean) == len(breaths):
            ve = float(vt.sum() / exposure_min)
            summary.update(ve_l_min=ve, ve_complete_cycles_l_min=ve,
                           ve_observed_l_min=float(vt.sum() * 60 / observed_exposure_s)
                           if observed_exposure_s else None)
    # Integrating observed positive flow includes partial edge breaths, zero-flow
    # holds, and recordings with zero complete cycles; it does not require len(clean) > 0.
    if calibrated and clip_fraction <= 0.05 and not censored and observed_exposure_s > 0:
        summary["ve_observed_flow_l_min"] = float(observed_inspired_area * 60 / observed_exposure_s)
    return summary


def analyse_airflow(raw, fs, *, start_time=0.0, sensor="flow", calibrated=False,
                    inspiration_positive=True, upsample_hz=60.0, pause_rel_thresh=0.10,
                    drift_window_s=60.0, min_cycle_s=1.4, max_cycle_s=20.0,
                    lower_rail=None, upper_rail=None, baseline="auto", units=None) -> dict:
    """Measure complete inspiration–expiration cycles on contiguous observed spans.

    Set calibrated only when oriented, baseline-corrected flow (after signed
    square root for nasal pressure) is in L/s. The tracker uses its historical
    *_mm column names for sensor values and relative lung volume. Times share the input clock.
    """
    raw = np.asarray(raw, dtype=float)
    if raw.ndim != 1 or not raw.size:
        raise ValueError("Expected a non-empty one-dimensional airway recording")
    if sensor not in ("flow", "nasal_pressure"):
        raise ValueError("sensor must be flow or nasal_pressure")
    if not np.isfinite([fs, upsample_hz, start_time, drift_window_s, pause_rel_thresh,
                        min_cycle_s, max_cycle_s]).all():
        raise ValueError("Sampling rates, start time and analysis settings must be finite")
    if min(fs, upsample_hz, drift_window_s) <= 0 or not 0 < min_cycle_s < max_cycle_s:
        raise ValueError("Expected positive sampling rates, drift window and ordered cycle bounds")
    if not 0 <= pause_rel_thresh < 1:
        raise ValueError("pause_rel_thresh must lie in [0, 1)")
    if any(v is not None and not np.isfinite(v) for v in (lower_rail, upper_rail)):
        raise ValueError("Rails must be finite")
    if lower_rail is not None and upper_rail is not None and lower_rail >= upper_rail:
        raise ValueError("lower_rail must be smaller than upper_rail")

    if baseline not in ("auto", "none", "balanced", "median"):
        raise ValueError("baseline must be auto, none, balanced or median")
    if baseline == "auto":
        baseline = "none" if calibrated and sensor == "flow" else "balanced"
    if calibrated:
        units = "L/s"
    elif units is None:
        units = "relative flow" if sensor == "nasal_pressure" else "a.u."
    finite = np.isfinite(raw)
    rail = np.zeros(len(raw), bool)
    if lower_rail is not None:
        rail |= finite & (raw <= lower_rail)
    if upper_rail is not None:
        rail |= finite & (raw >= upper_rail)
    flat = _flatline_mask(raw, fs, rail, drift_window_s, baseline, sensor)
    clip_fraction = float(rail.sum() / max(1, finite.sum()))
    rate = max(fs, upsample_hz)
    ratio = rate / fs
    native_pos = np.arange(int(np.floor((len(raw) - 1) * ratio)) + 1) / ratio
    nearest = np.rint(native_pos).astype(int)
    time = start_time + np.arange(len(native_pos)) / rate
    masks = dict(rail_clipped=rail[nearest], flatline=flat[nearest],
                 exp_pause=np.zeros(time.size, bool), inh_pause=np.zeros(time.size, bool))
    native = np.full(time.size, np.nan)
    flow = native.copy()
    rv, rvt, volume = native.copy(), native.copy(), native.copy()
    records, areas, peaks, troughs = [], [], [], []
    segment = -1
    for a, b in _runs(finite & ~flat & ~rail):
        if b - a < 2:
            continue
        lo, hi = native_pos.searchsorted(a), native_pos.searchsorted(b - 1, side="right")
        if hi-lo < 2:
            continue
        values = raw[a:b]
        corrected = _remove_baseline(values, fs, drift_window_s, baseline, sensor)
        # A balanced exact-zero pause can differ from its fitted baseline by
        # machine round-off; the square root would amplify that discrepancy.
        corrected = np.where(np.abs(corrected) <= 16*np.spacing(np.max(np.abs(values))), 0., corrected)
        if sensor == "nasal_pressure" and fs > 4:
            corrected = _smooth_pressure(corrected, fs)
        if rate > fs:
            indices = np.arange(a, b)
            native[lo:hi] = np.interp(native_pos[lo:hi], indices, values)
            corrected = PchipInterpolator(indices, corrected)(native_pos[lo:hi])
        else:
            native[lo:hi] = values
        if sensor == "nasal_pressure":
            corrected = np.sign(corrected) * np.sqrt(np.abs(corrected))
        q = corrected if inspiration_positive else -corrected
        flow[lo:hi] = q
        integrated = cumulative_trapezoid(q, dx=1/rate, initial=0)
        local_peaks, local_troughs = [], []
        previous_end = None
        midpoints, area_rates = [], []
        for breath, area in _cycles(q, rate, time[lo], pause_rel_thresh, min_cycle_s, max_cycle_s):
            if breath["start_s"] != previous_end:
                segment += 1
            previous_end = breath["end_s"]
            vt = area if calibrated and clip_fraction <= 0.05 else np.nan
            records.append(dict(**breath, vt_l=vt, vt_ti_l_s=vt / breath["ti_s"],
                                source="airflow", segment=segment, polarity_known="true", clipped=False))
            areas.append(area)
            pin, pex, end = np.rint((np.array([breath["insp_peak_s"], breath["exp_peak_s"],
                                                 breath["end_s"]]) - time[lo]) * rate).astype(int)
            local_peaks.append(pin + np.argmax(integrated[pin:pex+1]))
            local_troughs.append(pex + np.argmin(integrated[pex:end+1]))
            for label, begin, end in (("inh_pause", "insp_end_s", "exp_start_s"),
                                      ("exp_pause", "exp_end_s", "end_s")):
                i, j = time.searchsorted([breath[begin], breath[end]])
                masks[label][i:j] = True
            midpoints.append((breath["start_s"] + breath["end_s"]) / 2)
            area_rates.append(area / breath["duration_s"])
        # Sustained observed zero-flow holds represent zero ventilation (apnoea),
        # not missing data to interpolate across in RVT.
        q_scale = float(np.percentile(np.abs(q), 95))
        zero_floor = 0.05 * q_scale if q_scale > 0 else 0.0
        holds = [(ha, hb) for ha, hb in _runs(np.abs(q) <= zero_floor) if (hb - ha) / rate >= 4.0]
        if midpoints or holds:
            pts_t = list(midpoints)
            pts_v = list(area_rates)
            for ha, hb in holds:
                pts_t.extend((time[lo + ha], time[lo + hb - 1]))
                pts_v.extend((0.0, 0.0))
            order = np.argsort(pts_t, kind="stable")
            rvt[lo:hi] = np.interp(time[lo:hi], np.asarray(pts_t)[order], np.asarray(pts_v)[order])
            for ha, hb in holds:
                rvt[lo + ha:lo + hb] = 0.0

        # Remove accumulated leak/offset on this span. Estimate secular drift
        # between comparable lung states so partial edge breaths do not tilt V.
        first, last = (local_troughs[0], local_troughs[-1]) if len(local_troughs) > 1 else (0, len(q)-1)
        slope = (integrated[last] - integrated[first]) / (last-first)
        detrended = integrated - slope * np.arange(len(q))
        width = min(len(q), max(1, round(rate * drift_window_s)))
        v = detrended - _rolling(detrended, width, "mean")
        volume[lo:hi] = v
        rv[lo:hi] = pd.Series(v).rolling(max(1, round(6*rate)), center=True, min_periods=1).std(ddof=0)
        peaks.extend(lo + np.asarray(local_peaks, int))
        troughs.extend(lo + np.asarray(local_troughs, int))

    observed = np.isfinite(flow)
    masks["observed"] = observed
    z, phase = np.full(time.size, np.nan), np.full(time.size, np.nan)
    if observed.any():
        y = volume[observed]
        z[observed] = (y - y.mean()) / y.std() if y.std() else 0
        phase = glover_phase(volume, time, observed)
    anchors = np.isfinite(rvt)
    missing = observed & ~anchors
    if anchors.any() and missing.any():
        rvt[missing] = np.interp(time[missing], time[anchors], rvt[anchors])
    breaths = pd.DataFrame.from_records(records, columns=COLUMNS)
    # The complete-cycle table cannot include clipped intervals: rails split spans above.
    observed_area = sum(trapezoid(np.maximum(flow[a:b], 0), dx=1/rate)
                        for a, b in _runs(observed))
    summary = _summary(breaths, areas, calibrated, clip_fraction,
                       float(observed.sum() / rate), observed_area)
    flags = []
    if rail.any():
        flags.append("rail_clipped")
    if flat.any():
        flags.append("flatline")
    if not finite.all():
        flags.append("nonfinite_input")
    if not records:
        flags.append("no_complete_breaths")
    elif len(records) < 3:
        flags.append("fewer_than_three_complete_breaths")
    status = "pass"
    if flags:
        status = "warn" if records else "fail"
    qc = dict(status=status, flags=flags,
              clip_fraction=clip_fraction, coverage_frac=float(observed.mean()), n_breaths=len(records))
    resp = RespSeries(time, rate, native, volume, z, phase, np.zeros(time.size, bool),
                      np.zeros(time.size, bool), np.asarray(peaks, int), np.asarray(troughs, int), rv, rvt, qc)
    return dict(time_s=time, fs=rate, flow=flow, baseline=baseline, units=units, resp=resp, breaths=breaths, summary=summary, qc=qc, masks=masks)


def _airway_column(columns, requested):
    if requested is not None:
        if requested in columns:
            return requested
        if requested.isdecimal() and int(requested) < len(columns):
            return columns[int(requested)]
        raise ValueError(f"Unknown physio column {requested}")
    if len(columns) == 1 and isinstance(columns[0], (int, np.integer)):
        return columns[0]  # Unlabelled single-channel recording.
    candidates = []
    for column in columns:
        name = re.sub(r"[^a-z0-9]+", "_", str(column).lower())
        if any(k in name for k in ("blood", "arterial", "bp", "cardiac", "ecg", "ppg", "pulse")):
            continue
        if any(k in name for k in ("flow", "cannula", "nasal", "pneumotach", "spirom", "airway_pressure")):
            candidates.append(column)
    if len(candidates) != 1:
        raise ValueError("Select the airway channel with --column")
    return candidates[0]


def _load_airway(path, sidecar, column, fs):
    meta = _physio_metadata(path, sidecar)
    if "Columns" in meta:
        column = _airway_column(meta["Columns"], column)
        return load_bids_physio(path, sidecar, column, fs)
    # Keep empty TSV cells and empty single-channel rows on the native clock.
    sep = "," if path.name.removesuffix(".gz").endswith(".csv") else "\t"
    frame = pd.read_csv(path, sep=sep, header=None, na_values=["n/a"], skip_blank_lines=False)
    first = frame.iloc[0]
    if first.notna().all() and pd.to_numeric(first, errors="coerce").isna().all():
        if first.duplicated().any():
            raise ValueError("Airway table headers must be unique")
        frame.columns = first
        frame = frame.iloc[1:]
    selected = _airway_column(list(frame), column)
    fs = meta.get("SamplingFrequency") if fs is None else fs
    if fs is None:
        raise ValueError("Supply a SamplingFrequency or --fs")
    return (frame[selected].to_numpy(float), float(fs), float(meta.get("StartTime", 0)),
            {**meta, "SelectedColumn": str(selected)})


def cli_run(argv=None):
    parser = argparse.ArgumentParser(prog="neuroresp airflow", description=__doc__)
    parser.add_argument("physio_file", type=Path)
    parser.add_argument("--out", required=True, type=Path, help="Output directory")
    parser.add_argument("--sidecar", type=Path, help="Explicit BIDS JSON sidecar")
    parser.add_argument("--column", help="Airway channel name or zero-based index")
    parser.add_argument("--fs", type=float, help="Native sampling rate in Hz")
    parser.add_argument("--sensor", choices=("flow", "nasal_pressure"), default="flow",
                        help="Airway sensor type: linear flow (default) or nasal_pressure")
    parser.add_argument("--baseline", choices=("auto", "none", "balanced", "median"), default="auto",
                        help="Baseline drift removal mode (default: auto)")
    parser.add_argument("--calibrated", action="store_true", help="Assert that linearised flow is in L/s")
    parser.add_argument("--inspiration-negative", action="store_true",
                        help="Set when negative values denote inspiration")
    parser.add_argument("--lower-rail", type=float, help="Known lower saturation limit in input units")
    parser.add_argument("--upper-rail", type=float, help="Known upper saturation limit in input units")
    parser.add_argument("--no-plot", action="store_true", help="Skip the QC figure")
    args = parser.parse_args(argv)
    path = args.physio_file
    out = args.out
    stem = path.name.removesuffix(".gz").rsplit(".", 1)[0].removesuffix("_physio") + "_desc-airflow_physio"
    names = ["respiration.csv", "breaths.tsv", "summary.json", "metadata.json",
             stem + ".tsv.gz", stem + ".json"]
    if not args.no_plot:
        names.append("qc.png")
    check_output_collisions((path, args.sidecar), (out / name for name in names))
    raw, fs, start, meta = _load_airway(path, args.sidecar, args.column, args.fs)
    default_units = "L/s" if args.calibrated and args.sensor == "flow" else "a.u."
    raw_units = meta.get(meta["SelectedColumn"], {}).get("Units", default_units)
    units = raw_units
    if args.sensor == "nasal_pressure":
        units = "relative flow" if raw_units == "a.u." else f"sqrt({raw_units})"
    lower, upper = args.lower_rail, args.upper_rail
    factor = 1.0
    declared_units = meta.get(meta["SelectedColumn"], {}).get("Units")
    if args.calibrated and declared_units:
        key = declared_units.strip().lower().replace(" ", "")
        factors = {"l/s": 1., "ml/s": .001, "l/min": 1/60, "ml/min": 1/60000}
        if args.sensor == "nasal_pressure":
            factors = {f"({unit})^2": k*k for unit, k in factors.items()}
        if key not in factors:
            raise ValueError(f"--calibrated requires units convertible to L/s after linearisation; got {declared_units!r}")
        factor = factors[key]
        raw = raw * factor
        lower = None if lower is None else lower * factor
        upper = None if upper is None else upper * factor
    result = analyse_airflow(raw, fs, start_time=start, sensor=args.sensor, calibrated=args.calibrated,
                             baseline=args.baseline, units=units, inspiration_positive=not args.inspiration_negative,
                             lower_rail=lower, upper_rail=upper)
    out.mkdir(parents=True, exist_ok=True)
    resp = result["resp"]
    resp.raw_pe_mm /= factor  # Preserve the original sensor units in the raw channel.
    table = respiration_table(resp)
    table.to_csv(out / "respiration.csv", index=False, na_rep="n/a")
    result["breaths"].to_csv(out / "breaths.tsv", sep="\t", index=False, na_rep="n/a")
    physio = table[["raw_pe_mm", "phase_rad", "rv_amp", "rvt"]].rename(columns={"raw_pe_mm": "raw_sensor"})
    physio.insert(1, "respiratory", result["flow"])
    flow_units = result["units"]
    volume_units = "L" if args.calibrated else "a.u."
    for name, mask in result["masks"].items():
        physio[name] = mask.astype(int)
    physio.to_csv(out / (stem + ".tsv.gz"), sep="\t", index=False, header=False, na_rep="n/a")
    side = dict(SamplingFrequency=resp.sampling_rate_hz, StartTime=start, Columns=list(physio.columns),
                respiratory={"Units": flow_units}, raw_sensor={"Units": raw_units}, phase_rad={"Units": "rad"},
                rv_amp={"Units": volume_units}, rvt={"Units": flow_units, "Description": "Inspiratory area / cycle duration"})
    summary = dict(result["summary"], units=volume_units, neuroresp_version=__version__)
    metadata = dict(source="airflow", sensor=args.sensor, input_units=declared_units, selected_column=meta["SelectedColumn"],
                    input_sampling_rate_hz=fs, sampling_rate_hz=resp.sampling_rate_hz, start_time_s=start,
                    inspiration_positive=not args.inspiration_negative, calibrated=args.calibrated,
                    lower_rail=args.lower_rail, upper_rail=args.upper_rail, pause_rel_thresh=0.10,
                    baseline=result["baseline"], drift_window_s=60.0, units=volume_units,
                    flow_units=flow_units, volume_proxy_units=volume_units, qc=result["qc"])
    for name, obj in (("summary.json", summary), ("metadata.json", metadata), (stem + ".json", side)):
        (out / name).write_text(json.dumps(obj, allow_nan=False, indent=2) + "\n")
    if not args.no_plot:
        from .report import save_airflow_qc_figure

        save_airflow_qc_figure(result, out / "qc.png")
    return 0
