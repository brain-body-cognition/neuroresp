"""Recover respiratory timing and excursion from a shot-timed PE displacement."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.signal import butter, sosfiltfilt
from scipy.stats import median_abs_deviation, rankdata

from .breaths import detect_turning_points
from .types import ExtractionResult, RespSeries


def _runs(mask):
    """Yield start and exclusive stop indices of contiguous true samples."""
    edges = np.flatnonzero(np.diff(mask, prepend=False, append=False))
    return zip(edges[::2], edges[1::2], strict=True)


def glover_phase(volume, time, active):
    """Amplitude-rank phase, retaining the incoming direction on a volume plateau."""
    direction = np.zeros(len(time))
    for a, b in _runs(np.isfinite(volume)):
        x = volume[a:b]
        if len(x) < 2:
            continue
        sign = np.sign(np.gradient(x, time[a:b]))
        # np.gradient with floating-point time steps may give a tiny nonzero
        # derivative on an exactly flat plateau.
        sign[1:-1][x[:-2] == x[2:]] = 0
        moving = np.flatnonzero(sign)
        if len(moving):
            previous = np.maximum.accumulate(np.where(sign != 0, np.arange(len(x)), moving[0]))
            sign = sign[previous]
        direction[a:b] = sign
    phase = np.full(len(time), np.nan)
    phase[active] = np.pi * rankdata(volume[active]) / max(active.sum(), 1) * direction[active]
    return phase


def _motion_spikes(time, x, fs):
    # Compare the shot to its neighbours before a spline can spread an impulse.
    width = max(3, 2 * round(fs * 0.5) + 1)
    median = pd.Series(x).rolling(width, center=True, min_periods=1).median()
    residual = x - median.to_numpy()
    prediction = x[:-2] + (x[2:] - x[:-2]) * (
        (time[1:-1] - time[:-2]) / (time[2:] - time[:-2])
    )
    innovations = x[1:-1] - prediction
    amplitude = median_abs_deviation(x, scale="normal")
    # The amplitude floor protects genuine extrema of clean, finely sampled breaths.
    floor = max(0.2 * amplitude, 1e-12)
    local_scale = max(median_abs_deviation(innovations, scale="normal"), floor)
    return (np.abs(residual) > 5 * local_scale) | (
        np.abs(x - np.median(x)) > 5 * max(amplitude, floor)
    )


def _stillness(x, fs, rel_thresh, min_s):
    # Use local excursion before bandpass filtering so ringing around a hold
    # cannot reintroduce cycles. Restore the half-window at each quiet boundary.
    half = max(1, round(0.75 * fs))
    rolling = pd.Series(x).rolling(2 * half + 1, min_periods=1, center=True)
    excursion = (rolling.max() - rolling.min()).to_numpy()
    threshold = max(rel_thresh * np.percentile(excursion, 75), 1e-12)
    quiet = np.zeros(x.size, dtype=bool)
    for a, b in _runs(excursion <= threshold):
        if b - a >= max(1, int(np.ceil(min_s * fs)) - 2 * half):
            left, right = max(0, a - half), min(x.size, b + half)
            if right - left >= min_s * fs:
                quiet[left:right] = True
    return quiet


def _within_stack_stillness(shots, cleaned, spikes, grid, tr, rel_thresh, min_s):
    """Detect holds despite a repeating pattern of residual stack offsets."""
    time = shots["time_s"].to_numpy()
    values = pd.Series(np.where(spikes, np.nan, cleaned))
    change = values.groupby(shots["stack"].to_numpy()).diff().abs().to_numpy()
    valid = np.isfinite(change)
    quiet = np.zeros(len(grid), dtype=bool)
    if not valid.any():
        return quiet
    dt = grid[1] - grid[0]
    interp = np.interp(grid, time[valid], change[valid])
    # Pool per-stack changes across one volume (~1 TR) so an isolated noisy
    # stack sample does not fragment a sustained breath hold.
    window = max(1, int(round(tr / dt)))
    pooled = pd.Series(interp).rolling(window, center=True, min_periods=1).median().to_numpy()
    threshold = max(rel_thresh * np.percentile(pooled, 75), 1e-12)
    small = pooled <= threshold
    for a, b in _runs(small):
        if (b - a) * dt >= min_s:
            quiet[np.searchsorted(grid, grid[a] - tr):b] = True
    return quiet


def _events_and_rvt(x, time, fs, quiet, spikes, observed):
    peaks, troughs = detect_turning_points(x, time, fs, quiet=quiet, spikes=spikes, observed=observed)
    rvt = np.full(x.size, np.nan)
    rvt[quiet] = 0.0
    for a, b in _runs(np.isfinite(x) & observed & ~quiet):
        p = peaks[peaks.searchsorted(a):peaks.searchsorted(b)]
        q = troughs[troughs.searchsorted(a):troughs.searchsorted(b)]
        centres, rates = [], []
        for i, j in zip(p[:-1], p[1:]):
            lows = q[(q > i) & (q < j)]
            # Multiple troughs indicate a missed or masked peak. Skip that cycle.
            if len(lows) == 1 and not spikes[i:j + 1].any():
                excursion = 0.5 * (x[i] + x[j]) - x[lows[0]]
                centres.append(0.5 * (time[i] + time[j]))
                rates.append(max(0.0, excursion) / (time[j] - time[i]))
        if len(rates) == 1:
            rvt[a:b] = rates[0]
        elif rates:
            t = np.clip(time[a:b], centres[0], centres[-1])
            rvt[a:b] = PchipInterpolator(centres, rates)(t)

    # A brief resumption between holds can lack a complete measured breath.
    # Hold zeros are not breath estimates. Use surrounding active RVT values
    # within each observed span, or the run median when an island is unbracketed.
    estimated = observed & ~quiet & np.isfinite(rvt)
    if estimated.any():
        median_rvt = np.median(rvt[estimated])
        for a, b in _runs(observed):
            missing = np.flatnonzero(~np.isfinite(rvt[a:b])) + a
            if not missing.size:
                continue
            anchors = np.flatnonzero(estimated[a:b]) + a
            if anchors.size:
                rvt[missing] = np.interp(time[missing], time[anchors], rvt[anchors],
                                         left=median_rvt, right=median_rvt)
            else:
                rvt[missing] = median_rvt
    return peaks, troughs, rvt


def process_extraction(
    result: ExtractionResult,
    band_hz=(0.10, 0.50),
    rv_window_s=6.0,
    stillness_rel_thresh=0.20,
    stillness_min_s=3.0,
    *,
    regress_nuisance=False,
) -> RespSeries:
    """Process shot displacements in mm. RV is in mm and RVT in mm/s.

    Optional regression removes the linear contribution of available centred RO
    displacement and in-plane rotation before estimating the waveform and envelopes.
    Phase direction follows the PE trace and requires external calibration to label
    inspiration. Stillness denotes low measured excursion, not a clinical diagnosis.
    """
    from .qc import compute_qc

    shots = result.shots.sort_values("time_s")
    time = shots["time_s"].to_numpy(dtype=float)
    fs = result.acquisition.nominal_shot_rate_hz
    low, high = map(float, band_hz)
    if not (np.isfinite(fs) and fs > 0 and 0 < low < high < np.inf):
        raise ValueError("Expected positive shot rate and ordered finite band limits")
    if not (0 <= stillness_rel_thresh < 1 and stillness_min_s > 0 and rv_window_s > 0):
        raise ValueError("Invalid stillness threshold, duration or RV window")
    # Whole-volume acquisitions can only recover the observable part of the band.
    upper = high if high < fs / 2 else 0.95 * fs / 2
    if low >= upper:
        raise ValueError("The shot Nyquist frequency is too low for the respiration band")
    if not np.all(np.isfinite(time)) or np.any(np.diff(time) <= 0):
        raise ValueError("Expected distinct, finite shot times across the recording")
    columns = ["pe_mm"]
    if regress_nuisance:
        columns.extend(k for k in ("ro_mm", "inplane_rot_deg") if k in shots)
    values = shots[columns].replace([np.inf, -np.inf], np.nan)
    medians = values.groupby(shots["stack"]).transform("median")
    centered = values - medians
    finite = np.isfinite(centered.to_numpy()).all(axis=1)
    acq = result.acquisition
    n = acq.n_frames * acq.n_shots
    grid = min(acq.offsets_s) + np.arange(n) / fs
    sos = butter(4, (low, upper), btype="bandpass", fs=fs, output="sos")
    padlen = 3 * (2 * len(sos) + 1)
    if n <= padlen:
        raise ValueError("Recording is too short for the zero-phase respiration filter")

    raw = np.full(n, np.nan)
    wave = np.full(n, np.nan)
    direction = np.full(n, np.nan)
    rv = np.full(n, np.nan)
    still = np.zeros(n, dtype=bool)
    spike_mask = np.zeros(n, dtype=bool)
    # The acquisition clock includes blackouts at the beginning and end of a run.
    # A stack with no finite PE anywhere (e.g. an air slice) is a regular
    # sampling pause. Only transient failures invalidate a grid sample within
    # a span. The run boundaries below still exclude long gaps and margins.
    dropout = ~finite & medians["pe_mm"].notna().to_numpy()
    nearest = np.rint((time - grid[0]) * fs).astype(int)
    invalid = np.zeros(n, dtype=bool)
    invalid[nearest[dropout & (nearest >= 0) & (nearest < n)]] = True
    rows = np.flatnonzero(finite)
    gap_limit = max(2.5, 2.5 * acq.tr_s)
    splits = np.flatnonzero(np.diff(time[rows]) > gap_limit) + 1
    for run in np.split(rows, splits):
        if not run.size:
            continue
        t = time[run]
        # No regular sample strictly between widely separated observations is valid.
        a = max(0, nearest[run[0]])
        b = min(n, nearest[run[-1]] + 1)
        if run[0] != rows[0]:
            a = max(a, grid.searchsorted(t[0] - 1e-9))
        if run[-1] != rows[-1]:
            b = min(b, grid.searchsorted(t[-1] + 1e-9, side="right"))
        if b <= a:
            continue
        segment = slice(a, b)
        tt = grid[segment]
        x = centered["pe_mm"].to_numpy()[run]
        raw[segment] = (CubicSpline(t, x)(np.clip(tt, t[0], t[-1]))
                        if len(t) >= 2 else x[0])
        # Short islands retain their measured PE but cannot support a waveform.
        if b - a <= padlen or len(t) < 4:
            continue
        spikes = _motion_spikes(t, x, fs)
        good = ~spikes
        spike_mask[np.clip(nearest[run[spikes]], a, b - 1)] = True
        if good.sum() < 4:
            continue
        cleaned = x.copy()
        if len(columns) > 1:
            nuisance = centered[columns[1:]].to_numpy()[run]
            beta = np.linalg.lstsq(nuisance[good], x[good], rcond=None)[0]
            cleaned -= nuisance @ beta
        clean = CubicSpline(t[good], cleaned[good])(np.clip(tt, t[good][0], t[good][-1]))
        quiet = _stillness(clean, fs, stillness_rel_thresh, stillness_min_s)
        if acq.n_shots > 1:
            quiet |= _within_stack_stillness(
                shots.iloc[run], cleaned, spikes, tt, acq.tr_s,
                stillness_rel_thresh, stillness_min_s,
            )
        still[segment] = quiet
        filtered = sosfiltfilt(sos, clean)
        filtered[quiet] = 0
        wave[segment] = filtered
        direction[segment] = np.sign(np.gradient(filtered))
        filtered[invalid[segment]] = np.nan
        rv[segment] = pd.Series(filtered).rolling(
            max(1, round(rv_window_s * fs)), center=True, min_periods=1
        ).std(ddof=0).to_numpy()

    raw[invalid] = wave[invalid] = rv[invalid] = np.nan
    still[invalid] = spike_mask[invalid] = False
    active = np.isfinite(wave) & ~(still | spike_mask)
    phase = np.full(n, np.nan)
    phase[active] = np.pi * rankdata(wave[active]) / max(1, active.sum()) * direction[active]
    z = np.where(np.isfinite(wave), 0.0, np.nan)
    if active.any() and wave[active].std() > 1e-12:
        z = (wave - wave[active].mean()) / wave[active].std()
        z[still] = 0
    peaks, troughs, rvt = _events_and_rvt(wave, grid, fs, still, spike_mask, np.isfinite(raw))
    resp = RespSeries(grid, fs, raw, wave, z, phase, still, spike_mask,
                      peaks, troughs, rv, rvt)
    resp.qc = {"band_hz": [low, upper], "requested_band_hz": [low, high],
               "nuisance_columns": columns[1:], "gap_threshold_s": gap_limit}
    resp.qc.update(compute_qc(resp, result))
    return resp
