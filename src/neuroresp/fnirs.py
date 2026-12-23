"""Zero-training respiratory extraction and nuisance regression for optical recordings."""

import itertools
from dataclasses import replace

import numpy as np
import pandas as pd
from scipy import signal
from scipy.interpolate import CubicSpline

from . import __version__
from ._fnirs_cli import cli_run
from ._snirf import beer_lambert, load_snirf, load_snirf_pulse, optical_density
from .breaths import segment_breaths, summarize_respiration
from .denoise import build_design, orthogonalise_matrix
from .meg import _modulation_quality
from .signal import _events_and_rvt
from .types import RespSeries

__all__ = ["cli_run", "denoise_fnirs", "load_snirf", "load_snirf_pulse", "respiration_from_fnirs"]


def _band(x, fs, lo, hi):
    sos = signal.butter(3, [lo, hi], btype="bandpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x, axis=0, padlen=min(21, len(x) - 1))


def _pulse_modulation(card, time, grid):
    up = np.arange(0, time[-1], 0.01)
    pulse = CubicSpline(time, card)(up)
    nperseg = min(len(pulse), 1600)
    f_c, p_c = signal.welch(pulse, 100.0, nperseg=nperseg, nfft=max(4096, 2 * nperseg))
    c_band = (f_c >= 0.65) & (f_c <= 2.5)
    hr_est = float(f_c[c_band][np.argmax(p_c[c_band])]) if c_band.any() else 1.1
    min_dist = max(35, round(0.62 * 100.0 / max(hr_est, 0.55)))
    mad = 1.4826 * np.median(np.abs(pulse - np.median(pulse)))
    peaks, _ = signal.find_peaks(pulse, distance=min_dist, prominence=max(1.0 * mad, 1e-12))
    if len(peaks) < 20:
        return {}, None
    times = up[peaks]
    rr = np.diff(times)
    median = np.median(rr)
    spread = 1.4826 * np.median(abs(rr - median))
    keep = (rr >= 0.35) & (rr <= 1.8) & (abs(rr - median) <= max(0.25, 4 * spread))
    if keep.sum() < 15 or keep.mean() < 0.75 or times[-1] - times[0] < 0.8 * time[-1]:
        return {}, None
    cues = {}
    amps = np.array([pulse[b] - pulse[a:b].min() for a, b in itertools.pairwise(peaks)])
    # Robust spread keeps isolated edge transients from qualifying an unmodulated pulse.
    amp_span = np.ptp(np.percentile(amps[keep], [10, 90]))
    if amp_span > 0.015 * np.median(amps[keep]):
        cues["amplitude"] = np.interp(grid, times[1:][keep], amps[keep])
    if np.ptp(np.percentile(rr[keep], [10, 90])) > 0.015:  # exceed 100 Hz timing jitter
        mids = (times[1:] + times[:-1]) / 2
        cues["rsa"] = np.interp(grid, mids[keep], -rr[keep])
    return cues, 1 / median


def _pulse_floors(card, fs_hz, hr_hz, cues, *, check_harmonic_fold=False):
    """Physical peak-height and beat-timing discretisation floors for 100 Hz spline peaks."""
    d2 = float(np.percentile(np.abs(np.diff(card, n=2)), 90))
    # When the 3rd cardiac harmonic folds across fs into the [0.55, 0.45*fs] passband,
    # spline interpolation cannot undo pre-sampling aliasing; retain raw-grid floors.
    if check_harmonic_fold and (0.55 * fs_hz <= 3 * hr_hz or len(card) < 5):
        amp_floor = d2 / 8
        rsa_floor = max(0.005, 0.5 / fs_hz)
    else:
        d4 = float(np.percentile(np.abs(np.diff(card, n=4)), 90))
        amp_floor = 5 / 384 * d4
        rsa_floor = max(0.005, d4 / (24 * max(d2, np.finfo(float).eps) * fs_hz))
    floors = {}
    if "amplitude" in cues:
        floors["amplitude"] = max(amp_floor, 0.004 * float(np.median(cues["amplitude"])))
    if "rsa" in cues:
        floors["rsa"] = rsa_floor
    return floors


def _conjugate_sidebands(card, fs_hz, hr_hz, rate_hz):
    """Reject single-sided folded cardiac harmonics when 3*HR can alias into card."""
    f, p = signal.welch(card, fs_hz, nperseg=min(len(card), round(32 * fs_hz)), nfft=4096)
    hi_cut = min(2.5, 0.45 * fs_hz)
    f_lo, f_hi = hr_hz - rate_hz, hr_hz + rate_hz
    if f_lo < 0.65 or f_hi > hi_cut:
        return False
    p_lo = float(p[np.abs(f - f_lo) <= 0.045].max(initial=0.0))
    p_hi = float(p[np.abs(f - f_hi) <= 0.045].max(initial=0.0))
    bg = float(np.median(p[(f >= 0.65) & (f <= hi_cut)]))
    return min(p_lo, p_hi) > 3.0 * bg and min(p_lo, p_hi) >= 0.045 * max(p_lo, p_hi, np.finfo(float).tiny)


def _rate(cues, fs, band):
    """Clipped two-pass 1/f log-whitened spectral peak with f/2 sub-harmonic guard."""
    scores = []
    for name, cue in cues.items():
        n = min(len(cue), round(64 * fs))
        f, power = signal.welch(cue, fs, nperseg=n, nfft=max(2048, 4 * n))
        fit = (f >= min(0.05, band[0])) & (f <= min(0.47 * fs, max(0.65, band[1])))
        log_f = np.log(f[fit])
        log_p = np.log(np.maximum(power[fit], np.finfo(float).tiny))
        slope, intercept = np.polyfit(log_f, log_p, 1)
        resid = log_p - (intercept + slope * log_f)
        keep = resid <= np.quantile(resid, 0.75)
        if keep.sum() >= 6:
            slope, intercept = np.polyfit(log_f[keep], log_p[keep], 1)
        slope = float(np.clip(slope, -4.0, 0.0))
        intercept = (
            float(np.median(log_p[keep] - slope * log_f[keep])) if keep.sum() >= 6 else float(intercept)
        )
        whitened = log_p - (intercept + slope * log_f)
        if name in ("od", "hbt"):
            whitened += np.log1p(-0.55 * np.exp(-0.5 * ((f[fit] - 0.10) / 0.018) ** 2))
        scores.append(whitened)
    freq = f[fit]
    mean_score = np.mean(scores, axis=0)
    use = (freq >= band[0]) & (freq <= band[1])
    peaks, _ = signal.find_peaks(mean_score)
    in_band = [p for p in peaks if band[0] <= freq[p] <= band[1]]
    best = (
        max(in_band, key=lambda i: mean_score[i])
        if in_band
        else int(np.flatnonzero(use)[np.argmax(mean_score[use])])
    )
    fpk = float(freq[best])
    top = float(mean_score[best])
    # Guard against 2x harmonic jumps without stepping into the ~0.10 Hz Mayer band.
    sub_floor = max(band[0], 0.15)
    subs = [p for p in in_band if freq[p] >= sub_floor and abs(freq[p] - fpk / 2) <= 0.02]
    if subs:
        cand = max(subs, key=lambda i: mean_score[i])
        if top > 0 and mean_score[cand] > max(0.35, 0.70 * top):
            fpk = float(freq[cand])
    return fpk


def _orient(wave, rsa, fs, rate):
    correlations = []
    for lag in range(int(np.ceil(-0.35 * fs)), int(np.floor(min(0.60, 0.22 / rate) * fs)) + 1):
        a, b = max(0, -lag), len(wave) - max(0, lag)
        correlations.append(np.corrcoef(wave[a:b], rsa[a + lag : b + lag])[0, 1])
    best = correlations[np.argmax(np.abs(correlations))]
    sign = np.sign(best)
    opposing = max(0.0, np.max(-sign * np.array(correlations)))
    return sign, float(abs(best) - opposing)


def respiration_from_fnirs(
    intensity,
    fs_hz,
    *,
    wavelengths_nm=None,
    distances_mm=None,
    is_short=None,
    start_time_s=0.0,
    sci_min=0.70,
    cv_max=0.25,
    band_hz=(0.10, 0.50),
    output_fs=4.0,
    orient_polarity=True,
):
    """Recover a waveform, complete breath cycles and run summary.

    Supply a T × measurement matrix with wavelengths in column order. The nth
    occurrence of each wavelength belongs to the same optode pair (as in
    load_snirf). Without wavelength labels, channels are treated as single-colour
    observations and cardiac agreement is estimated against the ensemble.
    """
    x = np.asarray(intensity, float)
    if x.ndim == 1:
        x = x[:, None]
    if (
        x.ndim != 2
        or not x.shape[1]
        or not np.isfinite([fs_hz, output_fs, start_time_s]).all()
        or not 0 < band_hz[0] < band_hz[1] < min(fs_hz, output_fs) / 2
        or len(x) < max(24, 16 * fs_hz)
    ):
        raise ValueError(
            "Expected at least 16 seconds of intensity and a band below both Nyquist frequencies"
        )
    if not -1 <= sci_min <= 1 or not cv_max > 0:
        raise ValueError("Invalid SCI or CV cutoff")
    wl = np.asarray(wavelengths_nm if wavelengths_nm is not None else np.zeros(x.shape[1]))
    if wl.shape != (x.shape[1],) or not np.isfinite(wl).all():
        raise ValueError("wavelengths_nm must give one finite wavelength per measurement")
    wavelengths = np.unique(wl)
    groups = [np.flatnonzero(wl == w) for w in wavelengths]
    if len(set(map(len, groups))) != 1:
        raise ValueError("Expected a complete wavelength set for each optode pair")
    idx = np.column_stack(groups)
    for values in (is_short, distances_mm):
        if values is not None and np.shape(values) not in ((len(idx),), (x.shape[1],)):
            raise ValueError("Channel geometry must match optode pairs or measurements")
    od = optical_density(x)
    valid = np.isfinite(od).all(axis=0)
    cv = np.full(x.shape[1], np.inf)
    cv[valid] = x[:, valid].std(axis=0) / np.median(x[:, valid], axis=0)
    eligible = (cv[idx] < cv_max).all(axis=1)
    if not eligible.any():
        raise ValueError("No positive finite optical pairs pass intensity CV")
    hi = min(2.5, 0.47 * fs_hz)
    cardiac = np.zeros_like(od)
    if hi > 0.65:
        cardiac[:, valid] = _band(od[:, valid], fs_hz, 0.65, hi)
    # Exclude filter-edge transients when deciding if cardiac SCI is measurable.
    inner = slice(round(fs_hz * 3), -round(fs_hz * 3))
    long = idx[:, -1]
    a = cardiac[inner, :][:, idx[:, 0]]
    b = cardiac[inner, :][:, long]
    if len(groups) == 1:
        a = np.broadcast_to(np.median(b[:, eligible], axis=1)[:, None], b.shape)
    a, b = a - a.mean(axis=0), b - b.mean(axis=0)
    norms = np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0)
    sci = np.divide((a * b).sum(axis=0), norms, out=np.zeros(len(idx)), where=norms > 0)
    # A slow sinusoid can leak through a cardiac bandpass with perfect correlation.
    measurable = b.std(axis=0) > np.maximum(1e-12, 0.01 * od[inner, :][:, long].std(axis=0))
    good = eligible & measurable & (sci >= sci_min)
    if not good.any() and (eligible & measurable).any():
        raise ValueError("No optode pairs pass cardiac SCI")
    use = good if good.any() else eligible
    weights = np.maximum(sci[use], 0.01) if good.any() else np.ones(use.sum())
    time = np.arange(len(x)) / fs_hz
    grid = np.arange(int(np.floor(time[-1] * output_fs)) + 1) / output_fs
    ppg, hr, quality = {}, None, {}
    if good.any():
        card = np.average(cardiac[:, long[use]], weights=weights, axis=1)
        ppg, hr = _pulse_modulation(card, time, grid)
        if ppg and 0.45 * hr > band_hz[0]:
            p_upper = min(band_hz[1], 0.45 * hr)
            p_rate = _rate(ppg, output_fs, (band_hz[0], p_upper))
            if 0.55 * fs_hz <= 3 * hr and not _conjugate_sidebands(card, fs_hz, hr, p_rate):
                ok, quality = False, {}
            else:
                quality, ok = _modulation_quality(
                    ppg, p_rate, _pulse_floors(card, fs_hz, hr, ppg), fs=output_fs
                )
            ppg = {k: v for k, v in ppg.items() if quality[k]["supported"]} if ok else {}
        else:
            ppg = {}
    # Filter at the native rate before decimating, standardising channels before SVD
    # so isolated high-variance optodes cannot hijack the ensemble waveform.
    lo = 0.5 * band_hz[0]
    hi = min(0.47 * min(fs_hz, output_fs), 1.4 * band_hz[1])
    native = _band(od[:, long[use]], fs_hz, lo, hi)
    if native.std() < 1e-12:
        raise ValueError("No measurable optical waveform")
    od_scale = np.maximum(native.std(axis=0), 1e-12)
    od_norm = native / od_scale
    od_mean = np.average(od_norm, weights=weights, axis=1)
    direct = np.linalg.svd(od_norm * weights, full_matrices=False)[0][:, 0]
    if np.dot(direct, od_mean) < 0:
        direct = -direct
    cues = {"od": np.interp(grid, time, direct)}
    od_mean_grid = np.interp(grid, time, od_mean)
    if len(groups) >= 2 and distances_mm is not None:
        dist = np.asarray(distances_mm, float)
        if dist.size != len(idx):
            dist = dist[long]
        if not np.isfinite(dist).all() or min(dist) <= 0:
            raise ValueError("Optode distances must be positive and finite")
        hb = beer_lambert(od[:, idx[use]], wavelengths, dist[use], 6.0)
        hbt_mat = _band(hb.sum(axis=2), fs_hz, lo, hi)
        hbt_scale = np.maximum(hbt_mat.std(axis=0), 1e-12)
        hbt = np.average(hbt_mat / hbt_scale, weights=weights, axis=1)
        if hbt.std() > 1e-12:
            cues["hbt"] = np.interp(grid, time, hbt)
    upper = min(band_hz[1], 0.45 * hr) if ppg else band_hz[1]
    if upper <= band_hz[0]:
        ppg, upper = {}, band_hz[1]
    rate = _rate({**cues, **ppg}, output_fs, (band_hz[0], upper))
    nb_lo = max(0.8 * band_hz[0], rate - 0.10)
    nb_hi = min(0.48 * output_fs, upper + 0.05, rate + 0.12)
    timed = {}
    for name, values in (ppg or cues).items():
        nb = _band(values, output_fs, nb_lo, nb_hi)
        timed[name] = nb / nb.std()
    wave = next(iter(timed.values())).copy()
    confidence, polarity, polarity_source = 0.0, "false", "none"
    if orient_polarity:
        if "rsa" in timed:
            sign, confidence = _orient(wave, timed["rsa"], output_fs, rate)
            wave *= sign
            polarity = "approximate" if confidence >= 0.20 else "ambiguous"
            polarity_source = "rsa"
        elif "amplitude" in timed:
            # Negative intrathoracic pressure during spontaneous inspiration
            # lowers left-ventricular preload and arterial pulse height (RIAV).
            wave = -timed["amplitude"].copy()
            q = quality["amplitude"]
            floor = max(q["sampling_floor"], q["noise_floor"])
            confidence = float(np.clip(1.0 - floor / max(q["rms"], np.finfo(float).eps), 0, 1))
            polarity = "approximate" if q["strong"] and confidence >= 0.20 else "ambiguous"
            polarity_source = "riav"
        elif "od" in timed:
            # Thoracic suction during spontaneous inspiration accelerates cranial
            # venous drainage, lowering optical density (-OD = inspiration-up).
            # Project onto the global narrowband mean OD and guard against both
            # localized PC1 artifacts and <=0.16 Hz Mayer/baroreflex phase rotation.
            nb_mean = _band(od_mean_grid, output_fs, nb_lo, nb_hi)
            r_global = float(np.corrcoef(wave, nb_mean)[0, 1]) if nb_mean.std() > 1e-12 else 0.0
            if np.isfinite(r_global) and r_global != 0.0:
                wave *= -np.sign(r_global)
                confidence = float(np.clip(abs(r_global), 0.0, 1.0))
                polarity = "approximate" if rate > 0.16 and confidence >= 0.50 else "ambiguous"
            else:
                polarity = "ambiguous"
            polarity_source = "optical_od"
    for other in list(timed.values())[1:]:
        wave += other if np.dot(wave, other) >= 0 else -other
    wave /= len(timed)
    t = grid + start_time_s
    zero = np.zeros(len(t), bool)
    peaks, troughs, rvt = _events_and_rvt(wave, t, output_fs, zero, zero, ~zero)
    rv = pd.Series(wave).rolling(max(2, round(6 * output_fs)), center=True, min_periods=2).std(ddof=0)
    qc = {
        "fs_hz": float(fs_hz),
        "n_good_channels": int(good.sum()),
        "cardiac_sci_median": float(np.median(sci[eligible & measurable]))
        if (eligible & measurable).any()
        else None,
        "head_ppg_used": bool(ppg),
        "polarity_confidence": confidence,
        "polarity_known": polarity,
        "polarity_source": polarity_source,
        "low_sampling_rate_warning": bool(fs_hz < 5),
        "f_resp_hz": rate,
    }
    if is_short is not None:
        short = np.asarray(is_short, bool)
        if short.size != len(idx):
            short = short[long]
        qc["n_good_short_channels"] = int(np.sum(good & short))
        qc["n_good_long_channels"] = int(np.sum(good & ~short))
    resp = RespSeries(
        t,
        output_fs,
        wave.copy(),
        wave,
        (wave - wave.mean()) / wave.std(),
        np.angle(signal.hilbert(wave)),
        zero,
        zero.copy(),
        peaks,
        troughs,
        rv.to_numpy(),
        rvt,
        qc,
    )
    breaths = segment_breaths(
        wave, t, output_fs, source="fnirs", polarity_known=polarity, turning_points=(peaks, troughs)
    )
    summary = summarize_respiration(
        breaths, time_s=t, fs=output_fs, observed_mask=~zero, polarity_known=polarity
    )
    summary.update(qc, units="a.u.", neuroresp_version=__version__)
    return resp, breaths, summary


def denoise_fnirs(
    hbo,
    hbr,
    resp,
    fs_hz,
    *,
    short_hbo=None,
    short_hbr=None,
    n_short_pcs=6,
    n_harmonics=2,
    include_slow_rv=False,
    edge_s=0.0,
    start_time_s=None,
):
    """Regress joint short PCs and orthogonal respiratory terms, preserving channel means.

    Optical timestamps start at start_time_s (defaulting to resp.time_s[0]).
    edge_s trims both ends before fitting. Returned arrays and confounds share
    the trimmed native optical clock.
    """
    oxy, deoxy = np.asarray(hbo, float), np.asarray(hbr, float)
    if (
        oxy.shape != deoxy.shape
        or oxy.ndim != 2
        or not oxy.shape[1]
        or not np.isfinite(oxy).all()
        or not np.isfinite(deoxy).all()
    ):
        raise ValueError("Expected matching finite T × long-channel matrices")
    t0 = resp.time_s[0] if start_time_s is None else float(start_time_s)
    if (
        not np.isfinite([fs_hz, edge_s, t0]).all()
        or fs_hz <= 0
        or edge_s < 0
        or not isinstance(n_short_pcs, int)
        or n_short_pcs < 0
        or not isinstance(n_harmonics, int)
        or n_harmonics < 0
    ):
        raise ValueError("Invalid sampling rate, edge duration or regressor count")
    n = len(oxy)
    edge = round(edge_s * fs_hz)
    if n - 2 * edge < 3:
        raise ValueError("Too few samples after trimming")
    retain = slice(edge, n - edge)
    t = np.arange(n) / fs_hz
    rt = resp.time_s - t0
    step = 1 / resp.sampling_rate_hz
    if max(rt[0] - t[0], t[-1] - rt[-1]) >= step - 1e-7 or not np.all(np.diff(rt) > 0):
        raise ValueError("Tracker must cover the optical recording")
    short = []
    for values in (short_hbo, short_hbr):
        if values is not None:
            arr = np.asarray(values, float)
            if arr.ndim != 2 or len(arr) != n or not np.isfinite(arr).all():
                raise ValueError("Short channels must be finite and aligned to long channels")
            short.append(arr[retain])
    design = pd.DataFrame(index=np.arange(n - 2 * edge))
    if short and n_short_pcs:
        matrix = np.column_stack(short)
        matrix -= matrix[:1]
        matrix -= matrix.mean(axis=0)
        scale = matrix.std(axis=0)
        matrix /= np.where(scale > 0, scale, 1)
        u, s, _ = np.linalg.svd(matrix, full_matrices=False)
        for j in range(min(n_short_pcs, np.sum(s > s.max(initial=0) * 1e-9))):
            design[f"short_pc{j + 1}"] = u[:, j]
    terms = {}
    active = np.isfinite(resp.phase_rad) & ~(resp.stillness_mask | resp.motion_spike_mask)
    active &= np.isfinite(resp.respiration)
    for k in range(1, n_harmonics + 1):
        for name, func in (("sin", np.sin), ("cos", np.cos)):
            term = np.where(active, func(k * resp.phase_rad), 0.0)
            terms[f"resp_{name}{k}"] = np.interp(t[retain], rt, term)
    if include_slow_rv:
        slow = build_design(
            replace(resp, time_s=rt), 1 / fs_hz, n, retro_order=0, include_slow=("rv",), volume_offset_s=0.0
        )
        terms.update({k: v.to_numpy()[retain] for k, v in slow.confounds.items()})
    if terms:
        perp = orthogonalise_matrix(np.column_stack(list(terms.values())), design.to_numpy())
        design[list(terms)] = perp
    z = design.to_numpy(dtype=float)
    summary = {
        "neuroresp_version": __version__,
        "n_short_pcs": len(design.columns) - len(terms),
        "n_harmonics": n_harmonics,
        "edge_s": edge_s,
        "include_slow_rv": include_slow_rv,
    }
    result = {"confounds": design, "summary": summary}
    for name, y in (("hbo", oxy[retain]), ("hbr", deoxy[retain])):
        clean = y - z @ np.linalg.lstsq(z, y - y.mean(axis=0), rcond=None)[0]
        result[name + "_clean"] = clean
        total = np.var(y, axis=0).sum()
        summary[name + "_variance_fraction_removed"] = (
            float(1 - np.var(clean, axis=0).sum() / total) if total else None
        )
    return result
