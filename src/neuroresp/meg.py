"""Respiration from ECG morphology or active MEG head coils.

Nothing here knows about HCP. Inputs are plain arrays: a single ECG lead with its sampling rate, an MEG
array (channels x samples) with sensor positions, optional reference channels and an optional vertical EOG.
The same functions serve HCP (4D Magnes, 248 magnetometers, 2034.5 Hz bipolar ECG) and Cam-CAN
(Elekta Neuromag, 102 magnetometers + 204 gradiometers, 1 kHz bipolar ECG): only the I/O wrapper differs.

Conventions
  * Feature clock: 4 Hz (FS_FEAT), starting at sample 0 of the run. Slow RV uses a separate 1 Hz clock.
  * Breath phase: Hilbert phase of the ECG-morphology respiration waveform (R amplitude + QRS area), signed so
    that the waveform rises towards the heart-rate peak of respiratory sinus arrhythmia. Phase 0 is therefore the
    waveform peak, close to end-inspiration (the HR peak sits within ~0.2 s of end-inspiration in ECG + belt
    data, SL-1154); -pi..0 is the inspiratory half, 0..pi the expiratory half. The anchor is approximate.
  * Slow breathing variation: continuous 6-s rolling SD of the waveform (the SL-1142/SL-1153 RV definition),
    0.01-0.05 Hz Lomb-Scargle share on the 0.005-0.15 Hz grid.
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from scipy import interpolate, signal
from scipy.fft import next_fast_len

from . import __version__

FS_FEAT = 4.0
BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 45), "hgamma": (65, 100)}
SLOW_GRID = np.linspace(0.005, 0.15, 146)
SLOW_MASK = (SLOW_GRID >= 0.01) & (SLOW_GRID <= 0.05)


# ------------------------------------------------------------------ ECG -> respiration
def r_peaks(ecg: np.ndarray, fs: float):
    """R peaks on a 5-25 Hz band-passed lead (polarity detected), refined on a 0.5-40 Hz trace.
    A beat is 'good' when its preceding interval is 0.33-2.0 s and within 35% of the run median."""
    f = signal.sosfiltfilt(signal.butter(3, [5, 25], btype="bandpass", fs=fs, output="sos"), ecg)
    pol = 1 if np.quantile(f, .999) > abs(np.quantile(f, .001)) else -1
    pk, _ = signal.find_peaks(pol * f, distance=int(.33 * fs), prominence=2.5 * np.std(f))
    b = signal.sosfiltfilt(signal.butter(2, [0.5, 40], btype="bandpass", fs=fs, output="sos"), ecg)
    w = int(.03 * fs)
    pk = np.array([p - w + np.argmax(pol * b[p - w:p + w]) for p in pk if w < p < len(b) - w], dtype=int)
    if len(pk) < 2:
        return pk, np.zeros(len(pk), dtype=bool), pol, b
    ibi = np.diff(pk) / fs
    med = np.median(ibi)
    good = np.r_[False, (ibi > .33) & (ibi < 2.0) & (np.abs(ibi - med) < .35 * med)]
    return pk, good, pol, b


def _grid(t, v, ok, n_out):
    """Beat-wise values -> 4 Hz series (PCHIP), robustly clipped at 5 MAD; NaN outside the beat span."""
    t, v = t[ok & np.isfinite(v)], v[ok & np.isfinite(v)]
    if len(t) < 20:
        return np.full(n_out, np.nan)
    # Split on accepted beat timestamps before interpolation to preserve gaps longer than 4 s.
    clock = np.arange(n_out) / FS_FEAT
    y = np.full(n_out, np.nan)
    for indices in np.split(np.arange(len(t)), np.flatnonzero(np.diff(t) > 4.0) + 1):
        if len(indices) >= 2:
            start = np.searchsorted(clock, t[indices[0]])
            stop = np.searchsorted(clock, t[indices[-1]], side="right")
            span = slice(start, stop)
            y[span] = interpolate.PchipInterpolator(t[indices], v[indices])(clock[span])
    med = np.nanmedian(y)
    mad = 1.4826 * np.nanmedian(np.abs(y - med)) + 1e-20
    return np.clip(y, med - 5 * mad, med + 5 * mad)


def _observed_runs(mask):
    """Slices of contiguous supported samples, including runs touching either end."""
    bounds = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return [slice(start, stop) for start, stop in bounds.reshape(-1, 2)]


def _rate_spectra(series, f_min_hz=0.07):
    """Return the frequency grid, whitened power and normalised raw power."""
    spec = []
    raw_norm = []
    for y in series:
        # Pool spectra on one frequency grid, without fitting power to an interpolated dropout.
        segments = [y[span] for span in _observed_runs(np.isfinite(y)) if span.stop - span.start >= 4]
        if not segments:
            raise ValueError("Insufficient continuous beat coverage for breathing-rate estimation.")
        nfft = int(64 * FS_FEAT)
        powers = []
        for segment in segments:
            f, power = signal.welch(segment, fs=FS_FEAT, nperseg=min(nfft, len(segment)), nfft=nfft)
            powers.append(power)
        p = np.average(powers, axis=0, weights=[len(segment) for segment in segments])
        m_bg = (f > 0.05) & (f < 1.0)
        lf, lp = np.log(f[m_bg]), np.log(p[m_bg] + 1e-30)
        a, b = np.polyfit(lf, lp, 1)
        keep = (lp - (b + a * lf)) <= np.quantile(lp - (b + a * lf), 0.70)
        if keep.sum() >= 6:
            a, b = np.polyfit(lf[keep], lp[keep], 1)
        a = float(np.clip(a, -2.5, 0.0))
        b = float(np.median(lp[keep] - a * lf[keep])) if keep.sum() >= 6 else float(b)
        spec.append(p / np.exp(b + a * np.log(np.maximum(f, 1e-3))))
        m_band = (f >= f_min_hz) & (f <= 0.6)
        raw_norm.append(p / (p[m_band].sum() + 1e-30))
    return f, np.mean(spec, 0), np.mean(raw_norm, 0)


def breathing_rate_hz(series: list[np.ndarray], hr_hz: float, f_min_hz: float = 0.07) -> float:
    """Spectral peak (4.2-36 breaths/min by default, capped below half the heart rate) of the mean
    robustly 1/f-whitened spectrum, with sub-harmonic guards (f/2, f/3) against harmonic jumps.

    Uses a two-pass log-log background fit (excluding the top 30% spectral peaks before refitting) so a
    large slow respiratory peak (4.5-7 breaths/min) does not tilt the 1/f slope and amplify high-frequency
    noise, while keeping steeper 1/f slopes (down to -2.5) to suppress Mayer-wave drift in RR intervals.
    """
    f, s, rn = _rate_spectra(series, f_min_hz)
    hi = min(0.6, 0.45 * hr_hz)
    m = (f >= f_min_hz) & (f <= hi)
    # Ignore tiny high-frequency noise ripples (<0.5% of in-band power) when a real peak exists.
    cand = m & (rn >= 0.005)
    if not cand.any():
        cand = m
    fpk = f[cand][np.argmax(s[cand])]
    for div in (2, 3):
        sub = cand & (np.abs(f - fpk / div) < 0.02)
        if sub.any() and s[sub].max() > 0.6 * s[cand].max():
            fpk = f[sub][np.argmax(s[sub])]
            break
    return float(fpk)


def _local_rates(g, spans, hr_hz, f_resp):
    """Find sustained local peaks using overlapping 64-s windows.

    Require agreement between morphology and the fused spectrum in two consecutive
    windows before widening the run passband. A single noisy window cannot let
    low-frequency drift (including Mayer waves) override the global estimate.
    """
    length = int(64 * FS_FEAT)
    hop = length // 2
    regimes = []
    for span in spans:
        previous = None
        for start in range(span.start, span.stop - length + 1, hop):
            window = slice(start, start + length)
            morphology = [g[k][window] for k in ("r_amp", "qrs_area")]
            local = breathing_rate_hz(morphology + [g["rr"][window]], hr_hz)
            morph = breathing_rate_hz(morphology, hr_hz)
            f, _, power = _rate_spectra(morphology)
            concentration = power[abs(f - morph) <= 0.04].sum()
            # Adjacent windows must support the same alternative regime. Require
            # concentrated morphology power, not only an RSA/Mayer-wave peak.
            if abs(local - morph) > 2 / 60 or concentration < 0.25:
                previous = None
                continue
            if previous is not None and abs(local - previous) <= 2 / 60:
                regimes.append((local + previous) / 2)
            previous = local
    rates = [f_resp, *regimes]
    shift = 60 * (max(rates) - min(rates))
    protect_passband = shift >= max(4.0, 0.25 * 60 * f_resp)
    return min(rates), max(rates), shift, protect_passband


def _modulation_quality(g, f_resp, quantisation, *, fs=FS_FEAT):
    """Respiratory-band RMS relative to timing/morphology and broadband noise floors.

    Use the spectral neighbourhood of the selected peak (±2.4 breaths/min) before
    normalising channels. The broadband median estimates a noise bin's power;
    comparing equal bandwidths avoids treating arbitrary voltage as evidence.
    """
    diagnostic = {}
    supported = []
    strong = []
    for key, floor in quantisation.items():
        y = g[key]
        segments = [y[s] for s in _observed_runs(np.isfinite(y)) if s.stop - s.start >= 4]
        nfft = round(64 * fs)
        powers = [signal.welch(x, fs=fs, nperseg=min(nfft, len(x)), nfft=nfft)[1]
                  for x in segments]
        p = np.average(powers, axis=0, weights=[len(x) for x in segments])
        f = np.fft.rfftfreq(nfft, 1 / fs)
        peak = abs(f - f_resp) <= 0.04
        background = (f >= 0.07) & (f <= 0.60) & ~peak
        rms = np.sqrt(p[peak].sum() * fs / nfft)
        noise = np.sqrt(np.median(p[background]) * peak.sum() * fs / nfft)
        scale = abs(np.nanmedian(y))
        if scale == 0:
            scale = np.nanmax(abs(y))
        if scale == 0:
            scale = 1.0
        # A strong peak alone is sufficient. For diffuse breathing spectra,
        # accept corroborating features with excess band power, provided at
        # least one clears twice its sampling floor.
        support = bool(rms > max(floor, 1.3 * noise))
        strong.append(bool(rms > max(2 * floor, 2.5 * noise)))
        supported.append((support, bool(rms > 2 * floor)))
        factor = 1000 if key == "rr" else 100 / scale
        diagnostic[key] = dict(rms=float(factor * rms), sampling_floor=float(factor * floor),
                               noise_floor=float(factor * noise), supported=support,
                               strong=strong[-1])
    corroborated = sum(v for v, _ in supported) >= 2 and any(v and clear for v, clear in supported)
    return diagnostic, any(strong) or corroborated


def respiration_from_ecg(ecg: np.ndarray, fs: float, n_out: int | None = None) -> dict:
    """ECG-derived respiration on the 4 Hz feature clock: waveform, phase, envelope, rate, HR, slow measures."""
    ecg = np.asarray(ecg, float)
    if ecg.ndim != 1 or not np.isfinite(ecg).all():
        raise ValueError("ECG must be a finite, one-dimensional lead.")
    if not np.isfinite(fs) or fs <= 80:
        raise ValueError("ECG sampling frequency must exceed 80 Hz for the 40 Hz QRS filter.")
    n_out = n_out or int(len(ecg) / fs * FS_FEAT)
    pk, good, pol, b = r_peaks(ecg, fs)
    t = pk / fs
    ms = lambda x: int(round(x * fs / 1000))
    ok = good.copy()
    r_amp, qrs = np.full(len(pk), np.nan), np.full(len(pk), np.nan)
    # Sensitivity to a half-sample fiducial error, in native feature units.
    amp_jitter, area_jitter = np.full(len(pk), np.nan), np.full(len(pk), np.nan)
    for i, p in enumerate(pk):
        if p - ms(300) < 0 or p + ms(450) >= len(b):
            ok[i] = False
            continue
        baseline = np.median(b[p - ms(80):p - ms(50)])  # PR segment
        r_amp[i] = pol * (b[p] - baseline)
        qrs[i] = np.abs(b[p - ms(40):p + ms(40)] - baseline).sum() / fs
        # Estimate the discretisation floor from the same measurement with
        # neighbouring sample fiducials, including the shifted PR baseline.
        shifted = []
        for j in (p - 1, p + 1):
            base = np.median(b[j - ms(80):j - ms(50)])
            shifted.append((pol * (b[j] - base),
                            np.abs(b[j - ms(40):j + ms(40)] - base).sum() / fs))
        amp_jitter[i], area_jitter[i] = np.max(abs(np.asarray(shifted) - [r_amp[i], qrs[i]]), axis=0) / 2
    if ok.sum() < 20:
        raise ValueError("ECG-derived respiration requires at least 20 usable beats.")
    rr = np.diff(t)
    # Time covered by accepted beat intervals, clipped to the requested feature duration.
    duration = n_out / FS_FEAT
    coverage = np.diff(np.minimum(t, duration))[ok[1:]].sum() / duration
    midpoints = 0.5 * (t[:-1] + t[1:])
    g = {"r_amp": _grid(t, r_amp, ok, n_out), "qrs_area": _grid(t, qrs, ok, n_out),
         "rr": _grid(midpoints, rr, ok[1:], n_out)}
    observed = np.isfinite(g["r_amp"]) & np.isfinite(g["rr"])
    spans = _observed_runs(observed)
    hr_hz = 1 / np.median(np.diff(t)[good[1:]])
    f_resp = breathing_rate_hz([g["r_amp"], g["qrs_area"], g["rr"]], hr_hz)
    lower, upper, rate_shift, protect_passband = _local_rates(g, spans, hr_hz, f_resp)
    # A filter may need protection even for ordinary resting-rate variation.
    # Reserve the QC warning for larger shifts in both absolute and relative terms.
    rate_shift_ratio = upper / lower
    nonstationary = rate_shift >= 6.0 and rate_shift_ratio >= 1.5
    if not protect_passband:
        lower = upper = f_resp
    # Preserve the original Mayer-wave protection whenever the hard cutoffs
    # already contain the sustained local rates. Widen only the threatened side.
    lo, hi = 0.6 * f_resp, 1.5 * f_resp
    if lower < lo:
        lo = 0.6 * lower
    if upper > hi:
        hi = 1.5 * upper
    band = [max(0.045, lo), min(hi, 0.48 * hr_hz, 0.9)]
    modulation, has_modulation = _modulation_quality(g, f_resp, {
        "r_amp": np.nanmedian(amp_jitter[ok]), "qrs_area": np.nanmedian(area_jitter[ok]), "rr": 1 / fs,
    })
    sos = signal.butter(2, band, btype="bandpass", fs=FS_FEAT, output="sos")
    bp = {key: np.full(n_out, np.nan) for key in g}
    for key, values in g.items():
        for span in spans:
            x = values[span]
            bp[key][span] = signal.sosfiltfilt(sos, x - x.mean(), padlen=min(15, len(x) - 1))
    neg_rr = -bp["rr"]

    def lagged_sign(x):
        # Positive lag means RSA follows morphology. A half cycle would invert the sign.
        first = int(np.ceil(-0.35 * FS_FEAT))
        last = int(np.floor(min(0.6, 0.22 / f_resp) * FS_FEAT))
        cc = []
        for lag in range(first, last + 1):
            start = max(0, -lag)
            stop = n_out - max(0, lag)
            left, right = x[start:stop], neg_rr[start + lag:stop + lag]
            keep = np.isfinite(left) & np.isfinite(right)
            a, b = left[keep], right[keep]
            if len(a) >= 3 and a.std() > 0 and b.std() > 0:
                cc.append(np.corrcoef(a, b)[0, 1])
        if not cc:
            return 1, 0.0, 0.0
        best = cc[np.argmax(np.abs(cc))]
        sign = 1 if best >= 0 else -1
        opposing = max(0.0, np.max(-sign * np.asarray(cc)))
        return sign, abs(best), abs(best) - opposing

    s_r, c_r, margin_r = lagged_sign(bp["r_amp"])
    s_q, c_q, margin_q = lagged_sign(bp["qrs_area"])
    # Heuristic margin over the opposing polarity, conservatively taking the weaker morphology channel.
    confidence = float(min(margin_r, margin_q)) if has_modulation else 0.0
    wave = s_r * bp["r_amp"] / np.nanstd(bp["r_amp"]) + s_q * bp["qrs_area"] / np.nanstd(bp["qrs_area"])
    wave /= np.nanstd(wave)
    phase, env, rate = (np.full(n_out, np.nan) for _ in range(3))
    for span in spans:
        analytic = signal.hilbert(wave[span])
        ph = np.angle(analytic)
        phase[span], env[span] = ph, np.abs(analytic)
        up = np.flatnonzero((ph[:-1] < 0) & (ph[1:] >= 0))
        if len(up) > 3:
            rate[span] = np.interp(np.arange(len(ph)), up[1:], 60 * FS_FEAT / np.diff(up))
    valid = observed & (env > 0.25 * np.nanmedian(env)) & has_modulation
    hr4 = np.where(observed, 60 / g["rr"], np.nan)
    # Agreement of the two mechanisms (morphology vs RSA) on rate, as in the SL-781 gate.
    f_morph = breathing_rate_hz([g["r_amp"], g["qrs_area"]], hr_hz)
    f_rsa = breathing_rate_hz([g["rr"]], hr_hz)
    return dict(time_s=np.arange(n_out) / FS_FEAT, fs_hz=FS_FEAT,
                wave=wave.astype("float32"), phase=phase.astype("float32"), env=env.astype("float32"),
                valid=valid, observed=observed, rate_bpm=rate.astype("float32"), hr_bpm=hr4.astype("float32"),
                r_amp=g["r_amp"].astype("float32"), qrs_area=g["qrs_area"].astype("float32"),
                rr=g["rr"].astype("float32"), r_peak_samples=pk[good], f_resp=f_resp, hr_mean=60 * hr_hz,
                rate_morph_bpm=60 * f_morph, rate_rsa_bpm=60 * f_rsa, morph_rsa_r=float(np.mean([c_r, c_q])),
                coverage_frac=float(coverage), polarity_confidence=confidence,
                polarity_ambiguous=confidence < 0.2 or not has_modulation,
                modulation_quality=modulation, has_respiratory_modulation=has_modulation,
                rate_shift_bpm=rate_shift, rate_shift_ratio=rate_shift_ratio,
                rate_nonstationary=nonstationary,
                frac_good_beats=float(good.mean()), slow=slow_measures(wave, rate, hr4))


def slow_share(y: np.ndarray, fs: float) -> float:
    """0.01-0.05 Hz Lomb-Scargle share of a series on the SL-1137 grid (0.005-0.15 Hz)."""
    t = np.arange(len(y)) / fs
    keep = np.isfinite(y)
    if keep.sum() < 120 or np.nanstd(y) < 1e-12:
        return np.nan
    p = signal.lombscargle(t[keep], y[keep] - y[keep].mean(), 2 * np.pi * SLOW_GRID, normalize=True)
    return float(p[SLOW_MASK].sum() / p.sum())


def slow_measures(wave, rate, hr4) -> dict:
    """Continuous 6-s RV of the respiration waveform (1 Hz) and its 0.01-0.05 Hz share; slow rate and HR shares."""
    n = int(len(wave) / FS_FEAT)
    rv = np.array([wave[max(0, int((i - 3) * FS_FEAT)):int((i + 3) * FS_FEAT)].std() if 3 <= i <= n - 3 else np.nan for i in range(n)])
    one_hz = lambda x: np.asarray(x[: n * 4], float).reshape(n, 4).mean(1)
    return dict(rv_1hz=rv.astype("float32"), rv6_slow_share=slow_share(rv, 1.0),
                rate_slow_share=slow_share(one_hz(rate), 1.0), hr_slow_share=slow_share(one_hz(hr4), 1.0))


# ------------------------------------------------------------------ MEG cleaning
def regress_out(X: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Least-squares removal of reference-channel signals (rows of R) from every MEG channel (rows of X)."""
    Rc = R - R.mean(1, keepdims=True)
    beta = np.linalg.lstsq(Rc.T, (X - X.mean(1, keepdims=True)).T, rcond=None)[0]
    return X - (Rc.T @ beta).T


def bad_samples(X: np.ndarray, fs: float, z_thresh: float = 6.0) -> np.ndarray:
    """Mark 1-s blocks whose median-across-channel robust-z RMS exceeds z_thresh, dilated by one block."""
    blk = int(fs)
    nb = X.shape[1] // blk
    rms = np.sqrt((X[:, : nb * blk].reshape(X.shape[0], nb, blk) ** 2).mean(2))
    med = np.median(rms, 1, keepdims=True)
    mad = 1.4826 * np.median(np.abs(rms - med), 1, keepdims=True) + 1e-30
    bad_blk = np.median((rms - med) / mad, 0) > z_thresh
    bad_blk = np.convolve(bad_blk, np.ones(3), "same") > 0
    out = np.repeat(bad_blk, blk)
    return np.r_[out, np.full(X.shape[1] - len(out), bad_blk[-1] if len(bad_blk) else False)]


def event_projector(X: np.ndarray, fs: float, events: np.ndarray, tmin: float, tmax: float, max_comp: int,
                    lock_ratio: float = 3.0, seed: int = 1168):
    """SSP from the event-locked average (QRS- or blink-locked), keeping only components that are truly locked.

    A candidate spatial component is kept when the RMS of its time course in the event-locked average exceeds
    lock_ratio times its RMS in an average over the same number of randomly timed epochs. Without this check the
    leading component of a weakly locked average is residual spontaneous activity (e.g. alpha), and projecting it
    out removes neural signal. Returns (P, U_kept, variance share of kept components)."""
    a, b = int(tmin * fs), int(tmax * fs)
    ev = events[(events + a >= 0) & (events + b < X.shape[1])]
    epoch_avg = lambda e: np.mean([X[:, i + a:i + b] for i in e], axis=0)
    avg = epoch_avg(ev)
    avg -= avg.mean(1, keepdims=True)
    rnd = np.random.default_rng(seed).integers(-a, X.shape[1] - b, len(ev))
    null = epoch_avg(rnd)
    null -= null.mean(1, keepdims=True)
    U, S, _ = np.linalg.svd(avg, full_matrices=False)
    keep = [k for k in range(min(max_comp, len(S))) if np.sqrt(((U[:, k] @ avg) ** 2).mean()) > lock_ratio * np.sqrt(((U[:, k] @ null) ** 2).mean())]
    Uk = U[:, keep]
    return np.eye(X.shape[0]) - Uk @ Uk.T, Uk, (S[keep] ** 2 / (S ** 2).sum())


def blink_events(veog: np.ndarray, fs: float) -> np.ndarray:
    f = signal.sosfiltfilt(signal.butter(3, [1, 10], btype="bandpass", fs=fs, output="sos"), veog)
    f = f if np.quantile(f, .999) > abs(np.quantile(f, .001)) else -f
    pk, _ = signal.find_peaks(f, distance=int(.5 * fs), height=np.median(f) + 6 * 1.4826 * np.median(np.abs(f - np.median(f))))
    return pk


# ------------------------------------------------------------------ MEG features
def to_feat_clock(x: np.ndarray, fs: float, n_out: int) -> np.ndarray:
    """Average non-overlapping 0.25-s blocks of the last axis (power-like inputs)."""
    blk = fs / FS_FEAT
    edges = np.round(np.arange(n_out + 1) * blk).astype(int)
    edges[-1] = min(edges[-1], x.shape[-1])
    c = np.concatenate([np.zeros(x.shape[:-1] + (1,)), np.cumsum(x, -1)], -1)
    return (c[..., edges[1:]] - c[..., edges[:-1]]) / np.maximum(np.diff(edges), 1)


def band_analytic(X: np.ndarray, fs: float, lo: float, hi: float) -> np.ndarray:
    """Band-passed analytic signal; the Hilbert FFT is zero-padded to a fast length and truncated."""
    sos = signal.butter(4, [lo, min(hi, 0.45 * fs)], btype="bandpass", fs=fs, output="sos")
    n = X.shape[-1]
    return signal.hilbert(signal.sosfiltfilt(sos, X, axis=-1), N=next_fast_len(n), axis=-1)[..., :n]


def band_logpower(X: np.ndarray, fs: float, n_out: int) -> np.ndarray:
    """log10 band power per channel on the 4 Hz clock: (n_band, n_ch, n_out)."""
    return np.stack([np.log10(to_feat_clock(np.abs(band_analytic(X, fs, lo, hi)) ** 2, fs, n_out) + 1e-40)
                     for lo, hi in BANDS.values()]).astype("float32")


def region_spectrogram(X: np.ndarray, fs: float, regions: np.ndarray, n_out: int, fmax: float = 100.0, *, n_regions=None):
    """1-s Hann STFT (0.25-s step) averaged over the sensors of each region: log10 power (n_reg, n_freq, n_out)."""
    nper = int(round(fs))
    f, t_stft, Z = signal.stft(X, fs=fs, window="hann", nperseg=nper, noverlap=nper - int(round(fs / FS_FEAT)), boundary=None, padded=False)
    keep = (f >= 1) & (f <= fmax)
    P = np.abs(Z[:, keep]) ** 2
    clock = np.arange(n_out) / FS_FEAT
    if n_regions is None:
        n_regions = regions.max() + 1
    out = np.full((n_regions, keep.sum(), n_out), np.nan, dtype="float32")
    for r in np.unique(regions):
        spectra = np.log10(P[regions == r].mean(0) + 1e-40)
        for j, spectrum in enumerate(spectra):
            out[r, j] = np.interp(clock, t_stft, spectrum)
    return f[keep], out


def aperiodic_exponent(freqs: np.ndarray, logp: np.ndarray, fit=(2.0, 40.0)) -> np.ndarray:
    """Fixed-mode (no knee) aperiodic exponent with a two-pass robust fit in the spirit of FOOOF/specparam: fit a
    line to log10 power vs log10 frequency, keep the frequencies whose residual is at or below its 25th percentile
    (i.e. away from oscillatory peaks), refit. logp: (..., n_freq) log10 power. Returns the exponent (slope x -1)."""
    m = (freqs >= fit[0]) & (freqs <= fit[1])
    lf = np.log10(freqs[m])
    Y = logp[..., m].reshape(-1, m.sum())
    A = np.column_stack([np.ones_like(lf), lf])
    b1 = np.linalg.lstsq(A, Y.T, rcond=None)[0]
    resid = Y - (A @ b1).T
    thr = np.percentile(resid, 25, axis=1, keepdims=True)
    W = (resid <= thr).astype(float)
    # weighted least-squares slope for every spectrum at once
    sw, sx, sy = W.sum(1), W @ lf, (W * Y).sum(1)
    sxx, sxy = W @ lf ** 2, (W * Y * lf).sum(1)
    slope = (sw * sxy - sx * sy) / (sw * sxx - sx ** 2)
    return (-slope).reshape(logp.shape[:-1])


def region_virtual_channels(X: np.ndarray, regions: np.ndarray, *, n_regions=None) -> np.ndarray:
    """First principal component of each region's sensors (spatial filter fixed per run)."""
    if n_regions is None:
        n_regions = regions.max() + 1
    out = np.full((n_regions, X.shape[1]), np.nan)
    for r in np.unique(regions):
        Xr = X[regions == r]
        U, _, _ = np.linalg.svd(Xr - Xr.mean(1, keepdims=True), full_matrices=False)
        out[r] = U[:, 0] @ Xr
    return out


def envelope_connectivity(V: np.ndarray, fs: float, n_out: int, win_s: float = 20.0, step_s: float = 5.0, mask=None):
    """Plain and orthogonalised (Hipp et al., 2012) log-envelope correlations between region virtual channels.

    Returns per band: region envelopes (n_reg, n_out), whole-run edges (plain, orth) and windowed edges
    (n_win, n_edges) for both. Orthogonalised edges are symmetrised (mean of both directions)."""
    n = V.shape[0]
    iu = np.triu_indices(n, 1)
    w, s = int(win_s * FS_FEAT), int(step_s * FS_FEAT)
    starts = np.arange(0, n_out - w + 1, s)
    ok = np.ones(n_out, bool) if mask is None else ~mask
    win_ok = np.array([ok[st:st + w].all() for st in starts])        # windows touching a bad block are dropped

    def zs(x, axis=-1):
        return (x - x.mean(axis, keepdims=True)) / (x.std(axis, keepdims=True) + 1e-30)

    res = {}
    for name, (lo, hi) in BANDS.items():
        Z = band_analytic(V, fs, lo, hi)
        env = np.log10(to_feat_clock(np.abs(Z) ** 2, fs, n_out) + 1e-40)
        unit = np.divide(Z, np.abs(Z) + 1e-30, out=np.full_like(Z, np.nan), where=np.isfinite(Z))
        orth = np.zeros((n, n, n_out))
        for a in range(n):
            # component of every region's signal orthogonal to region a, then its log power envelope
            orth[a] = np.log10(to_feat_clock(np.abs(np.imag(Z * np.conj(unit[a])[None, :])) ** 2, fs, n_out) + 1e-40)
        # whole run (good samples only): r(env_a, orth_ab), symmetrised over the two directions
        Eg, Og = zs(env[:, ok]), zs(orth[:, :, ok])
        R = np.einsum("at,abt->ab", Eg, Og) / ok.sum()
        plain = np.atleast_2d(np.corrcoef(env[:, ok]))[iu]
        orthc = ((R + R.T) / 2)[iu]
        # sliding windows
        Ew = np.stack([env[:, st:st + w] for st in starts])                # (n_win, n, w)
        Ow = np.stack([orth[:, :, st:st + w] for st in starts])            # (n_win, n, n, w)
        Rw = np.einsum("kat,kabt->kab", zs(Ew), zs(Ow)) / w
        Cw = np.einsum("kat,kbt->kab", zs(Ew), zs(Ew)) / w
        win_orth = ((Rw + Rw.transpose(0, 2, 1)) / 2)[:, iu[0], iu[1]]
        win_plain = Cw[:, iu[0], iu[1]]
        win_orth[~win_ok], win_plain[~win_ok] = np.nan, np.nan
        res[name] = dict(env=env.astype("float32"), plain=plain.astype("float32"), orth=orthc.astype("float32"),
                         win_plain=win_plain.astype("float32"), win_orth=win_orth.astype("float32"))
    return res, (starts + w / 2) / FS_FEAT


def resp_locked_field(X_low: np.ndarray, fs: float, phase4: np.ndarray, valid4: np.ndarray) -> np.ndarray:
    """Breath-locked slow field (head/body movement proxy): per-sensor cos/sin regression of the 0.08-1 Hz field
    on breath phase, in the input units. Returns (n_ch, 2)."""
    n_out = len(phase4)
    xl = to_feat_clock(X_low, fs, n_out)
    valid = valid4 & np.isfinite(phase4)
    phase = phase4[valid]
    design = np.column_stack((np.ones(len(phase)), np.cos(phase), np.sin(phase)))
    coef, _, rank, _ = np.linalg.lstsq(design, xl[:, valid].T, rcond=None)
    if rank < 3:
        return np.full((len(X_low), 2), np.nan, dtype="float32")
    return coef[1:].T.astype("float32")


def sensor_regions(pos: np.ndarray, n_regions: int = 20, seed: int = 1168) -> np.ndarray:
    """k-means on sensor positions (device frame; identical across subjects for a fixed helmet)."""
    rng = np.random.default_rng(seed)
    C = pos[rng.choice(len(pos), n_regions, replace=False)]
    for _ in range(200):
        lab = np.argmin(((pos[:, None] - C[None]) ** 2).sum(-1), 1)
        C_new = np.array([pos[lab == k].mean(0) if (lab == k).any() else C[k] for k in range(n_regions)])
        if np.allclose(C_new, C):
            break
        C = C_new
    return lab


# ------------------------------------------------------------------ one run, end to end
def extract_run(meg: np.ndarray, fs: float, regions: np.ndarray, ecg: np.ndarray, fs_ecg: float,
                ref: np.ndarray | None = None, veog: np.ndarray | None = None, fs_eog: float | None = None,
                bad_channels: np.ndarray | None = None) -> dict:
    """Complete SL-1168 feature set for one continuous run.

    meg: (n_ch, n_t) magnetometer-like data in the analysis units (fT), sampled at fs (>= 200 Hz).
    regions: (n_ch,) integer region label per channel. ecg at fs_ecg, aligned so sample 0 = meg sample 0.
    """
    n_out = int(meg.shape[1] / fs * FS_FEAT)
    resp = respiration_from_ecg(ecg, fs_ecg, n_out)
    good_ch = np.ones(meg.shape[0], bool) if bad_channels is None else ~bad_channels
    if not good_ch.any():
        raise ValueError("MEG extraction requires at least one good channel.")
    X = meg.astype("float64")
    if ref is not None:
        X = regress_out(X, ref)
    low = signal.sosfiltfilt(signal.butter(2, [0.08, 1.0], btype="bandpass", fs=fs, output="sos"), X, axis=1)
    X = signal.sosfiltfilt(signal.butter(4, 1.0, btype="highpass", fs=fs, output="sos"), X, axis=1)
    for f0 in (60, 120):
        if f0 < fs / 2:
            bn, an = signal.iirnotch(f0, 30, fs)
            X = signal.filtfilt(bn, an, X, axis=1)
    # Cardiac and ocular SSP from the event-locked averages on good channels.
    rpk = (resp["r_peak_samples"] / fs_ecg * fs).astype(int)
    P_ecg, U_ecg, var_ecg = event_projector(X[good_ch], fs, rpk, -0.2, 0.4, 2)
    Xg = X[good_ch]
    ecg_comp = U_ecg.T @ Xg
    Xc = P_ecg @ Xg
    U_eog = np.zeros((good_ch.sum(), 0))
    if veog is not None:
        blinks = (blink_events(veog, fs_eog) / fs_eog * fs).astype(int)
        if len(blinks) >= 10:
            P_eog, U_eog, _ = event_projector(Xc, fs, blinks, -0.3, 0.5, 1)
            Xc = P_eog @ Xc
    bad_t = bad_samples(Xc, fs)                     # after cleaning, so heartbeats and blinks are not 'bad'
    bad4 = to_feat_clock(bad_t[None].astype(float), fs, n_out)[0] > 0
    reg_g = regions[good_ch]
    out = dict(resp=resp, bad4=bad4, n_out=n_out, good_ch=good_ch, ssp_ecg_topo=U_ecg.astype("float32"),
               ssp_ecg_var=var_ecg, ssp_eog_topo=U_eog.astype("float32"))
    full = lambda A: _expand(A, good_ch)
    out["bandpow"] = full(band_logpower(Xc, fs, n_out))                      # cleaned (ref + ECG/EOG SSP)
    out["bandpow_nossp"] = full(band_logpower(Xg, fs, n_out))                # reference-regressed only
    out["bandpow_ecgcomp"] = band_logpower(ecg_comp, fs, n_out)              # the removed cardiac components
    if ref is not None:
        Rh = signal.sosfiltfilt(signal.butter(4, 1.0, btype="highpass", fs=fs, output="sos"), ref, axis=1)
        out["bandpow_ref"] = band_logpower(Rh, fs, n_out)
    out["spec_freqs"], out["region_spec"] = region_spectrogram(Xc, fs, reg_g, n_out, n_regions=regions.max() + 1)
    V = region_virtual_channels(Xc, reg_g, n_regions=regions.max() + 1)
    out["conn"], out["conn_win_t"] = envelope_connectivity(V, fs, n_out, mask=bad4)
    out["resp_field"] = full(resp_locked_field(low[good_ch], fs, resp["phase"], resp["valid"] & ~bad4))
    out["low_field_rms"] = to_feat_clock(np.sqrt((low[good_ch] ** 2).mean(0))[None], fs, n_out)[0].astype("float32")
    return out


def _expand(A: np.ndarray, good: np.ndarray) -> np.ndarray:
    """Insert NaN rows for bad channels along the channel axis (axis -2 for (band, ch, t), axis 0 for (ch, k))."""
    if A.ndim == 3:
        out = np.full((A.shape[0], len(good), A.shape[2]), np.nan, A.dtype)
        out[:, good] = A
    else:
        out = np.full((len(good),) + A.shape[1:], np.nan, A.dtype)
        out[good] = A
    return out


def meg_resp_qc(resp_dict: dict) -> dict:
    """Summarise ECG respiratory QC using the original beat and rate-agreement gates.

    A usable phase with >=90% good beats and rates within 1.5 breaths/min
    passes when observed-time coverage is >=90% and polarity is resolved. Coverage
    <75% fails. Polarity confidence is the smaller of the two morphology channels'
    correlation margins over the strongest opposite sign in the allowed lag window.
    Margins <0.2 flag ambiguous polarity. Weak respiratory modulation fails even
    with apparent cross-feature agreement; sustained rate shifts of at least 6
    breaths/min and a 1.5-fold rate ratio warn. Modulation
    RMS and noise/sampling floors are in percent of median morphology or RR ms.
    """
    if resp_dict.get("source") in {"chpi", "cwl"}:
        return resp_dict["qc"].copy()
    rate = 60 * float(resp_dict["f_resp"])
    morph = float(resp_dict["rate_morph_bpm"])
    rsa = float(resp_dict["rate_rsa_bpm"])
    diff = abs(morph - rsa)
    fraction = float(resp_dict["frac_good_beats"])
    phase = np.asarray(resp_dict["phase"])
    valid = np.asarray(resp_dict["valid"], dtype=bool)
    coverage = float(resp_dict.get("coverage_frac", np.nan))
    confidence = float(resp_dict.get("polarity_confidence", np.nan))
    ambiguous = bool(resp_dict.get("polarity_ambiguous", True))
    flags = []
    if not all(np.isfinite(v) and v > 0 for v in (rate, morph, rsa)):
        flags.append("invalid_rate")
    if not 0 < fraction <= 1:
        flags.append("invalid_good_beat_fraction")
    if not np.any(valid & np.isfinite(phase)):
        flags.append("no_valid_phase")
    if not resp_dict.get("has_respiratory_modulation", True):
        flags.append("weak_respiratory_modulation")
    failed = bool(flags) or coverage < 0.75
    if resp_dict.get("rate_nonstationary", False):
        flags.append("rate_nonstationary")
    if not np.isfinite(coverage):
        flags.append("unknown_coverage")
    elif coverage < 0.90:
        flags.append("low_coverage")
    if ambiguous:
        flags.append("polarity_ambiguous")
    if 0 < fraction < 0.90:
        flags.append("few_good_beats")
    if np.isfinite(diff) and diff > 1.5:
        flags.append("morph_rsa_disagreement")
    return {
        "status": "fail" if failed else "warn" if flags else "pass",
        "dominant_rate_bpm": rate,
        "morph_rsa_diff_bpm": diff,
        "frac_good_beats": fraction,
        "coverage_frac": coverage,
        "polarity_confidence": confidence,
        "polarity_ambiguous": ambiguous,
        "flags": flags,
        **{key: resp_dict[key] for key in ("modulation_quality", "rate_shift_bpm", "rate_shift_ratio", "rate_nonstationary")
           if key in resp_dict},
    }


def write_meg_physio_bids(output_dir, resp_dict: dict, prefix=None) -> tuple[Path, Path]:
    """Write a headerless 4 Hz BIDS derivative and sidecar. Return both paths."""
    columns = {
        "wave": {"Description": "Standardised ECG morphology respiration waveform", "Units": "arbitrary"},
        "phase": {
            "Description": "Phase 0 is the morphology waveform peak, signed to align approximately "
                           "with the RSA heart-rate peak near end-inspiration.",
            "Units": "rad",
        },
        "env": {"Description": "Hilbert amplitude of the respiration waveform", "Units": "arbitrary"},
        "valid": {"Description": "1 when respiratory modulation passes QC, ECG is observed and the waveform envelope exceeds 25% of its observed median, else 0"},
        "observed": {"Description": "1 for samples bracketed by observed ECG beats, else 0"},
        "rate_bpm": {"Description": "Cycle-based instantaneous breathing rate", "Units": "breaths/min"},
        "hr_bpm": {"Description": "Heart rate from interpolated beat intervals", "Units": "beats/min"},
    }
    source = resp_dict.get("source", "ecg")
    prefix = source if prefix is None else prefix
    if not prefix or Path(prefix).name != prefix:
        raise ValueError("prefix must be a filename prefix without directory components")
    if source == "chpi":
        columns.pop("hr_bpm")
        columns["wave"]["Description"] = "Standardised cHPI respiratory head motion"
        columns["phase"]["Description"] = ("Phase 0 is the motion waveform peak. " +
            ("Inhalation polarity is uncalibrated." if resp_dict["polarity_ambiguous"] else
             "Sign is oriented approximately to end-inspiration by simultaneous ECG."))
        columns["valid"]["Description"] = "Quiet observed data with sufficient envelope after filter margins"
        ctf = resp_dict["qc"].get("hardware") == "ctf_hlc"
        frame = "run-median head frame from CTF HLC fiducials" if ctf else "initial accepted head pose"
        columns.update(pitch_deg={"Description": f"Head pitch relative to the {frame}", "Units": "deg"},
                       ap_mm={"Description": f"Head AP translation relative to the {frame}", "Units": "mm"},
                       observed={"Description": "Sample bracketed by active, accepted poses"},
                       motion_spike_mask={"Description": "Gross head movement including padding"})
    elif source == "cwl":
        columns.pop("hr_bpm")
        columns["wave"]["Description"] = "Standardised Faraday-integrated carbon-wire loop respiratory displacement"
        columns["phase"]["Description"] = ("Phase 0 is the integrated loop displacement peak. " +
            ("Loop polarity is uncalibrated." if resp_dict["polarity_ambiguous"] else
             f"Sign is oriented approximately by simultaneous {resp_dict.get('ref_kind') or 'reference'}."))
        columns["valid"]["Description"] = "Observed scan-window data without motion spikes and with sufficient envelope"
        columns["observed"]["Description"] = "Sample inside the active scan window"
        columns.update(cwl_velocity={"Description": "Fused bandpass-filtered CWL induced-EMF velocity (~dPhi/dt)", "Units": "a.u."},
                       motion_spike_mask={"Description": "Gross motion spike mask (|z| > 5)"})
    data = np.column_stack([resp_dict[key] for key in columns])
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    tsv = directory / f"{prefix}_desc-{source}_physio.tsv.gz"
    sidecar = directory / f"{prefix}_desc-{source}_physio.json"
    with gzip.open(tsv, "wt", encoding="utf-8") as out:
        for row in data:
            out.write("\t".join(f"{v:.9g}" if np.isfinite(v) else "n/a" for v in row) + "\n")
    metadata = {"SamplingFrequency": resp_dict.get("sampling_rate_hz", FS_FEAT), "StartTime": 0.0, "Columns": list(columns), **columns}
    metadata["Source"] = source
    if source == "chpi":
        metadata.update(Method=resp_dict["method"], HeadTracking=resp_dict["qc"].get("hardware", "head_pos"),
                        polarity_known=resp_dict["polarity_known"],
                        ecg_agreement_r=resp_dict["ecg_agreement_r"], ecg_polarity_sign=resp_dict["ecg_polarity_sign"])
        metadata["PolarityConvention"] = resp_dict["qc"]["polarity"]
        metadata["polarity_ambiguous"] = resp_dict["polarity_ambiguous"]
    elif source == "cwl":
        metadata.update(
            Integration="Faraday cumulative integration of bandpassed CWL velocity (~dPhi/dt) to displacement",
            SelectedChannels=resp_dict["qc"]["selected_channels"],
            ChannelSigns=resp_dict["qc"]["channel_signs"],
            ScanWindowS=resp_dict["qc"]["scan_window_s"],
            polarity_known=resp_dict["polarity_known"],
            polarity_ambiguous=resp_dict["polarity_ambiguous"],
            PolarityConvention=resp_dict["qc"]["polarity"],
            ref_kind=resp_dict.get("ref_kind"),
            ref_agreement_r=resp_dict.get("ref_agreement_r"),
            ref_plv=resp_dict.get("ref_plv"),
            ref_polarity_sign=resp_dict.get("ref_polarity_sign"),
        )
    elif resp_dict.get("polarity_ambiguous", False):
        metadata["polarity_ambiguous"] = True
        metadata["polarity_confidence"] = float(resp_dict["polarity_confidence"])
        metadata["phase"]["Description"] = (
            "Phase 0 is the morphology waveform peak. RSA polarity is ambiguous, "
            "so its alignment with end-inspiration is uncertain."
        )
    sidecar.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return tsv, sidecar


def _select_source(source, read_ecg, read_chpi, read_cwl=None):
    from .chpi import orient_to_ecg
    from .cwl import orient_cwl_to_ecg

    if source not in {"ecg", "auto", "both", "chpi", "cwl"}:
        raise ValueError(f"Unknown MEG source {source!r}.")
    if source == "cwl":
        if read_cwl is None:
            raise ValueError("CWL source is not available for this input.")
        return read_cwl()
    ecg = None
    reasons = {}
    try:
        ecg = read_ecg()
        ecg["source"] = "ecg"
    except ValueError as exc:
        if source in {"ecg", "both"}:
            raise
        reasons["ecg"] = str(exc)
    if ecg is not None:
        qc = meg_resp_qc(ecg)
        if source == "ecg" or (source == "auto" and qc["status"] != "fail" and not qc["polarity_ambiguous"]):
            return ecg
    if read_chpi is None:
        if source != "auto":
            raise ValueError("cHPI source is not available for this input.")
        if read_cwl is not None:
            try:
                cwl_resp = read_cwl()
            except ValueError as cwl_exc:
                reasons["cwl"] = str(cwl_exc)
            else:
                if ecg is not None:
                    orient_cwl_to_ecg(cwl_resp, ecg)
                if cwl_resp["qc"]["status"] != "fail" or ecg is None:
                    if ecg is not None:
                        reasons["ecg"] = "failed ECG QC or ambiguous polarity"
                    cwl_resp["source_diagnostics"] = reasons
                    return cwl_resp
                reasons["cwl"] = "failed CWL QC"
        if ecg is None:
            raise ValueError(
                f"No usable respiratory source: ECG: {reasons.get('ecg', 'unavailable')}; "
                f"CWL: {reasons.get('cwl', 'unavailable')}"
            )
        ecg["source_diagnostics"] = {k: v for k, v in reasons.items() if k != "ecg"}
        return ecg
    try:
        motion = read_chpi()
    except ValueError as exc:
        if source != "auto":
            raise
        reasons["chpi"] = str(exc)
        if read_cwl is not None:
            try:
                cwl_resp = read_cwl()
            except ValueError as cwl_exc:
                reasons["cwl"] = str(cwl_exc)
            else:
                if ecg is not None:
                    orient_cwl_to_ecg(cwl_resp, ecg)
                if cwl_resp["qc"]["status"] != "fail" or ecg is None:
                    if ecg is not None:
                        reasons["ecg"] = "failed ECG QC or ambiguous polarity"
                    cwl_resp["source_diagnostics"] = reasons
                    return cwl_resp
                reasons["cwl"] = "failed CWL QC"
        if ecg is None:
            raise ValueError(f"No usable MEG respiratory source: cHPI: {exc}; ECG: {reasons['ecg']}") from exc
        ecg["source_diagnostics"] = {k: v for k, v in reasons.items() if k != "ecg"}
        return ecg
    if ecg is not None:
        orient_to_ecg(motion, ecg)
        if source == "both":
            motion["ecg"] = ecg
        elif source == "auto":
            if motion["qc"]["status"] == "fail":
                ecg["source_diagnostics"] = {"chpi": "failed cHPI QC"}
                return ecg
            reasons["ecg"] = "failed ECG QC or ambiguous polarity"
    motion["source_diagnostics"] = reasons
    return motion


def _pose_archive(path, method, skip, duration=None):
    from .chpi import head_pos_to_motion, respiration_from_chpi
    from .ctf import respiration_from_hlc

    with np.load(path, allow_pickle=False) as data:
        if "hlc" in data:
            if "fs_hlc" not in data:
                raise ValueError("CTF HLC NPZ requires hlc (samples x 9, metres) and fs_hlc")
            return respiration_from_hlc(data["hlc"], float(data["fs_hlc"].item()), skip_start_s=skip, method=method)
        if "pos" in data:
            pos = data["pos"]
            pt, motion = head_pos_to_motion(pos[pos[:, 0] >= skip])
        elif {"t_pos", "motion_6"}.issubset(data.files):
            pt = data["t_pos"]
            keep = pt >= skip
            pt, motion = pt[keep], data["motion_6"][keep]
        else:
            raise ValueError("Head-position NPZ requires pos, both motion_6 and t_pos, or hlc and fs_hlc")
        if duration is None and "duration_s" in data:
            duration = float(data["duration_s"].item())
    return respiration_from_chpi(motion, pt, duration_s=duration, method=method)


def _cwl_archive(path, cwl_ch=None):
    from .cwl import respiration_from_cwl

    with np.load(path, allow_pickle=False) as data:
        if not {"cwl", "fs_cwl"}.issubset(data.files):
            raise ValueError("CWL NPZ requires cwl and fs_cwl")
        ch_names = [str(c) for c in data["ch_names"]] if "ch_names" in data else None
        scan_win = tuple(float(v) for v in data["scan_window_s"]) if "scan_window_s" in data else None
        return respiration_from_cwl(data["cwl"], float(data["fs_cwl"].item()),
                                    ch_names=ch_names, cwl_ch=cwl_ch, scan_window_s=scan_win)


def _load_ref_resp_csv(path: Path):
    import pandas as pd

    df = pd.read_csv(path, na_values=["n/a", "NA", ""])
    if "time_s" not in df.columns:
        raise ValueError(f"Reference respiration CSV {path} must contain a time_s column.")
    for col in ("respiration_z", "respiration", "wave", "pe_mm"):
        if col in df.columns:
            wave = df[col].to_numpy(dtype=float)
            break
    else:
        raise ValueError(f"Reference respiration CSV {path} lacks a waveform column (respiration_z/respiration/wave/pe_mm).")
    time_s = df["time_s"].to_numpy(dtype=float)
    valid = np.isfinite(wave) & np.isfinite(time_s)
    for mask_col in ("valid", "observed_mask"):
        if mask_col in df.columns:
            valid &= df[mask_col].astype(bool).to_numpy()
    dt = np.diff(time_s[np.isfinite(time_s)])
    ref_fs = float(1.0 / np.median(dt[dt > 0])) if np.any(dt > 0) else 4.0
    return time_s, wave, valid, ref_fs


def extract_from_raw(raw_path, ecg_ch=None, *, source="ecg", chpi_method="pitch_ap",
                     skip_start_s=0., chpi_pos=None, cwl_ch=None) -> dict:
    """Read ECG, head coils (Elekta cHPI / CTF HLC), or EEG-fMRI CWL loops from a raw recording.

    In auto mode, prefers a usable signed ECG, then cHPI/HLC, then carbon-wire loops.
    """
    from .chpi import _from_raw, _mne
    from .ctf import is_ctf, respiration_from_hlc
    from .cwl import respiration_from_cwl

    mne = _mne()
    fif = str(raw_path).lower().endswith((".fif", ".fif.gz"))
    options = {"allow_maxshield": True} if fif and source != "ecg" else {}
    with mne.io.read_raw(raw_path, preload=False, verbose="ERROR", **options) as raw:
        if ecg_ch is not None and ecg_ch not in raw.ch_names:
            raise ValueError(f"No channel named {ecg_ch!r} in this recording.")

        def read_ecg():
            name = ecg_ch
            if name is None:
                picks = mne.pick_types(raw.info, meg=False, ecg=True)
                if len(picks) == 1:
                    name = raw.ch_names[picks[0]]
                elif len(picks) == 0:
                    exact = [ch for ch in raw.ch_names if ch.strip().lower() == "ecg"]
                    if len(exact) == 1:
                        name = exact[0]
                    else:
                        raise ValueError("Found 0 usable ECG channels. Select one by name with --ecg-ch.")
                else:
                    raise ValueError(f"Found {len(picks)} usable ECG channels. Select one by name with --ecg-ch.")
            return respiration_from_ecg(raw.get_data(picks=[name])[0], raw.info["sfreq"])

        has_meg = chpi_pos is not None or is_ctf(raw, raw_path) or len(mne.pick_types(raw.info, meg=True)) > 0

        def read_chpi():
            if chpi_pos is not None:
                return _pose_archive(chpi_pos, chpi_method, skip_start_s, raw.n_times / raw.info["sfreq"])
            if is_ctf(raw, raw_path):
                return respiration_from_hlc(raw, skip_start_s=skip_start_s, method=chpi_method)
            return _from_raw(raw, skip_start_s, chpi_method)

        def read_cwl():
            return respiration_from_cwl(raw, cwl_ch=cwl_ch)

        return _select_source(source, read_ecg, read_chpi if (has_meg or source in {"chpi", "both"}) else None, read_cwl)


def cli_run(argv=None) -> int:
    """Export respiratory physiology from MEG head coils, EEG-fMRI CWL loops, or ECG."""
    parser = argparse.ArgumentParser(prog="neuroresp meg", description=__doc__.splitlines()[0])
    parser.add_argument("input", type=Path, nargs="?",
                        help="Raw recording (Elekta .fif, CTF .ds, EEGLAB .set, ...) or an ECG/pose/CWL NPZ archive")
    parser.add_argument("--out", required=True, type=Path, help="Output directory")
    parser.add_argument("--source", choices=("ecg", "chpi", "cwl", "auto", "both"), default="auto")
    parser.add_argument("--chpi-method", choices=("pitch_ap", "z_trans", "pc1"), default="pitch_ap")
    parser.add_argument("--skip-start", type=float, default=0., help="Ignore initial seconds of poses; retain recording clock")
    parser.add_argument("--chpi-pos", type=Path,
                        help="NPZ with recording-relative pos, motion_6 + t_pos, or CTF hlc + fs_hlc")
    parser.add_argument("--cwl-ch", nargs="+", help="Explicit carbon-wire loop channel name(s)")
    parser.add_argument("--ref-resp", type=Path, help="Reference respiration.csv (e.g. neuroresp extract) to orient CWL polarity")
    parser.add_argument("--prefix", help="Filename prefix, e.g. sub-01_task-rest")
    parser.add_argument("--ecg-ch", help="ECG channel name in a raw recording")
    parser.add_argument("--no-plot", action="store_true", help="Skip QC figures")
    args = parser.parse_args(argv)
    path = args.input or args.chpi_pos
    if path is None or not np.isfinite(args.skip_start) or args.skip_start < 0:
        parser.error("Supply a recording or --chpi-pos, and a finite nonnegative --skip-start")
    from .io import check_output_collisions
    planned_meg = [args.out / n for n in ("respiration.csv", "breaths.tsv", "summary.json", "qc.png", "chpi_qc.png", "overlay_qc.png")]
    if args.source in ("both", "auto"):
        planned_meg.extend(args.out / "ecg" / n for n in ("respiration.csv", "breaths.tsv", "summary.json", "qc.png"))
    try:
        check_output_collisions((args.input, args.chpi_pos, args.ref_resp), planned_meg)
    except ValueError as exc:
        parser.error(str(exc))
    try:
        if path.suffix.lower() == ".npz":
            def read_ecg():
                with np.load(path, allow_pickle=False) as data:
                    if not {"ecg", "fs_ecg"}.issubset(data.files):
                        raise ValueError("ECG NPZ requires ecg and fs_ecg")
                    return respiration_from_ecg(data["ecg"], float(data["fs_ecg"].item()))
            resp = _select_source(
                args.source,
                read_ecg,
                lambda: _pose_archive(args.chpi_pos or path, args.chpi_method, args.skip_start),
                lambda: _cwl_archive(path, cwl_ch=args.cwl_ch),
            )
        else:
            resp = extract_from_raw(path, ecg_ch=args.ecg_ch, source=args.source, chpi_method=args.chpi_method,
                                    skip_start_s=args.skip_start, chpi_pos=args.chpi_pos, cwl_ch=args.cwl_ch)
        if args.ref_resp is not None and resp.get("source") == "cwl":
            from .cwl import orient_cwl_to_reference

            ref_t, ref_wave, ref_valid, ref_fs = _load_ref_resp_csv(args.ref_resp)
            orient_cwl_to_reference(resp, ref_wave, ref_valid, ref_fs=ref_fs, ref_kind="fmri", ref_time_s=ref_t)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))

    both = "ecg" in resp
    outputs = _write_meg_outputs(args.out, resp, args.prefix, args.no_plot, paired=both)
    if both:
        ecg = resp["ecg"]
        _write_meg_outputs(args.out / "ecg", ecg, args.prefix, args.no_plot)
        if not args.no_plot:
            from .report import save_comparison_figure
            overlay = args.out / "overlay_qc.png"
            try:
                save_comparison_figure(resp["time_s"], resp["wave"], np.arange(len(ecg["wave"])) / FS_FEAT,
                                       np.where(ecg["valid"], ecg["wave"], np.nan), overlay,
                                       primary_label="cHPI", reference_label="ECG", max_lag_s=.5,
                                       align_polarity=False, title="cHPI and ECG respiratory waveforms")
            except ValueError as exc:
                if "overlap" not in str(exc).lower():
                    raise
                overlay.unlink(missing_ok=True)
                qc = json.loads(outputs["qc"].read_text())
                qc["overlay_skipped_reason"] = str(exc)
                outputs["qc"].write_text(json.dumps(qc, indent=2, allow_nan=False) + "\n")
                print(f"Skipped overlay_qc.png: {exc}")
    return 0


def _write_meg_outputs(out, resp, prefix, no_plot, *, paired=False):
    import pandas as pd

    from .breaths import detect_turning_points, segment_breaths, summarize_respiration

    source = resp.get("source", "ecg")
    tsv, sidecar = write_meg_physio_bids(out, resp, prefix=prefix)
    wave = resp["wave"]
    fs = resp.get("sampling_rate_hz", FS_FEAT)
    time = np.arange(len(wave)) / fs
    polarity = "ambiguous" if resp["polarity_ambiguous"] else "approximate"
    if source in {"chpi", "cwl"} and resp["polarity_ambiguous"]:
        polarity = "false"
    observed = np.asarray(resp["observed"], dtype=bool)
    events = detect_turning_points(wave, time, fs, observed=resp["valid"])
    breaths = segment_breaths(wave, time, fs, source=source, observed=resp["valid"],
                              polarity_known=polarity, turning_points=events)
    table = pd.DataFrame({
        "time_s": time, "respiration_z": wave, "phase_rad": resp["phase"],
        "rate_bpm": resp["rate_bpm"], "valid": resp["valid"], "observed_mask": observed,
    })
    if source == "chpi":
        for col in ("pitch_deg", "ap_mm", "motion_spike_mask"):
            table[col] = resp[col]
    elif source == "cwl":
        for col in ("cwl_velocity", "motion_spike_mask"):
            table[col] = resp[col]
    for name, ix in zip(("peak", "trough"), events):
        table[name] = False
        table.loc[ix, name] = True
    table.to_csv(out / "respiration.csv", index=False, na_rep="n/a")
    summary = summarize_respiration(breaths, fs=fs, time_s=time,
                                    observed_mask=observed, polarity_known=polarity)
    summary["source"] = source
    summary["units"] = "a.u."
    summary["neuroresp_version"] = __version__
    breaths.to_csv(out / "breaths.tsv", sep="\t", index=False, na_rep="n/a")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    qc = meg_resp_qc(resp)
    if resp.get("source_diagnostics"):
        qc["source_diagnostics"] = resp["source_diagnostics"]
    # ECG QC can contain missing numeric diagnostics on short or incomplete recordings.
    qc_json = {k: None if isinstance(v, float) and not np.isfinite(v) else v for k, v in qc.items()}
    if source == "chpi":
        name = f"{prefix or source}_chpi_qc.json"
    elif source == "cwl":
        name = f"{prefix}_cwl_qc.json" if prefix else "cwl_qc.json"
    else:
        name = f"{prefix or source}_qc.json"
    qc_path = out / name
    qc_path.write_text(json.dumps(qc_json, indent=2, allow_nan=False) + "\n")
    if not no_plot:
        if source == "chpi":
            from .report import save_chpi_qc_figure
            save_chpi_qc_figure(resp, qc, summary, out / ("chpi_qc.png" if paired else "qc.png"))
        elif source == "cwl":
            from .report import save_cwl_qc_figure
            save_cwl_qc_figure(resp, qc, summary, out / "qc.png")
        else:
            from .report import save_meg_qc_figure
            save_meg_qc_figure(resp, qc, summary, out / "qc.png")
    for unavailable, reason in resp.get("source_diagnostics", {}).items():
        print(f"{unavailable} unavailable: {reason}")
    rate = qc["dominant_rate_bpm"]
    rate_text = "unavailable" if rate is None else f"{rate:.2f} breaths/min"
    print(f"{source} QC {qc['status']}, dominant breathing rate {rate_text}"
          + (f" ({', '.join(qc['flags'])})" if qc["flags"] else ""))
    return dict(physio=tsv, sidecar=sidecar, breaths=out / "breaths.tsv", summary=out / "summary.json", qc=qc_path)
