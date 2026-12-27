"""Spectral and time-domain quality measures for MRI-derived respiration."""

from __future__ import annotations

import numpy as np
from scipy.signal import periodogram, welch

from .signal import _runs
from .types import ExtractionResult, RespSeries


def _spectrum(resp):
    # Use unfiltered PE: filtering first would inflate respiratory spectral SNR.
    x = np.asarray(resp.raw_pe_mm)
    fs = resp.sampling_rate_hz
    nfft = min(len(x), max(4, round(64 * fs)))
    spectra, weights = [], []
    for a, b in _runs(np.isfinite(x)):
        good = ~resp.motion_spike_mask[a:b]
        if good.sum() < 4:
            continue
        t = resp.time_s[a:b]
        clean = np.interp(t, t[good], x[a:b][good])
        f, psd = welch(clean, fs=fs, detrend="linear", nfft=nfft,
                       nperseg=min(b - a, nfft))
        spectra.append(psd)
        weights.append(b - a)
    if not spectra:
        return np.array([]), np.array([])
    return f, np.average(spectra, axis=0, weights=weights)


def _near_tr_harmonic_lock(resp, result, low, high):
    """Screen for a finite-run spectral line that stack-wise centring can absorb."""
    acq = result.acquisition
    if acq.n_shots <= 1:
        return False
    fs = resp.sampling_rate_hz
    raw = np.asarray(resp.raw_pe_mm)
    # Use the longest well-observed span and its full Fourier resolution,
    # not the short Welch windows used for descriptive respiratory SNR.
    a, b = max(_runs(np.isfinite(raw)), key=lambda run: run[1] - run[0], default=(0, 0))
    duration = (b - a) / fs
    if duration < 60 or b - a < 0.8 * len(raw):
        return False
    width = 2 / duration
    harmonics = np.arange(1, int(np.floor((high + width) * acq.tr_s)) + 1) / acq.tr_s
    if not len(harmonics):
        return False  # Fast-TR acquisitions have no harmonic in the respiratory band.
    good = ~resp.motion_spike_mask[a:b]
    if good.mean() < 0.95:
        return False
    t = resp.time_s[a:b]
    clean = np.interp(t, t[good], raw[a:b][good])
    if np.std(clean) <= 1e-12:
        return False  # Exact locking can be unidentifiable; flat signals fail other QC.
    f, psd = periodogram(clean, fs=fs, window="hann", detrend="linear")
    band = (f >= low) & (f <= high)
    power = psd[band].sum()
    if power <= 0:
        return False
    # Within two full-run Fourier bins of k/TR captures the narrow spectral
    # line and sidebands from stack median absorption. Require >=80% of the
    # respiratory-band power there: merely having a peak at a TR harmonic
    # in ordinary variable-rate breathing is not enough to trigger this warning.
    for harmonic in harmonics:
        near = band & (np.abs(f - harmonic) <= width + 1e-12)
        if psd[near].sum() / power >= 0.8:
            return True
    return False


def compute_qc(resp: RespSeries, result: ExtractionResult) -> dict:
    """Measure raw-PE band power and screen for weak or contaminated waveforms.

    SNR (dB) compares mean spectral density inside the respiratory band against
    mean density in the remaining positive-frequency bins. Power above volume
    Nyquist is expressed as a fraction of respiratory-band power. Screening
    cutoffs are descriptive heuristics and have no diagnostic interpretation.
    """
    tr = result.acquisition.tr_s
    vol_nyquist = 0.5 / tr
    low, high = resp.qc.get("band_hz", (0.10, 0.50))
    f, psd = _spectrum(resp)
    band = (f >= low) & (f <= high)
    background = (f > 0) & ~band
    power = psd[band].sum()
    snr = rate = above = None
    if power > 0:
        rate = float(60 * f[band][np.argmax(psd[band])])
        above = float(psd[band & (f > vol_nyquist)].sum() / power)
        if background.any():
            tiny = np.finfo(float).tiny
            snr = float(10 * (np.log10(max(psd[band].mean(), tiny))
                              - np.log10(max(psd[background].mean(), tiny))))
    quiet = float(np.mean(resp.stillness_mask))
    spikes = float(np.mean(resp.motion_spike_mask))
    flags = list(dict.fromkeys(note.strip() for note in result.acquisition.warnings if note.strip()))
    status = "warn" if flags else "pass"
    coverage = float(np.mean(np.isfinite(resp.raw_pe_mm)))
    if coverage < 0.90:
        status = "fail" if coverage < 0.75 else "warn"
        flags.append(f"PE time-series coverage is {coverage:.1%} of the acquisition.")
    if rate is None or len(resp.peaks_idx) < 2 or len(resp.troughs_idx) < 1:
        status = "fail"
        flags.append("Insufficient respiratory cycles to estimate breath timing.")
    if snr is not None and snr < 3:
        if status == "pass":
            status = "warn"
        flags.append("Respiratory spectral SNR is below 3 dB.")
    if snr is None:
        if status == "pass":
            status = "warn"
        flags.append("Spectral SNR could not be estimated.")
    if quiet >= 0.20:
        if status == "pass":
            status = "warn"
        flags.append("Low PE excursion occupies at least 20% of the recording.")
    if spikes >= 0.05:
        if status == "pass":
            status = "warn"
        flags.append("Motion spikes affect at least 5% of the recording.")
    if high < resp.qc.get("requested_band_hz", [low, high])[1]:
        if status == "pass":
            status = "warn"
        flags.append("Shot sampling limits the observable respiratory band.")
    near_lock = _near_tr_harmonic_lock(resp, result, low, high)
    if near_lock:
        if status == "pass":
            status = "warn"
        flags.append("near_tr_harmonic_lock: respiration lies near a volume-rate harmonic; "
                     "stack centring may distort respiratory amplitude and phase.")
    elif result.acquisition.n_shots > 1 and rate is not None and len(f) >= 2:
        # A broad peak can coincide with k/TR without meeting the narrow-line test.
        df = float(f[1] - f[0])
        f_peak = float(f[band][np.argmax(psd[band])])
        harmonics = np.arange(1, int(np.floor((high + df) * tr)) + 1) / tr
        if harmonics.size and np.any(np.abs(f_peak - harmonics) <= df + 1e-12):
            if status == "pass":
                status = "warn"
            flags.append("Dominant spectral peak coincides with a volume-rate harmonic (k/TR); "
                         "residual per-slice drift or slice-order structure may bias spectral rate and SNR.")
    return {
        "near_tr_harmonic_lock": near_lock,
        "spectral_snr_db": snr,
        "dominant_rate_bpm": rate,
        "volume_nyquist_hz": vol_nyquist,
        "fraction_power_above_volume_nyquist": above,
        "coverage_frac": coverage,
        "gap_frac": float(np.mean(~np.isfinite(resp.raw_pe_mm))),
        "stillness_fraction": quiet,
        "spike_fraction": spikes,
        "status": status,
        "flags": flags,
    }
