"""Respiration from EEG-fMRI carbon-wire loop (CWL) motion sensors.

Carbon-wire loops fixed to an EEG cap move through B0 with breathing-related
head and chest motion. By Faraday's law, each loop records an induced voltage
proportional to flux velocity (~dPhi/dt), ~90 degrees ahead of displacement.
Bandpassing, integrating back to displacement, and fusing correlated loops after
sign alignment recovers breathing rate and phase without touching scalp EEG.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy import signal

from .chpi import _cycles, _observed_runs, orient_to_ecg

_CWL_PATTERN = re.compile(r"^(?:cwl|cw)(?:[_\-\s]?[1-9]\d*|_[a-z0-9]+)(?:[-_][a-z0-9]+)?$", re.IGNORECASE)
_DEFAULT_TR_MARKERS = ("T  1", "Response/R128", "R128", "Scanner", "MR")


class CwlError(ValueError):
    """Raised when carbon-wire loop data cannot yield a respiratory trace."""


def find_cwl_channels(ch_names: Sequence[str]) -> list[str]:
    """Return channel names matching carbon-wire loops without grabbing scalp EEG."""
    return [name for name in ch_names if _CWL_PATTERN.match(str(name).strip())]


def _detect_scan_bounds(raw, *, marker_pattern: str = "T  1", trim_edge_s: float = 4.0) -> tuple[float, float, float] | None:
    """Return (first_TR_s, window_start_s, window_end_s) when >=40 s remain, else None."""
    annotations = getattr(raw, "annotations", None)
    if annotations is None or len(annotations) == 0:
        return None
    if trim_edge_s < 0 or not np.isfinite(trim_edge_s):
        raise ValueError("trim_edge_s must be finite and nonnegative")

    descs = np.asarray([str(d) for d in annotations.description], dtype=object)
    onsets = np.asarray(annotations.onset, dtype=float)
    candidates = _DEFAULT_TR_MARKERS if marker_pattern == "T  1" else (marker_pattern,)
    matched = np.array([], dtype=float)
    for cand in candidates:
        needle = cand.strip().lower()
        hits = np.array([d.strip().lower() == needle for d in descs], dtype=bool)
        if not hits.any() and cand != "T  1":
            hits = np.array([needle in d.lower() for d in descs], dtype=bool)
        if hits.sum() >= 2:
            matched = np.sort(onsets[hits])
            break
    if matched.size < 2:
        return None

    duration_s = float(raw.n_times) / float(raw.info["sfreq"])
    first_time = float(getattr(raw, "first_time", 0.0) or 0.0)
    if getattr(annotations, "orig_time", None) is not None and first_time > 0 and matched[0] >= first_time:
        matched = matched - first_time
    matched = matched[(matched >= 0.0) & (matched <= duration_s)]
    if matched.size < 2:
        return None
    first_tr_s = float(matched[0])
    start_s, end_s = float(first_tr_s + trim_edge_s), float(matched[-1] - trim_edge_s)
    return (first_tr_s, max(0.0, start_s), min(duration_s, end_s)) if end_s - start_s >= 40.0 else None


def detect_scan_window(raw, *, marker_pattern: str = "T  1", trim_edge_s: float = 4.0) -> tuple[float, float] | None:
    """Return (first_TR + trim_edge_s, last_TR - trim_edge_s) when >=40 s remain, else None."""
    bounds = _detect_scan_bounds(raw, marker_pattern=marker_pattern, trim_edge_s=trim_edge_s)
    return None if bounds is None else (bounds[1], bounds[2])


def _robust_sd(x: np.ndarray) -> float:
    finite = x[np.isfinite(x)]
    if finite.size == 0:
        return 0.0
    mad = 1.4826 * float(np.median(np.abs(finite - float(np.median(finite)))))
    if mad > 1e-12:
        return mad
    sd = float(np.std(finite))
    return sd if sd > 1e-12 else 0.0


def _loop_spectrum(x: np.ndarray, fs: float, band_hz: tuple[float, float]):
    """Robust 1/f-whitened respiratory SNR (dB) and peak rate (bpm)."""
    if len(x) < max(16, int(16 * fs)) or _robust_sd(x) == 0.0:
        return None, 0.0, np.array([]), np.array([])
    nfft = max(256, round(256 * fs))
    f, p = signal.welch(x, fs=fs, nperseg=min(round(64 * fs), len(x)), nfft=nfft, detrend="linear")
    bg = (f >= 0.055) & (f <= min(0.90, 0.48 * fs))
    if bg.sum() < 8:
        return None, 0.0, np.array([]), np.array([])
    logf, logp = np.log(f[bg]), np.log(p[bg] + 1e-30)
    slope, intercept = np.polyfit(logf, logp, 1)
    keep = (logp - (slope * logf + intercept)) <= np.quantile(logp - (slope * logf + intercept), 0.70)
    if keep.sum() >= 6:
        slope = float(np.clip(np.polyfit(logf[keep], logp[keep], 1)[0], -2.5, 0.0))
        intercept = float(np.median(logp[keep] - slope * logf[keep]))
    whitened = np.exp(np.log(p + 1e-30) - (intercept + slope * np.log(np.maximum(f, 1e-3))))
    lo, hi = (max(0.10, band_hz[0]), min(0.50, band_hz[1]))
    if lo >= hi:
        lo, hi = band_hz
    inside = (f >= lo) & (f <= hi)
    if not inside.any():
        return None, 0.0, np.array([]), np.array([])
    snr_db = float(10.0 * np.log10(max(float(whitened[inside].max()) / max(float(np.median(whitened[bg])), 1e-30), 1e-6)))
    return float(60.0 * f[inside][int(np.argmax(whitened[inside]))]), snr_db, f[inside], whitened[inside]


def _resample_span(data: np.ndarray, fs_in: float, fs_out: float, t_span: np.ndarray, t0: float) -> np.ndarray:
    """Anti-aliased resampling of (n_ch, n_samples) onto the regular output clock."""
    if fs_in <= fs_out * (1.0 + 1e-9):
        t_in = t0 + np.arange(data.shape[1]) / fs_in
        return np.vstack([np.interp(t_span, t_in, row) for row in data])
    ratio = Fraction(fs_out / fs_in).limit_denominator(1000)
    sampled = signal.resample_poly(data, ratio.numerator, ratio.denominator, axis=1,
                                   window=("kaiser", 8.0), padtype="line")
    t_res = t0 + np.arange(sampled.shape[1]) / (fs_in * float(ratio))
    return np.vstack([np.interp(t_span, t_res, row) for row in sampled])


def _extract_input(cwl, fs, ch_names, cwl_ch):
    if fs is None and hasattr(cwl, "info"):
        all_names = list(cwl.ch_names)
        if cwl_ch is None:
            picked = find_cwl_channels(all_names)
            if not picked:
                raise CwlError("No carbon-wire loop (CWL) channels found in this recording.")
        else:
            picked = [cwl_ch] if isinstance(cwl_ch, str) else list(cwl_ch)
            missing = [name for name in picked if name not in all_names]
            if missing:
                raise CwlError(f"CWL channel(s) not found in recording: {', '.join(missing)}")
        return np.asarray(cwl.get_data(picks=picked), dtype=float), float(cwl.info["sfreq"]), picked

    if fs is None or not (np.isfinite(fs) and fs > 0):
        raise ValueError("Supply a positive finite sampling rate fs when passing a NumPy array.")
    arr = np.asarray(cwl, dtype=float)
    arr = arr[None, :] if arr.ndim == 1 else arr
    if arr.ndim != 2:
        raise ValueError("Expected a 1D (samples,) or 2D (channels, samples) CWL array.")
    names = list(ch_names) if ch_names is not None else [f"CWL{i + 1}" for i in range(arr.shape[0])]
    if len(names) != arr.shape[0]:
        raise ValueError("Length of ch_names must match the number of rows in cwl.")
    if cwl_ch is not None:
        req = [cwl_ch] if isinstance(cwl_ch, str) else list(cwl_ch)
        missing = [name for name in req if name not in names]
        if missing:
            raise CwlError(f"CWL channel(s) not found: {', '.join(missing)}")
        arr, names = arr[[names.index(name) for name in req]], req
    elif ch_names is not None:
        detected = find_cwl_channels(names)
        if not detected:
            raise CwlError("No carbon-wire loop (CWL) channels found in ch_names.")
        arr, names = arr[[names.index(name) for name in detected]], detected
    return arr, float(fs), names


def respiration_from_cwl(
    cwl,
    fs: float | None = None,
    *,
    ch_names: Sequence[str] | None = None,
    cwl_ch: str | Sequence[str] | None = None,
    scan_window_s: tuple[float, float] | None = None,
    trim_edge_s: float = 4.0,
    fs_out: float = 4.0,
    band_hz: tuple[float, float] = (0.08, 0.55),
    min_loop_corr: float = 0.45,
    ref_wave: np.ndarray | None = None,
    ref_valid: np.ndarray | None = None,
    ref_fs: float | None = None,
    ref_kind: str = "fmri",
) -> dict:
    """Recover Faraday-integrated respiratory displacement and phase from CWL loops."""
    if not (np.isfinite(fs_out) and fs_out > 0):
        raise ValueError("fs_out must be positive and finite.")
    if not (len(band_hz) == 2 and 0.0 < band_hz[0] < band_hz[1] < fs_out / 2.0):
        raise ValueError("band_hz must satisfy 0 < low < high < fs_out / 2.")
    if not (0.0 < min_loop_corr <= 1.0):
        raise ValueError("min_loop_corr must lie in (0, 1].")

    data, fs_in, names = _extract_input(cwl, fs, ch_names, cwl_ch)
    duration_s = data.shape[1] / fs_in
    if duration_s < 40.0:
        raise CwlError(f"CWL extraction requires at least 40 s of data (got {duration_s:.1f} s).")

    scan_start_s: float | None = None
    if scan_window_s is None and fs is None and hasattr(cwl, "info"):
        bounds = _detect_scan_bounds(cwl, trim_edge_s=trim_edge_s)
        if bounds is not None:
            scan_start_s = bounds[0]
            if trim_edge_s > 0:
                scan_window_s = (bounds[1], bounds[2])
    if scan_window_s is not None:
        w0, w1 = max(0.0, float(scan_window_s[0])), min(duration_s, float(scan_window_s[1]))
        if w1 - w0 < 40.0:
            raise CwlError(f"Scan window is shorter than 40 s ({w1 - w0:.1f} s).")
        active_window = (w0, w1)
    else:
        w0, w1, active_window = 0.0, duration_s, None

    i0, i1 = max(0, int(np.floor(w0 * fs_in))), min(data.shape[1], int(np.ceil(w1 * fs_in)))
    span_data = data[:, i0:i1]
    if not np.isfinite(span_data).all():
        if float(np.isfinite(span_data).all(axis=0).mean()) < 0.5:
            raise CwlError("CWL channels contain too many non-finite samples inside the active window.")
        t_idx = np.arange(span_data.shape[1])
        span_data = np.vstack([np.interp(t_idx, t_idx[ok], row[ok]) for row in span_data for ok in (np.isfinite(row),)])

    n_out = int(np.floor(duration_s * fs_out))
    time_s = np.arange(n_out) / fs_out
    observed = (time_s >= w0) & (time_s <= w1)
    obs_idx = np.flatnonzero(observed)
    if obs_idx.size < int(30.0 * fs_out):
        raise CwlError("Insufficient output samples inside the active CWL window.")

    vel_res = _resample_span(span_data, fs_in, fs_out, time_s[obs_idx], i0 / fs_in)
    sos = signal.butter(4, band_hz, btype="bandpass", fs=fs_out, output="sos")
    padlen = min(vel_res.shape[1] - 1, 3 * (2 * len(sos) + 1))

    velocities, displacements = np.empty_like(vel_res), np.empty_like(vel_res)
    loop_snr: dict[str, float] = {}
    for k, ch in enumerate(names):
        v = signal.sosfiltfilt(sos, vel_res[k] - np.mean(vel_res[k]), padlen=padlen)
        x = signal.sosfiltfilt(sos, np.cumsum(v - np.mean(v)) / fs_out, padlen=padlen)
        velocities[k], displacements[k] = v, x
        _, loop_snr[ch], _, _ = _loop_spectrum(x, fs_out, band_hz)

    best_idx = int(np.argmax([loop_snr[ch] for ch in names]))
    primary_name, primary_disp = names[best_idx], displacements[best_idx]
    primary_sd = _robust_sd(primary_disp)
    if primary_sd == 0.0:
        raise CwlError(f"Primary CWL channel {primary_name!r} has zero respiratory-band variance.")

    selected, signs = [primary_name], {primary_name: 1}
    aligned_disp = [primary_disp / primary_sd]
    aligned_vel = [velocities[best_idx] / (_robust_sd(velocities[best_idx]) or 1.0)]
    for k, ch in enumerate(names):
        sd_k = _robust_sd(displacements[k])
        if k == best_idx or sd_k == 0.0:
            continue
        r_val = float(np.corrcoef(primary_disp, displacements[k])[0, 1])
        if np.isfinite(r_val) and abs(r_val) >= min_loop_corr:
            sgn = 1 if r_val >= 0.0 else -1
            selected.append(ch)
            signs[ch] = sgn
            aligned_disp.append(sgn * displacements[k] / sd_k)
            aligned_vel.append(sgn * velocities[k] / (_robust_sd(velocities[k]) or 1.0))

    fused_disp = np.mean(aligned_disp, axis=0)
    fused_disp = (fused_disp - np.median(fused_disp)) / (_robust_sd(fused_disp) or 1.0)
    fused_vel = np.mean(aligned_vel, axis=0)
    fused_vel = (fused_vel - np.median(fused_vel)) / (_robust_sd(fused_vel) or 1.0)

    spike_span = np.abs(fused_disp) > 5.0
    motion_spike_mask = np.zeros(n_out, dtype=bool)
    motion_spike_mask[obs_idx] = spike_span

    wave_full, vel_full = np.full(n_out, np.nan), np.full(n_out, np.nan)
    analytic_full = np.full(n_out, np.nan + 1j * np.nan, dtype=complex)
    wave_full[obs_idx] = np.where(~spike_span, fused_disp, np.nan)
    vel_full[obs_idx] = np.where(~spike_span, fused_vel, np.nan)
    for run in _observed_runs(~spike_span):
        if run.stop - run.start >= int(8.0 * fs_out):
            seg = fused_disp[run]
            analytic_full[obs_idx[run]] = signal.hilbert(seg - np.mean(seg))

    env_full = np.abs(analytic_full)
    finite_env = env_full[np.isfinite(env_full)]
    env_thresh = 0.25 * float(np.median(finite_env)) if finite_env.size else np.inf
    valid = observed & ~motion_spike_mask & np.isfinite(env_full) & (env_full > env_thresh)

    dominant_bpm, rate_bpm = _cycles(analytic_full, valid, fs_out, band_hz)
    spec_bpm, snr_db, spec_freqs, spec_power = _loop_spectrum(np.where(~spike_span, fused_disp, 0.0), fs_out, band_hz)
    if dominant_bpm is None and spec_bpm is not None and snr_db >= 6.0:
        dominant_bpm = spec_bpm

    coverage_frac = float(valid[obs_idx].mean()) if obs_idx.size else 0.0
    spike_frac = float(spike_span.mean())
    flags = [
        name for cond, name in (
            (dominant_bpm is None, "no_valid_phase"),
            (snr_db < 6.0, "low_snr"),
            (len(selected) == 1 and len(names) > 1, "single_loop"),
            (coverage_frac < 0.75, "low_coverage"),
            (spike_frac > 0.10, "high_spike_frac"),
            ((w1 - w0) < 90.0, "short_duration"),
        ) if cond
    ]
    status = "fail" if dominant_bpm is None or coverage_frac < 0.25 or snr_db < 3.0 else "warn" if flags else "pass"
    qc = {
        "status": status, "flags": flags, "dominant_rate_bpm": dominant_bpm, "spectral_peak_bpm": spec_bpm,
        "snr_db": snr_db, "coverage_frac": coverage_frac, "spike_frac": spike_frac,
        "selected_channels": selected, "primary_channel": primary_name, "channel_signs": signs,
        "channel_snr_db": loop_snr, "scan_start_s": scan_start_s,
        "scan_window_s": list(active_window) if active_window else None,
        "polarity": "uncalibrated", "polarity_known": "false", "polarity_ambiguous": True,
        "ref_agreement_r": None, "ref_plv": None, "ref_polarity_sign": None, "ref_kind": None,
        "ref_offset_s": None, "ecg_agreement_r": None, "ecg_polarity_sign": None,
    }
    resp = {
        "source": "cwl", "sampling_rate_hz": float(fs_out), "time_s": time_s,
        "wave": np.where(valid, wave_full, np.nan), "cwl_velocity": np.where(valid, vel_full, np.nan),
        "phase": np.where(valid, np.angle(analytic_full), np.nan), "env": np.where(valid, env_full, np.nan),
        "valid": valid, "observed": observed, "motion_spike_mask": motion_spike_mask,
        "rate_bpm": rate_bpm, "f_resp": dominant_bpm / 60.0 if dominant_bpm is not None else np.nan,
        "band_hz": band_hz, "spec_freqs": spec_freqs, "spec_power": spec_power, "qc": qc, **qc,
    }
    if ref_wave is not None:
        orient_cwl_to_reference(resp, ref_wave, ref_valid, ref_fs=fs_out if ref_fs is None else ref_fs, ref_kind=ref_kind)
    elif ref_valid is not None:
        raise ValueError("ref_valid requires ref_wave")
    return resp


def orient_cwl_to_reference(
    resp: dict,
    ref_wave: np.ndarray,
    ref_valid: np.ndarray | None = None,
    *,
    ref_fs: float = 4.0,
    ref_kind: str = "fmri",
    min_r: float = 0.25,
    ref_time_s: np.ndarray | None = None,
    ref_offset_s: float | None = None,
) -> dict:
    """Orient CWL respiratory polarity against a simultaneous reference waveform.

    When ref_kind == "fmri" and ref_offset_s is None, a reference starting near
    t = 0 (fMRI volume 0) is automatically shifted by resp["scan_start_s"] (the
    first MRI trigger onset on the EEG clock) if detected. Pass ref_offset_s=0.0
    if ref_time_s is already on the EEG recording clock.
    """
    ref = np.asarray(ref_wave, dtype=float)
    if ref.ndim != 1 or ref.size < 2:
        raise ValueError("ref_wave must be a 1D array with at least two samples.")
    if not (np.isfinite(ref_fs) and ref_fs > 0):
        raise ValueError("ref_fs must be positive and finite.")
    good_ref = np.isfinite(ref)
    if ref_valid is not None:
        rv = np.asarray(ref_valid, dtype=bool)
        if rv.shape != ref.shape:
            raise ValueError("ref_valid and ref_wave must have the same length.")
        good_ref &= rv

    t_cwl, fs = np.asarray(resp["time_s"], dtype=float), float(resp["sampling_rate_hz"])
    if ref_time_s is not None:
        t_ref = np.asarray(ref_time_s, dtype=float)
        if t_ref.shape != ref.shape:
            raise ValueError("ref_time_s and ref_wave must have the same length.")
        good_ref &= np.isfinite(t_ref)
    else:
        t_ref = np.arange(ref.size) / float(ref_fs)

    applied_offset = 0.0
    if ref_offset_s is not None:
        if not np.isfinite(ref_offset_s):
            raise ValueError("ref_offset_s must be finite.")
        applied_offset = float(ref_offset_s)
    elif ref_kind == "fmri":
        scan_start = resp.get("scan_start_s")
        if scan_start is None and isinstance(resp.get("qc"), dict):
            scan_start = resp["qc"].get("scan_start_s")
        finite_t = t_ref[good_ref]
        if (
            scan_start is not None
            and np.isfinite(scan_start)
            and scan_start > 0
            and finite_t.size
            and float(finite_t[0]) < 0.5 * float(scan_start)
        ):
            applied_offset = float(scan_start)
    if applied_offset != 0.0:
        t_ref = t_ref + applied_offset

    ref_on_cwl, ref_ph_on_cwl = np.full(t_cwl.size, np.nan), np.full(t_cwl.size, np.nan)
    for run in _observed_runs(good_ref):
        if run.stop - run.start < 2:
            continue
        ts, ys = t_ref[run], ref[run]
        inside = (t_cwl >= ts[0]) & (t_cwl <= ts[-1])
        if inside.any():
            ref_on_cwl[inside] = np.interp(t_cwl[inside], ts, ys)
            if run.stop - run.start >= int(8.0 * ref_fs):
                ref_ph_on_cwl[inside] = np.interp(t_cwl[inside], ts, np.unwrap(np.angle(signal.hilbert(ys - np.mean(ys)))))

    joint = np.asarray(resp["valid"], dtype=bool) & np.isfinite(resp["wave"]) & np.isfinite(ref_on_cwl)
    min_samples = max(10, int(15.0 * fs))
    if int(joint.sum()) < min_samples:
        update = {"ref_kind": ref_kind, "ref_offset_s": applied_offset,
                  "ref_agreement_r": None, "ref_plv": None, "ref_polarity_sign": None,
                  "orientation_reason": "insufficient overlapping valid reference samples"}
        resp.update(update)
        resp["qc"].update(update)
        return resp

    left, right = resp["wave"][joint], ref_on_cwl[joint]
    r_val = 0.0 if np.std(left) == 0.0 or np.std(right) == 0.0 else float(np.corrcoef(left, right)[0, 1])
    ph_joint = joint & np.isfinite(resp["phase"]) & np.isfinite(ref_ph_on_cwl)
    plv = float(np.abs(np.mean(np.exp(1j * (resp["phase"][ph_joint] - ref_ph_on_cwl[ph_joint]))))) if ph_joint.sum() >= min_samples else float("nan")

    if abs(r_val) >= min_r:
        sign = 1 if r_val >= 0.0 else -1
        if sign < 0:
            resp["wave"] = resp["wave"] * -1.0
            resp["phase"] = np.angle(-np.exp(1j * resp["phase"]))
            _, resp["rate_bpm"] = _cycles(np.exp(1j * resp["phase"]), resp["valid"], fs, resp["band_hz"])
        update = {"polarity_known": "approximate", "polarity_ambiguous": False, "polarity": f"{ref_kind}-oriented (approximate)",
                  "ref_kind": ref_kind, "ref_offset_s": applied_offset, "ref_agreement_r": float(abs(r_val)),
                  "ref_plv": None if not np.isfinite(plv) else plv, "ref_polarity_sign": sign}
        resp["qc"].pop("orientation_reason", None)
        resp.pop("orientation_reason", None)
    else:
        update = {"ref_kind": ref_kind, "ref_offset_s": applied_offset, "ref_agreement_r": float(abs(r_val)),
                  "ref_plv": None if not np.isfinite(plv) else plv, "ref_polarity_sign": None,
                  "orientation_reason": f"weak reference correlation (|r| = {abs(r_val):.2f} < {min_r:.2f})"}
    resp.update(update)
    resp["qc"].update(update)
    return resp


def orient_cwl_to_ecg(resp: dict, ecg: dict) -> dict:
    """Orient CWL polarity using the same ECG quality and ambiguity gate as cHPI."""
    orient_to_ecg(resp, ecg)
    if not resp["polarity_ambiguous"]:
        update = {"ref_kind": "ecg", "ref_agreement_r": resp.get("ecg_agreement_r"),
                  "ref_polarity_sign": resp.get("ecg_polarity_sign")}
        resp.update(update)
        resp["qc"].update(update)
    return resp


def cwl_resp_qc(cwl_dict: dict) -> dict:
    """Return a copy of the CWL respiratory quality summary."""
    return cwl_dict["qc"].copy()


def write_cwl_physio_bids(output_dir, cwl_dict: dict, prefix: str = "cwl") -> dict:
    """Export the CWL tracker, breath table, BIDS physiology, summary and QC."""
    from .meg import _write_meg_outputs

    return _write_meg_outputs(Path(output_dir), cwl_dict, prefix, no_plot=True)
