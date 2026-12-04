"""Breath timing from active Elekta/MEGIN cHPI coils on the 4 Hz MEG clock."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
from scipy import signal
from scipy.spatial.transform import Rotation

from .meg import _observed_runs


class ChpiError(ValueError):
    """The recording does not support respiratory tracking via cHPI."""


def _mne():
    try:
        import mne
    except ModuleNotFoundError as exc:
        if exc.name != "mne":
            raise
        raise ImportError("Reading a raw MEG recording requires pip install neuroresp[meg].") from exc
    return mne


def _carrier_gate(raw, start_s, min_db, diagnostics):
    mne = _mne()

    for entry in raw.info.get("proc_history", []):
        max_info = entry.get("max_info") or {}
        if any(max_info.get(k) for k in ("sss_info", "max_st", "sss_cal", "sss_ctc")):
            diagnostics["maxfilter_history"] = True
            raise ChpiError("Recorded Maxwell/SSS processing: cHPI requires pre-MaxFilter data.")
    fs = raw.info["sfreq"]
    duration = raw.n_times / fs
    if duration - start_s < 40:
        raise ChpiError("At least 40 s of raw cHPI data are required.")
    try:
        hz, status, bits = mne.chpi.get_chpi_info(raw.info, on_missing="ignore", verbose=False)
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise ChpiError(f"Unreadable cHPI frequency/status metadata: {exc}") from exc
    if len(hz) < 3:
        raise ChpiError("Fewer than three configured cHPI carriers.")
    if status is None or len(bits) != len(hz):
        raise ChpiError("No readable cHPI active-coil status channel.")
    if len(np.unique(bits)) != len(bits) or len(np.unique(hz)) != len(hz):
        raise ChpiError("Cannot identify distinct carrier frequencies and coil status bits.")
    bits = np.asarray(bits, dtype=int)
    flags = np.rint(raw.get_data(picks=[status])[0]).astype(np.int64)
    start_sample = int(np.ceil(start_s * fs))
    enabled = sum(((flags & int(bit)) != 0).astype(np.int8) for bit in bits) >= 3
    diagnostics["active_pct"] = float(100 * enabled[start_sample:].mean())
    if not enabled[start_sample:].any():
        raise ChpiError("Status bits never show three simultaneously active coils.")

    picks = mne.pick_types(raw.info, meg="grad")
    if not len(picks):
        raise ChpiError("No good MEG channels for the carrier SNR check.")
    ratios = []
    for start in np.linspace(start_sample, raw.n_times - round(4 * fs), 5, dtype=int):
        x = raw.get_data(picks=picks[::4], start=start, stop=start + round(4 * fs))
        f, power = signal.periodogram(x, fs, window="hann")
        power = power.mean(axis=0)
        probe = []
        for h in hz:
            d = abs(f - h)
            if 3 < h < fs / 2 - 3:
                noise = np.median(power[(d > 1) & (d < 3)])
                line = power[d < 0.4].max()
                probe.append(line / noise if line > 0 and noise > 0 else 0.0)
            else:
                probe.append(0.0)
        ratios.append(probe)
    snr = np.median(ratios, axis=0)
    db = [float(10 * np.log10(s)) if s > 0 else None for s in snr]
    diagnostics.update(carriers_hz=list(map(float, hz)), carrier_db=db, carrier_snr_db=db)
    strong = snr >= 10**(min_db / 10)
    if strong.sum() < 3:
        raise ChpiError(f"Only {strong.sum()} cHPI carriers meet {min_db:g} dB above local background.")
    active = sum(((flags & int(b)) != 0).astype(np.int8) for b in bits[strong]) >= 3
    if not active[start_sample:].any():
        raise ChpiError("Status bits never show three strong carriers active together.")
    active[:start_sample] = False
    diagnostics.update(active_fraction=float(active[start_sample:].mean()),
                       internal_active_shielding=bool(raw.info.get("maxshield", False)),
                       mne_version=mne.__version__)
    return active, diagnostics


def _cadence(times, duration, min_hz, max_gap, diagnostics):
    """Find the first sustained fit (up to 30 s startup), then check middle and end."""

    def probe(start):
        t = times[(times >= start) & (times < start + 20)]
        hz = len(t) / 20
        gap = float(np.percentile(np.diff(t), 95)) if len(t) >= 2 else np.inf
        ok = hz >= min_hz and gap <= max_gap and t[0] - start <= 0.4 and start + 20 - t[-1] <= 0.4
        return ok, {"start_s": float(start), "poses_per_s": hz, "p95_gap_s": gap}

    for start in range(int(min(30, duration - 20)) + 1):
        ok, first = probe(start)
        if ok:
            break
    probes = [first]
    first_ok = ok
    for at in (max(start, (duration - 20) / 2), duration - 20):
        _, result = probe(at)
        probes.append(result)
    rates = [p["poses_per_s"] for p in probes]
    gaps = [p["p95_gap_s"] for p in probes]
    diagnostics.update(window_pose_hz=rates, p95_gap_s=max(gaps) if np.isfinite(max(gaps)) else None)
    if not first_ok:
        raise ChpiError("No sustained pose window within 30 s of startup.")
    if not all(probe(p["start_s"])[0] for p in probes):
        raise ChpiError("Insufficient pose yield in middle or final window.")
    return start, probes


def _solve(raw, start, stop, step, gof):
    chpi = _mne().chpi
    t_window = 0.2
    try:
        amps = chpi.compute_chpi_amplitudes(raw, tmin=start, tmax=stop, t_step_min=step, t_window=t_window, verbose="ERROR")
        locs = chpi.compute_chpi_locs(raw.info, amps, t_step_max=step, verbose="ERROR")
        pos = chpi.compute_head_pos(raw.info, locs, gof_limit=gof, verbose="ERROR")
    except (ValueError, RuntimeError, IndexError) as exc:
        raise ChpiError(f"MNE could not fit cHPI poses at coil GOF >= {gof}: {exc}") from exc
    pos = np.asarray(pos, dtype=float).reshape(-1, 10).copy()
    # MNE timestamps each amplitude fit at the leading edge of its data window.
    pos[:, 0] += t_window / 2 - raw.first_time
    keep = np.isfinite(pos[:, :7]).all(axis=1) & (pos[:, 0] >= start)
    if stop is not None:
        keep &= pos[:, 0] <= stop
    return pos[keep]


def extract_head_pos(raw, *, skip_start_s=0.0, t_step=0.1, gof_limit=0.98):
    """Fit native cHPI poses, with times in seconds from recording start."""
    if not (0 <= skip_start_s < raw.n_times / raw.info["sfreq"] and t_step > 0 and 0 < gof_limit <= 1):
        raise ValueError("Invalid cHPI start time, fit step or GOF threshold")
    return _solve(raw, skip_start_s, None, t_step, gof_limit)


def _fit_active_poses(raw, start, stop, active):
    pos = _solve(raw, start, stop, 0.1, 0.98)
    fs = raw.info["sfreq"]
    duration = raw.n_times / fs
    if not len(pos):
        raise ChpiError("MNE accepted zero head poses at coil GOF >=0.98.")
    pos = pos[np.isfinite(pos[:, :7]).all(axis=1) & (pos[:, 0] >= 0) & (pos[:, 0] < duration)]
    samples = np.minimum(np.rint(pos[:, 0] * fs).astype(int), len(active) - 1)
    on = active[samples]
    return pos[on], samples[on]


def _survey(raw, skip, min_db, min_hz, max_gap, diagnostics):
    duration = raw.n_times / raw.info["sfreq"]
    if not (np.isfinite(skip) and skip >= 0 and np.isfinite(min_db) and min_hz > 0 and max_gap > 0):
        raise ValueError("Invalid cHPI preflight parameters")
    active, _ = _carrier_gate(raw, skip, min_db, diagnostics)
    middle = (skip + duration - 20) / 2
    # Allow up to 30 s of initial coil stabilisation. Middle/end fits use only 21–22 s.
    windows = [(skip, min(skip + 51, duration)), (middle - 1, middle + 21), (duration - 21, duration)]
    times = []
    for start, stop in windows:
        try:
            pos, _ = _fit_active_poses(raw, start, min(stop, raw.times[-1]), active)
            times.append(pos[:, 0])
        except ChpiError:
            times.append(np.empty(0))
    start, probes = _cadence(np.unique(np.concatenate(times)) - skip, duration - skip,
                             min_hz, max_gap, diagnostics)
    for probe in probes:
        probe["start_s"] += skip
    diagnostics.update(startup_s=start + skip, cadence_probes=probes, eligible=True, reason="pass")
    return active


def _diagnostics():
    return dict(eligible=False, reason=None, maxfilter_history=False, active_pct=None,
                carrier_db=[], window_pose_hz=[], p95_gap_s=None)


def preflight_chpi(raw, *, skip_start_s=0.0, min_carrier_db=3.0, min_pose_hz=5.0,
                   max_p95_gap_s=0.201) -> dict:
    """Test coil status, measured gradiometer carriers and local spatial fits before full extraction."""
    diagnostics = _diagnostics()
    try:
        _survey(raw, skip_start_s, min_carrier_db, min_pose_hz, max_p95_gap_s, diagnostics)
    except ChpiError as exc:
        diagnostics["reason"] = str(exc)
    return diagnostics


def head_pos_to_motion(pos):
    """Convert MNE device-to-head poses to mm and rotation-vector degrees in the initial head frame."""
    pos = np.asarray(pos, dtype=float)
    if pos.ndim != 2 or pos.shape[1] != 10 or not len(pos) or not np.isfinite(pos[:, :7]).all():
        raise ValueError("Expected finite times and transforms in a ten-column MNE head_pos table")
    q = pos[:, 1:4]
    norm2 = (q*q).sum(axis=1)
    if np.any(norm2 > 1 + 1e-6):
        raise ValueError("Invalid vector part of cHPI quaternion")
    rot = Rotation.from_quat(np.column_stack((q, np.sqrt(np.maximum(0, 1 - norm2))))).as_matrix()
    inverse = rot.transpose(0, 2, 1)
    loc = -np.einsum("tij,tj->ti", inverse, pos[:, 4:7])
    xyz = 1000 * (loc - loc[0]) @ rot[0].T
    angles = Rotation.from_matrix(rot[0] @ inverse).as_rotvec(degrees=True)
    return pos[:, 0].copy(), np.column_stack((xyz, angles))


def _from_raw(raw, skip_start_s=0., method="pitch_ap", **options):
    diagnostics = _diagnostics()
    active = _survey(raw, skip_start_s, 3., 5., .201, diagnostics)
    pos, samples = _fit_active_poses(raw, diagnostics["startup_s"], None, active)
    times = pos[:, 0]
    periods = np.cumsum(active & ~np.r_[False, active[:-1]])[samples]
    counts = np.searchsorted(times, times + 1, side="right") - np.searchsorted(times, times - 1)
    keep = counts >= 10
    if keep.sum() < 2:
        raise ChpiError("Too few active poses at sufficient cadence")
    duration = raw.n_times / raw.info["sfreq"]
    resp = _respiration_from_poses(pos[keep], periods[keep], duration, method=method, **options)
    resp["qc"]["hardware"] = "elekta_chpi"
    resp["qc"]["preflight"] = dict(diagnostics, accepted_poses=len(pos), used_poses=int(keep.sum()))
    return resp


def _respiration_from_poses(pos, periods, duration, **options):
    pt, motion = head_pos_to_motion(pos)
    return _track(motion, pt, periods, duration_s=duration, **options)


def respiration_from_chpi(motion_6, t_pos=None, *, duration_s=None, fs_out=4.0, band_hz=(0.07, 0.60),
                          max_gap_s=0.4, fidget_trans_mm_s=2.0, fidget_rot_deg_s=2.0, fidget_pad_s=2.0,
                          method="pitch_ap", ecg_wave=None, ecg_valid=None) -> dict:
    """Track from initial-head-frame poses or an open MNE Raw, on a clock starting at recording zero.

    Optional ECG waveform and validity use the same regular output clock. Only polarity is adjusted.
    """
    options = dict(fs_out=fs_out, band_hz=band_hz, max_gap_s=max_gap_s, fidget_trans_mm_s=fidget_trans_mm_s,
                   fidget_rot_deg_s=fidget_rot_deg_s, fidget_pad_s=fidget_pad_s, method=method)
    if t_pos is None and hasattr(motion_6, "info"):
        resp = _from_raw(motion_6, **options)
    else:
        resp = _track(motion_6, t_pos, None, duration_s=duration_s, **options)
    if ecg_wave is not None:
        _orient_wave(resp, ecg_wave, ecg_valid)
    elif ecg_valid is not None:
        raise ValueError("ecg_valid requires ecg_wave")
    return resp


def _guarded_spectrum(axes, quiet, fs, band):
    """Equal-axis geometric mean of quiet, unfiltered spectra after robust 1/f whitening."""
    spans = [s for s in _observed_runs(quiet) if s.stop - s.start >= 24 * fs]
    if not spans:
        return None, None, np.array([]), np.array([])
    nfft = max(256, round(256 * fs))
    power = []
    for span in spans:
        n = span.stop - span.start
        f, p = signal.welch(axes[span], fs=fs, axis=0, nperseg=min(round(64 * fs), n),
                            nfft=nfft, detrend="linear")
        power.append(p)
    p = np.average(power, axis=0, weights=[s.stop - s.start for s in spans])
    bg = (f >= .055) & (f <= .9)
    logf = np.log(f[bg])
    whitened = []
    for axis in p.T:
        logp = np.log(axis[bg] + 1e-30)
        slope, intercept = np.polyfit(logf, logp, 1)
        residual = logp - (slope * logf + intercept)
        keep = residual <= np.quantile(residual, .7)
        slope = np.clip(np.polyfit(logf[keep], logp[keep], 1)[0], -2.5, 0)
        intercept = np.median(logp[keep] - slope * logf[keep])
        whitened.append(np.log(axis + 1e-30) - (intercept + slope * np.log(np.maximum(f, .001))))
    inside = (f >= band[0]) & (f <= band[1])
    joint = np.exp(np.mean(whitened, axis=0)[inside])
    return float(60 * f[inside][np.argmax(joint)]), float(joint.max() / np.median(joint)), f[inside], joint


def _cycles(analytic, valid, fs, band):
    """Fractional positive-going phase-zero crossings; intervals never span a mask boundary."""
    rate = np.full(len(valid), np.nan)
    intervals = []
    for span in _observed_runs(valid):
        ph = np.angle(analytic[span])
        i = np.flatnonzero((ph[:-1] <= 0) & (ph[1:] > 0) & (np.diff(ph) < np.pi))
        peaks = i - ph[i] / (ph[i+1] - ph[i])
        for left, right, dt in zip(i[:-1], i[1:], np.diff(peaks) / fs):
            if 1 / band[1] <= dt <= 1 / band[0]:
                intervals.append(dt)
                rate[span.start + left + 1:span.start + right + 1] = 60 / dt
    return (float(60 / np.median(intervals)) if len(intervals) >= 5 else None), rate


def _sample_poses(knots, motion, time, fs_out):
    """Low-pass native poses before sampling a slower output clock, within one supported stretch."""
    dt = np.diff(knots)
    native_fs = 1 / np.median(dt)
    if native_fs <= fs_out * (1 + 1e-9):
        return knots, motion, np.column_stack([np.interp(time, knots, axis) for axis in motion.T])
    if not np.allclose(dt, 1 / native_fs, rtol=1e-5, atol=1e-9):
        # Dropped fits leave irregular samples. Filter in physical time on the native cadence.
        grid = np.linspace(knots[0], knots[-1], round((knots[-1] - knots[0]) * native_fs) + 1)
        motion = np.column_stack([np.interp(grid, knots, axis) for axis in motion.T])
        knots = grid
        native_fs = 1 / (grid[1] - grid[0])
    cutoff = min(1.5, 0.375 * fs_out)
    sos = signal.butter(8, cutoff, fs=native_fs, output="sos")
    # Strong stop-band rejection matters because the tracker subsequently standardises each axis.
    pad = min(len(knots) - 1, 3 * (2 * len(sos) + 1))
    motion = signal.sosfiltfilt(sos, motion, axis=0, padlen=pad)
    # Band-limited rate conversion avoids the spectral images of linear interpolation
    # directly from native samples (e.g. 5 Hz to 4 Hz). Align the output clock last.
    ratio = Fraction(fs_out / native_fs).limit_denominator(1000)
    sampled = signal.resample_poly(motion, ratio.numerator, ratio.denominator, axis=0,
                                   window=("kaiser", 12.), padtype="line")
    sampled_times = knots[0] + np.arange(len(sampled)) / (native_fs * float(ratio))
    values = np.column_stack([np.interp(time, sampled_times, axis) for axis in sampled.T])
    return knots, motion, values


def _track(motion, pt, periods, *, duration_s=None, fs_out=4., band_hz=(.07, .60), max_gap_s=.4,
           fidget_trans_mm_s=2., fidget_rot_deg_s=2., fidget_pad_s=2., method="pitch_ap"):
    pt, motion = np.asarray(pt, float), np.asarray(motion, float)
    if (pt.ndim != 1 or len(pt) < 2 or motion.shape != (len(pt), 6) or not np.isfinite(pt).all()
            or np.any(np.diff(pt) <= 0) or pt[0] < 0 or not np.isfinite(motion).all()):
        raise ValueError("Expected increasing recording-relative pose times and finite (n, 6) motion")
    if (method not in ("pitch_ap", "z_trans", "pc1") or not 0 < band_hz[0] < band_hz[1] < fs_out / 2
            or min(max_gap_s, fidget_trans_mm_s, fidget_rot_deg_s) <= 0 or fidget_pad_s < 0):
        raise ValueError("Invalid cHPI method, passband, or motion masking thresholds")
    if duration_s is not None and not (np.isfinite(duration_s) and duration_s > 0):
        raise ValueError("duration_s must be positive and finite")
    n = int(np.floor(pt[-1] * fs_out)) + 1 if duration_s is None else int(duration_s * fs_out)
    time = np.arange(n) / fs_out
    raw = np.full((n, 6), np.nan)
    gross = np.zeros(n, bool)
    breaks = np.diff(pt) > max_gap_s + 1e-9
    if periods is not None:
        breaks |= np.diff(periods) != 0
    analytic = np.full(raw.shape, np.nan + 1j*np.nan)
    speed_mm_s = np.full(n, np.nan)
    sos = signal.butter(2, band_hz, fs=fs_out, btype="bandpass", output="sos")
    trim = max(1, round(5 * fs_out))
    for part in np.split(np.arange(len(pt)), np.flatnonzero(breaks) + 1):
        knots, x = pt[part], motion[part]
        ix = np.arange(time.searchsorted(knots[0]), time.searchsorted(knots[-1], side="right"))
        if len(part) < 2 or not len(ix):
            continue
        knots, x, raw[ix] = _sample_poses(knots, x, time[ix], fs_out)
        speed = np.diff(x, axis=0) / np.diff(knots)[:, None]
        translation_speed = np.linalg.norm(speed[:, :3], axis=1)
        speed_mm_s[ix] = translation_speed[np.maximum(0, knots.searchsorted(time[ix]) - 1)]
        moving = ((translation_speed > fidget_trans_mm_s)
                  | (np.linalg.norm(speed[:, 3:], axis=1) > fidget_rot_deg_s))
        starts, ends = knots[:-1][moving] - fidget_pad_s, knots[1:][moving] + fidget_pad_s
        gross[ix] = starts.searchsorted(time[ix], side="right") > ends.searchsorted(time[ix])
        for span in _observed_runs(~gross[ix]):
            run = ix[span]
            if len(run) < 30 * fs_out:
                continue
            # A persistent change in head position sets a new local baseline.
            centred = raw[run] - raw[run].mean(axis=0)
            filtered = signal.sosfiltfilt(sos, centred, axis=0)
            analytic[run[trim:-trim]] = signal.hilbert(filtered, axis=0)[trim:-trim]
    observed = np.isfinite(raw[:, 0])
    quiet = np.isfinite(analytic[:, 0]) & ~gross
    if not quiet.any():
        raise ChpiError("Insufficient quiet pose coverage after filter margins.")
    candidates = {"pitch_ap": [3, 1], "z_trans": [2], "pc1": list(range(6))}[method]
    scale = analytic[quiet].real.std(axis=0)
    axes = [i for i in candidates if scale[i] > 1e-9]
    if not axes:
        raise ChpiError(f"No measurable quiet respiratory-band motion for {method}.")
    scaled = analytic[:, axes] / scale[axes]
    weights = np.ones(len(axes)) / len(axes)
    flags = []
    if method == "pitch_ap":
        if len(axes) == 2:
            agreement = np.corrcoef(scaled[quiet].real.T)[0, 1]
            weights[1] *= 1 if agreement >= 0 else -1
            if abs(agreement) < .4:
                flags.append("pitch_ap_disagreement")
        else:
            flags.append("single_motion_axis")
    elif method == "pc1":
        _, _, vectors = np.linalg.svd(scaled[quiet].real - scaled[quiet].real.mean(0), full_matrices=False)
        weights = vectors[0] * np.sign(vectors[0, np.argmax(abs(vectors[0]))])
    y = scaled @ weights
    env = abs(y)
    valid = quiet & (env > .25 * np.median(env[quiet]))
    dominant, rate = _cycles(y, valid, fs_out, band_hz)
    if method == "pitch_ap":
        rates = [_cycles(a, quiet, fs_out, band_hz)[0] for a in scaled.T]
        rates = [v for v in rates if v is not None]
        if len(rates) == 2 and np.ptp(rates) > 3:
            dominant = None  # A midpoint between discordant axes is not an observed rhythm.
            flags.append("weak_axis_rate")
        elif len(rates) == 2 and dominant is not None:
            dominant = float(np.median(rates))
        else:
            flags.append("weak_axis_rate")
    # Pitch/AP spectra provide an independent anatomical check on PC1 when available.
    guard_axes = [i for i in (3, 1) if scale[i] > 1e-9]
    unfiltered = raw[:, axes] / scale[axes] @ weights
    guard_input = raw[:, guard_axes] if guard_axes and method != "z_trans" else unfiltered[:, None]
    spectral, prominence, spec_freqs, spec_power = _guarded_spectrum(guard_input, quiet, fs_out, band_hz)
    if spectral is None or dominant is None or abs(dominant - spectral) > 3 or prominence < 3:
        flags.append("spectral_guard_weak_or_disagrees")
    if quiet.sum() / fs_out < 90:
        flags.append("short_quiet_duration")
    coverage = float(valid.mean())
    if coverage < .75:
        flags.append("low_quiet_coverage")
    weak = bool(flags)
    status = "fail" if dominant is None or coverage < .25 else "warn" if weak else "pass"
    qc = dict(method=method, status=status, flags=flags, dominant_rate_bpm=dominant, spectral_guard_bpm=spectral,
              spectral_prominence=prominence, low_confidence=weak, coverage_frac=coverage,
              fidget_frac=float(gross.mean()), polarity_known="false", polarity="uncalibrated",
              polarity_ambiguous=True, ecg_polarity_sign=None, ecg_agreement_r=None)
    return dict(source="chpi", sampling_rate_hz=fs_out, time_s=time, fidget_trans_mm_s=fidget_trans_mm_s,
                spec_freqs=spec_freqs, spec_power=spec_power, speed_mm_s=speed_mm_s, quiet=quiet, band_hz=band_hz,
                wave=np.where(valid, y.real, np.nan), phase=np.where(valid, np.angle(y), np.nan),
                env=np.where(valid, env, np.nan), valid=valid, observed=observed, motion_spike_mask=gross,
                pitch_deg=raw[:, 3], ap_mm=raw[:, 1], rate_bpm=rate,
                f_resp=dominant / 60 if dominant is not None else np.nan, qc=qc, **qc)


def _orient_wave(resp, ecg_wave, ecg_valid):
    x, ref = resp["wave"], np.asarray(ecg_wave, dtype=float)
    if ref.ndim != 1:
        raise ValueError("ECG must use the same regular recording-relative output clock")
    good = np.isfinite(ref)
    if ecg_valid is not None:
        if np.shape(ecg_valid) != ref.shape:
            raise ValueError("ECG validity and waveform lengths must match")
        good &= ecg_valid
    n = min(len(x), len(ref))
    fs = resp["sampling_rate_hz"]
    best_pos = best_neg = 0.0
    for lag in range(-int(.5*fs), int(.5*fs)+1):
        a, b = max(0, -lag), min(n, n-lag)
        if b <= a:
            continue
        mask = resp["valid"][a:b] & good[a+lag:b+lag]
        if mask.sum() < max(3, 15 * fs):
            continue
        left, right = x[a:b][mask], ref[a+lag:b+lag][mask]
        if left.std() > 0 and right.std() > 0:
            r = np.corrcoef(left, right)[0, 1]
            best_pos = max(best_pos, float(r))
            best_neg = min(best_neg, float(r))
    strength = max(best_pos, -best_neg)
    margin = abs(best_pos + best_neg)
    sign = None
    if strength >= 0.20 and margin >= 0.20:
        sign = 1 if best_pos > -best_neg else -1
    update = dict(ecg_agreement_r=strength, ecg_polarity_margin=margin, ecg_polarity_sign=sign)
    if sign is not None:
        resp["wave"] *= sign
        if sign < 0:
            resp["phase"] = np.angle(-np.exp(1j * resp["phase"]))
            _, resp["rate_bpm"] = _cycles(np.exp(1j * resp["phase"]), resp["valid"], fs, resp["band_hz"])
        update.update(polarity_known="approximate", polarity_ambiguous=False, polarity="ECG-oriented (approximate)")
    else:
        update["orientation_reason"] = "weak, ambiguous or insufficient simultaneous quiet ECG"
    resp.update(update)
    resp["qc"].update(update)


def orient_to_ecg(resp, ecg):
    """An ambiguous or failed ECG estimate cannot establish inspiratory polarity."""
    from .meg import meg_resp_qc
    if ecg["polarity_ambiguous"] or meg_resp_qc(ecg)["status"] == "fail":
        resp["qc"]["orientation_reason"] = "ECG quality or polarity insufficient"
        return
    _orient_wave(resp, ecg["wave"], ecg["valid"])


def chpi_resp_qc(chpi_dict) -> dict:
    """Report rate confidence, quiet coverage, fidget fraction and sign calibration."""
    return chpi_dict["qc"].copy()


def write_chpi_physio_bids(output_dir, chpi_dict, prefix="chpi") -> dict:
    """Export the motion tracker, breath table, BIDS physiology, run summary and QC."""
    from pathlib import Path
    from .meg import _write_meg_outputs
    return _write_meg_outputs(Path(output_dir), chpi_dict, prefix, no_plot=True)
