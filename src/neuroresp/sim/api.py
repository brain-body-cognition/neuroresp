"""High-level public entry points for coupled multi-sensor respiratory simulation."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid, trapezoid
from scipy.signal import butter, sosfiltfilt

from .drive import simulate_mechanics_core
from .mechanics import _split_chest_wall
from .presets import PRESET_SHARED_DEFAULTS, resolve_mechanics_params
from .sensors import _clock, _synthesize_sensors

_TRUTH_COLUMNS = (
    "start_s", "insp_end_s", "exp_start_s", "exp_end_s", "end_s",
    "duration_s", "ti_s", "te_active_s", "inh_pause_s", "exp_pause_s", "vt_l", "is_sigh",
)


def _windows(intervals, duration, fs, name):
    """Validate times before merging adjacent windows on the sample grid."""
    tol = 1e-9
    try:
        intervals = sorted(tuple(map(float, pair)) for pair in intervals)
        if any(not np.isfinite([a, d]).all() or a < 0 or d <= 0 or
               a + d > duration + tol for a, d in intervals):
            raise ValueError
        if any(a + d > b + tol for (a, d), (b, _) in itertools.pairwise(intervals)):
            raise ValueError
    except (TypeError, ValueError):
        raise ValueError(f"{name} must contain non-overlapping (start, duration) pairs in the run") from None
    windows = []
    for a, d in intervals:
        start, end = round(a * fs), round((a + d) * fs)
        if end <= start:
            raise ValueError(f"{name} intervals must span at least one sample")
        if windows and start <= windows[-1][1]:
            windows[-1] = (windows[-1][0], end)
        else:
            windows.append((start, end))
    return windows


def _lobe(flow, start, end, depth, fs, skew):
    u = np.linspace(0, 1, end - start + 1)
    shape = np.sin(np.pi * u) ** 2 * (1 + skew * (1 - 2 * u))
    shape[[0, -1]] = 0
    shape *= depth / trapezoid(shape, dx=1 / fs)
    stop = min(end + 1, len(flow))
    if start < stop:
        flow[start:stop] += shape[:stop - start]


def simulate_sensors_from_flow(
    flow_l_s,
    fs,
    *,
    volume_l=None,
    baseline_correct=True,
    rc_fraction=0.40,
    rc_ab_lag_s=0.08,
    ac_highpass_hz=0.05,
    belt_clip_quantile=None,
    loose_intervals_s=(),
    motion_intervals_s=(),
    mri_tr_s=1.5,
    mri_shots_per_tr=8,
    mri_pe_scale_mm_per_l=1.2,
    mri_polarity=1,
    ecg_fs=500.0,
    heart_rate_bpm=68.0,
    rsa_amp_bpm=3.0,
    mayer_amp_bpm=2.5,
    ectopic_rate_per_min=0.0,
    qrs_mod_depth=0.20,
    ppg_pwa_scale=1.0,
    oral_leak_frac=0.0,
    capno_delay_s=2.0,
    dead_space_l=0.15,
    etco2_mmhg=38.0,
    thermistor_tau_s=0.70,
    noise_level=0.01,
    seed=0,
):
    """Run any calibrated airflow recording (L/s) through the coupled sensor layer."""
    flow_in = np.asarray(flow_l_s, dtype=float)
    if flow_in.ndim != 1 or len(flow_in) < 4 or not np.isfinite(flow_in).all():
        raise ValueError("flow_l_s must be a finite 1D array with at least 4 samples")
    fs = float(fs)
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("fs must be finite and positive")
    if not 0 < rc_fraction < 1 or not np.isfinite(rc_ab_lag_s) or abs(rc_ab_lag_s) > 1.0:
        raise ValueError("Expected 0 < rc_fraction < 1 and |rc_ab_lag_s| <= 1.0")
    if not 0 <= ac_highpass_hz < fs / 2:
        raise ValueError("ac_highpass_hz must be nonnegative and below Nyquist")
    if belt_clip_quantile is not None and not 0 < belt_clip_quantile < 1:
        raise ValueError("belt_clip_quantile must lie in (0, 1)")
    if (not isinstance(mri_shots_per_tr, (int, np.integer)) or isinstance(mri_shots_per_tr, bool)
            or mri_shots_per_tr < 1 or mri_polarity not in (-1, 1)):
        raise ValueError("Expected positive integer mri_shots_per_tr and mri_polarity of -1 or 1")
    if (not 0 <= qrs_mod_depth < 1 or rsa_amp_bpm >= heart_rate_bpm
            or not np.isfinite(mayer_amp_bpm) or mayer_amp_bpm < 0 or noise_level < 0):
        raise ValueError("Expected 0 <= qrs_mod_depth < 1, RSA below heart rate, and nonnegative noise")
    if not np.isfinite(ppg_pwa_scale) or ppg_pwa_scale < 0:
        raise ValueError("ppg_pwa_scale must be finite and nonnegative")
    if not np.isfinite(oral_leak_frac) or not 0.0 <= oral_leak_frac <= 1.0:
        raise ValueError("oral_leak_frac must lie in [0, 1]")
    if (not np.isfinite(capno_delay_s) or capno_delay_s < 0
            or not np.isfinite(dead_space_l) or dead_space_l <= 0
            or not np.isfinite(etco2_mmhg) or etco2_mmhg <= 0
            or not np.isfinite(thermistor_tau_s) or thermistor_tau_s < 0):
        raise ValueError("Expected nonnegative capno_delay_s/thermistor_tau_s and positive dead_space_l/etco2_mmhg")

    n = len(flow_in)
    duration_s = n / fs
    time = np.arange(n, dtype=float) / fs
    latent_time = np.arange(n + 1, dtype=float) / fs
    loose_pairs = tuple(tuple(pair) for pair in loose_intervals_s)
    loose = _windows(loose_pairs, duration_s, fs, "loose_intervals_s")
    motion_pairs = tuple(tuple(pair) for pair in motion_intervals_s)
    motion_windows = _windows(motion_pairs, duration_s, fs, "motion_intervals_s")

    flow_pad = np.append(flow_in, flow_in[-1])
    if volume_l is not None:
        vol_in = np.asarray(volume_l, dtype=float)
        if vol_in.shape != flow_in.shape or not np.isfinite(vol_in).all():
            raise ValueError("volume_l must be a finite 1D array matching flow_l_s")
        vol_pad = np.append(vol_in, vol_in[-1])
    else:
        raw_vol = cumulative_trapezoid(flow_pad, dx=1.0 / fs, initial=0.0)
        if baseline_correct and duration_s > 25.0 and fs > 0.2:
            sos = butter(2, 0.02, btype="highpass", fs=fs, output="sos")
            detrended = sosfiltfilt(sos, raw_vol)
            vol_pad = detrended - float(np.percentile(detrended, 5))
        elif baseline_correct:
            trend = np.linspace(raw_vol[0], raw_vol[-1], len(raw_vol))
            detrended = raw_vol - trend
            vol_pad = detrended - float(np.percentile(detrended, 5))
        else:
            vol_pad = raw_vol

    v_rc, v_ab = _split_chest_wall(vol_pad, flow_pad, fs, rc_fraction, rc_ab_lag_s)
    vt_est = float(max(0.1, np.percentile(vol_pad[:n], 95) - np.percentile(vol_pad[:n], 5)))
    rng = np.random.default_rng(seed)
    sensors = _synthesize_sensors(
        time=time, latent_time=latent_time, flow=flow_pad, volume=vol_pad,
        belt_source=v_ab[:n] / (1.0 - rc_fraction),
        fs=fs, duration_s=duration_s, vt_l=vt_est, rate_bpm=14.0, duty_cycle=0.40,
        ac_highpass_hz=ac_highpass_hz, belt_clip_quantile=belt_clip_quantile, loose=loose,
        motion_windows=motion_windows,
        mri_tr_s=mri_tr_s, mri_shots_per_tr=mri_shots_per_tr,
        mri_pe_scale_mm_per_l=mri_pe_scale_mm_per_l, mri_polarity=mri_polarity,
        ecg_fs=ecg_fs, heart_rate_bpm=heart_rate_bpm, rsa_amp_bpm=rsa_amp_bpm,
        mayer_amp_bpm=mayer_amp_bpm, qrs_mod_depth=qrs_mod_depth, ectopic_rate_per_min=ectopic_rate_per_min,
        ppg_pwa_scale=ppg_pwa_scale, oral_leak_frac=oral_leak_frac,
        noise_level=noise_level, include_extended=True, pmus=None,
        rip_chest=v_rc, rip_abdomen=v_ab,
        flow_fast=None, flow_slow=None, heterogeneity=0.0,
        capno_delay_s=capno_delay_s, dead_space_l=dead_space_l, etco2_mmhg=etco2_mmhg,
        thermistor_tau_s=thermistor_tau_s, rng=rng,
    )
    return {"time_s": time, "fs": fs, **sensors}


def simulate_respiration(
    duration_s=180.0, fs=100.0, rate_bpm=None, rate_sd_bpm=None,
    duty_cycle=0.40, inh_pause_s=0.15, exp_pause_s=0.40, vt_l=None, vt_cv=None,
    sigh_times_s=(), sigh_scale=2.2, hold_intervals_s=(), hold_phase="trough",
    ac_highpass_hz=0.05, belt_clip_quantile=None, loose_intervals_s=(),
    mri_tr_s=1.5, mri_shots_per_tr=8, mri_pe_scale_mm_per_l=1.2, mri_polarity=1,
    ecg_fs=500.0, heart_rate_bpm=68.0, rsa_amp_bpm=None, qrs_mod_depth=0.20,
    noise_level=0.01, seed=0,
    *,
    model=None,
    preset=None,
    resistance_cmh2o_s_l=None,
    rohrer_k2=None,
    compliance_l_cmh2o=None,
    exp_resistance_ratio=None,
    volume_resistance_slope=None,
    insp_drive_exp=None,
    braking_tau_s=None,
    ventilation_heterogeneity=None,
    peak_pmus_cmh2o=None,
    rc_fraction=None,
    rc_ab_lag_s=None,
    ar1_phi=None,
    ar1_phi_depth=None,
    drift_amp_frac=None,
    post_sigh_pause_s=None,
    post_sigh_scale=None,
    periodic_cycle_s=None,
    periodic_apnoea_frac=None,
    obstructive_period_s=None,
    obstructive_duration_s=None,
    obstructive_intervals_s=(),
    motion_intervals_s=(),
    mayer_amp_bpm=None,
    ectopic_rate_per_min=0.0,
    ppg_pwa_scale=None,
    oral_leak_frac=0.0,
    capno_delay_s=2.0,
    dead_space_l=0.15,
    etco2_mmhg=38.0,
    thermistor_tau_s=0.70,
    swallow_times_s=(),
):
    """Generate coupled multi-sensor respiratory recordings on shared clocks."""
    if model is None:
        model = "mechanics" if preset is not None else "analytic"
    if model not in ("analytic", "mechanics"):
        raise ValueError("model must be 'analytic' or 'mechanics'")
    if model == "analytic" and preset is not None:
        raise ValueError("preset is only supported with model='mechanics'")

    shared_defaults = {}
    if model == "mechanics":
        preset_key = "quiet_rest" if preset is None else preset
        shared_defaults = PRESET_SHARED_DEFAULTS.get(preset_key, {})
    if rate_bpm is None:
        rate_bpm = shared_defaults.get("rate_bpm", 14.0)
    if rate_sd_bpm is None:
        rate_sd_bpm = shared_defaults.get("rate_sd_bpm", 1.0)
    if vt_l is None:
        vt_l = shared_defaults.get("vt_l", 0.50)
    if vt_cv is None:
        vt_cv = shared_defaults.get("vt_cv", 0.08)
    if rsa_amp_bpm is None:
        rsa_amp_bpm = shared_defaults.get("rsa_amp_bpm", 3.0 if model == "mechanics" else 6.0)
    if mayer_amp_bpm is None:
        mayer_amp_bpm = shared_defaults.get("mayer_amp_bpm", 2.5 if model == "mechanics" else 0.0)
    if ppg_pwa_scale is None:
        ppg_pwa_scale = shared_defaults.get("ppg_pwa_scale", 1.0)

    params = locals().copy()
    positive = {
        "duration_s": duration_s, "fs": fs, "rate_bpm": rate_bpm, "vt_l": vt_l,
        "mri_tr_s": mri_tr_s, "mri_pe_scale_mm_per_l": mri_pe_scale_mm_per_l,
        "ecg_fs": ecg_fs, "heart_rate_bpm": heart_rate_bpm, "sigh_scale": sigh_scale,
        "dead_space_l": dead_space_l, "etco2_mmhg": etco2_mmhg,
    }
    nonnegative = {
        "rate_sd_bpm": rate_sd_bpm, "inh_pause_s": inh_pause_s, "exp_pause_s": exp_pause_s,
        "vt_cv": vt_cv, "rsa_amp_bpm": rsa_amp_bpm, "mayer_amp_bpm": mayer_amp_bpm,
        "ppg_pwa_scale": ppg_pwa_scale, "oral_leak_frac": oral_leak_frac,
        "capno_delay_s": capno_delay_s, "thermistor_tau_s": thermistor_tau_s,
        "noise_level": noise_level,
    }
    mech_params = None
    if model == "mechanics":
        mech_params = resolve_mechanics_params(preset, {
            "resistance_cmh2o_s_l": resistance_cmh2o_s_l,
            "rohrer_k2": rohrer_k2,
            "compliance_l_cmh2o": compliance_l_cmh2o,
            "exp_resistance_ratio": exp_resistance_ratio,
            "volume_resistance_slope": volume_resistance_slope,
            "insp_drive_exp": insp_drive_exp,
            "braking_tau_s": braking_tau_s,
            "ventilation_heterogeneity": ventilation_heterogeneity,
            "rc_fraction": rc_fraction,
            "rc_ab_lag_s": rc_ab_lag_s,
            "ar1_phi": ar1_phi,
            "ar1_phi_depth": ar1_phi_depth,
            "drift_amp_frac": drift_amp_frac,
            "post_sigh_pause_s": post_sigh_pause_s,
            "post_sigh_scale": post_sigh_scale,
            "periodic_cycle_s": periodic_cycle_s,
            "periodic_apnoea_frac": periodic_apnoea_frac,
            "obstructive_period_s": obstructive_period_s,
            "obstructive_duration_s": obstructive_duration_s,
        })
        params.update(mech_params)
        positive.update(
            resistance_cmh2o_s_l=mech_params["resistance_cmh2o_s_l"],
            compliance_l_cmh2o=mech_params["compliance_l_cmh2o"],
            exp_resistance_ratio=mech_params["exp_resistance_ratio"],
            insp_drive_exp=mech_params["insp_drive_exp"],
            post_sigh_scale=mech_params["post_sigh_scale"],
        )
        nonnegative.update(
            rohrer_k2=mech_params["rohrer_k2"],
            volume_resistance_slope=mech_params["volume_resistance_slope"],
            braking_tau_s=mech_params["braking_tau_s"],
            ventilation_heterogeneity=mech_params["ventilation_heterogeneity"],
            drift_amp_frac=mech_params["drift_amp_frac"],
            post_sigh_pause_s=mech_params["post_sigh_pause_s"],
            periodic_cycle_s=mech_params["periodic_cycle_s"],
            obstructive_period_s=mech_params["obstructive_period_s"],
            obstructive_duration_s=mech_params["obstructive_duration_s"],
        )
    for name, value in (positive | nonnegative).items():
        if not np.isfinite(value) or value < 0 or (name in positive and value == 0):
            raise ValueError(f"{name} must be finite and {'positive' if name in positive else 'nonnegative'}")
    if oral_leak_frac > 1.0:
        raise ValueError("oral_leak_frac must lie in [0, 1]")
    if mech_params is not None:
        if peak_pmus_cmh2o is not None and (not np.isfinite(peak_pmus_cmh2o) or peak_pmus_cmh2o <= 0):
            raise ValueError("peak_pmus_cmh2o must be finite and positive when provided")
        if not 0.15 <= mech_params["insp_drive_exp"] <= 2.5:
            raise ValueError("insp_drive_exp must lie in [0.15, 2.5]")
        if not 0 < mech_params["rc_fraction"] < 1 or not np.isfinite(mech_params["rc_ab_lag_s"]) or abs(mech_params["rc_ab_lag_s"]) > 1.0:
            raise ValueError("Expected 0 < rc_fraction < 1 and |rc_ab_lag_s| <= 1.0")
        for phi_name in ("ar1_phi", "ar1_phi_depth"):
            if not np.isfinite(mech_params[phi_name]) or not 0 <= mech_params[phi_name] < 1:
                raise ValueError(f"{phi_name} must lie in [0, 1)")
        if not 0 <= mech_params["ventilation_heterogeneity"] < 1:
            raise ValueError("ventilation_heterogeneity must lie in [0, 1)")
        if not 0 <= mech_params["periodic_apnoea_frac"] < 0.9:
            raise ValueError("periodic_apnoea_frac must lie in [0, 0.9)")
    if not 0 < duty_cycle < 1 or hold_phase not in ("trough", "peak"):
        raise ValueError("Expected 0 < duty_cycle < 1 and hold_phase of trough or peak")
    if not 0 <= ac_highpass_hz < fs / 2:
        raise ValueError("ac_highpass_hz must be nonnegative and below Nyquist")
    if belt_clip_quantile is not None and not 0 < belt_clip_quantile < 1:
        raise ValueError("belt_clip_quantile must lie in (0, 1)")
    if (not isinstance(mri_shots_per_tr, (int, np.integer)) or isinstance(mri_shots_per_tr, bool)
            or mri_shots_per_tr < 1 or mri_polarity not in (-1, 1)):
        raise ValueError("Expected positive integer mri_shots_per_tr and mri_polarity of -1 or 1")
    if not 0 <= qrs_mod_depth < 1 or rsa_amp_bpm >= heart_rate_bpm:
        raise ValueError("Expected 0 <= qrs_mod_depth < 1 and RSA amplitude below heart rate")
    if sigh_scale < 1 or duration_s * fs < 2 or duration_s * ecg_fs < 2:
        raise ValueError("Expected sigh_scale >= 1 and at least two samples per recording")
    ip, ep = round(inh_pause_s * fs), round(exp_pause_s * fs)
    if model == "analytic":
        minimum = max(ip + ep + 4, 2 / duty_cycle, (ip + ep + 3) / (1 - duty_cycle))
        if 60 * fs / rate_bpm < minimum:
            raise ValueError("Breath period is too short for the duty cycle, pauses and sample rate")

    for name in ("hold_intervals_s", "loose_intervals_s", "obstructive_intervals_s", "motion_intervals_s"):
        try:
            params[name] = tuple(tuple(pair) for pair in params[name])
        except TypeError:
            raise ValueError(f"{name} must contain (start, duration) pairs") from None
    holds = _windows(params["hold_intervals_s"], duration_s, fs, "hold_intervals_s")
    loose = _windows(params["loose_intervals_s"], duration_s, fs, "loose_intervals_s")
    obstructive_windows = _windows(params["obstructive_intervals_s"], duration_s, fs, "obstructive_intervals_s")
    motion_windows = _windows(params["motion_intervals_s"], duration_s, fs, "motion_intervals_s")
    event_arrays = {}
    for name, raw_times in (("sigh_times_s", sigh_times_s), ("swallow_times_s", swallow_times_s)):
        try:
            arr = np.asarray(tuple(raw_times), dtype=float)
        except (TypeError, ValueError):
            raise ValueError(f"{name} must contain finite times within the run") from None
        params[name] = tuple(arr)
        if arr.ndim != 1 or not np.isfinite(arr).all() or np.any((arr < 0) | (arr >= duration_s)):
            raise ValueError(f"{name} must contain finite times within the run")
        event_arrays[name] = arr
    sighs, swallows = event_arrays["sigh_times_s"], event_arrays["swallow_times_s"]

    rng = np.random.default_rng(seed)
    time = _clock(duration_s, fs)
    n = len(time)
    latent_time = np.arange(n + 1) / fs
    mech = None
    if model == "mechanics":
        mech = simulate_mechanics_core(
            n=n, fs=fs, duration_s=duration_s, rate_bpm=rate_bpm, rate_sd_bpm=rate_sd_bpm,
            duty_cycle=duty_cycle, vt_l=vt_l, vt_cv=vt_cv, sighs=sighs, sigh_scale=sigh_scale,
            swallows=swallows, holds=holds, hold_phase=hold_phase,
            obstructive_windows=obstructive_windows,
            peak_pmus_cmh2o=peak_pmus_cmh2o, rng=rng, **mech_params,
        )
        flow = mech["flow"]
        volume = mech["volume"]
        sigh_windows = mech["sigh_windows_s"]
        truth_df = mech["truth"]
        belt_source = mech["rip_abdomen"][:n] / (1.0 - mech_params["rc_fraction"])
    else:
        flow = np.zeros(n + 1)
        records = []
        sigh_windows = []
        start = 0
        initial_volume = 0.0
        while start < n:
            rate = np.clip(rng.normal(rate_bpm, rate_sd_bpm), rate_bpm / 4, 60 * fs / minimum)
            period = max(round(minimum), round(60 * fs / rate))
            ti = min(period - ip - ep - 2, max(2, round(period * duty_cycle)))
            te = period - ti - ip - ep
            inh, exp = ip, ep
            if holds:
                anchor, stop = holds[0]
                if anchor < start:
                    raise ValueError("Hold intervals are too close to fit the requested breath phase")
                min_ti, min_te = (max(2, round(.25 * phase), min(phase, round(.25 * fs)))
                                  for phase in (ti, te))
                if hold_phase == "trough" and anchor <= start + 1.5 * period:
                    holds.pop(0)
                    if anchor == start == 0:
                        start = stop
                        continue
                    available = anchor - start
                    spare = available - min_ti - min_te
                    if spare < 0:
                        raise ValueError("Trough hold is too close to fit inspiration and expiration")
                    inh = min(ip, spare)
                    exp = min(ep, spare - inh)
                    ti = min(available - inh - exp - min_te, max(min_ti, round(available * duty_cycle)))
                    te = available - ti - inh - exp
                    exp += stop - anchor
                elif hold_phase == "peak" and anchor <= start + period + ti / 2:
                    holds.pop(0)
                    ti = anchor - start
                    if holds:
                        room = holds[0][0] - stop - min_ti
                        if room < min_te:
                            raise ValueError("Peak holds are too close to fit expiration and inspiration")
                        inh = min(ip, max(0, room - te))
                        te = min(te, room - inh)
                        exp = min(ep, room - inh - te)
                    if anchor == start == 0:
                        initial_volume = vt_l
                        _lobe(flow, stop + inh, stop + inh + te, -initial_volume, fs, .45)
                        start = stop + inh + te + exp
                        continue
                    if ti < min_ti:
                        raise ValueError("Peak hold is too close to fit inspiration")
                    inh += stop - anchor
            insp_end = start + ti
            exp_start = insp_end + inh
            exp_end = exp_start + te
            end = exp_end + exp
            sigh = bool(np.any((sighs >= start / fs) & (sighs < end / fs)))
            if sigh:
                sigh_windows.append((start / fs, min(end / fs, duration_s)))
            sigma = np.sqrt(np.log1p(vt_cv ** 2))
            depth = vt_l * np.exp(rng.normal(-sigma ** 2 / 2, sigma)) * (sigh_scale if sigh else 1)
            _lobe(flow, start, insp_end, depth, fs, -.15)
            _lobe(flow, exp_start, exp_end, -depth, fs, .45)
            if end <= duration_s * fs + 1e-12:
                records.append((*np.array([start, insp_end, exp_start, exp_end, end,
                                          end - start, ti, te, inh, exp]) / fs, depth, sigh))
            start = end

        volume = initial_volume + cumulative_trapezoid(flow, dx=1 / fs, initial=0)
        truth_df = pd.DataFrame(records, columns=_TRUTH_COLUMNS)
        belt_source = volume[:n]
    sensors = _synthesize_sensors(
        time=time, latent_time=latent_time, flow=flow, volume=volume, belt_source=belt_source,
        fs=fs, duration_s=duration_s, vt_l=vt_l, rate_bpm=rate_bpm, duty_cycle=duty_cycle,
        ac_highpass_hz=ac_highpass_hz, belt_clip_quantile=belt_clip_quantile, loose=loose,
        motion_windows=motion_windows,
        mri_tr_s=mri_tr_s, mri_shots_per_tr=mri_shots_per_tr,
        mri_pe_scale_mm_per_l=mri_pe_scale_mm_per_l, mri_polarity=mri_polarity,
        ecg_fs=ecg_fs, heart_rate_bpm=heart_rate_bpm, rsa_amp_bpm=rsa_amp_bpm,
        mayer_amp_bpm=mayer_amp_bpm, qrs_mod_depth=qrs_mod_depth, ectopic_rate_per_min=ectopic_rate_per_min,
        ppg_pwa_scale=ppg_pwa_scale, oral_leak_frac=oral_leak_frac,
        noise_level=noise_level, include_extended=(mech is not None),
        pmus=(None if mech is None else mech["pmus"]),
        rip_chest=(None if mech is None else mech["rip_chest"]),
        rip_abdomen=(None if mech is None else mech["rip_abdomen"]),
        flow_fast=(None if mech is None else mech["flow_fast"]),
        flow_slow=(None if mech is None else mech["flow_slow"]),
        heterogeneity=(0.0 if mech_params is None else mech_params["ventilation_heterogeneity"]),
        capno_delay_s=capno_delay_s, dead_space_l=dead_space_l, etco2_mmhg=etco2_mmhg,
        thermistor_tau_s=thermistor_tau_s, rng=rng,
    )
    result = {"time_s": time, "fs": fs, "sigh_windows_s": sigh_windows, "truth": truth_df,
              **sensors, "params": params}
    if mech is not None:
        result.update(
            pmus_cmh2o=mech["pmus"][:n],
            alveolar_pressure_cmh2o=mech["alveolar_pressure"][:n],
        )
    return result
