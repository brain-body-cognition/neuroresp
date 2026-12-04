"""Coupled, one-dimensional synthetic respiratory recordings."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid, trapezoid
from scipy.signal import butter, lfilter, sosfiltfilt


_TRUTH_COLUMNS = (
    "start_s", "insp_end_s", "exp_start_s", "exp_end_s", "end_s",
    "duration_s", "ti_s", "te_active_s", "inh_pause_s", "exp_pause_s", "vt_l", "is_sigh",
)


def _windows(intervals, duration, fs, name):
    """Validate times before merging adjacent windows on the sample grid."""
    tol = 1e-9  # Allow floating-point roundoff at touching endpoints.
    try:
        intervals = sorted(tuple(map(float, pair)) for pair in intervals)
        if any(not np.isfinite([a, d]).all() or a < 0 or d <= 0 or
               a + d > duration + tol for a, d in intervals):
            raise ValueError
        if any(a + d > b + tol for (a, d), (b, _) in zip(intervals, intervals[1:])):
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
    # Zero-valued endpoints permit exact trapezoidal integration at sample
    # boundaries, including when two lobes meet without a pause.
    u = np.linspace(0, 1, end - start + 1)
    shape = np.sin(np.pi * u)**2 * (1 + skew * (1 - 2 * u))
    shape[[0, -1]] = 0
    shape *= depth / trapezoid(shape, dx=1/fs)
    stop = min(end + 1, len(flow))
    if start < stop:
        flow[start:stop] += shape[:stop - start]


def _mayer_wave(clock, rng):
    """Zero-mean unit-SD broadband vasomotor wave centred near 0.10 Hz (0.075-0.125 Hz)."""
    freqs = np.linspace(0.075, 0.125, 9)
    weights = np.exp(-0.5 * ((freqs - 0.10) / 0.014) ** 2)
    weights /= np.sqrt(0.5 * np.sum(weights ** 2))
    phases = rng.uniform(0.0, 2.0 * np.pi, size=len(freqs))
    wave = np.sum(weights[:, None] * np.sin(2.0 * np.pi * freqs[:, None] * clock[None, :] + phases[:, None]), axis=0)
    return np.clip(wave, -2.5, 2.5)


def _cardiac_beats(time, volume, clock, vt, hr, rsa, mayer_amp_bpm=0.0, baseline_volume=0.0, rng=None):
    """Shared cardiac beat clock with breath-linked RSA and optional ~0.1 Hz Mayer waves."""
    expansion = 2 * (np.interp(clock, time, volume) - baseline_volume) / vt - 1
    mayer = _mayer_wave(clock, rng) if (mayer_amp_bpm > 0.0 and rng is not None) else np.zeros_like(clock)
    # Bound instantaneous heart rate even during a very deep sigh. QRS gain
    # continues increasing with chest expansion beyond the ordinary tidal range.
    inst_hr = np.maximum(25.0, hr + rsa * np.clip(expansion, -1, 1) + mayer_amp_bpm * mayer)
    cardiac_cycles = cumulative_trapezoid(inst_hr / 60, clock, initial=0)
    beats = np.interp(np.arange(0.5, cardiac_cycles[-1], 1), cardiac_cycles, clock)
    return beats, expansion, mayer


def _ecg(clock, beats, expansion, mod, noise, rng):
    """A Gaussian P-QRS-T template with breath-linked beat timing and gain."""
    amplitudes = 1 + mod * np.interp(beats, clock, expansion)
    ecg = noise * rng.standard_normal(len(clock))
    for beat, amp in zip(beats, amplitudes):
        lo, hi = clock.searchsorted([beat - .27, beat + .48])
        t = clock[lo:hi] - beat
        for centre, width, height, gain in (
            (-.17, .028, .12, 1), (-.025, .009, -.17, amp),
            (0., .012, 1., amp), (.028, .012, -.25, amp), (.24, .06, .30, 1),
        ):
            ecg[lo:hi] += height * gain * np.exp(-.5 * ((t - centre) / width)**2)
    return ecg


def _ppg(time, volume, clock, beats, vt, noise, rng, *, pmus=None, mayer_clock=None, mayer=None, mayer_amp_bpm=0.0, motion=None):
    """Finger PPG pulse train with RSA, RIAV/pulsus paradoxus, PTT jitter, RIIV and Mayer waves."""
    # Centre around resting volume midpoint so dynamic hyperinflation does not saturate PPG clip bounds.
    vol_mid = float(np.median(volume))
    expansion = 2 * (np.interp(clock, time, volume) - vol_mid) / vt
    exp_beats = np.clip(np.interp(beats, clock, expansion), -1.5, 1.5)
    mayer_ppg = np.interp(clock, mayer_clock, mayer) if (mayer is not None and mayer_clock is not None) else np.zeros_like(clock)
    mayer_beats = np.interp(beats, clock, mayer_ppg)
    if pmus is not None:
        effort_beats = np.clip(np.interp(beats, time, pmus) / 7.5, 0.0, 3.0)
        riav = 0.04 * exp_beats + 0.14 * effort_beats
        ptt_beats = 0.20 + 0.010 * effort_beats - 0.006 * mayer_beats
    else:
        riav = 0.12 * exp_beats
        ptt_beats = 0.20 + 0.008 * exp_beats - 0.006 * mayer_beats
    pulse_amp = np.clip(1.0 - riav, 0.30, 1.45)
    ppg = (-0.15 * np.clip(expansion, -1.5, 1.5)
           - 0.05 * mayer_amp_bpm * mayer_ppg
           + (0.45 * motion if motion is not None else 0.0)
           + noise * rng.standard_normal(len(clock)))
    for beat, amp, ptt in zip(beats, pulse_amp, ptt_beats):
        lo, hi = clock.searchsorted([beat + .02, beat + .75])
        t = clock[lo:hi] - beat
        # Systolic peak (~200 ms dynamic PTT) plus dicrotic diastolic wave (+220 ms).
        ppg[lo:hi] += amp * (
            np.exp(-.5 * ((t - ptt) / .065)**2) + .38 * np.exp(-.5 * ((t - (ptt + .22)) / .10)**2)
        )
    return ppg


def _clock(duration_s, rate):
    grid = np.arange(int(np.ceil(duration_s * rate))) / rate
    return grid[grid < duration_s]


def _synthesize_sensors(
    *,
    time,
    latent_time,
    flow,
    volume,
    belt_source,
    fs,
    duration_s,
    vt_l,
    rate_bpm,
    duty_cycle,
    ac_highpass_hz,
    belt_clip_quantile,
    loose,
    motion_windows,
    mri_tr_s,
    mri_shots_per_tr,
    mri_pe_scale_mm_per_l,
    mri_polarity,
    ecg_fs,
    heart_rate_bpm,
    rsa_amp_bpm,
    mayer_amp_bpm,
    qrs_mod_depth,
    noise_level,
    include_extended,
    pmus,
    rip_chest,
    rip_abdomen,
    flow_fast,
    flow_slow,
    heterogeneity,
    capno_delay_s,
    dead_space_l,
    thermistor_tau_s,
    rng,
):
    """Shared forward sensor translation layer decoupled from the lung core."""
    n = len(time)
    # Pressure is nonlinear in flow, with a fixed transducer zero offset.
    pressure = np.sign(flow[:n]) * flow[:n]**2 + .1
    pressure += noise_level * (vt_l * rate_bpm / (60 * duty_cycle))**2 * rng.standard_normal(n)
    a = np.exp(-2 * np.pi * ac_highpass_hz / fs)
    belt = lfilter([a, -a], [1, -a], belt_source) + noise_level * vt_l * rng.standard_normal(n)
    rail = None if belt_clip_quantile is None else float(np.quantile(belt, belt_clip_quantile))
    clipped = np.zeros(n, bool) if rail is None else belt >= rail
    if rail is not None:
        belt = np.minimum(belt, rail)
    for lo, hi in loose:
        belt[lo:hi] = belt[max(0, lo - 1)]
        clipped[lo:hi] = False

    shot_rate = mri_shots_per_tr / mri_tr_s
    shot_time = _clock(duration_s, shot_rate)
    vol_time = shot_time[::mri_shots_per_tr]
    motion_latent = None
    motion_n = None
    if motion_windows:
        from ._sensors import motion_artifact_wave

        motion_latent = motion_artifact_wave(latent_time, motion_windows, fs)
        motion_n = motion_latent[:n]
    pe = volume * mri_pe_scale_mm_per_l * mri_polarity
    if motion_latent is not None:
        pe = pe + 1.80 * motion_latent
    ecg_time = _clock(duration_s, ecg_fs)
    # Remove steady-state dynamic hyperinflation offset in mechanics/replay mode so
    # RSA and QRS amplitude stay centred instead of saturating against the +1 clip.
    v_floor = float(np.percentile(volume, 5)) if include_extended else 0.0
    beats, expansion, mayer = _cardiac_beats(
        latent_time, volume, ecg_time, vt_l, heart_rate_bpm, rsa_amp_bpm,
        mayer_amp_bpm=mayer_amp_bpm, baseline_volume=v_floor, rng=rng,
    )
    ecg = _ecg(ecg_time, beats, expansion, qrs_mod_depth, noise_level, rng)
    out = {
        "flow_l_s": flow[:n],
        "nasal_pressure": pressure,
        "rip_volume": volume[:n],
        "ac_belt": belt,
        "belt_clip_mask": clipped,
        "belt_upper_rail": rail,
        "mri_vol_time_s": vol_time,
        "mri_vol_pe_mm": np.interp(vol_time, latent_time, pe),
        "mri_subtr_time_s": shot_time,
        "mri_subtr_pe_mm": np.interp(shot_time, latent_time, pe),
        "ecg_time_s": ecg_time,
        "ecg": ecg,
        "ecg_fs": ecg_fs,
    }
    if include_extended:
        from ._sensors import (
            apply_dc_rip_realism,
            bold_rrf_from_volume,
            capnogram_from_flow,
            meg_head_coils_from_volume,
            thermistor_from_flow,
            thoracic_impedance_from_chest,
        )

        rc_obs, ab_obs, rip_obs = apply_dc_rip_realism(
            rip_chest[:n], rip_abdomen[:n], time, fs, beats,
            vt_l=vt_l, noise_level=noise_level, rng=rng,
        )
        out["lung_volume_l"] = volume[:n]
        out["rip_chest_volume"] = rc_obs
        out["rip_abdomen_volume"] = ab_obs
        out["rip_volume"] = rip_obs
        out["ppg"] = _ppg(
            latent_time, volume, time, beats, vt_l, noise_level, rng,
            pmus=pmus, mayer_clock=ecg_time, mayer=mayer, mayer_amp_bpm=mayer_amp_bpm,
            motion=motion_n,
        )
        out["capnogram_mmhg"] = capnogram_from_flow(
            flow[:n], fs, flow_fast=flow_fast, flow_slow=flow_slow,
            heterogeneity=heterogeneity, dead_space_l=dead_space_l,
            delay_s=capno_delay_s, noise_level=noise_level, rng=rng,
        )
        out["thermistor"] = thermistor_from_flow(
            flow[:n], fs, tau_s=thermistor_tau_s, noise_level=noise_level, rng=rng,
        )
        out["thoracic_impedance"] = thoracic_impedance_from_chest(
            rip_chest[:n], time, beats, motion=motion_n, noise_level=noise_level, rng=rng,
        )
        ap, pitch = meg_head_coils_from_volume(
            volume[:n], time, fs, beats, motion=motion_n, noise_level=noise_level, rng=rng,
        )
        out["meg_chpi_ap_mm"] = ap
        out["meg_chpi_pitch_deg"] = pitch
        out["bold_rv_rrf"] = bold_rrf_from_volume(
            volume[:n], time, fs, vol_time, noise_level=noise_level, rng=rng,
        )
    return out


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
    rsa_amp_bpm=6.0,
    mayer_amp_bpm=2.5,
    qrs_mod_depth=0.20,
    capno_delay_s=2.0,
    dead_space_l=0.15,
    thermistor_tau_s=0.70,
    noise_level=0.01,
    seed=0,
):
    """Run any calibrated airflow recording (L/s) through the coupled sensor layer.

    Integrates lung volume (optionally removing slow spirometer drift when
    baseline_correct=True), applies a Konno-Mead ribcage/abdomen split, and
    emits nasal pressure, paired DC RIP, clipped AC belt, MRI phase-encoding
    shifts on volume and shot clocks, chest ECG, and finger PPG.
    """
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
    if (not np.isfinite(capno_delay_s) or capno_delay_s < 0
            or not np.isfinite(dead_space_l) or dead_space_l <= 0
            or not np.isfinite(thermistor_tau_s) or thermistor_tau_s < 0):
        raise ValueError("Expected nonnegative capno_delay_s/thermistor_tau_s and positive dead_space_l")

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

    from ._mechanics import _split_chest_wall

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
        mayer_amp_bpm=mayer_amp_bpm, qrs_mod_depth=qrs_mod_depth,
        noise_level=noise_level, include_extended=True, pmus=None,
        rip_chest=v_rc, rip_abdomen=v_ab,
        flow_fast=None, flow_slow=None, heterogeneity=0.0,
        capno_delay_s=capno_delay_s, dead_space_l=dead_space_l,
        thermistor_tau_s=thermistor_tau_s, rng=rng,
    )
    return {
        "time_s": time,
        "fs": fs,
        **sensors,
    }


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
    braking_tau_s=None,
    ventilation_heterogeneity=None,
    peak_pmus_cmh2o=None,
    rc_fraction=None,
    rc_ab_lag_s=None,
    ar1_phi=None,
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
    capno_delay_s=2.0,
    dead_space_l=0.15,
    thermistor_tau_s=0.70,
    swallow_times_s=(),
):
    """Generate coupled multi-sensor respiratory recordings on shared clocks.

    Supports two waveform engines selected by model:
    - "analytic" (default): exact volume-balanced squared-sine lobes with
      clean zero-flow pause boundaries for unit tests and quickstarts.
    - "mechanics": quiet-rest nonlinear Rohrer-RC lung mechanics with
      asymmetric/volume-dependent resistance, post-inspiratory braking, AR(1)
      breath variability, post-sigh reset, glottic peak holds and swallows, and
      a volume-conserving Konno-Mead ribcage and abdomen chest-wall split.

    All channels share one latent lung-volume trajectory (litres above end
    expiration). Flow and volume are noise-free ground truth; pressure, AC
    belt and ECG have additive sensor noise. MRI is an ideal signed PE shift
    sampled on two clocks, without image registration or head-motion errors.

    Duty cycle is active inspiration / baseline breath duration. Sigh times
    identify the breath containing each time. Holds start at the requested
    sample (nearest 1/fs), lengthen the designated dwell, and may retime the
    neighbouring breath to reach that dwell within physiological timing limits.
    Truth includes complete breaths
    only, with landmarks at zero flow, not the extractor's relative threshold.
    A peak hold at the beginning starts with an already expanded lung.
    Loose belt windows freeze the already clipped belt at its previous value.
    The clip mask excludes these dropouts. Noise is scaled to native
    sensor units. All time arrays start at zero and exclude duration_s.
    """
    if model is None:
        model = "mechanics" if preset is not None else "analytic"
    if model not in ("analytic", "mechanics"):
        raise ValueError("model must be 'analytic' or 'mechanics'")
    if model == "analytic" and preset is not None:
        raise ValueError("preset is only supported with model='mechanics'")

    shared_defaults = {}
    if model == "mechanics" and preset is not None:
        from ._mechanics import PRESET_SHARED_DEFAULTS

        shared_defaults = PRESET_SHARED_DEFAULTS.get(preset, {})
    if rate_bpm is None:
        rate_bpm = shared_defaults.get("rate_bpm", 14.0)
    if rate_sd_bpm is None:
        rate_sd_bpm = shared_defaults.get("rate_sd_bpm", 1.0)
    if vt_l is None:
        vt_l = shared_defaults.get("vt_l", 0.50)
    if vt_cv is None:
        vt_cv = shared_defaults.get("vt_cv", 0.08)
    if rsa_amp_bpm is None:
        rsa_amp_bpm = shared_defaults.get("rsa_amp_bpm", 6.0)
    if mayer_amp_bpm is None:
        mayer_amp_bpm = shared_defaults.get("mayer_amp_bpm", 2.5 if model == "mechanics" else 0.0)

    params = locals().copy()
    positive = dict(duration_s=duration_s, fs=fs, rate_bpm=rate_bpm, vt_l=vt_l,
                    mri_tr_s=mri_tr_s, mri_pe_scale_mm_per_l=mri_pe_scale_mm_per_l,
                    ecg_fs=ecg_fs, heart_rate_bpm=heart_rate_bpm, sigh_scale=sigh_scale)
    nonnegative = dict(rate_sd_bpm=rate_sd_bpm, inh_pause_s=inh_pause_s, exp_pause_s=exp_pause_s,
                       vt_cv=vt_cv, rsa_amp_bpm=rsa_amp_bpm, mayer_amp_bpm=mayer_amp_bpm,
                       capno_delay_s=capno_delay_s, thermistor_tau_s=thermistor_tau_s,
                       noise_level=noise_level)
    positive["dead_space_l"] = dead_space_l
    mech_params = None
    if model == "mechanics":
        from ._mechanics import resolve_mechanics_params

        mech_params = resolve_mechanics_params(preset, {
            "resistance_cmh2o_s_l": resistance_cmh2o_s_l,
            "rohrer_k2": rohrer_k2,
            "compliance_l_cmh2o": compliance_l_cmh2o,
            "exp_resistance_ratio": exp_resistance_ratio,
            "volume_resistance_slope": volume_resistance_slope,
            "braking_tau_s": braking_tau_s,
            "ventilation_heterogeneity": ventilation_heterogeneity,
            "rc_fraction": rc_fraction,
            "rc_ab_lag_s": rc_ab_lag_s,
            "ar1_phi": ar1_phi,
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
    if mech_params is not None:
        if peak_pmus_cmh2o is not None and (not np.isfinite(peak_pmus_cmh2o) or peak_pmus_cmh2o <= 0):
            raise ValueError("peak_pmus_cmh2o must be finite and positive when provided")
        if not 0 < mech_params["rc_fraction"] < 1 or not np.isfinite(mech_params["rc_ab_lag_s"]) or abs(mech_params["rc_ab_lag_s"]) > 1.0:
            raise ValueError("Expected 0 < rc_fraction < 1 and |rc_ab_lag_s| <= 1.0")
        if not np.isfinite(mech_params["ar1_phi"]) or not 0 <= mech_params["ar1_phi"] < 1:
            raise ValueError("ar1_phi must lie in [0, 1)")
        if not 0 <= mech_params["ventilation_heterogeneity"] < 1:
            raise ValueError("ventilation_heterogeneity must lie in [0, 1)")
        if not 0 <= mech_params["periodic_apnoea_frac"] < 0.9:
            raise ValueError("periodic_apnoea_frac must lie in [0, 0.9)")
    if not 0 < duty_cycle < 1 or hold_phase not in ("trough", "peak"):
        raise ValueError("Expected 0 < duty_cycle < 1 and hold_phase of trough or peak")
    if not 0 <= ac_highpass_hz < fs/2:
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
        minimum = max(ip + ep + 4, 2/duty_cycle, (ip + ep + 3)/(1-duty_cycle))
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
        from ._mechanics import simulate_mechanics_core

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
        # Include one extra latent sample to interpolate independent sensor clocks.
        flow = np.zeros(n + 1)
        records = []
        sigh_windows = []
        start = 0
        initial_volume = 0.0
        while start < n:
            rate = np.clip(rng.normal(rate_bpm, rate_sd_bpm), rate_bpm/4, 60*fs/minimum)
            period = max(round(minimum), round(60*fs/rate))
            ti = min(period - ip - ep - 2, max(2, round(period * duty_cycle)))
            te = period - ti - ip - ep
            inh, exp = ip, ep
            if holds:
                anchor, stop = holds[0]
                if anchor < start:
                    raise ValueError("Hold intervals are too close to fit the requested breath phase")
                # Keep at least a quarter of each baseline active phase, with a
                # 250 ms floor where the baseline phase itself permits it.
                min_ti, min_te = (max(2, round(.25 * phase), min(phase, round(.25 * fs)))
                                  for phase in (ti, te))
                if hold_phase == "trough" and anchor <= start + 1.5 * period:
                    holds.pop(0)
                    if anchor == start == 0:  # A hold at onset needs no preceding breath.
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
                elif hold_phase == "peak" and anchor <= start + period + ti/2:
                    holds.pop(0)
                    ti = anchor - start
                    # Leave room for an expiration and the next inspiration if
                    # another peak hold follows closely.
                    if holds:
                        room = holds[0][0] - stop - min_ti
                        if room < min_te:
                            raise ValueError("Peak holds are too close to fit expiration and inspiration")
                        inh = min(ip, max(0, room - te))
                        te = min(te, room - inh)
                        exp = min(ep, room - inh - te)
                    if anchor == start == 0:
                        # The recording starts at the peak of a partial breath.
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
            sigh = bool(np.any((sighs >= start/fs) & (sighs < end/fs)))
            if sigh:
                sigh_windows.append((start/fs, min(end/fs, duration_s)))
            # Lognormal depth variation keeps all tidal volumes positive.
            sigma = np.sqrt(np.log1p(vt_cv**2))
            depth = vt_l * np.exp(rng.normal(-sigma**2/2, sigma)) * (sigh_scale if sigh else 1)
            _lobe(flow, start, insp_end, depth, fs, -.15)
            _lobe(flow, exp_start, exp_end, -depth, fs, .45)
            if end <= duration_s * fs + 1e-12:
                records.append((*np.array([start, insp_end, exp_start, exp_end, end,
                                          end-start, ti, te, inh, exp])/fs, depth, sigh))
            start = end

        volume = initial_volume + cumulative_trapezoid(flow, dx=1/fs, initial=0)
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
        mayer_amp_bpm=mayer_amp_bpm, qrs_mod_depth=qrs_mod_depth, noise_level=noise_level,
        include_extended=(mech is not None),
        pmus=(None if mech is None else mech["pmus"]),
        rip_chest=(None if mech is None else mech["rip_chest"]),
        rip_abdomen=(None if mech is None else mech["rip_abdomen"]),
        flow_fast=(None if mech is None else mech["flow_fast"]),
        flow_slow=(None if mech is None else mech["flow_slow"]),
        heterogeneity=(0.0 if mech_params is None else mech_params["ventilation_heterogeneity"]),
        capno_delay_s=capno_delay_s, dead_space_l=dead_space_l,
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


def _interval(value):
    try:
        start, duration = value.split(":")
        return float(start), float(duration)
    except ValueError:
        raise argparse.ArgumentTypeError("expected START:DURATION in seconds") from None


def _sigh_times(value):
    try:
        return tuple(float(token) for token in value.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError("expected comma-separated sigh times in seconds") from None


def cli_run(argv=None):
    from ._mechanics import MECHANICS_PRESETS

    parser = argparse.ArgumentParser(prog="neuroresp simulate", description=__doc__,
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--out", type=Path, required=True, help="Directory for the simulated recordings")
    parser.add_argument("--model", choices=("analytic", "mechanics"), default=None,
                        help="Waveform engine: analytic lobes (default) or nonlinear RC + Konno-Mead mechanics")
    parser.add_argument("--preset", choices=tuple(MECHANICS_PRESETS), default=None,
                        help="Named physiology, lung-mechanics, or sleep preset (implies --model mechanics)")
    parser.add_argument("--resistance", dest="resistance_cmh2o_s_l", type=float, default=None,
                        help="Inspiratory linear airway resistance R1 in cmH2O*s/L (mechanics model)")
    parser.add_argument("--rohrer-k2", type=float, default=None,
                        help="Quadratic Rohrer resistance R2 in cmH2O*s^2/L^2 (mechanics model)")
    parser.add_argument("--compliance", dest="compliance_l_cmh2o", type=float, default=None,
                        help="Respiratory system compliance C in L/cmH2O (mechanics model)")
    parser.add_argument("--exp-resistance-ratio", type=float, default=None,
                        help="Expiratory-to-inspiratory resistance ratio R_exp/R_insp (mechanics model)")
    parser.add_argument("--volume-resistance-slope", type=float, default=None,
                        help="Inverse-volume resistance gain near FRC for bronchoconstriction (mechanics model)")
    parser.add_argument("--braking-tau-s", type=float, default=None,
                        help="Post-inspiratory muscle relaxation time constant in s (mechanics model)")
    parser.add_argument("--ventilation-heterogeneity", type=float, default=None,
                        help="Two-unit parallel lung heterogeneity in [0, 1) for shark-fin capnography (mechanics model)")
    parser.add_argument("--capno-delay-s", type=float, default=2.0,
                        help="Sidestream capnography tubing transport delay in s (0 for mainstream)")
    parser.add_argument("--dead-space-l", type=float, default=0.15,
                        help="Anatomical dead space volume in litres for capnogram washout")
    parser.add_argument("--thermistor-tau-s", type=float, default=0.70,
                        help="Sleep-lab nasal/oral thermistor thermal lag in seconds")
    parser.add_argument("--peak-pmus", dest="peak_pmus_cmh2o", type=float, default=None,
                        help="Fixed baseline peak P_mus in cmH2O; overrides vt_l calibration (mechanics model)")
    parser.add_argument("--rc-fraction", type=float, default=None,
                        help="Ribcage share of total chest-wall volume (mechanics model)")
    parser.add_argument("--rc-ab-lag-s", type=float, default=None,
                        help="Ribcage lead relative to abdomen in seconds (mechanics model)")
    parser.add_argument("--ar1-phi", type=float, default=None,
                        help="Breath-to-breath AR(1) persistence in [0, 1) (mechanics model)")
    parser.add_argument("--drift-amp-frac", type=float, default=None,
                        help="Minute-scale slow ventilation drift fraction (mechanics model)")
    parser.add_argument("--post-sigh-pause-s", type=float, default=None,
                        help="Extra post-sigh expiratory pause in seconds (mechanics model)")
    parser.add_argument("--post-sigh-scale", type=float, default=None,
                        help="Drive scale applied to the recovery breath after a sigh (mechanics model)")
    parser.add_argument("--periodic-cycle-s", type=float, default=None,
                        help="Cheyne-Stokes waxing-waning cycle period in seconds (mechanics model)")
    parser.add_argument("--periodic-apnoea-frac", type=float, default=None,
                        help="Central apnoea fraction of each periodic cycle (mechanics model)")
    parser.add_argument("--obstructive", dest="obstructive_intervals_s", type=_interval, action="append",
                        metavar="START:DURATION", help="Obstructive apnoea window in seconds (repeatable, mechanics model)")
    parser.add_argument("--swallow-times", dest="swallow_times_s", type=_sigh_times, default=(),
                        help="Comma-separated swallow times in seconds causing ~0.6 s glottic pauses (mechanics model)")
    parser.add_argument("--duration-s", type=float, default=180., help="Recording length in seconds")
    parser.add_argument("--fs", type=float, default=100., help="Airway and belt sampling frequency in Hz")
    parser.add_argument("--rate-bpm", type=float, default=None, help="Mean breathing rate in breaths/min (default 14 or preset)")
    parser.add_argument("--rate-sd-bpm", type=float, default=None, help="Between-breath rate SD (default 1 or preset)")
    parser.add_argument("--duty-cycle", type=float, default=.40, help="Active inspiratory fraction")
    parser.add_argument("--inh-pause-s", type=float, default=.15, help="End-inspiratory pause in seconds")
    parser.add_argument("--exp-pause-s", type=float, default=.40, help="End-expiratory pause in seconds")
    parser.add_argument("--vt-l", type=float, default=None, help="Mean tidal volume in litres (default 0.50 or preset)")
    parser.add_argument("--vt-cv", type=float, default=None, help="Tidal volume coefficient of variation (default 0.08 or preset)")
    parser.add_argument("--sigh-times", dest="sigh_times_s", type=_sigh_times, default=(),
                        help="Comma-separated times selecting breaths to deepen")
    parser.add_argument("--sigh-scale", type=float, default=2.2, help="Sigh depth multiplier")
    parser.add_argument("--hold", dest="hold_intervals_s", type=_interval, action="append",
                        metavar="START:DURATION", help="Hold window in seconds (repeatable)")
    parser.add_argument("--hold-phase", choices=("trough", "peak"), default="trough")
    parser.add_argument("--ac-highpass-hz", type=float, default=.05, help="AC belt high-pass cutoff")
    parser.add_argument("--belt-clip-quantile", type=float, help="Clip the AC belt at this quantile")
    parser.add_argument("--loose", dest="loose_intervals_s", type=_interval, action="append",
                        metavar="START:DURATION", help="Freeze the AC belt in this window (repeatable)")
    parser.add_argument("--motion", dest="motion_intervals_s", type=_interval, action="append",
                        metavar="START:DURATION", help="Head fidget/movement window hitting MRI, MEG, PPG, and impedance (repeatable)")
    parser.add_argument("--mri-tr-s", type=float, default=1.5, help="Volume repetition time in seconds")
    parser.add_argument("--mri-shots-per-tr", type=int, default=8, help="Shot samples per volume")
    parser.add_argument("--mri-pe-scale", dest="mri_pe_scale_mm_per_l", type=float, default=1.2,
                        help="Phase-encoding displacement in mm per litre")
    parser.add_argument("--mri-polarity", type=int, choices=(-1, 1), default=1)
    parser.add_argument("--ecg-fs", type=float, default=500., help="ECG sampling frequency in Hz")
    parser.add_argument("--heart-rate-bpm", type=float, default=68., help="Baseline heart rate in beats/min")
    parser.add_argument("--rsa-amp-bpm", type=float, default=None, help="Breath-linked heart rate amplitude (default 6 or preset)")
    parser.add_argument("--mayer-amp-bpm", type=float, default=None,
                        help="Broadband ~0.1 Hz Mayer-wave HR amplitude in bpm (default 0 analytic, 2.5 mechanics)")
    parser.add_argument("--qrs-mod-depth", type=float, default=.20, help="Fractional QRS gain modulation")
    parser.add_argument("--noise-level", type=float, default=.01, help="Relative sensor noise")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--no-plot", action="store_true", help="Skip overview.png")
    parser.set_defaults(hold_intervals_s=[], loose_intervals_s=[], obstructive_intervals_s=[], motion_intervals_s=[])
    params = vars(parser.parse_args(argv))
    out = params.pop("out")
    plot = not params.pop("no_plot")
    sim = simulate_respiration(**params)
    out.mkdir(parents=True, exist_ok=True)
    sim["truth"].to_csv(out / "truth.tsv", sep="\t", index=False)
    for filename, clock, column, values in (
        ("flow", "time_s", "flow_l_s", "flow_l_s"),
        ("nasal_pressure", "time_s", "nasal_pressure", "nasal_pressure"),
        ("mri_subtr", "mri_subtr_time_s", "pe_mm", "mri_subtr_pe_mm"),
        ("mri_vol", "mri_vol_time_s", "pe_mm", "mri_vol_pe_mm"),
    ):
        pd.DataFrame({"time_s": sim[clock], column: sim[values]}).to_csv(out / f"{filename}.csv", index=False)
    for desc, signal, units in (("rip", "rip_volume", "L"), ("acbelt", "ac_belt", "arbitrary units")):
        stem = f"sub-sim_task-rest_desc-{desc}_physio"
        pd.Series(sim[signal]).to_csv(out / (stem + ".tsv.gz"), index=False, header=False)
        meta = {"Columns": ["respiratory"], "StartTime": 0., "SamplingFrequency": sim["fs"],
                "respiratory": {"Units": units}}
        if desc == "acbelt" and sim["belt_upper_rail"] is not None:
            meta["UpperRail"] = sim["belt_upper_rail"]
        (out / (stem + ".json")).write_text(json.dumps(meta, indent=2) + "\n")
    if sim["params"]["model"] == "mechanics":
        dual_stem = "sub-sim_task-rest_desc-ripdual_physio"
        pd.DataFrame({
            "chest": sim["rip_chest_volume"],
            "abdomen": sim["rip_abdomen_volume"],
        }).to_csv(out / (dual_stem + ".tsv.gz"), sep="\t", index=False, header=False)
        dual_meta = {
            "Columns": ["chest", "abdomen"],
            "StartTime": 0.0,
            "SamplingFrequency": sim["fs"],
            "chest": {"Units": "L"},
            "abdomen": {"Units": "L"},
        }
        (out / (dual_stem + ".json")).write_text(json.dumps(dual_meta, indent=2) + "\n")
        pd.DataFrame({
            "time_s": sim["time_s"],
            "pmus_cmh2o": sim["pmus_cmh2o"],
            "alveolar_pressure_cmh2o": sim["alveolar_pressure_cmh2o"],
            "rip_chest_l": sim["rip_chest_volume"],
            "rip_abdomen_l": sim["rip_abdomen_volume"],
        }).to_csv(out / "mechanics.csv", index=False)
        pd.DataFrame({"time_s": sim["time_s"], "ppg": sim["ppg"]}).to_csv(out / "ppg.csv", index=False)
        pd.DataFrame({
            "time_s": sim["time_s"],
            "capnogram_mmhg": sim["capnogram_mmhg"],
            "thermistor": sim["thermistor"],
            "thoracic_impedance": sim["thoracic_impedance"],
            "meg_chpi_ap_mm": sim["meg_chpi_ap_mm"],
            "meg_chpi_pitch_deg": sim["meg_chpi_pitch_deg"],
        }).to_csv(out / "sensors_extra.csv", index=False)
        pd.DataFrame({
            "time_s": sim["mri_vol_time_s"],
            "bold_rv_rrf": sim["bold_rv_rrf"],
        }).to_csv(out / "bold_rrf.csv", index=False)
    np.savez_compressed(out / "ecg.npz", ecg=sim["ecg"], fs_ecg=sim["ecg_fs"])
    (out / "metadata.json").write_text(json.dumps(sim["params"], indent=2) + "\n")
    if plot:
        from .report import save_simulation_figure
        save_simulation_figure(sim, out / "overview.png")
    print(out)
    return 0
