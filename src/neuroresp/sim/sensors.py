"""Forward physiological and neuroimaging sensor adapters.

Each adapter reads only the physiological state variables its real instrument
couples to (flow, volume, two-unit flows, ribcage excursion, cardiac beat times)
without depending on nibabel or MNE.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.signal import fftconvolve, lfilter


def _clock(duration_s: float, rate: float) -> np.ndarray:
    grid = np.arange(int(np.ceil(duration_s * rate))) / rate
    return grid[grid < duration_s]


def motion_artifact_wave(time: np.ndarray, windows: list[tuple[int, int]], fs: float) -> np.ndarray:
    """Smooth non-respiratory head-fidget / movement envelope inside motion windows."""
    wave = np.zeros(len(time), dtype=float)
    for lo, hi in windows:
        lo_c = max(0, min(len(time), lo))
        hi_c = max(lo_c, min(len(time), hi))
        if hi_c <= lo_c + 1:
            continue
        t_rel = (np.arange(hi_c - lo_c, dtype=float)) / fs
        dur = max(1.0 / fs, (hi_c - lo_c - 1) / fs)
        u = t_rel / dur
        env = np.sin(np.pi * u) ** 2
        wave[lo_c:hi_c] += env * (0.45 + 0.70 * np.sin(2.0 * np.pi * 0.65 * t_rel))
    return wave


def apply_dc_rip_realism(
    v_rc: np.ndarray,
    v_ab: np.ndarray,
    time: np.ndarray,
    fs: float,
    beats: np.ndarray,
    *,
    v_total: np.ndarray | None = None,
    vt_l: float,
    noise_level: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Add gentle viscoelastic strap creep, ~3 mL cardiogenic ripple, and sensor noise to DC RIP.

    Returns (rip_chest, rip_abdomen, rip_sum) conserving rip_chest + rip_abdomen == rip_sum.
    Inactive when noise_level == 0 so exact unit-test invariants remain clean.
    """
    if noise_level <= 0.0:
        return v_rc, v_ab, (v_rc + v_ab if v_total is None else v_total)
    a_creep = math.exp(-(1.0 / fs) / 4.0)
    rc_slow = lfilter([1.0 - a_creep], [1.0, -a_creep], v_rc)
    ab_slow = lfilter([1.0 - a_creep], [1.0, -a_creep], v_ab)
    rc_out = v_rc - 0.035 * rc_slow + 0.015 * ab_slow
    ab_out = v_ab - 0.035 * ab_slow - 0.015 * rc_slow
    cardiac = np.zeros(len(time), dtype=float)
    for beat in beats:
        lo, hi = time.searchsorted([beat + 0.02, beat + 0.35])
        t_b = time[lo:hi] - beat
        cardiac[lo:hi] -= 0.003 * np.exp(-0.5 * ((t_b - 0.13) / 0.045) ** 2)
    rc_out = rc_out + cardiac + (0.25 * noise_level * vt_l) * rng.standard_normal(len(time))
    ab_out = ab_out + (0.25 * noise_level * vt_l) * rng.standard_normal(len(time))
    return rc_out, ab_out, rc_out + ab_out


def _mayer_wave(clock: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Zero-mean unit-SD broadband vasomotor wave centred near 0.10 Hz (0.075-0.125 Hz)."""
    freqs = np.linspace(0.075, 0.125, 9)
    weights = np.exp(-0.5 * ((freqs - 0.10) / 0.014) ** 2)
    weights /= np.sqrt(0.5 * np.sum(weights ** 2))
    phases = rng.uniform(0.0, 2.0 * np.pi, size=len(freqs))
    wave = np.sum(weights[:, None] * np.sin(2.0 * np.pi * freqs[:, None] * clock[None, :] + phases[:, None]), axis=0)
    return np.clip(wave, -2.5, 2.5)


def _cardiac_beats(
    time: np.ndarray,
    volume: np.ndarray,
    clock: np.ndarray,
    vt: float,
    hr: float,
    rsa: float,
    mayer_amp_bpm: float = 0.0,
    baseline_volume: float = 0.0,
    rng: np.random.Generator | None = None,
    ectopic_rate_per_min: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Shared cardiac beat clock with breath-linked RSA and optional ~0.1 Hz Mayer waves."""
    expansion = 2 * (np.interp(clock, time, volume) - baseline_volume) / vt - 1
    mayer = _mayer_wave(clock, rng) if (mayer_amp_bpm > 0.0 and rng is not None) else np.zeros_like(clock)
    inst_hr = np.maximum(25.0, hr + rsa * np.clip(expansion, -1, 1) + mayer_amp_bpm * mayer)
    cardiac_cycles = cumulative_trapezoid(inst_hr / 60, clock, initial=0)
    beats = np.interp(np.arange(0.5, cardiac_cycles[-1], 1), cardiac_cycles, clock)
    if not np.isfinite(ectopic_rate_per_min) or ectopic_rate_per_min < 0:
        raise ValueError("ectopic_rate_per_min must be finite and nonnegative")
    if ectopic_rate_per_min > 0:
        rng = np.random.default_rng() if rng is None else rng
        i = 1
        while i < len(beats) - 1:
            rr = beats[i] - beats[i - 1]
            if rng.random() < -np.expm1(-(ectopic_rate_per_min / 60) * rr):
                # Advance one beat; the next sinus beat stays on its original clock.
                beats[i] -= rng.uniform(.25, .40) * rr
                i += 1
            i += 1
    return beats, expansion, mayer


def _ecg(
    clock: np.ndarray,
    beats: np.ndarray,
    expansion: np.ndarray,
    mod: float,
    noise: float,
    rng: np.random.Generator,
) -> np.ndarray:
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
            ecg[lo:hi] += height * gain * np.exp(-.5 * ((t - centre) / width) ** 2)
    return ecg


def _ppg(
    time: np.ndarray,
    volume: np.ndarray,
    clock: np.ndarray,
    beats: np.ndarray,
    vt: float,
    noise: float,
    rng: np.random.Generator,
    *,
    pmus: np.ndarray | None = None,
    mayer_clock: np.ndarray | None = None,
    mayer: np.ndarray | None = None,
    mayer_amp_bpm: float = 0.0,
    ppg_pwa_scale: float = 1.0,
    motion: np.ndarray | None = None,
) -> np.ndarray:
    """Finger PPG pulse train with RSA, tunable RIAV/PWA, PTT jitter, RIIV and Mayer waves."""
    vol_mid = float(np.median(volume))
    expansion = 2 * (np.interp(clock, time, volume) - vol_mid) / vt
    exp_beats = np.clip(np.interp(beats, clock, expansion), -1.5, 1.5)
    mayer_ppg = np.interp(clock, mayer_clock, mayer) if (mayer is not None and mayer_clock is not None) else np.zeros_like(clock)
    mayer_beats = np.interp(beats, clock, mayer_ppg)
    if pmus is not None:
        effort_beats = np.clip(np.interp(beats, time, pmus) / 7.5, 0.0, 3.0)
        riav = ppg_pwa_scale * (0.020 * exp_beats + 0.070 * effort_beats)
        ptt_beats = 0.20 + 0.010 * effort_beats - 0.006 * mayer_beats
    else:
        riav = ppg_pwa_scale * (0.055 * exp_beats)
        ptt_beats = 0.20 + 0.008 * exp_beats - 0.006 * mayer_beats
    pulse_amp = np.clip(1.0 - riav, 0.30, 1.45)
    ppg = (
        -0.08 * np.clip(expansion, -1.5, 1.5)
        - 0.05 * mayer_amp_bpm * mayer_ppg
        + (0.45 * motion if motion is not None else 0.0)
        + noise * rng.standard_normal(len(clock))
    )
    for beat, amp, ptt in zip(beats, pulse_amp, ptt_beats):
        lo, hi = clock.searchsorted([beat + .02, beat + .75])
        t = clock[lo:hi] - beat
        ppg[lo:hi] += amp * (
            np.exp(-.5 * ((t - ptt) / .065) ** 2) + .38 * np.exp(-.5 * ((t - (ptt + .22)) / .10) ** 2)
        )
    return ppg


def capnogram_from_flow(
    flow: np.ndarray,
    fs: float,
    *,
    flow_fast: np.ndarray | None = None,
    flow_slow: np.ndarray | None = None,
    heterogeneity: float = 0.0,
    dead_space_l: float = 0.15,
    delay_s: float = 2.0,
    mixing_tau_s: float = 0.20,
    etco2_mmhg: float = 38.0,
    noise_level: float = 0.01,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Simulate a mouth/sidestream CO2 capnogram (mmHg) via a branched dead-space tree."""
    q = np.asarray(flow, dtype=float)
    n = len(q)
    dt = 1.0 / fs
    mouth_co2 = np.zeros(n, dtype=float)

    def _advect(tube: np.ndarray, dv_bin: float, dv: float, p_in: float) -> float:
        m = len(tube)
        if dv > 0.0:
            steps = int(dv // dv_bin)
            if steps >= m:
                tube[:] = p_in
            else:
                if steps > 0:
                    tube[steps:] = tube[:-steps]
                    tube[:steps] = p_in
                rem = (dv - steps * dv_bin) / dv_bin
                if rem > 0.0:
                    tube[1:] = (1.0 - rem) * tube[1:] + rem * tube[:-1]
                    tube[0] = (1.0 - rem) * tube[0] + rem * p_in
        elif dv < 0.0:
            edv = -dv
            steps = int(edv // dv_bin)
            if steps >= m:
                tube[:] = p_in
            else:
                if steps > 0:
                    tube[:-steps] = tube[steps:]
                    tube[-steps:] = p_in
                rem = (edv - steps * dv_bin) / dv_bin
                if rem > 0.0:
                    tube[:-1] = (1.0 - rem) * tube[:-1] + rem * tube[1:]
                    tube[-1] = (1.0 - rem) * tube[-1] + rem * p_in
        return float(tube[0])

    has_units = (
        flow_fast is not None
        and flow_slow is not None
        and len(flow_fast) >= n
        and len(flow_slow) >= n
    )
    qf_arr = np.asarray(flow_fast[:n], dtype=float) if has_units else 0.5 * q
    qs_arr = np.asarray(flow_slow[:n], dtype=float) if has_units else 0.5 * q
    qf_list = qf_arr.tolist()
    qs_list = qs_arr.tolist()
    v_dead = max(dead_space_l, 0.02)
    h_eff = max(0.0, float(heterogeneity)) if has_units else 0.0

    n_trach, n_br = 12, 10
    dv_trach = (0.40 * v_dead) / n_trach
    trach = np.zeros(n_trach, dtype=float)
    br_fast = np.zeros(n_br, dtype=float)
    br_slow = np.zeros(n_br, dtype=float)
    h_clip = min(h_eff, 0.75)
    dv_br_fast = (0.30 * v_dead * (1.0 + 0.5 * h_clip)) / n_br
    dv_br_slow = (0.30 * v_dead * (1.0 - 0.5 * h_clip)) / n_br
    p_fast_base = etco2_mmhg - 3.5 * h_clip
    p_slow_base = etco2_mmhg + 22.0 * h_eff
    cum_exp_v = 0.0
    for i in range(n):
        qf, qs = qf_list[i], qs_list[i]
        dv_tot = (qf + qs) * dt
        if dv_tot > 0.0:
            cum_exp_v = 0.0
        elif dv_tot < 0.0:
            cum_exp_v += -dv_tot
        grad = -0.5 + 1.0 * min(1.0, cum_exp_v / 0.50)
        p_fast = p_fast_base + grad
        p_slow = p_slow_base + grad

        if dv_tot > 0.0:
            _advect(trach, dv_trach, dv_tot, 0.0)
        carina_in = float(trach[-1])

        c_f = _advect(br_fast, dv_br_fast, qf * dt, carina_in if qf > 0.0 else p_fast)
        c_s = _advect(br_slow, dv_br_slow, qs * dt, carina_in if qs > 0.0 else p_slow)

        if dv_tot < 0.0:
            ef = max(0.0, -qf)
            es = max(0.0, -qs)
            tot = ef + es
            carina_mix = (ef * c_f + es * c_s) / tot if tot > 1e-9 else carina_in
            mouth_co2[i] = _advect(trach, dv_trach, dv_tot, carina_mix)
        else:
            mouth_co2[i] = float(trach[0])

    if mixing_tau_s > 0.0:
        alpha = math.exp(-dt / mixing_tau_s)
        mouth_co2 = lfilter([1.0 - alpha], [1.0, -alpha], mouth_co2)

    shift = max(0, round(delay_s * fs))
    if shift > 0:
        delayed = np.zeros_like(mouth_co2)
        if shift < n:
            delayed[shift:] = mouth_co2[:-shift]
        mouth_co2 = delayed

    if noise_level > 0.0 and rng is not None:
        mouth_co2 = mouth_co2 + (noise_level * 0.4 * etco2_mmhg) * rng.standard_normal(n)
    return np.maximum(0.0, mouth_co2)


def thermistor_from_flow(
    flow: np.ndarray,
    fs: float,
    *,
    tau_s: float = 0.70,
    noise_level: float = 0.01,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Sleep-lab nasal/oral thermal flow probe with slow first-order lag (~0.7 s)."""
    q = np.asarray(flow, dtype=float)
    if tau_s > 0.0:
        alpha = math.exp(-(1.0 / fs) / tau_s)
        therm = lfilter([1.0 - alpha], [1.0, -alpha], q)
    else:
        therm = q.copy()
    scale = float(max(0.2, np.std(q)))
    if noise_level > 0.0 and rng is not None:
        therm = therm + (noise_level * scale) * rng.standard_normal(len(q))
    return therm


def thoracic_impedance_from_chest(
    rip_chest: np.ndarray,
    time: np.ndarray,
    beats: np.ndarray,
    *,
    motion: np.ndarray | None = None,
    ohm_per_l: float = 1.4,
    cardiac_ohm: float = 0.025,
    noise_level: float = 0.01,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Hospital bedside ECG-lead impedance pneumography (Ohms) with cardiogenic ripple."""
    chest = np.asarray(rip_chest, dtype=float)
    z = ohm_per_l * (chest - float(np.median(chest)))
    for beat in beats:
        lo, hi = time.searchsorted([beat + 0.02, beat + 0.42])
        t = time[lo:hi] - beat
        z[lo:hi] -= cardiac_ohm * np.exp(-0.5 * ((t - 0.14) / 0.06) ** 2)
    if motion is not None:
        z = z + 0.35 * motion
    if noise_level > 0.0 and rng is not None:
        z = z + (noise_level * 0.5) * rng.standard_normal(len(time))
    return z


def meg_head_coils_from_volume(
    volume: np.ndarray,
    time: np.ndarray,
    fs: float,
    beats: np.ndarray,
    *,
    motion: np.ndarray | None = None,
    ap_mm_per_l: float = 0.22,
    pitch_deg_per_l: float = 0.14,
    noise_level: float = 0.01,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Continuous MEG head-coil AP translation (mm) and pitch nodding (deg)."""
    vol = np.asarray(volume, dtype=float)
    v_rel = vol - float(np.median(vol))
    ap = ap_mm_per_l * v_rel
    alpha = math.exp(-(1.0 / fs) / 0.06)
    pitch = pitch_deg_per_l * lfilter([1.0 - alpha], [1.0, -alpha], v_rel)
    for beat in beats:
        lo, hi = time.searchsorted([beat + 0.05, beat + 0.40])
        t = time[lo:hi] - beat
        pulse = np.exp(-0.5 * ((t - 0.16) / 0.05) ** 2)
        ap[lo:hi] += 0.015 * pulse
        pitch[lo:hi] += 0.010 * pulse
    if motion is not None:
        ap = ap + 1.40 * motion
        pitch = pitch + 1.20 * motion
    if noise_level > 0.0 and rng is not None:
        drift_scale = min(1.0, noise_level / 0.01)
        a_d = math.exp(-(1.0 / fs) / 30.0)
        drift_ap = lfilter([math.sqrt(1.0 - a_d * a_d)], [1.0, -a_d], rng.standard_normal(len(time)))
        drift_pi = lfilter([math.sqrt(1.0 - a_d * a_d)], [1.0, -a_d], rng.standard_normal(len(time)))
        ap = ap + (0.025 * drift_scale) * drift_ap + (noise_level * 0.15) * rng.standard_normal(len(time))
        pitch = pitch + (0.018 * drift_scale) * drift_pi + (noise_level * 0.10) * rng.standard_normal(len(time))
    return ap, pitch


def bold_rrf_from_volume(
    volume: np.ndarray,
    time: np.ndarray,
    fs: float,
    vol_time: np.ndarray,
    *,
    noise_level: float = 0.01,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Delayed cortical BOLD CO2 wave (% signal) from rolling 6 s RV * Birn RRF."""
    vol = np.asarray(volume, dtype=float)
    rv_fs = 2.0
    grid = np.arange(0.0, time[-1] + 0.5 / fs, 1.0 / rv_fs)
    v_grid = np.interp(grid, time, vol)
    win = max(3, round(6.0 * rv_fs))
    pad = win // 2
    padded = np.pad(v_grid, (pad, win - 1 - pad), mode="edge")
    csum = np.cumsum(np.insert(padded, 0, 0.0))
    csum2 = np.cumsum(np.insert(padded * padded, 0, 0.0))
    mean = (csum[win:] - csum[:-win]) / win
    var = np.maximum(0.0, (csum2[win:] - csum2[:-win]) / win - mean * mean)
    rv = np.sqrt(var)
    rv_centred = rv - float(np.median(rv))

    kt = np.arange(0.0, 40.0 + 1e-9, 1.0 / rv_fs)
    rrf = 0.6 * (kt ** 2.1) * np.exp(-kt / 1.6) - 0.0023 * (kt ** 3.54) * np.exp(-kt / 4.25)
    rrf /= max(1e-9, float(np.max(np.abs(rrf))))
    bold_grid = fftconvolve(rv_centred, rrf)[:len(grid)] / rv_fs
    bold = 1.6 * np.interp(vol_time, grid, bold_grid)
    if noise_level > 0.0 and rng is not None:
        bold = bold + (noise_level * 2.0) * rng.standard_normal(len(vol_time))
    return bold


def _synthesize_sensors(
    *,
    time: np.ndarray,
    latent_time: np.ndarray,
    flow: np.ndarray,
    volume: np.ndarray,
    belt_source: np.ndarray,
    fs: float,
    duration_s: float,
    vt_l: float,
    rate_bpm: float,
    duty_cycle: float,
    ac_highpass_hz: float,
    belt_clip_quantile: float | None,
    loose: list[tuple[int, int]],
    motion_windows: list[tuple[int, int]],
    mri_tr_s: float,
    mri_shots_per_tr: int,
    mri_pe_scale_mm_per_l: float,
    mri_polarity: int,
    ecg_fs: float,
    heart_rate_bpm: float,
    ectopic_rate_per_min: float,
    rsa_amp_bpm: float,
    mayer_amp_bpm: float,
    qrs_mod_depth: float,
    ppg_pwa_scale: float,
    oral_leak_frac: float,
    noise_level: float,
    include_extended: bool,
    pmus: np.ndarray | None,
    rip_chest: np.ndarray | None,
    rip_abdomen: np.ndarray | None,
    flow_fast: np.ndarray | None,
    flow_slow: np.ndarray | None,
    heterogeneity: float,
    capno_delay_s: float,
    dead_space_l: float,
    etco2_mmhg: float,
    thermistor_tau_s: float,
    rng: np.random.Generator,
) -> dict:
    """Shared forward sensor translation layer decoupled from the lung core."""
    n = len(time)
    nasal_flow = (1.0 - oral_leak_frac) * flow[:n]
    pressure = np.sign(nasal_flow) * nasal_flow ** 2 + .1
    pressure += noise_level * (vt_l * rate_bpm / (60 * duty_cycle)) ** 2 * rng.standard_normal(n)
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
        motion_latent = motion_artifact_wave(latent_time, motion_windows, fs)
        motion_n = motion_latent[:n]
    pe = volume * mri_pe_scale_mm_per_l * mri_polarity
    if motion_latent is not None:
        pe = pe + 1.80 * motion_latent
    ecg_time = _clock(duration_s, ecg_fs)
    v_floor = float(np.percentile(volume, 5)) if include_extended else 0.0
    beats, expansion, mayer = _cardiac_beats(
        latent_time, volume, ecg_time, vt_l, heart_rate_bpm, rsa_amp_bpm,
        mayer_amp_bpm=mayer_amp_bpm, baseline_volume=v_floor, rng=rng, ectopic_rate_per_min=ectopic_rate_per_min,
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
        rc_obs, ab_obs, rip_obs = apply_dc_rip_realism(
            rip_chest[:n], rip_abdomen[:n], time, fs, beats,
            v_total=volume[:n], vt_l=vt_l, noise_level=noise_level, rng=rng,
        )
        out["lung_volume_l"] = volume[:n]
        out["rip_chest_volume"] = rc_obs
        out["rip_abdomen_volume"] = ab_obs
        out["rip_volume"] = rip_obs
        out["ppg"] = _ppg(
            latent_time, volume, time, beats, vt_l, noise_level, rng,
            pmus=pmus, mayer_clock=ecg_time, mayer=mayer, mayer_amp_bpm=mayer_amp_bpm,
            ppg_pwa_scale=ppg_pwa_scale, motion=motion_n,
        )
        out["capnogram_mmhg"] = capnogram_from_flow(
            flow[:n], fs, flow_fast=flow_fast, flow_slow=flow_slow,
            heterogeneity=heterogeneity, dead_space_l=dead_space_l,
            delay_s=capno_delay_s, etco2_mmhg=etco2_mmhg,
            noise_level=noise_level, rng=rng,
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
