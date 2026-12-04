"""Forward physiological and neuroimaging sensor adapters.

Each adapter reads only the physiological state variables its real instrument
couples to (flow, volume, two-unit flows, ribcage excursion, cardiac beat times)
without depending on nibabel or MNE.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.signal import fftconvolve, lfilter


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
        # Smooth Hann-squared envelope carrying a postural step plus ~0.65 Hz nodding.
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
    vt_l: float,
    noise_level: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Add gentle viscoelastic strap creep, ~3 mL cardiogenic ripple, and sensor noise to DC RIP.

    Returns (rip_chest, rip_abdomen, rip_sum) conserving rip_chest + rip_abdomen == rip_sum.
    Inactive when noise_level == 0 so exact unit-test invariants remain clean.
    """
    if noise_level <= 0.0:
        return v_rc, v_ab, v_rc + v_ab
    # Subtle ~3.5% elastic-band stress relaxation (tau ~ 4 s) plus slight opposite internal shift.
    a_creep = math.exp(-(1.0 / fs) / 4.0)
    rc_slow = lfilter([1.0 - a_creep], [1.0, -a_creep], v_rc)
    ab_slow = lfilter([1.0 - a_creep], [1.0, -a_creep], v_ab)
    rc_out = v_rc - 0.035 * rc_slow + 0.015 * ab_slow
    ab_out = v_ab - 0.035 * ab_slow - 0.015 * rc_slow
    # Tiny ~3 mL systolic cardiogenic micro-ripple on chest wall (visible during breath holds).
    cardiac = np.zeros(len(time), dtype=float)
    for beat in beats:
        lo, hi = time.searchsorted([beat + 0.02, beat + 0.35])
        t_b = time[lo:hi] - beat
        cardiac[lo:hi] -= 0.003 * np.exp(-0.5 * ((t_b - 0.13) / 0.045) ** 2)
    rc_out = rc_out + cardiac + (0.25 * noise_level * vt_l) * rng.standard_normal(len(time))
    ab_out = ab_out + (0.25 * noise_level * vt_l) * rng.standard_normal(len(time))
    return rc_out, ab_out, rc_out + ab_out


def capnogram_from_flow(
    flow: np.ndarray,
    fs: float,
    *,
    flow_fast: np.ndarray | None = None,
    flow_slow: np.ndarray | None = None,
    heterogeneity: float = 0.0,
    dead_space_l: float = 0.15,
    delay_s: float = 2.0,
    mixing_tau_s: float = 0.12,
    etco2_mmhg: float = 38.0,
    noise_level: float = 0.01,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Simulate a mouth/sidestream CO2 capnogram (mmHg) via a branched dead-space tree.

    Total anatomical dead space (dead_space_l, default 0.15 L) is partitioned into
    a shared upper-airway trachea (40%) feeding parallel fast and slow bronchial
    trees (30% each). Healthy homogeneous lungs (heterogeneity=0) clear both
    branches in sync and emit a flat ~38 mmHg Phase III square wave. Under
    ventilation heterogeneity (heterogeneity > 0), the fast unobstructed branch
    clears first with lower CO2 while the slow constricted branch clears later
    with higher CO2, producing a mechanistic rising Phase III 'shark-fin' slope.
    """
    q = np.asarray(flow, dtype=float)
    n = len(q)
    dt = 1.0 / fs
    mouth_co2 = np.zeros(n, dtype=float)

    def _advect(tube: np.ndarray, dv_bin: float, dv: float, p_in: float) -> float:
        """1D upwind advection along a dead-space tube (bin 0 = proximal/mouth)."""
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

    # Unified branched conducting tree (40% shared trachea + 30% fast + 30% slow)
    # keeps capnogram continuous at heterogeneity -> 0 and handles pendelluft cleanly.
    n_trach, n_br = 12, 10
    dv_trach = (0.40 * v_dead) / n_trach
    trach = np.zeros(n_trach, dtype=float)
    br_fast = np.zeros(n_br, dtype=float)
    br_slow = np.zeros(n_br, dtype=float)
    # Keep fast-unit CO2 bounded at extreme heterogeneity so hyperventilated regions
    # do not drop unrealistically while slow constricted regions accumulate CO2.
    h_clip = min(h_eff, 0.75)
    # Bronchoconstriction narrows luminal dead-space volume in the slow branch while
    # preserving exact total dead space (0.40 + 0.30*(1+0.5h) + 0.30*(1-0.5h) == 1.0).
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
        # Subtle physiological V/Q gradient (~1 mmHg) persists even at heterogeneity=0.
        grad = -0.5 + 1.0 * min(1.0, cum_exp_v / 0.50)
        p_fast = p_fast_base + grad
        p_slow = p_slow_base + grad

        if dv_tot > 0.0:
            _advect(trach, dv_trach, dv_tot, 0.0)
        carina_in = float(trach[-1])

        # Advect each branch by its own flow sign (naturally supports pendelluft).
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

    # Axial dispersion + sidestream gas-cell mixing low-pass filter.
    if mixing_tau_s > 0.0:
        alpha = math.exp(-dt / mixing_tau_s)
        mouth_co2 = lfilter([1.0 - alpha], [1.0, -alpha], mouth_co2)

    # Sidestream tubing transport delay (0 s for mainstream capnography).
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
    cardiac_ohm: float = 0.08,
    noise_level: float = 0.01,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Hospital bedside ECG-lead impedance pneumography (Ohms) with cardiogenic ripple."""
    chest = np.asarray(rip_chest, dtype=float)
    z = ohm_per_l * (chest - float(np.median(chest)))
    # Systolic blood ejection briefly lowers thoracic impedance (~140 ms post R-peak).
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
    # Pitch nodding lags chest volume slightly (~60 ms neck/pillow compliance).
    alpha = math.exp(-(1.0 / fs) / 0.06)
    pitch = pitch_deg_per_l * lfilter([1.0 - alpha], [1.0, -alpha], v_rel)
    # Subtle ballistocardiographic micro-nod synced to the cardiac beat clock.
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
        # Scale postural drift smoothly to zero as noise_level -> 0 (full drift at >= 0.01).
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
    # Resample volume onto a 2 Hz working grid to compute rolling 6 s RV cheaply.
    rv_fs = 2.0
    grid = np.arange(0.0, time[-1] + 0.5 / fs, 1.0 / rv_fs)
    v_grid = np.interp(grid, time, vol)
    win = max(3, round(6.0 * rv_fs))
    pad = win // 2
    padded = np.pad(v_grid, (pad, win - 1 - pad), mode="edge")
    # Rolling 6 s standard deviation (Chang & Glover 2009 RV).
    csum = np.cumsum(np.insert(padded, 0, 0.0))
    csum2 = np.cumsum(np.insert(padded * padded, 0, 0.0))
    mean = (csum[win:] - csum[:-win]) / win
    var = np.maximum(0.0, (csum2[win:] - csum2[:-win]) / win - mean * mean)
    rv = np.sqrt(var)
    rv_centred = rv - float(np.median(rv))

    # Birn et al. (2008) Respiration Response Function over 0..40 s.
    kt = np.arange(0.0, 40.0 + 1e-9, 1.0 / rv_fs)
    rrf = 0.6 * (kt ** 2.1) * np.exp(-kt / 1.6) - 0.0023 * (kt ** 3.54) * np.exp(-kt / 4.25)
    rrf /= max(1e-9, float(np.max(np.abs(rrf))))
    bold_grid = fftconvolve(rv_centred, rrf)[:len(grid)] / rv_fs
    # Scale to realistic resting % BOLD (~0.8% per 0.10 L RV excursion).
    bold = 1.6 * np.interp(vol_time, grid, bold_grid)
    if noise_level > 0.0 and rng is not None:
        bold = bold + (noise_level * 2.0) * rng.standard_normal(len(vol_time))
    return bold

