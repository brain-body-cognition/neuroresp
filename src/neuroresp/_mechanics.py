"""Quiet-rest nonlinear RC lung mechanics and Konno-Mead chest-wall core.

Zero neuroimaging imports: this module emits pure physiological states
(P_mus, airway flow, lung volume, alveolar pressure, ribcage and abdomen
volumes, and ground-truth breath landmarks) that downstream sensor adapters
translate into peripheral, cardiac, or imaging recordings.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from scipy.optimize import brentq

_MECHANICS_TRUTH_COLUMNS = (
    "start_s", "insp_end_s", "exp_start_s", "exp_end_s", "end_s",
    "duration_s", "ti_s", "te_active_s", "inh_pause_s", "exp_pause_s", "vt_l", "is_sigh",
    "drive_start_s", "drive_peak_s", "peak_pmus_cmh2o", "end_exp_volume_l",
    "tptef_te", "rc_ab_phase_deg",
)

_BASE_QUIET_REST: dict[str, float] = {
    "resistance_cmh2o_s_l": 4.0,
    "rohrer_k2": 1.5,
    "compliance_l_cmh2o": 0.10,
    "exp_resistance_ratio": 1.0,
    "volume_resistance_slope": 0.0,
    "braking_tau_s": 0.44,
    "ventilation_heterogeneity": 0.0,
    "rc_fraction": 0.40,
    "rc_ab_lag_s": -0.16,
    "ar1_phi": 0.35,
    "drift_amp_frac": 0.06,
    "post_sigh_pause_s": 0.50,
    "post_sigh_scale": 0.85,
    "periodic_cycle_s": 0.0,
    "periodic_apnoea_frac": 0.25,
    "obstructive_period_s": 0.0,
    "obstructive_duration_s": 12.0,
}

# Named physiology, lung-mechanics, and sleep parameter sets.
# All regimes use open-loop prescribed drive or event timing rather than
# closed-loop chemoreflex or Starling pharyngeal collapse models.
MECHANICS_PRESETS: dict[str, dict[str, float]] = {
    "quiet_rest": {**_BASE_QUIET_REST},
    "seated_rest": {**_BASE_QUIET_REST, "rc_fraction": 0.60, "rc_ab_lag_s": 0.06},
    "slow_deep": {**_BASE_QUIET_REST, "braking_tau_s": 0.65, "rc_fraction": 0.35, "rc_ab_lag_s": -0.18},
    "fast_stressed": {**_BASE_QUIET_REST, "braking_tau_s": 0.22, "rc_fraction": 0.55, "rc_ab_lag_s": 0.04},
    "healthy_ageing": {**_BASE_QUIET_REST, "compliance_l_cmh2o": 0.11, "rc_fraction": 0.45, "rc_ab_lag_s": -0.14},
    "mild_bronchoconstriction": {
        **_BASE_QUIET_REST,
        "resistance_cmh2o_s_l": 6.5, "rohrer_k2": 2.0, "exp_resistance_ratio": 1.35,
        "volume_resistance_slope": 1.0, "braking_tau_s": 0.28, "ventilation_heterogeneity": 0.35,
        "rc_fraction": 0.48, "rc_ab_lag_s": -0.22,
    },
    "moderate_bronchoconstriction": {
        **_BASE_QUIET_REST,
        "resistance_cmh2o_s_l": 9.5, "rohrer_k2": 2.5, "exp_resistance_ratio": 1.45,
        "volume_resistance_slope": 2.0, "braking_tau_s": 0.20, "ventilation_heterogeneity": 0.60,
        "rc_fraction": 0.55, "rc_ab_lag_s": -0.28,
    },
    "restrictive_stiff": {
        **_BASE_QUIET_REST,
        "resistance_cmh2o_s_l": 3.5, "compliance_l_cmh2o": 0.042, "braking_tau_s": 0.22,
        "rc_fraction": 0.52, "rc_ab_lag_s": -0.08,
    },
    "air_trapping": {
        **_BASE_QUIET_REST,
        "resistance_cmh2o_s_l": 8.5, "rohrer_k2": 2.5, "compliance_l_cmh2o": 0.16,
        "exp_resistance_ratio": 1.55, "volume_resistance_slope": 1.8, "braking_tau_s": 0.18,
        "ventilation_heterogeneity": 0.50, "rc_fraction": 0.56, "rc_ab_lag_s": -0.26,
    },
    "nrem_sleep": {
        **_BASE_QUIET_REST,
        "resistance_cmh2o_s_l": 4.8, "braking_tau_s": 0.48, "ar1_phi": 0.55, "drift_amp_frac": 0.02,
    },
    "rem_sleep": {
        **_BASE_QUIET_REST,
        "resistance_cmh2o_s_l": 4.5, "braking_tau_s": 0.30, "rc_fraction": 0.28,
        "rc_ab_lag_s": -0.24, "ar1_phi": 0.15, "drift_amp_frac": 0.08,
    },
    "cheyne_stokes": {
        **_BASE_QUIET_REST,
        "braking_tau_s": 0.35, "periodic_cycle_s": 48.0, "periodic_apnoea_frac": 0.25,
        "drift_amp_frac": 0.02,
    },
    "obstructive_apnoea": {
        **_BASE_QUIET_REST,
        "resistance_cmh2o_s_l": 6.0, "exp_resistance_ratio": 1.20, "braking_tau_s": 0.32,
        "rc_fraction": 0.42, "rc_ab_lag_s": -0.20,
        "obstructive_period_s": 40.0, "obstructive_duration_s": 12.0,
    },
}

# Optional physiological defaults for top-level rate/depth/cardiac arguments when
# the caller leaves them unspecified (None). Explicit arguments always override.
PRESET_SHARED_DEFAULTS: dict[str, dict[str, float]] = {
    "slow_deep": {"rate_bpm": 6.0, "rate_sd_bpm": 0.35, "vt_l": 0.85, "vt_cv": 0.05, "rsa_amp_bpm": 11.0},
    "fast_stressed": {"rate_bpm": 22.0, "rate_sd_bpm": 1.6, "vt_l": 0.36, "vt_cv": 0.10, "rsa_amp_bpm": 4.0},
    "healthy_ageing": {"rate_bpm": 14.0, "vt_l": 0.46, "rsa_amp_bpm": 0.8, "mayer_amp_bpm": 3.0},
    "restrictive_stiff": {"rate_bpm": 22.0, "rate_sd_bpm": 0.8, "vt_l": 0.32, "vt_cv": 0.06},
    "nrem_sleep": {"rate_bpm": 12.0, "rate_sd_bpm": 0.25, "vt_l": 0.46, "vt_cv": 0.03, "rsa_amp_bpm": 5.5},
    "rem_sleep": {"rate_bpm": 16.0, "rate_sd_bpm": 2.8, "vt_l": 0.38, "vt_cv": 0.24, "rsa_amp_bpm": 4.5},
    "cheyne_stokes": {"rate_bpm": 15.0, "rate_sd_bpm": 0.4, "vt_l": 0.48, "vt_cv": 0.04, "rsa_amp_bpm": 3.5},
    "obstructive_apnoea": {"rate_bpm": 14.0, "rate_sd_bpm": 0.6, "vt_l": 0.48, "vt_cv": 0.06, "rsa_amp_bpm": 4.0},
}


def resolve_mechanics_params(preset: str | None, overrides: dict[str, float | None]) -> dict[str, float]:
    """Resolve mechanics parameters from an optional preset plus explicit overrides."""
    base_name = "quiet_rest" if preset is None else preset
    if base_name not in MECHANICS_PRESETS:
        names = ", ".join(MECHANICS_PRESETS)
        raise ValueError(f"Unknown mechanics preset {preset!r}; expected one of: {names}")
    resolved = dict(MECHANICS_PRESETS[base_name])
    for key, val in overrides.items():
        if val is not None:
            resolved[key] = float(val)
    return resolved


def _effective_resistance(
    dp: float,
    volume: float,
    r1: float,
    exp_ratio: float,
    vol_slope: float,
) -> float:
    """Phase- and low-volume-dependent linear resistance R_eff(V, sign(dp))."""
    r_phase = r1 if dp >= 0.0 else r1 * exp_ratio
    if vol_slope == 0.0:
        return r_phase
    v_pos = max(0.0, volume)
    return r_phase * (1.0 + vol_slope * math.exp(-v_pos / 0.22))


def _flow_from_state(
    pmus: float,
    volume: float,
    inv_c: float,
    r1: float,
    r2: float,
    exp_ratio: float,
    vol_slope: float,
    vol_scale: float = 1.0,
) -> float:
    """Solve R_eff(V, Q)*Q + R2*|Q|*Q = P_mus - V/C without cancellation as R2 -> 0."""
    dp = pmus - volume * inv_c
    if dp == 0.0:
        return 0.0
    r_eff = _effective_resistance(dp, volume * vol_scale, r1, exp_ratio, vol_slope)
    a = abs(dp)
    mag = 2.0 * a / (r_eff + math.sqrt(r_eff * r_eff + 4.0 * r2 * a))
    return mag if dp > 0.0 else -mag


def _breath_drive_value(elapsed: float, ti: float, te: float, pmax: float, braking_tau: float) -> float:
    """C1 smooth inspiratory effort (0..ti) with raised-cosine post-inspiratory braking."""
    if elapsed <= 0.0 or elapsed >= ti + te or pmax <= 0.0:
        return 0.0
    if elapsed <= ti:
        u = elapsed / ti
        return 0.5 * pmax * (1.0 - math.cos(math.pi * (u ** 0.60)))
    if braking_tau <= 0.0 or te <= 0.0:
        return 0.0
    s = elapsed - ti
    t_brake = min(te, 2.5 * braking_tau)
    if s >= t_brake:
        return 0.0
    return 0.5 * pmax * (1.0 + math.cos(math.pi * s / t_brake))


def _split_chest_wall(
    volume: np.ndarray,
    flow: np.ndarray,
    fs: float,
    rc_fraction: float,
    rc_ab_lag_s: float,
    *,
    pmus: np.ndarray | None = None,
    glottis_closed: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Volume-conserving Konno-Mead split: V_rc + V_ab == V at every sample."""
    has_paradox = (
        pmus is not None
        and glottis_closed is not None
        and bool(np.any(glottis_closed & (pmus > 0.0)))
    )
    if rc_ab_lag_s == 0.0 and not has_paradox:
        return rc_fraction * volume, (1.0 - rc_fraction) * volume
    gain = rc_fraction * (1.0 - rc_fraction) * rc_ab_lag_s
    tau_cw = max(0.06, 0.5 * abs(rc_ab_lag_s)) if rc_ab_lag_s != 0.0 else 0.06
    alpha = math.exp(-(1.0 / fs) / tau_cw)
    u = np.zeros_like(volume)
    u_val = 0.0
    q_list = flow.tolist()
    p_list = pmus.tolist() if has_paradox else None
    c_list = glottis_closed.tolist() if has_paradox else None
    for i in range(1, len(volume)):
        target = gain * 0.5 * (q_list[i - 1] + q_list[i])
        if has_paradox and c_list[i] and p_list[i] > 0.0:
            # Occluded inspiratory effort draws the ribcage inward while pushing the
            # abdomen outward (180 deg paradoxical opposition with V_rc + V_ab == V).
            target -= 0.020 * p_list[i]
        u_val = alpha * u_val + (1.0 - alpha) * target
        u[i] = u_val
    return rc_fraction * volume + u, (1.0 - rc_fraction) * volume - u


def _glottic_conductance(glottis_closed: np.ndarray, fs: float, release_s: float = 0.06) -> np.ndarray:
    """Smooth glottic aperture factor in [0, 1] with ~60 ms raised-cosine opening."""
    n = len(glottis_closed)
    g = np.where(glottis_closed, 0.0, 1.0)
    ramp_n = round(release_s * fs)
    if ramp_n <= 1 or not np.any(glottis_closed):
        return g
    closed = glottis_closed
    releases = np.flatnonzero(closed[:-1] & ~closed[1:]) + 1
    for r_idx in releases:
        hi = min(n, r_idx + ramp_n)
        for k in range(r_idx, hi):
            if closed[k]:
                break
            u = (k - r_idx + 0.5) / ramp_n
            g[k] = min(g[k], 0.5 * (1.0 - math.cos(math.pi * u)))
    return g


def solve_lung_mechanics(
    pmus: np.ndarray,
    glottis_closed: np.ndarray,
    fs: float,
    *,
    resistance_cmh2o_s_l: float = 4.0,
    rohrer_k2: float = 1.5,
    compliance_l_cmh2o: float = 0.10,
    exp_resistance_ratio: float = 1.0,
    volume_resistance_slope: float = 0.0,
    ventilation_heterogeneity: float = 0.0,
    rc_fraction: float = 0.40,
    rc_ab_lag_s: float = 0.08,
    initial_volume: float = 0.0,
) -> dict[str, np.ndarray]:
    """Forward lung and chest-wall solver decoupled from breath-drive generation.

    Any neural drive trajectory P_mus(t) (stochastic quiet rest or an external
    learned sequence generator) can be passed here to obtain coupled flow,
    volume, alveolar pressure, and ribcage/abdomen compartments.
    """
    pmus = np.asarray(pmus, dtype=float)
    glottis_closed = np.asarray(glottis_closed, dtype=bool)
    n = len(pmus)
    dt = 1.0 / fs
    r1 = float(resistance_cmh2o_s_l)
    r2 = float(rohrer_k2)
    comp = float(compliance_l_cmh2o)
    exp_ratio = float(exp_resistance_ratio)
    vol_slope = float(volume_resistance_slope)
    het = float(ventilation_heterogeneity)
    inv_c = 1.0 / comp

    def _integrate_unit(
        r1_u: float, r2_u: float, inv_c_u: float, v0: float, vol_scale: float,
        er_u: float, vs_u: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        min_tau = min(r1_u, r1_u * er_u) / inv_c_u
        substeps = max(1, math.ceil(max(500.0, 20.0 / min_tau) / fs))
        h_step = dt / substeps
        vol = [0.0] * n
        v = float(v0)
        vol[0] = v
        for i in range(n - 1):
            g0 = g_list[i]
            g1 = g_list[i + 1]
            if g0 == 0.0 and g1 == 0.0:
                vol[i + 1] = v
                continue
            p0 = p_list[i]
            dp_step = (p_list[i + 1] - p0) / substeps
            dg_step = (g1 - g0) / substeps
            for s in range(substeps):
                pa = p0 + dp_step * s
                pm = pa + 0.5 * dp_step
                pb = pa + dp_step
                ga = g0 + dg_step * s
                gm = ga + 0.5 * dg_step
                gb = ga + dg_step
                k1 = ga * _flow_from_state(pa, v, inv_c_u, r1_u, r2_u, er_u, vs_u, vol_scale)
                k2 = gm * _flow_from_state(pm, v + 0.5 * h_step * k1, inv_c_u, r1_u, r2_u, er_u, vs_u, vol_scale)
                k3 = gm * _flow_from_state(pm, v + 0.5 * h_step * k2, inv_c_u, r1_u, r2_u, er_u, vs_u, vol_scale)
                k4 = gb * _flow_from_state(pb, v + h_step * k3, inv_c_u, r1_u, r2_u, er_u, vs_u, vol_scale)
                v += (h_step / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            vol[i + 1] = v
        v_arr = np.asarray(vol, dtype=float)
        dp_arr = pmus - v_arr * inv_c_u
        r_phase = np.where(dp_arr >= 0.0, r1_u, r1_u * er_u)
        vp_arr = np.maximum(v_arr * vol_scale, 0.0)
        r_eff_u = r_phase * (1.0 + vs_u * np.exp(-vp_arr / 0.22))
        abs_dp = np.abs(dp_arr)
        q_arr = g_arr * np.sign(dp_arr) * (2.0 * abs_dp / (r_eff_u + np.sqrt(r_eff_u * r_eff_u + 4.0 * r2_u * abs_dp)))
        q_arr[glottis_closed] = 0.0
        return v_arr, q_arr, r_eff_u

    p_list = pmus.tolist()
    g_arr = _glottic_conductance(glottis_closed, fs)
    g_list = g_arr.tolist()

    if het <= 0.0:
        volume, flow, r_eff = _integrate_unit(r1, r2, inv_c, initial_volume, 1.0, exp_ratio, vol_slope)
        flow_fast = 0.5 * flow
        flow_slow = 0.5 * flow
    else:
        # Two parallel RC units sharing P_mus(t) and total compliance C (each C/2):
        # reduces identically to the single-unit lung as heterogeneity -> 0.
        r1_fast = 2.0 * r1 * (1.0 - 0.72 * het)
        r1_slow = 2.0 * r1 * (1.0 + 2.20 * het)
        er_fast = 1.0 + (exp_ratio - 1.0) * (1.0 - het)
        er_slow = 1.0 + (exp_ratio - 1.0) * (1.0 + het)
        vs_fast = vol_slope * (1.0 - het)
        vs_slow = vol_slope * (1.0 + het)
        r2_u = 4.0 * r2
        inv_c_u = 2.0 * inv_c
        v_fast, flow_fast, r_fast = _integrate_unit(r1_fast, r2_u, inv_c_u, 0.5 * initial_volume, 2.0, er_fast, vs_fast)
        v_slow, flow_slow, r_slow = _integrate_unit(r1_slow, r2_u, inv_c_u, 0.5 * initial_volume, 2.0, er_slow, vs_slow)
        volume = v_fast + v_slow
        flow = flow_fast + flow_slow
        r_eff = (r_fast * r_slow) / (r_fast + r_slow)

    v_rc, v_ab = _split_chest_wall(
        volume, flow, fs, rc_fraction, rc_ab_lag_s,
        pmus=pmus, glottis_closed=glottis_closed,
    )
    # In two-unit mode (equal unit compliance C/2), V/C - P_mus is the mean alveolar pressure.
    alveolar_pressure = volume * inv_c - pmus
    return {
        "pmus": pmus,
        "flow": flow,
        "flow_fast": flow_fast,
        "flow_slow": flow_slow,
        "volume": volume,
        "alveolar_pressure": alveolar_pressure,
        "rip_chest": v_rc,
        "rip_abdomen": v_ab,
        "r_eff": r_eff,
    }


def _calibrate_peak_pmus(
    vt_l: float,
    period_s: float,
    duty_cycle: float,
    r1: float,
    r2: float,
    compliance: float,
    exp_ratio: float,
    vol_slope: float,
    ventilation_heterogeneity: float,
    braking_tau: float,
) -> float:
    """Find baseline peak P_mus (cmH2O) whose steady-state excursion equals vt_l."""
    cal_fs = 100.0
    ti = period_s * duty_cycle
    te = period_s - ti
    n_cycles = 5
    n_per = max(8, round(period_s * cal_fs))
    n_total = n_cycles * n_per + 1
    t_cycle = np.arange(n_per) / cal_fs
    unit = np.array([_breath_drive_value(float(t), ti, te, 1.0, braking_tau) for t in t_cycle])
    unit_series = np.zeros(n_total, dtype=float)
    for k in range(n_cycles):
        unit_series[k * n_per:(k + 1) * n_per] = unit
    closed = np.zeros(n_total, dtype=bool)

    def delivered_vt(pmax: float) -> float:
        out = solve_lung_mechanics(
            pmax * unit_series, closed, cal_fs,
            resistance_cmh2o_s_l=r1, rohrer_k2=r2, compliance_l_cmh2o=compliance,
            exp_resistance_ratio=exp_ratio, volume_resistance_slope=vol_slope,
            ventilation_heterogeneity=ventilation_heterogeneity,
            rc_ab_lag_s=0.0,
        )
        last = out["volume"][(n_cycles - 1) * n_per:]
        return float(np.max(last) - np.min(last))

    lo = 0.0
    hi = max(vt_l / compliance, 1.0)
    while delivered_vt(hi) < vt_l and hi < 500.0:
        hi *= 2.0
    if delivered_vt(hi) < vt_l:
        return hi
    return float(brentq(lambda p: delivered_vt(p) - vt_l, lo, hi, xtol=1e-4, rtol=1e-4, maxiter=24))


def _phase_angle_deg(v_rc: np.ndarray, v_ab: np.ndarray) -> float:
    """Lissajous phase angle in degrees (positive when ribcage leads abdomen)."""
    rc = v_rc - np.mean(v_rc)
    ab = v_ab - np.mean(v_ab)
    rc_sd = float(np.std(rc))
    ab_sd = float(np.std(ab))
    if rc_sd <= 1e-12 or ab_sd <= 1e-12:
        return 0.0
    r = float(np.clip(np.mean(rc * ab) / (rc_sd * ab_sd), -1.0, 1.0))
    angle = math.degrees(math.acos(r))
    area = float(np.sum(rc[:-1] * np.diff(ab) - ab[:-1] * np.diff(rc)))
    return angle if area >= 0.0 else -angle


def _extract_mechanics_truth(
    flow: np.ndarray,
    volume: np.ndarray,
    v_rc: np.ndarray,
    v_ab: np.ndarray,
    breaths_meta: list[dict],
    fs: float,
    duration_s: float,
) -> pd.DataFrame:
    """Extract airway-referenced ground-truth breath landmarks from simulated mechanics."""
    n = len(flow)
    records = []
    onsets = []
    for meta in breaths_meta:
        s_idx = meta["drive_start"]
        e_idx = min(n - 1, meta["drive_end"])
        seg = flow[s_idx:e_idx + 1]
        pos = np.flatnonzero(seg > 1e-6)
        onsets.append(s_idx + int(pos[0]) if len(pos) else s_idx)

    for idx, meta in enumerate(breaths_meta):
        end_idx = onsets[idx + 1] if idx + 1 < len(breaths_meta) else meta["drive_end"]
        if end_idx > round(duration_s * fs) or end_idx >= n:
            continue
        start_idx = onsets[idx]
        if end_idx <= start_idx + 3:
            continue

        search_hi = min(end_idx, meta["hold_start"] + 1 if meta["hold_start"] is not None else end_idx)
        seg_q = flow[start_idx:search_hi + 1]
        if np.max(seg_q) <= 1e-6:
            continue
        peak_q_rel = int(np.argmax(seg_q))
        if meta["hold_start"] is not None:
            insp_end_idx = meta["hold_start"]
            exp_start_idx = min(end_idx, meta["hold_end"])
        else:
            after_peak = flow[start_idx + peak_q_rel:end_idx + 1]
            nonpos = np.flatnonzero(after_peak <= 0.0)
            insp_end_idx = start_idx + peak_q_rel + (int(nonpos[0]) if len(nonpos) else len(after_peak) - 1)
            exp_start_idx = insp_end_idx

        exp_q = -flow[exp_start_idx:end_idx + 1]
        peak_exp = float(np.max(exp_q)) if len(exp_q) else 0.0
        if peak_exp > 1e-6:
            floor = max(0.02, 0.05 * peak_exp)
            active = np.flatnonzero(exp_q >= floor)
            exp_end_idx = exp_start_idx + int(active[-1]) if len(active) else exp_start_idx
            t_pef_rel = int(np.argmax(exp_q))
            te_total = max(1, end_idx - exp_start_idx)
            tptef_te = float(t_pef_rel / te_total)
        else:
            exp_end_idx = exp_start_idx
            tptef_te = float("nan")

        vt_l = float(trapezoid(np.maximum(flow[start_idx:insp_end_idx + 1], 0.0), dx=1.0 / fs))
        phase_deg = _phase_angle_deg(v_rc[start_idx:end_idx + 1], v_ab[start_idx:end_idx + 1])

        start_s = start_idx / fs
        insp_end_s = insp_end_idx / fs
        exp_start_s = exp_start_idx / fs
        exp_end_s = exp_end_idx / fs
        end_s = end_idx / fs
        records.append((
            start_s, insp_end_s, exp_start_s, exp_end_s, end_s,
            end_s - start_s, insp_end_s - start_s, exp_end_s - exp_start_s,
            exp_start_s - insp_end_s, end_s - exp_end_s,
            vt_l, bool(meta["is_sigh"]),
            meta["drive_start"] / fs, meta["drive_peak"] / fs,
            float(meta["peak_pmus"]), float(volume[end_idx]),
            tptef_te, phase_deg,
        ))
    return pd.DataFrame(records, columns=_MECHANICS_TRUTH_COLUMNS)


def simulate_mechanics_core(
    *,
    n: int,
    fs: float,
    duration_s: float,
    rate_bpm: float,
    rate_sd_bpm: float,
    duty_cycle: float,
    vt_l: float,
    vt_cv: float,
    sighs: np.ndarray,
    sigh_scale: float,
    swallows: np.ndarray,
    holds: list[tuple[int, int]],
    hold_phase: str,
    obstructive_windows: list[tuple[int, int]],
    resistance_cmh2o_s_l: float,
    rohrer_k2: float,
    compliance_l_cmh2o: float,
    exp_resistance_ratio: float,
    volume_resistance_slope: float,
    braking_tau_s: float,
    ventilation_heterogeneity: float,
    peak_pmus_cmh2o: float | None,
    rc_fraction: float,
    rc_ab_lag_s: float,
    ar1_phi: float,
    drift_amp_frac: float,
    post_sigh_pause_s: float,
    post_sigh_scale: float,
    periodic_cycle_s: float,
    periodic_apnoea_frac: float,
    obstructive_period_s: float,
    obstructive_duration_s: float,
    rng: np.random.Generator,
) -> dict:
    """Build quiet-rest AR(1) neural drive P_mus(t), solve RC mechanics, and split chest wall."""
    base_period_s = 60.0 / rate_bpm
    if peak_pmus_cmh2o is None:
        base_pmax = _calibrate_peak_pmus(
            vt_l, base_period_s, duty_cycle,
            resistance_cmh2o_s_l, rohrer_k2, compliance_l_cmh2o,
            exp_resistance_ratio, volume_resistance_slope, ventilation_heterogeneity,
            braking_tau_s,
        )
    else:
        base_pmax = float(peak_pmus_cmh2o)

    minimum = max(4, math.ceil(2.0 / duty_cycle), math.ceil(3.0 / (1.0 - duty_cycle)))
    if 60.0 * fs / rate_bpm < minimum:
        raise ValueError("Breath period is too short for the duty cycle and sample rate")

    pmus = np.zeros(n + 1, dtype=float)
    glottis_closed = np.zeros(n + 1, dtype=bool)
    sigh_windows: list[tuple[float, float]] = []
    breaths_meta: list[dict] = []
    holds_queue = list(holds)

    # Build occluded upper-airway intervals from explicit windows or repeating schedule.
    occ_windows = list(obstructive_windows)
    next_auto_occ_s = (0.35 * obstructive_period_s) if (
        not occ_windows and obstructive_period_s > 0.0 and obstructive_duration_s > 0.0
    ) else None
    occ_dur_samples = round(obstructive_duration_s * fs)

    start = 0
    initial_volume = 0.0
    sigma = math.sqrt(math.log1p(vt_cv * vt_cv))
    innov_scale = math.sqrt(max(0.0, 1.0 - ar1_phi * ar1_phi))
    z_rate = float(rng.standard_normal())
    z_amp = float(rng.standard_normal())
    # Broadband Ornstein-Uhlenbeck slow drift (~50 s correlation time) avoids
    # narrow sinusoidal peaks in slow RV over multi-minute recordings.
    tau_drift_s = 50.0
    d_rate = float(rng.standard_normal())
    d_amp = float(rng.standard_normal())
    prev_start_s = 0.0
    prev_was_sigh = False
    arousal_breaths_left = 0
    post_sigh_pause_samples = round(post_sigh_pause_s * fs)

    while start < n:
        if start > 0:
            z_rate = ar1_phi * z_rate + innov_scale * float(rng.standard_normal())
            z_amp = ar1_phi * z_amp + innov_scale * float(rng.standard_normal())
            dt_breath = (start / fs) - prev_start_s
            a_ou = math.exp(-dt_breath / tau_drift_s)
            s_ou = math.sqrt(max(0.0, 1.0 - a_ou * a_ou))
            d_rate = a_ou * d_rate + s_ou * float(rng.standard_normal())
            d_amp = a_ou * d_amp + s_ou * float(rng.standard_normal())
        t_start_s = start / fs
        prev_start_s = t_start_s
        rate_drift = (1.0 + 0.5 * drift_amp_frac * max(-2.5, min(2.5, d_rate))) if rate_sd_bpm > 0.0 else 1.0
        amp_drift = (1.0 + drift_amp_frac * max(-2.5, min(2.5, d_amp))) if vt_cv > 0.0 else 1.0
        rate = float(np.clip(rate_bpm * rate_drift + rate_sd_bpm * z_rate, rate_bpm / 4.0, 60.0 * fs / minimum))
        period = max(round(minimum), round(60.0 * fs / rate))
        ti = min(period - 2, max(2, round(period * duty_cycle)))
        te = period - ti
        hold_start = None
        hold_end = None

        if holds_queue:
            anchor, stop = holds_queue[0]
            if anchor < start:
                raise ValueError("Hold intervals are too close to fit the requested breath phase")
            min_ti, min_te = (max(2, round(0.25 * phase), min(phase, round(0.25 * fs))) for phase in (ti, te))
            if hold_phase == "trough" and anchor <= start + 1.5 * period:
                holds_queue.pop(0)
                if anchor == start == 0:
                    start = stop
                    continue
                available = anchor - start
                if available < min_ti + min_te:
                    raise ValueError("Trough hold is too close to fit inspiration and expiration")
                ti = min(available - min_te, max(min_ti, round(available * duty_cycle)))
                te = available - ti + (stop - anchor)
            elif hold_phase == "peak" and anchor <= start + period + ti / 2:
                holds_queue.pop(0)
                if holds_queue:
                    room = holds_queue[0][0] - stop - min_ti
                    if room < min_te:
                        raise ValueError("Peak holds are too close to fit expiration and inspiration")
                    te = min(te, room)
                if anchor == start == 0:
                    initial_volume = vt_l
                    glottis_closed[0:min(stop, n + 1)] = True
                    start = stop + te
                    continue
                ti = anchor - start
                if ti < min_ti:
                    raise ValueError("Peak hold is too close to fit inspiration")
                hold_start = anchor
                hold_end = stop

        end = (hold_end + te) if hold_start is not None else (start + ti + te)
        # Snap repeating obstructive occlusions to end-expiratory breath onset (FRC).
        if next_auto_occ_s is not None and (start / fs) >= next_auto_occ_s and (start / fs) < duration_s - 2.0:
            hi_occ = min(n, start + occ_dur_samples)
            if hi_occ > start + 2:
                occ_windows.append((start, hi_occ))
            next_auto_occ_s = (start / fs) + obstructive_period_s
        sigh = bool(np.any((sighs >= start / fs) & (sighs < end / fs)))
        if sigh:
            if hold_start is None and post_sigh_pause_samples > 0:
                max_extra = (holds_queue[0][0] - end - ti) if holds_queue else post_sigh_pause_samples
                extra = max(0, min(post_sigh_pause_samples, max_extra))
                te += extra
                end += extra
            sigh_windows.append((start / fs, min(end / fs, duration_s)))

        recovery = post_sigh_scale if (prev_was_sigh and not sigh) else 1.0
        drive_scale = amp_drift * math.exp(-0.5 * sigma * sigma + sigma * z_amp) * (sigh_scale if sigh else recovery)

        # Prescribed Cheyne-Stokes waxing-and-waning periodic drive with central apnoeas.
        if periodic_cycle_s > 0.0:
            t_mid_s = (start + 0.5 * period) / fs
            phi = (t_mid_s % periodic_cycle_s) / periodic_cycle_s
            active_frac = max(0.05, 1.0 - periodic_apnoea_frac)
            if phi >= active_frac:
                drive_scale = 0.0
            else:
                drive_scale *= 1.60 * math.sin(math.pi * phi / active_frac)

        # Escalating effort during occluded obstructive apnoea, followed by arousal recovery gasps.
        in_occ = None
        mid_idx = min(n, start + ti // 2)
        for lo, hi in occ_windows:
            if lo <= mid_idx < hi:
                in_occ = (lo, hi)
                break
        if in_occ is not None:
            prog = (mid_idx - in_occ[0]) / max(1, in_occ[1] - in_occ[0])
            drive_scale *= 1.15 + 0.85 * prog
            arousal_breaths_left = 2
        elif arousal_breaths_left > 0:
            drive_scale *= 1.65 if arousal_breaths_left == 2 else 1.30
            arousal_breaths_left -= 1

        pmax = base_pmax * drive_scale

        ti_s = ti / fs
        te_s = te / fs
        if hold_start is not None:
            hi_insp = min(hold_start, n + 1)
            for idx in range(start, hi_insp):
                u = (idx - start) / ti
                pmus[idx] = 0.5 * pmax * (1.0 - math.cos(math.pi * (u ** 0.60)))
            glottis_closed[hold_start:min(hold_end, n + 1)] = True
        else:
            hi = min(end + 1, n + 1)
            for idx in range(start, hi):
                pmus[idx] = _breath_drive_value((idx - start) / fs, ti_s, te_s, pmax, braking_tau_s)

        breaths_meta.append({
            "drive_start": start,
            "drive_peak": start + ti,
            "drive_end": end,
            "hold_start": hold_start,
            "hold_end": hold_end,
            "peak_pmus": pmax,
            "is_sigh": sigh,
        })
        prev_was_sigh = sigh
        start = end

    # Brief resting swallows act as ~0.6 s glottic closures pausing airway flow.
    swallow_len = max(1, round(0.6 * fs))
    for sw_t in swallows:
        lo = round(float(sw_t) * fs)
        hi = min(n + 1, lo + swallow_len)
        glottis_closed[lo:hi] = True
        pmus[lo:hi] = 0.0
    for lo, hi in occ_windows:
        glottis_closed[lo:min(hi, n + 1)] = True

    solved = solve_lung_mechanics(
        pmus, glottis_closed, fs,
        resistance_cmh2o_s_l=resistance_cmh2o_s_l,
        rohrer_k2=rohrer_k2,
        compliance_l_cmh2o=compliance_l_cmh2o,
        exp_resistance_ratio=exp_resistance_ratio,
        volume_resistance_slope=volume_resistance_slope,
        ventilation_heterogeneity=ventilation_heterogeneity,
        rc_fraction=rc_fraction,
        rc_ab_lag_s=rc_ab_lag_s,
        initial_volume=initial_volume,
    )
    truth = _extract_mechanics_truth(
        solved["flow"], solved["volume"], solved["rip_chest"], solved["rip_abdomen"],
        breaths_meta, fs, duration_s,
    )
    return {
        **solved,
        "glottis_closed": glottis_closed,
        "sigh_windows_s": sigh_windows,
        "truth": truth,
    }

