"""Nonlinear Rohrer-RC lung and Konno-Mead chest-wall physical plant.

Zero neuroimaging imports: maps any inspiratory muscle pressure trace P_mus(t)
and glottic-closure mask to coupled airway flow, lung volume, alveolar pressure,
and volume-conserving ribcage and abdomen compartments.
"""

from __future__ import annotations

import math

import numpy as np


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
    """Forward lung and chest-wall solver decoupled from breath-drive generation."""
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
