"""Two-pool alveolar/blood CO2 kinetics and arterial-CO2 cortical BOLD coupling.

Zero neuroimaging imports: maps any airway flow trace (L/s) through a fast
alveolar gas compartment buffered by a larger venous/tissue CO2 store into
continuous arterial PaCO2 (mmHg) and a delayed cortical BOLD response (%).
"""

from __future__ import annotations

import math

import numpy as np
from scipy.signal import lfilter

_PB_DRY_MMHG = 713.0  # Dry barometric pressure at BTPS (760 - 47 mmHg).
_BETA_CO2_L_PER_L_MMHG = 0.0055  # Linearised blood CO2 dissociation slope near 40 mmHg.


def _fresh_alveolar_flow(flow: np.ndarray, fs: float, dead_space_l: float) -> np.ndarray:
    """Inspiratory airflow (L/s) entering alveoli after clearing anatomical dead space."""
    dt = 1.0 / fs
    n = len(flow)
    q_fresh = np.zeros(n, dtype=float)
    v_inh = 0.0
    in_insp = False
    for i in range(n):
        qi = float(flow[i])
        if qi > 0.0:
            if not in_insp:
                v_inh = 0.0
                in_insp = True
            v_next = v_inh + qi * dt
            if v_next > dead_space_l:
                fresh_dv = v_next - max(v_inh, dead_space_l)
                q_fresh[i] = fresh_dv / dt
            v_inh = v_next
        else:
            in_insp = False
    return q_fresh


def simulate_two_pool_co2(
    flow_l_s: np.ndarray,
    fs: float,
    *,
    v_alv_l: float = 2.8,
    v_store_l: float = 18.0,
    cardiac_output_l_min: float = 5.0,
    vco2_l_min: float | None = None,
    dead_space_l: float = 0.15,
    paco2_init_mmhg: float = 40.0,
    cvr_pct_per_mmhg: float = 0.45,
    bold_lag_s: float = 5.0,
    bold_tau_s: float = 3.5,
    bold_time_s: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Integrate two-pool alveolar and tissue CO2 balance plus delayed cortical BOLD.

    When vco2_l_min is None, resting metabolic CO2 production is anchored to the
    recording's mean alveolar ventilation so PaCO2 starts in steady state around
    paco2_init_mmhg without artificial startup drift.
    """
    flow = np.asarray(flow_l_s, dtype=float)
    if flow.ndim != 1 or len(flow) < 4 or not np.isfinite(flow).all():
        raise ValueError("flow_l_s must be a finite 1D array with at least 4 samples")
    fs = float(fs)
    if not np.isfinite(fs) or fs <= 0.0:
        raise ValueError("fs must be finite and positive")
    if any(not np.isfinite(v) or v <= 0.0 for v in (v_alv_l, v_store_l, cardiac_output_l_min, dead_space_l, paco2_init_mmhg)):
        raise ValueError("Lung volumes, cardiac output, dead space and initial PaCO2 must be finite and positive")
    if vco2_l_min is not None and (not np.isfinite(vco2_l_min) or vco2_l_min <= 0.0):
        raise ValueError("vco2_l_min must be finite and positive when provided")
    if not np.isfinite(cvr_pct_per_mmhg) or not np.isfinite(bold_lag_s) or bold_lag_s < 0.0 or not np.isfinite(bold_tau_s) or bold_tau_s <= 0.0:
        raise ValueError("Expected finite CVR, nonnegative bold_lag_s, and positive bold_tau_s")

    n = len(flow)
    dt = 1.0 / fs
    time_s = np.arange(n, dtype=float) / fs
    q_fresh = _fresh_alveolar_flow(flow, fs, float(dead_space_l))
    q_blood_l_s = float(cardiac_output_l_min) / 60.0
    g_blood = q_blood_l_s * _BETA_CO2_L_PER_L_MMHG  # L_CO2 / (s * mmHg)

    if vco2_l_min is None:
        va_mean = max(1e-4, float(np.mean(q_fresh)))
        vco2_l_s = va_mean * (float(paco2_init_mmhg) / _PB_DRY_MMHG)
    else:
        vco2_l_s = float(vco2_l_min) / 60.0

    pa = float(paco2_init_mmhg)
    pv = pa + vco2_l_s / g_blood
    pa_arr = np.empty(n, dtype=float)
    pv_arr = np.empty(n, dtype=float)
    inv_va = _PB_DRY_MMHG / float(v_alv_l)
    inv_vs = 1.0 / (float(v_store_l) * _BETA_CO2_L_PER_L_MMHG)
    qf_list = q_fresh.tolist()

    # Explicit sub-stepping keeps integration unconditionally stable at low sample rates.
    sub = max(1, math.ceil(dt / 0.02))
    h = dt / sub
    for i in range(n):
        pa_arr[i] = pa
        pv_arr[i] = pv
        qf = qf_list[i]
        for _ in range(sub):
            flux = g_blood * (pv - pa)
            dpa = inv_va * (flux - qf * (pa / _PB_DRY_MMHG))
            dpv = inv_vs * (vco2_l_s - flux)
            pa = max(10.0, pa + h * dpa)
            pv = max(15.0, pv + h * dpv)

    # Smooth alveolar gas through brief pulmonary-capillary / arterial transit (~1.5 s).
    a_art = math.exp(-dt / 1.5)
    paco2 = lfilter([1.0 - a_art], [1.0, -a_art], pa_arr - pa_arr[0]) + pa_arr[0]

    # Delayed vascular BOLD response driven directly by arterial PaCO2 deviations.
    delta_co2 = paco2 - float(np.median(paco2))
    shift = max(0, round(float(bold_lag_s) * fs))
    delayed = np.zeros_like(delta_co2)
    if shift < n:
        delayed[shift:] = delta_co2[:n - shift]
    a_b = math.exp(-dt / float(bold_tau_s))
    # Second-order cascade produces a smooth, physiologically rounded hemodynamic rise/fall.
    bold_native = float(cvr_pct_per_mmhg) * lfilter(
        [1.0 - a_b], [1.0, -a_b], lfilter([1.0 - a_b], [1.0, -a_b], delayed),
    )
    if bold_time_s is not None:
        bt = np.asarray(bold_time_s, dtype=float)
        bold_out = np.interp(bt, time_s, bold_native)
    else:
        bt = time_s
        bold_out = bold_native

    return {
        "time_s": time_s,
        "bold_time_s": bt,
        "p_alv_co2_mmhg": pa_arr,
        "p_ven_co2_mmhg": pv_arr,
        "paco2_mmhg": paco2,
        "bold_co2_pct": bold_out,
        "vco2_l_min": float(vco2_l_s * 60.0),
    }
