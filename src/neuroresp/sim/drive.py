"""Quiet-rest stochastic respiratory drive generator and breath-truth extraction."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from scipy.optimize import brentq

from .mechanics import _phase_angle_deg, solve_lung_mechanics

_MECHANICS_TRUTH_COLUMNS = (
    "start_s", "insp_end_s", "exp_start_s", "exp_end_s", "end_s",
    "duration_s", "ti_s", "te_active_s", "inh_pause_s", "exp_pause_s", "vt_l", "is_sigh",
    "drive_start_s", "drive_peak_s", "peak_pmus_cmh2o", "end_exp_volume_l",
    "tptef_te", "rc_ab_phase_deg",
)


def _breath_drive_value(
    elapsed: float,
    ti: float,
    te: float,
    pmax: float,
    braking_tau: float,
    insp_drive_exp: float = 0.60,
) -> float:
    """C1 smooth inspiratory effort (0..ti) with raised-cosine post-inspiratory braking."""
    if elapsed <= 0.0 or elapsed >= ti + te or pmax <= 0.0:
        return 0.0
    if elapsed <= ti:
        u = elapsed / ti
        return 0.5 * pmax * (1.0 - math.cos(math.pi * (u ** insp_drive_exp)))
    if braking_tau <= 0.0 or te <= 0.0:
        return 0.0
    s = elapsed - ti
    t_brake = min(te, 2.5 * braking_tau)
    if s >= t_brake:
        return 0.0
    return 0.5 * pmax * (1.0 + math.cos(math.pi * s / t_brake))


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
    insp_drive_exp: float = 0.60,
) -> float:
    """Find baseline peak P_mus (cmH2O) whose steady-state excursion equals vt_l."""
    cal_fs = 100.0
    ti = period_s * duty_cycle
    te = period_s - ti
    n_cycles = 5
    n_per = max(8, round(period_s * cal_fs))
    n_total = n_cycles * n_per + 1
    t_cycle = np.arange(n_per) / cal_fs
    unit = np.array([
        _breath_drive_value(float(t), ti, te, 1.0, braking_tau, insp_drive_exp)
        for t in t_cycle
    ])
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
    insp_drive_exp: float,
    braking_tau_s: float,
    ventilation_heterogeneity: float,
    peak_pmus_cmh2o: float | None,
    rc_fraction: float,
    rc_ab_lag_s: float,
    ar1_phi: float,
    ar1_phi_depth: float,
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
            braking_tau_s, insp_drive_exp,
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

    occ_windows = list(obstructive_windows)
    next_auto_occ_s = (0.35 * obstructive_period_s) if (
        not occ_windows and obstructive_period_s > 0.0 and obstructive_duration_s > 0.0
    ) else None
    occ_dur_samples = round(obstructive_duration_s * fs)

    start = 0
    initial_volume = 0.0
    sigma = math.sqrt(math.log1p(vt_cv * vt_cv))
    innov_scale_rate = math.sqrt(max(0.0, 1.0 - ar1_phi * ar1_phi))
    innov_scale_depth = math.sqrt(max(0.0, 1.0 - ar1_phi_depth * ar1_phi_depth))
    z_rate = float(rng.standard_normal())
    z_amp = float(rng.standard_normal())
    tau_drift_s = 50.0
    d_rate = float(rng.standard_normal())
    d_amp = float(rng.standard_normal())
    prev_start_s = 0.0
    prev_was_sigh = False
    arousal_breaths_left = 0
    post_sigh_pause_samples = round(post_sigh_pause_s * fs)

    while start < n:
        if start > 0:
            z_rate = ar1_phi * z_rate + innov_scale_rate * float(rng.standard_normal())
            z_amp = ar1_phi_depth * z_amp + innov_scale_depth * float(rng.standard_normal())
            dt_breath = (start / fs) - prev_start_s
            a_ou = math.exp(-dt_breath / tau_drift_s)
            s_ou = math.sqrt(max(0.0, 1.0 - a_ou * a_ou))
            d_rate = a_ou * d_rate + s_ou * float(rng.standard_normal())
            d_amp = a_ou * d_amp + s_ou * float(rng.standard_normal())
        t_start_s = start / fs
        prev_start_s = t_start_s
        # Slow (~50 s) resting drift sits mainly in tidal depth; keeping timing drift gentle
        # prevents slow waves from artificially inflating lag-1 breath-interval persistence.
        rate_drift = (1.0 + 0.12 * drift_amp_frac * max(-2.5, min(2.5, d_rate))) if rate_sd_bpm > 0.0 else 1.0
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

        if periodic_cycle_s > 0.0:
            t_mid_s = (start + 0.5 * period) / fs
            phi = (t_mid_s % periodic_cycle_s) / periodic_cycle_s
            active_frac = max(0.05, 1.0 - periodic_apnoea_frac)
            if phi >= active_frac:
                drive_scale = 0.0
            else:
                drive_scale *= 1.60 * math.sin(math.pi * phi / active_frac)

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
                pmus[idx] = 0.5 * pmax * (1.0 - math.cos(math.pi * (u ** insp_drive_exp)))
            glottis_closed[hold_start:min(hold_end, n + 1)] = True
        else:
            hi = min(end + 1, n + 1)
            for idx in range(start, hi):
                pmus[idx] = _breath_drive_value(
                    (idx - start) / fs, ti_s, te_s, pmax, braking_tau_s, insp_drive_exp,
                )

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
