"""Uncertainty-aware sensor-array replay from one or two recorded signals.

Anchors the latent respiratory clock to a recorded airflow, belt, dual-RIP,
capnogram, or ECG trace and propagates plausible physiological and hardware
uncertainty across unobserved sensors, returning median and 90% credible bands.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import signal
from scipy.integrate import cumulative_trapezoid

from .gas import simulate_two_pool_co2
from .mechanics import _split_chest_wall
from .sensors import capnogram_from_flow

_SOURCES = ("airflow", "belt", "dual_rip", "ecg", "capnogram")


def _zscore(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    sd = float(np.nanstd(arr))
    return (arr - float(np.nanmean(arr))) / max(1e-9, sd)


def _envelope(draws: list[np.ndarray]) -> dict[str, np.ndarray]:
    mat = np.asarray(draws, dtype=float)
    return {
        "median": np.nanmedian(mat, axis=0),
        "p05": np.nanpercentile(mat, 5, axis=0),
        "p95": np.nanpercentile(mat, 95, axis=0),
    }


def _detrend_volume(flow: np.ndarray, fs: float) -> np.ndarray:
    raw = cumulative_trapezoid(flow, dx=1.0 / fs, initial=0.0)
    dur = len(flow) / fs
    if dur > 20.0 and fs > 0.2:
        sos = signal.butter(2, 0.03, btype="highpass", fs=fs, output="sos")
        vol = signal.sosfiltfilt(sos, raw)
    else:
        vol = raw - np.linspace(raw[0], raw[-1], len(raw))
    return vol - float(np.percentile(vol, 5))


def _bandpass_noise(n: int, fs: float, rng: np.random.Generator, hi_hz: float = 1.0) -> np.ndarray:
    raw = rng.standard_normal(n)
    hi = min(hi_hz, 0.45 * fs)
    if n > 24 and hi > 0.08:
        sos = signal.butter(2, (0.06, hi), btype="bandpass", fs=fs, output="sos")
        return _zscore(signal.sosfiltfilt(sos, raw))
    return raw


def replay_sensor_array(
    signal_in: np.ndarray,
    fs: float,
    *,
    source: str = "airflow",
    second_signal: np.ndarray | None = None,
    n_draws: int = 50,
    seed: int = 0,
    belt_band_hz: tuple[float, float] = (0.05, 1.00),
    bold_tr_s: float = 1.5,
) -> dict:
    """Project one or two recorded sensors across the coupled sensor array with 90% bands.

    Parameters
    ----------
    signal_in : array_like
        1D recorded signal (airflow in L/s, belt/impedance, chest strap for
        dual_rip, ECG, or CO2 capnogram in mmHg).
    fs : float
        Sampling frequency in Hz.
    source : {"airflow", "belt", "dual_rip", "ecg", "capnogram"}
        Physical sensor type of signal_in. When source="dual_rip", pass the
        paired abdominal strap as second_signal on the same clock.
    n_draws : int
        Number of Monte Carlo parameter draws used to form 5th-95th percentile bands.
    """
    if source not in _SOURCES:
        raise ValueError(f"Unknown source {source!r}; expected one of: {', '.join(_SOURCES)}")
    x = np.asarray(signal_in, dtype=float)
    if x.ndim != 1 or len(x) < 16 or not np.isfinite(x).all():
        raise ValueError("signal_in must be a finite 1D array with at least 16 samples")
    fs = float(fs)
    if not np.isfinite(fs) or fs <= 0.0:
        raise ValueError("fs must be finite and positive")
    if not isinstance(n_draws, (int, np.integer)) or isinstance(n_draws, bool) or n_draws < 5:
        raise ValueError("n_draws must be an integer >= 5")
    if not np.isfinite(bold_tr_s) or bold_tr_s <= 0.0:
        raise ValueError("bold_tr_s must be finite and positive")

    rng = np.random.default_rng(seed)
    lo_hz, hi_hz = belt_band_hz
    extra_out: dict = {}

    if source == "ecg":
        from ..meg import respiration_from_ecg

        ecg_res = respiration_from_ecg(x, fs)
        wave = pd.Series(ecg_res["wave"]).interpolate(limit_direction="both").fillna(0.0).to_numpy(float)
        n = len(wave)
        dur_s = len(x) / fs
        fs_out = n / max(1e-6, dur_s)
        time_s = np.arange(n, dtype=float) / fs_out
        w_z = _zscore(wave)
        r_coh = float(ecg_res.get("morph_rsa_r", 0.5))
        sig_r = float(np.clip(abs(r_coh) if np.isfinite(r_coh) else 0.3, 0.15, 0.92))
        resid_sd = math.sqrt(max(0.15, 1.0 - sig_r * sig_r))
        extra_out["hr_bpm"] = np.asarray(ecg_res["hr_bpm"], dtype=float)
        extra_out["morph_rsa_r"] = r_coh
    else:
        n = len(x)
        fs_out = fs
        time_s = np.arange(n, dtype=float) / fs_out
        if source == "dual_rip":
            if second_signal is None:
                raise ValueError("second_signal (abdomen strap) is required when source='dual_rip'")
            x2 = np.asarray(second_signal, dtype=float)
            if x2.shape != x.shape or not np.isfinite(x2).all():
                raise ValueError("second_signal must be a finite 1D array matching signal_in")
            sos = signal.butter(2, (lo_hz, min(hi_hz, 0.45 * fs_out)), btype="bandpass", fs=fs_out, output="sos")
            c_z = _zscore(signal.sosfiltfilt(sos, x - float(np.mean(x))))
            a_z = _zscore(signal.sosfiltfilt(sos, x2 - float(np.mean(x2))))
        elif source == "belt":
            sos = signal.butter(2, (lo_hz, min(hi_hz, 0.45 * fs_out)), btype="bandpass", fs=fs_out, output="sos")
            b_z = _zscore(signal.sosfiltfilt(sos, x - float(np.mean(x))))
        elif source == "capnogram":
            sos = signal.butter(2, (lo_hz, min(hi_hz, 0.45 * fs_out)), btype="bandpass", fs=fs_out, output="sos")
            insp_proxy = signal.sosfiltfilt(sos, -(x - float(np.median(x))))
            b_z = _zscore(_detrend_volume(insp_proxy, fs_out))
        else:  # airflow
            vol_obs = _detrend_volume(x, fs_out)

    bold_time = np.arange(0.0, time_s[-1] + 1e-9, float(bold_tr_s))
    if len(bold_time) < 2:
        bold_time = time_s

    flow_draws, vol_draws, rc_draws, ab_draws = [], [], [], []
    capno_draws, paco2_draws, b0_draws, bold_draws = [], [], [], []
    dhr_draws, ppg_draws = [], []

    for _ in range(int(n_draws)):
        rc_frac = float(np.clip(rng.normal(0.40, 0.14), 0.15, 0.78))
        rc_lag = float(np.clip(rng.normal(-0.14, 0.14), -0.45, 0.25))
        etco2 = float(np.clip(rng.normal(38.0, 3.2), 30.0, 48.0))
        dead_sp = float(np.clip(rng.normal(0.15, 0.025), 0.09, 0.22))
        mri_gain = float(np.exp(rng.normal(math.log(1.2), 0.28)))
        cvr = float(np.clip(np.exp(rng.normal(math.log(0.45), 0.30)), 0.15, 1.4))
        rsa_amp = float(np.clip(np.exp(rng.normal(math.log(2.0), 0.60)), 0.3, 10.0))
        pwa_pct = float(np.clip(np.exp(rng.normal(math.log(3.6), 0.55)), 0.8, 14.0))

        if source == "airflow":
            q_draw = x.copy()
            v_draw = vol_obs.copy()
            v_rc, v_ab = _split_chest_wall(v_draw, q_draw, fs_out, rc_frac, rc_lag)
            rc_draws.append(_zscore(v_rc) + 0.20 * _bandpass_noise(n, fs_out, rng))
            ab_draws.append(_zscore(v_ab) + 0.20 * _bandpass_noise(n, fs_out, rng))
        elif source == "dual_rip":
            vt_l = float(np.clip(np.exp(rng.normal(math.log(0.48), 0.28)), 0.20, 1.15))
            w_rc = float(np.clip(rng.normal(0.42, 0.10), 0.18, 0.70))
            v_raw = w_rc * c_z + (1.0 - w_rc) * a_z
            span = max(1e-6, float(np.percentile(v_raw, 95) - np.percentile(v_raw, 5)))
            v_draw = vt_l * (v_raw - float(np.percentile(v_raw, 5))) / span
            q_draw = np.gradient(v_draw, 1.0 / fs_out)
            rc_draws.append(c_z + 0.08 * _bandpass_noise(n, fs_out, rng))
            ab_draws.append(a_z + 0.08 * _bandpass_noise(n, fs_out, rng))
        else:
            vt_l = float(np.clip(np.exp(rng.normal(math.log(0.48), 0.28)), 0.20, 1.15))
            if source == "ecg":
                lag_s = float(rng.normal(0.15, 0.30))
                latent_z = sig_r * np.interp(time_s - lag_s, time_s, w_z) + resid_sd * _bandpass_noise(n, fs_out, rng, 0.65)
            elif source == "capnogram":
                lag_s = float(rng.normal(0.0, 0.30))
                latent_z = np.interp(time_s - lag_s, time_s, b_z) + 0.28 * _bandpass_noise(n, fs_out, rng)
            else:  # single belt
                lag_s = float(rng.normal(0.0, 0.14))
                latent_z = np.interp(time_s - lag_s, time_s, b_z) + 0.22 * _bandpass_noise(n, fs_out, rng)
            span = max(1e-6, float(np.percentile(latent_z, 95) - np.percentile(latent_z, 5)))
            v_draw = vt_l * (latent_z - float(np.percentile(latent_z, 5))) / span
            q_draw = np.gradient(v_draw, 1.0 / fs_out)
            v_rc, v_ab = _split_chest_wall(v_draw, q_draw, fs_out, rc_frac, rc_lag)
            rc_draws.append(_zscore(v_rc))
            ab_draws.append(_zscore(v_ab))

        flow_draws.append(q_draw)
        vol_draws.append(v_draw)
        cap = capnogram_from_flow(
            q_draw, fs_out, dead_space_l=dead_sp, delay_s=0.0,
            etco2_mmhg=etco2, mixing_tau_s=0.20, noise_level=0.01, rng=rng,
        )
        capno_draws.append(cap)
        gas = simulate_two_pool_co2(
            q_draw, fs_out, dead_space_l=dead_sp, paco2_init_mmhg=etco2 + 2.0,
            cvr_pct_per_mmhg=cvr, bold_time_s=bold_time,
        )
        paco2_draws.append(gas["paco2_mmhg"])
        bold_draws.append(gas["bold_co2_pct"])
        b0_draws.append(mri_gain * (v_draw - float(np.median(v_draw))) + 0.04 * rng.standard_normal(n))

        v_z = _zscore(v_draw)
        mayer_f = float(rng.uniform(0.08, 0.12))
        mayer = float(rng.uniform(0.5, 2.2)) * np.sin(
            2.0 * math.pi * mayer_f * time_s + float(rng.uniform(0.0, 2.0 * math.pi))
        )
        dhr_draws.append((rsa_amp / math.sqrt(2.0)) * v_z + mayer)
        ppg_draws.append(-pwa_pct * v_z + float(rng.uniform(0.6, 2.5)) * _bandpass_noise(n, fs_out, rng, 0.65))

    return {
        "time_s": time_s,
        "fs": fs_out,
        "bold_time_s": bold_time,
        "source": source,
        "flow_l_s": _envelope(flow_draws),
        "volume_l": _envelope(vol_draws),
        "rip_chest_z": _envelope(rc_draws),
        "rip_abdomen_z": _envelope(ab_draws),
        "capnogram_mmhg": _envelope(capno_draws),
        "paco2_mmhg": _envelope(paco2_draws),
        "mri_b0_mm": _envelope(b0_draws),
        "bold_co2_pct": _envelope(bold_draws),
        "hr_delta_bpm": _envelope(dhr_draws),
        "ppg_env_pct": _envelope(ppg_draws),
        **extra_out,
    }
