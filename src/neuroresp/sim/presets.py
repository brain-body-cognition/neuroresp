"""Named physiology, lung-mechanics, and sleep parameter sets."""

from __future__ import annotations

_BASE_QUIET_REST: dict[str, float] = {
    "resistance_cmh2o_s_l": 4.0,
    "rohrer_k2": 1.5,
    "compliance_l_cmh2o": 0.10,
    "exp_resistance_ratio": 1.0,
    "volume_resistance_slope": 0.0,
    "insp_drive_exp": 0.60,
    "braking_tau_s": 0.44,
    "ventilation_heterogeneity": 0.0,
    "rc_fraction": 0.40,
    "rc_ab_lag_s": -0.16,
    "ar1_phi": 0.25,
    "ar1_phi_depth": 0.50,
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
        "resistance_cmh2o_s_l": 4.8, "braking_tau_s": 0.48,
        "ar1_phi": 0.55, "ar1_phi_depth": 0.60, "drift_amp_frac": 0.02,
    },
    "rem_sleep": {
        **_BASE_QUIET_REST,
        "resistance_cmh2o_s_l": 4.5, "braking_tau_s": 0.30, "rc_fraction": 0.28,
        "rc_ab_lag_s": -0.24, "ar1_phi": 0.15, "ar1_phi_depth": 0.25, "drift_amp_frac": 0.08,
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
    "quiet_rest": {"rsa_amp_bpm": 3.0},
    "seated_rest": {"rsa_amp_bpm": 3.0},
    "slow_deep": {"rate_bpm": 6.0, "rate_sd_bpm": 0.35, "vt_l": 0.85, "vt_cv": 0.05, "rsa_amp_bpm": 11.0},
    "fast_stressed": {"rate_bpm": 22.0, "rate_sd_bpm": 1.6, "vt_l": 0.36, "vt_cv": 0.10, "rsa_amp_bpm": 3.0},
    "healthy_ageing": {"rate_bpm": 14.0, "vt_l": 0.46, "rsa_amp_bpm": 0.8, "mayer_amp_bpm": 3.0, "ppg_pwa_scale": 0.60},
    "restrictive_stiff": {"rate_bpm": 22.0, "rate_sd_bpm": 0.8, "vt_l": 0.32, "vt_cv": 0.06, "rsa_amp_bpm": 3.0},
    "nrem_sleep": {"rate_bpm": 12.0, "rate_sd_bpm": 0.25, "vt_l": 0.46, "vt_cv": 0.03, "rsa_amp_bpm": 4.5},
    "rem_sleep": {"rate_bpm": 16.0, "rate_sd_bpm": 2.8, "vt_l": 0.38, "vt_cv": 0.24, "rsa_amp_bpm": 3.5},
    "cheyne_stokes": {"rate_bpm": 15.0, "rate_sd_bpm": 0.4, "vt_l": 0.48, "vt_cv": 0.04, "rsa_amp_bpm": 2.5},
    "obstructive_apnoea": {"rate_bpm": 14.0, "rate_sd_bpm": 0.6, "vt_l": 0.48, "vt_cv": 0.06, "rsa_amp_bpm": 3.0},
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
    if overrides.get("ar1_phi") is not None and overrides.get("ar1_phi_depth") is None:
        resolved["ar1_phi_depth"] = float(overrides["ar1_phi"])
    return resolved
