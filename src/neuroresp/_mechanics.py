"""Backwards-compatible re-exports for neuroresp.sim mechanics, presets, and drive."""

from .sim.drive import (
    _MECHANICS_TRUTH_COLUMNS,  # noqa: F401
    _breath_drive_value,  # noqa: F401
    _calibrate_peak_pmus,  # noqa: F401
    _extract_mechanics_truth,  # noqa: F401
    simulate_mechanics_core,
)
from .sim.mechanics import (
    _effective_resistance,  # noqa: F401
    _flow_from_state,  # noqa: F401
    _glottic_conductance,  # noqa: F401
    _phase_angle_deg,  # noqa: F401
    _split_chest_wall,  # noqa: F401
    solve_lung_mechanics,
)
from .sim.presets import (
    MECHANICS_PRESETS,
    PRESET_SHARED_DEFAULTS,
    resolve_mechanics_params,
)

__all__ = [
    "MECHANICS_PRESETS",
    "PRESET_SHARED_DEFAULTS",
    "resolve_mechanics_params",
    "simulate_mechanics_core",
    "solve_lung_mechanics",
]
