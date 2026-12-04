"""Mechanistic respiratory forward simulator and sensor adapters.

Zero neuroimaging imports: separates named presets, the Rohrer-RC lung and
Konno-Mead chest-wall plant, quiet-rest neural drive generation, and coupled
physiological and imaging sensor adapters.
"""

from .api import simulate_respiration, simulate_sensors_from_flow
from .drive import simulate_mechanics_core
from .gas import simulate_two_pool_co2
from .mechanics import solve_lung_mechanics
from .presets import (
    MECHANICS_PRESETS,
    PRESET_SHARED_DEFAULTS,
    resolve_mechanics_params,
)
from .replay import replay_sensor_array
from .sensors import (
    apply_dc_rip_realism,
    bold_rrf_from_volume,
    capnogram_from_flow,
    meg_head_coils_from_volume,
    motion_artifact_wave,
    thermistor_from_flow,
    thoracic_impedance_from_chest,
)

__all__ = [
    "MECHANICS_PRESETS",
    "PRESET_SHARED_DEFAULTS",
    "apply_dc_rip_realism",
    "bold_rrf_from_volume",
    "capnogram_from_flow",
    "meg_head_coils_from_volume",
    "motion_artifact_wave",
    "replay_sensor_array",
    "resolve_mechanics_params",
    "simulate_mechanics_core",
    "simulate_respiration",
    "simulate_sensors_from_flow",
    "simulate_two_pool_co2",
    "solve_lung_mechanics",
    "thermistor_from_flow",
    "thoracic_impedance_from_chest",
]
