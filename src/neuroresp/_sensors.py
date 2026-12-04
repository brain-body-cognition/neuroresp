"""Backwards-compatible re-exports for neuroresp.sim.sensors."""

from .sim.sensors import (
    apply_dc_rip_realism,
    bold_rrf_from_volume,
    capnogram_from_flow,
    meg_head_coils_from_volume,
    motion_artifact_wave,
    thermistor_from_flow,
    thoracic_impedance_from_chest,
)

__all__ = [
    "apply_dc_rip_realism",
    "bold_rrf_from_volume",
    "capnogram_from_flow",
    "meg_head_coils_from_volume",
    "motion_artifact_wave",
    "thermistor_from_flow",
    "thoracic_impedance_from_chest",
]
