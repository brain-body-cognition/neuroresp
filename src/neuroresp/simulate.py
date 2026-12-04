"""Backwards-compatible re-exports for the neuroresp.sim subpackage."""

from .sim.api import (
    _lobe,  # noqa: F401
    _windows,  # noqa: F401
    simulate_respiration,
    simulate_sensors_from_flow,
)
from .sim.cli import cli_run
from .sim.sensors import _clock  # noqa: F401

__all__ = [
    "cli_run",
    "simulate_respiration",
    "simulate_sensors_from_flow",
]
