"""Shared immutable contracts across neuroresp modules."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from .belt_states import BeltStateSegmentation

ExtractionMode = Literal["multiband_stack", "whole_volume", "single_band_2d", "interleaved_2pass"]
QcStatus = Literal["pass", "warn", "fail"]


@dataclass(frozen=True)
class Acquisition:
    """Validated native 4D EPI acquisition geometry and timing."""

    tr_s: float
    slice_direction: str
    phase_direction: str
    offsets_s: tuple[float, ...]
    slice_groups: tuple[tuple[int, ...], ...]
    slice_axis: int
    pe_axis: int
    ro_axis: int
    pe_sign: int
    n_frames: int
    n_slices: int
    multiband_factor: int
    mode: ExtractionMode
    echo_time_s: float | None = None
    polarity: int = 1
    warnings: tuple[str, ...] = ()
    slice_timing_s: tuple[float, ...] | None = None  # Native voxel-index order, before pass pooling.

    @property
    def n_shots(self) -> int:
        return len(self.slice_groups)

    @property
    def nominal_shot_rate_hz(self) -> float:
        return self.n_shots / self.tr_s


@dataclass
class ExtractionResult:
    """Raw displacement series extracted by a registration backend."""

    acquisition: Acquisition
    backend: str
    reference_strategy: str
    shots: pd.DataFrame
    whole_volume: pd.DataFrame | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RespSeries:
    """Processed respiratory waveform, slow predictors, event masks, and QC summary."""

    time_s: np.ndarray
    sampling_rate_hz: float
    raw_pe_mm: np.ndarray
    respiration_mm: np.ndarray
    respiration_z: np.ndarray
    phase_rad: np.ndarray
    stillness_mask: np.ndarray
    motion_spike_mask: np.ndarray
    peaks_idx: np.ndarray
    troughs_idx: np.ndarray
    rv_amp: np.ndarray
    rvt: np.ndarray
    qc: dict[str, Any] = field(default_factory=dict)
    belt_states: BeltStateSegmentation | None = None


@dataclass
class DenoiseDesign:
    """Respiratory nuisance design matrices for tabular export or 4D NIfTI regression."""

    times_s: np.ndarray
    confounds: pd.DataFrame
    slice_offsets_s: np.ndarray | None = None
    slice_designs: dict[int, np.ndarray] | None = None
    orthogonalised_against_tedana: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)
