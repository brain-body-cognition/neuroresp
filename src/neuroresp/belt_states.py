"""Four-state chest-wall movement segmentation using local slope and flatness.

Ported from Breathalyse's slope-flatness method. The numerical codes follow
Szymanski; they describe belt displacement, not airway flow or apnoea.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, sosfiltfilt

VERSION = "slope-flatness-0.1.1-chest-wall"
STATE_NAMES = {1: "expansion", 2: "flat_after_expansion", -1: "recoil",
               0: "flat_after_recoil", 999: "uncertain"}
CYCLE_COLUMNS = (
    "start_s", "end_s", "cycle_s", "inst_rate_bpm", "expansion_s", "recoil_s",
    "peak_dwell_s", "trough_dwell_s", "expansion_interruption_s",
    "recoil_interruption_s", "expansion_recoil_ratio", "expansion_fraction",
    "peak_dwell_fraction", "trough_dwell_fraction", "segment", "source",
    "polarity_known",
)


@dataclass(frozen=True)
class BeltStateConfig:
    """Fixed slope and flatness thresholds in seconds or relative local scale."""
    sample_rate_hz: float = 10.0
    smoothing_sigma_s: float = 0.08
    scale_window_s: float = 20.0
    slope_fraction: float = 0.08
    minimum_active_s: float = 0.15
    minimum_excursion_fraction: float = 0.04
    minimum_pause_s: float = 0.30
    minimum_pause_cycle_fraction: float = 0.04
    maximum_active_s: float = 30.0
    maximum_gap_factor: float = 3.0
    polarity: int = 1
    pauses: bool = True

    def __post_init__(self):
        for key, value in asdict(self).items():
            if key not in {"polarity", "pauses"} and (not np.isfinite(value) or value <= 0):
                raise ValueError(f"{key} must be finite and positive")
        if self.polarity not in (-1, 1):
            raise ValueError("polarity must be -1 or 1")
        if self.slope_fraction >= 1 or self.minimum_excursion_fraction >= 1:
            raise ValueError("relative thresholds must be less than one")


@dataclass
class BeltStateSegmentation:
    """Regular-grid contour, sample states, contiguous runs and complete cycles.

    Both signal and cleaned reflect the configured expansion polarity.
    """

    time_s: np.ndarray
    signal: np.ndarray
    cleaned: np.ndarray
    derivative: np.ndarray
    states: np.ndarray
    runs: pd.DataFrame
    cycles: pd.DataFrame
    summary: dict[str, Any]
    metadata: dict[str, Any]


def _spans(values):
    cuts = np.r_[0, np.flatnonzero(values[1:] != values[:-1]) + 1, len(values)]
    for a, b in zip(cuts[:-1], cuts[1:]):
        yield int(a), int(b), values[a]


def _regularise(t, x, config):
    """Interpolate only within contiguous finite source stretches."""
    dt = np.diff(t)
    fs = config.sample_rate_hz
    grid = t[0] + np.arange(int(np.floor((t[-1] - t[0]) * fs + 1e-8)) + 1) / fs
    if len(grid) < 3:
        raise ValueError("Recording is too short for the requested state grid")
    output = np.full(len(grid), np.nan)
    good = np.isfinite(x)
    gap = dt > config.maximum_gap_factor * np.median(dt)
    cuts = np.r_[0, np.flatnonzero(gap | ~good[:-1] | ~good[1:]) + 1, len(t)]
    for a, b in zip(cuts[:-1], cuts[1:]):
        if b - a < 2 or not good[a:b].all():
            continue
        left = np.searchsorted(grid, t[a] - 1e-10)
        right = np.searchsorted(grid, t[b-1] + 1e-10, side="right")
        # Even a source gap shorter than one grid step must split the states.
        if left and np.isfinite(output[left-1]):
            left += 1
        native = x[a:b]
        native_fs = 1 / np.median(dt[a:b-1])
        if native_fs > fs and len(native) >= 16:
            sos = butter(4, 0.45 * fs, fs=native_fs, output="sos")
            native = sosfiltfilt(sos, native)
        output[left:right] = np.interp(grid[left:right], t[a:b], native)
    return grid, output


def _state_runs(t, states):
    rows = []
    segment = -1
    for a, b, state in _spans(states):
        if state != 999 and (a == 0 or states[a-1] == 999):
            segment += 1
        end = t[b] if b < len(t) else t[-1]
        rows.append((int(state), STATE_NAMES[state], t[a], end, end-t[a],
                     a, b, segment if state != 999 else -1))
    runs = pd.DataFrame(rows, columns=["state", "state_name", "start_s", "end_s",
                                       "duration_s", "start_index", "stop_index", "segment"])
    # A flat interval is terminal dwell only if the next movement reverses.
    mapping = {(1, 2, -1): "peak_dwell", (1, 2, 1): "expansion_interruption",
               (-1, 0, 1): "trough_dwell", (-1, 0, -1): "recoil_interruption"}
    codes = runs.state.to_numpy()
    runs["context"] = [
        mapping.get((codes[i-1], s, codes[i+1]), "ambiguous_dwell")
        if 0 < i < len(codes)-1 and s in (0, 2)
        else ("ambiguous_dwell" if s in (0, 2) else STATE_NAMES[s])
        for i, s in enumerate(codes)
    ]
    flat = runs.state.isin([0, 2])
    runs.loc[flat, "state_name"] = runs.loc[flat, "context"]
    return runs


def _cycles_from_runs(runs):
    """Measure expansion-onset to expansion-onset cycles without counting resumptions."""
    rows = []
    for segment, part in runs[runs.segment >= 0].groupby("segment", sort=False):
        part = part.reset_index(drop=True)
        codes = part.state.to_numpy()
        starts = [i for i in range(1, len(part))
                  if codes[i] == 1 and (codes[i-1] == -1 or
                                        part.context.iloc[i-1] == "trough_dwell")]
        for a, b in zip(starts[:-1], starts[1:]):
            cycle = part.iloc[a:b]
            sequence = codes[a:b]
            if -1 not in sequence or cycle.context.eq("ambiguous_dwell").any():
                continue
            first_recoil = np.flatnonzero(sequence == -1)[0]
            if not (np.isin(sequence[:first_recoil], [1, 2]).all() and
                    np.isin(sequence[first_recoil:], [-1, 0]).all()):
                continue
            durations = cycle.groupby("context").duration_s.sum().to_dict()
            expansion, recoil = durations.get("expansion", 0.), durations.get("recoil", 0.)
            if expansion <= 0 or recoil <= 0:
                continue
            start, end = part.start_s.iloc[a], part.start_s.iloc[b]
            period = end - start
            peak, trough = durations.get("peak_dwell", 0.), durations.get("trough_dwell", 0.)
            rows.append((start, end, period, 60 / period, expansion, recoil, peak, trough,
                         durations.get("expansion_interruption", 0.),
                         durations.get("recoil_interruption", 0.), expansion / recoil,
                         expansion / period, peak / period, trough / period,
                         int(segment), "belt", "true"))
    return pd.DataFrame(rows, columns=CYCLE_COLUMNS)


def _segment_finite(x, fs, config):
    n = len(x)
    unknown = np.full(n, 999, dtype=np.int16)
    if n < max(5, int(fs)):
        return x.copy(), np.zeros(n), unknown, np.nan
    scale = float(np.quantile(x, .95) - np.quantile(x, .05))
    if scale <= 1e-12 * max(1., np.max(np.abs(x))):
        return x.copy(), np.zeros(n), unknown, np.nan
    z = (x - np.median(x)) / scale
    clean = gaussian_filter1d(z, max(.5, config.smoothing_sigma_s * fs), mode="nearest")
    deriv = np.gradient(clean, 1 / fs)
    window = max(5, int(config.scale_window_s * fs) | 1)
    roll = pd.Series(np.abs(deriv)).rolling(window, center=True, min_periods=1)
    local_slope = roll.quantile(.90).to_numpy()
    floor = max(np.quantile(np.abs(deriv), .90) * .05, 1e-10)
    threshold = config.slope_fraction * np.maximum(local_slope, floor)
    core = np.where(deriv > threshold, 1, np.where(deriv < -threshold, -1, 0)).astype(np.int16)
    amplitude = pd.Series(clean).rolling(window, center=True, min_periods=1)
    local_range = (amplitude.quantile(.90) - amplitude.quantile(.10)).to_numpy()
    for a, b, value in list(_spans(core)):
        if value and ((b-a)/fs < config.minimum_active_s or
                      abs(clean[b-1]-clean[a]) < config.minimum_excursion_fraction * max(.02, local_range[(a+b)//2])):
            core[a:b] = 0
    starts = np.array([a / fs for a, b, value in _spans(core) if value == 1])
    periods = np.diff(starts)
    periods = periods[(periods >= .4) & (periods <= 60.)]
    period = float(np.median(periods)) if len(periods) else np.nan
    pause_minimum = max(config.minimum_pause_s,
                        config.minimum_pause_cycle_fraction * period if np.isfinite(period) else 0.)
    states = core.copy()
    for a, b, value in list(_spans(core)):
        if value:
            if (b-a)/fs > config.maximum_active_s:
                states[a:b] = 999
            continue
        left = int(core[a-1]) if a else None
        right = int(core[b]) if b < n else None
        duration = (b-a)/fs
        if left is None or right is None:
            states[a:b] = 999
        elif left == right:
            # A long flat interval between movements in the same direction is
            # an interruption, not a new cycle or a terminal dwell.
            states[a:b] = left if duration < pause_minimum else (
                (2 if left == 1 else 0) if config.pauses else 999)
        elif config.pauses and duration >= pause_minimum:
            states[a:b] = 2 if left == 1 else 0
        else:
            # The no-pause convention splits the low-slope turning zone at its
            # centre. It must not be described as an active airflow boundary.
            middle = (a+b)//2
            states[a:middle], states[middle:b] = left, right
    return clean * scale + np.median(x), deriv * scale, states, period


def segment_belt_states(signal, fs, *, time_s=None, start_time=0.0, observed=None,
                        polarity_known="true", config=None) -> BeltStateSegmentation:
    """Describe expansion, recoil and dwell on an un-high-passed belt contour.

    Increasing displacement must correspond to expansion (or set config.polarity
    to -1 for a known reversed sensor). Unobserved and uncertain intervals split
    cycles; flat intervals within a movement are recorded as interruptions.
    """
    if polarity_known != "true":
        raise ValueError("Chest-wall states require known polarity (expansion direction)")
    config = BeltStateConfig() if config is None else config
    x = np.asarray(signal, float)
    if x.ndim != 1 or len(x) < 3 or not np.isfinite(fs) or fs <= 0:
        raise ValueError("Expected a 1-D belt and a positive sampling rate")
    t = (start_time + np.arange(len(x)) / fs if time_s is None
         else np.asarray(time_s, float))
    if t.shape != x.shape or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("Timestamps must match the signal and increase strictly")
    if observed is not None:
        observed = np.asarray(observed, bool)
        if observed.shape != x.shape:
            raise ValueError("Observed mask must match the belt signal")
        x = np.where(observed, x, np.nan)
    grid, x = _regularise(t, np.where(np.isfinite(x), x * config.polarity, np.nan), config)
    clean, derivative = np.full(len(grid), np.nan), np.full(len(grid), np.nan)
    states = np.full(len(grid), 999, dtype=np.int16)
    periods = []
    for a, b, finite in _spans(np.isfinite(x)):
        if finite:
            c, d, s, period = _segment_finite(x[a:b], config.sample_rate_hz, config)
            clean[a:b], derivative[a:b], states[a:b] = c, d, s
            if np.isfinite(period):
                periods.append(period)
    runs = _state_runs(grid, states)
    cycles = _cycles_from_runs(runs)
    keys = ("expansion_s", "recoil_s", "peak_dwell_s", "trough_dwell_s",
            "peak_dwell_fraction", "trough_dwell_fraction", "expansion_recoil_ratio")
    summary = {key: float(cycles[key].median()) if len(cycles) else None for key in keys}
    known_seconds = float(runs.loc[runs.state != 999, "duration_s"].sum())
    duration = float(grid[-1] - grid[0])
    summary.update(n_state_cycles=len(cycles), n_state_segments=int(runs.loc[
        runs.segment >= 0, "segment"].nunique()), known_state_fraction=known_seconds / duration,
        state_semantics="chest_wall_movement")
    metadata = dict(version=VERSION, config=asdict(config), state_codes=STATE_NAMES,
                    state_semantics="chest_wall_movement", polarity_known=polarity_known,
                    nominal_period_s=float(np.median(periods)) if periods else None,
                    source_sampling_rate_hz=float(fs), start_time_s=float(grid[0]),
                    known_state_seconds=known_seconds)
    return BeltStateSegmentation(grid, x, clean, derivative, states, runs, cycles, summary, metadata)
