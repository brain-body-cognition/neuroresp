"""Physiology-only respiratory event candidates on the acquisition clock.

Confidence and the four probability traces are heuristic support scores in [0, 1].
Rates use observed recording time. They are research indices per recording hour.
"""

from __future__ import annotations

import itertools
import json
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.ndimage import (
    gaussian_filter1d,
    maximum_filter1d,
    minimum_filter1d,
    uniform_filter1d,
)
from scipy.signal import butter, find_peaks, sosfiltfilt

from . import __version__
from .airflow import analyse_airflow
from .belt import clean_belt
from .capno import analyse_capnogram
from .signal import _runs

EVENT_COLUMNS = (
    "onset_s",
    "end_s",
    "duration_s",
    "event_type",
    "subtype",
    "confidence",
    "evidence_tier",
    "censored_reason",
    "source_sensor",
    "peak_ratio",
    "n_breaths",
)
SENSORS = {"belt", "ac_belt", "rip", "airflow", "capnogram", "impedance", "thermistor", "mri_b0"}


@dataclass
class EventResult:
    events: pd.DataFrame
    breaths: pd.DataFrame
    scores: dict[str, float | None]
    traces: dict[str, np.ndarray]
    summary: dict


def _tapers(depth, measured, start, end):
    """Require an abrupt onset and several elevated breaths followed by recovery."""
    labels = np.full(len(depth), -1, int)
    for i in np.flatnonzero(depth >= 1.45):
        if i < 1 or labels[i] >= 0 or i + 2 >= len(depth):
            continue
        if not np.isfinite(measured[i - 1]) or measured[i] < 1.25 * measured[i - 1]:
            continue
        rise = depth[i] * (1 - measured[i - 1] / measured[i])
        if rise < 0.25 or depth[i + 1] < 1 + 0.30 * (depth[i] - 1) or depth[i + 1] > depth[i]:
            continue
        for j in range(i + 2, len(depth)):
            elapsed = end[j] - start[i]
            part = depth[i : j + 1]
            if elapsed > 60 or not np.isfinite(part).all() or depth[j] > depth[i]:
                break
            steps = -np.diff(part)
            if (
                elapsed >= 10
                and depth[j] <= 0.78 * depth[i]
                and np.mean(steps > 0) >= 0.65
                and rise > 1.35 * np.mean(steps)
                and rise >= 0.5 * (depth[i] - 1)
                and np.median(part[1:-1]) > 1.1
            ):
                # Include the remainder of the descent up to the local baseline.
                while j + 1 < len(depth) and 1 <= depth[j + 1] < depth[j] and end[j + 1] - start[i] <= 60:
                    j += 1
                labels[i : j + 1] = i
                break
            if depth[j] < 1:
                break
    return labels


def annotate_breaths(
    breaths: pd.DataFrame,
    *,
    sensor: str = "belt",
    clip_fraction: float | None = None,
    depth_col: str | None = None,
) -> pd.DataFrame:
    """Annotate complete cycles using a centred 21-cycle reference within each segment."""
    if sensor not in SENSORS:
        raise ValueError(f"Unknown sensor {sensor!r}")
    b = breaths.copy()
    if b.empty:
        for col in ("start_s", "end_s", "duration_s"):
            if col not in b:
                b[col] = pd.Series(dtype=float)
    if "duration_s" not in b:
        b["duration_s"] = b.end_s - b.start_s
    if depth_col is None:
        candidates = ("vt_l", "excursion", "q_peak_in") if sensor == "airflow" else ("excursion",)
        depth_col = next((k for k in candidates if k in b and b[k].notna().any()), None)
    depth = b[depth_col].astype(float) if depth_col else pd.Series(np.nan, index=b.index)
    b["event_censored"] = b.get("clipped", False) | bool(clip_fraction and clip_fraction > 0.05)
    unavailable = b.get("event_unusable", pd.Series(False, index=b.index)).to_numpy(bool)
    depth = depth.where((depth > 0) & ~b.event_censored & ~unavailable)
    duration = b.duration_s.astype(float)
    if not np.isfinite(duration).all() or (duration <= 0).any() or not b.start_s.is_monotonic_increasing:
        raise ValueError("Expected ordered breaths with positive finite durations")
    breaks = b.start_s.sub(b.end_s.shift()).abs().gt(0.75) | unavailable
    for col in ("segment", "source"):
        if col in b:
            breaks |= b[col].ne(b[col].shift())
    groups = breaks.cumsum()
    for name, values in (("depth_ratio", depth), ("duration_ratio", duration.where(~unavailable))):
        reference = values.groupby(groups).transform(
            lambda s: s.rolling(21, center=True, min_periods=3).median()
        )
        b[name] = values / reference
    exp = b.get(
        "exp_pause_s", (b.start_s.shift(-1) - b.end_s).where(groups.eq(groups.shift(-1))).clip(lower=0)
    )
    inh = b.get("inh_pause_s", pd.Series(np.nan, index=b.index, dtype=float))
    b["censored_reason"] = pd.Series(None, index=b.index, dtype=object).mask(
        b.event_censored, "rail_clipping"
    )
    b["post_sigh_pause_s"] = exp
    b["has_inh_pause"] = inh.ge(4)
    b["has_exp_pause"] = exp.ge(4)
    b["burst_id"] = -1
    for idx in b.groupby(groups, sort=False).indices.values():
        g = b.iloc[idx]
        ids = _tapers(
            g.depth_ratio.to_numpy(), depth.iloc[idx].to_numpy(), g.start_s.to_numpy(), g.end_s.to_numpy()
        )
        b.iloc[idx, b.columns.get_loc("burst_id")] = np.where(ids >= 0, ids + idx[0], -1)
    b["in_burst"] = b.burst_id.ge(0)
    deep = b.depth_ratio.ge(1.75 if depth_col == "vt_l" else 1.85)
    timing = b.event_censored & b.duration_ratio.ge(1.5)
    next_long = b.duration_ratio.shift(-1).ge(1.25) & groups.eq(groups.shift(-1))
    support = b.duration_ratio.ge(1.25) | exp.ge(0.4) | next_long
    # A broad crest in cyclic ventilation can exceed a local median for
    # several cycles; an isolated sigh has a distinct cycle-scale maximum.
    flanks = depth.groupby(groups).transform(
        lambda s: pd.concat([s.shift(1), s.shift(-1)], axis=1).max(axis=1)
    )
    deep &= depth.ge(1.22 * flanks)
    b["is_sigh"] = (deep | timing) & ~b.in_burst & ~unavailable
    b["sigh_confidence"] = np.where(b.is_sigh, np.where(timing, 0.4, 0.7 + 0.2 * support), 0.0)
    return b


def _window(fs, seconds):
    return max(1, round(fs * seconds))


def _extract(x, fs, start, sensor, polarity, supplied_loose):
    if sensor == "airflow":
        r = analyse_airflow(x, fs, start_time=start, calibrated=True)
        ix = np.minimum(np.rint(np.arange(len(x)) * r["fs"] / fs).astype(int), len(r["time_s"]) - 1)
        return r["breaths"], r["masks"]["rail_clipped"][ix], r["masks"]["flatline"][ix]
    empty = np.zeros(len(x), bool)
    if sensor == "capnogram":
        return analyse_capnogram(x, fs, start_time_s=start)["breaths"], empty, empty
    _, b, _, masks = clean_belt(
        x,
        fs,
        start_time=start,
        polarity_known=polarity,
        dc_coupled=sensor == "rip",
        loose_min_s=0 if supplied_loose else 4,
        band_hz=(0.05, min(1.0, 0.45 * fs)),
    )
    rail = masks["rail_clipped"]
    if sensor in {"belt", "ac_belt"}:
        # A transient outside an ADC plateau can move the empirical maximum.
        # Repeated identical flat tops/bottoms remain evidence of saturation.
        low, high = np.quantile(x, [0.15, 0.85])
        plateaus = {}
        for i, j in _runs(np.diff(x) == 0):
            if j + 1 - i >= 0.08 * fs and (x[i] >= high or x[i] <= low):
                plateaus.setdefault(x[i], []).append((i, j + 1))
        for runs in plateaus.values():
            if len(runs) >= 3:
                for i, j in runs:
                    rail[i:j] = True
    # clean_belt excludes low-excursion stretches from cycle extraction.
    # For event evidence, distinguish an ADC freeze from low excursion
    # with surviving sensor fluctuations. An explicit loose mask wins.
    loose = masks["loose_belt"].copy()
    for i, j in _runs(loose):
        frozen = any(v - u + 1 >= 4 * fs for u, v in _runs(np.diff(x[i:j]) == 0))
        if not frozen:
            loose[i:j] = False
    return b, rail, loose


def _transients(x, fs, sensor, external):
    """Identify short interruptions returning to same-sign flow, then broadband jerks."""
    scale = np.ptp(np.quantile(x, [0.05, 0.95]))
    swallow = np.zeros(len(x), bool)
    if not scale or len(x) < 5:
        return swallow, external.copy()
    d = np.diff(x, prepend=x[0])
    mad = np.median(np.abs(d - np.median(d)))
    # A discontinuity must also be appreciable in native breath-amplitude units.
    jerk = abs(d) > max(5 * 1.4826 * mad, 0.14 * scale)
    if sensor in {"airflow", "rip"}:
        quiet = (
            abs(x) < 0.035 * scale
            if sensor == "airflow"
            else abs(gaussian_filter1d(x, max(0.65, 0.05 * fs), order=1)) < 0.06 * scale / fs
        )
        for a, b in _runs(quiet):
            if a < 2 or b >= len(x) - 1 or not 0.08 <= (b - a) / fs < 2.5:
                continue
            w = _window(fs, 0.24)
            left, right = x[max(0, a - w) : a], x[b : b + w]
            if sensor == "airflow":
                before, after = np.median(left), np.median(right)
                notch = before * after > 0 and min(abs(before), abs(after)) > 0.12 * scale
            else:
                before, after = left[-1] - left[0], right[-1] - right[0]
                notch = before * after > 0 and min(abs(before), abs(after)) > 0.024 * scale
            if notch:
                swallow[a:b] = True
    if fs > 4 and len(x) > 18:
        high = sosfiltfilt(butter(2, 1.5, fs=fs, btype="high", output="sos"), x)
        energy = np.sqrt(np.maximum(0, uniform_filter1d(high**2, _window(fs, 0.3))))
        jerk |= energy > max(0.13 * scale, 6 * np.median(energy))
    guard = maximum_filter1d(swallow, _window(fs, 0.8))
    motion = maximum_filter1d(jerk & ~guard, _window(fs, 0.8)) | external
    swallow &= ~maximum_filter1d(motion, _window(fs, 0.5))
    return swallow, motion


@lru_cache(maxsize=8)
def _phrenic_step_response(corner_hz):
    """Render a displacement step through the optional forward transducer."""
    try:
        from phrenic import Hardware, simulate_sensors_from_flow
    except ImportError:
        return None
    hz = Hardware().ac_highpass_hz if corner_hz is None else float(corner_hz)
    fs = 25.0
    time = np.arange(35 * int(fs)) / fs
    volume = (time >= 2).astype(float)
    replay = simulate_sensors_from_flow(
        np.gradient(volume) * fs, fs, volume_l=volume, rc_ab_lag_s=0, noise_level=0, ac_highpass_hz=hz
    )
    ix = np.flatnonzero(time >= 2)
    return time[ix] - 2, replay["ac_belt"][ix]


def _decay(x, fs, a, b, scale, model):
    """Fit the observed tail to the one-pole AC step response, including its DC offset."""
    for start in (a, max(0, a - _window(fs, 1.5))):
        y = x[start:b]
        if len(y) < 4 or np.ptp(y) < 0.009 * scale:
            continue
        times = np.arange(len(y)) / fs
        corners = [0.025, 0.05, 0.08, 0.12, 0.18]
        templates = [np.exp(-2 * np.pi * hz * times) for hz in corners]
        if model is not None:
            templates.append(np.interp(times, *model))
        for template in templates:
            design = np.column_stack((template, np.ones_like(template)))
            pred = design @ np.linalg.lstsq(design, y, rcond=None)[0]
            if np.mean((pred - y) ** 2) < 0.02 * np.var(y):
                return True
    return False


def _ac_pauses(y, fs, period):
    """Find loss and return of oscillation while an AC strap is still recording."""
    if fs <= 1.2 or len(y) <= max(15, 3 * fs * period):
        return []
    sos = butter(2, [0.15, 0.60], fs=fs, btype="bandpass", output="sos")
    wave = sosfiltfilt(sos, y)
    power = uniform_filter1d(wave**2, _window(fs, period / 2))
    rms = np.sqrt(np.maximum(0, power))
    ref = pd.Series(rms).rolling(_window(fs, 90), center=True, min_periods=1).quantile(0.65).to_numpy()
    pauses = []
    flank = _window(fs, 2 * period)
    for i, j in _runs(rms < 0.35 * ref):
        if j - i < 4 * fs or i < flank or j + flank > len(y):
            continue
        # Exclude the filter transition at either end when checking the quiet core.
        trim = min(_window(fs, period / 2), (j - i) // 4)
        core = slice(i + trim, j - trim)
        if np.median(rms[core]) > 0.15 * np.median(ref[core]):
            continue
        before, after = slice(i - flank, i), slice(j, j + flank)
        if any(np.median(rms[side]) < 0.6 * np.median(ref[side]) for side in (before, after)):
            continue
        # Third differences suppress a smooth AC relaxation and retain sample
        # jitter. Require residual variation of both signs relative to the
        # neighbouring recording; a frozen ADC or noiseless decay fails here.
        residual = np.diff(y[core], n=3)
        if len(residual) < 3:
            continue
        jitter = min(np.median(abs(np.diff(y[side], n=3))) for side in (before, after))
        floor = max(0.05 * jitter, 16 * np.spacing(np.max(abs(y[core]))))
        low, high = np.quantile(residual, [0.25, 0.75])
        if low < -floor and high > floor:
            pauses.append((i, j, True))
    return pauses


def _effort(chest, abdomen, a, b, fs):
    if chest is None:
        return None
    verdicts = []
    for c, d in zip(np.array_split(chest[a:b], 2), np.array_split(abdomen[a:b], 2)):
        if len(c) < 3 or not np.isfinite(c + d).all():
            return None
        ratios = []
        for values, ref in ((c, chest), (d, abdomen)):
            nearby = ref[max(0, a - _window(fs, 30)) : a]
            nearby = nearby[np.isfinite(nearby)]
            if len(nearby) < fs * 3 or np.std(nearby) == 0:
                return None
            ratios.append(np.std(values) / np.std(nearby))
        if max(ratios) <= 0.15:
            verdicts.append("central")
        elif min(ratios) > 0.15 and max(ratios) <= 0.70 and np.corrcoef(c, d)[0, 1] >= 0.25:
            verdicts.append("reduced_effort")
        elif min(ratios) > 0.2 and np.corrcoef(c, d)[0, 1] < -0.25:
            verdicts.append("obstructive")
        else:
            return None
    if verdicts[0] == verdicts[1]:
        return verdicts[0]
    return "mixed" if set(verdicts) == {"central", "obstructive"} else None


def _periodic(env, fs, reference):
    """Two complete peak–trough–peak or trough–peak–trough cycles."""
    # The envelope modulation of interest is below 1/30 Hz.
    stride = max(1, int(fs / 2))
    samples = np.arange(0, len(env), stride)
    fs /= stride
    smooth = gaussian_filter1d(env[samples], max(0.5, fs * 3), mode="nearest")
    hits = []
    for sign in (1, -1):
        peaks = find_peaks(sign * smooth, distance=_window(fs, 24), prominence=0.15 * reference)[0]
        peaks = np.unique(np.r_[0, peaks, len(smooth) - 1])
        for a, m, b in zip(peaks, peaks[1:], peaks[2:]):
            periods = np.diff([a, m, b]) / fs
            if np.min(periods) < 30 or np.max(periods) > 90 or max(periods) / min(periods) > 1.45:
                continue
            turns = []
            for i, j in ((a, m), (m, b)):
                y = smooth[i : j + 1]
                template = sign * np.cos(2 * np.pi * np.arange(len(y)) / (len(y) - 1))
                if np.corrcoef(y, template)[0, 1] < 0.92:
                    break
                turns.append(np.ptp(y))
                turning = np.argmin(sign * y) / (j - i)
                if (
                    not 0.18 <= turning <= 0.82
                    or np.ptp(y) < 0.45 * y.max()
                    or np.ptp(y) < 0.25 * reference
                ):
                    break
            else:
                if min(turns) >= 0.65 * max(turns):
                    # Extend to supported adjacent extrema, including partial edge cycles.
                    half = int((b - a) / 4)
                    lo, hi = max(0, a - half), min(len(smooth) - 1, b + half)
                    for left, right in ((lo, a), (b, hi)):
                        flank = smooth[left : right + 1]
                        if len(flank) < 4 or np.ptp(flank) < 0.55 * np.mean(turns):
                            continue
                        shape = sign * np.cos(np.pi * np.arange(len(flank)) / (len(flank) - 1))
                        if right == a:
                            shape = -shape
                        if np.corrcoef(flank, shape)[0, 1] > 0.93:
                            if right == a:
                                a = lo
                            else:
                                b = hi
                    hits.append((a, b + 1))
    mask = np.zeros(len(env), bool)
    for a, b in hits:
        mask[a * stride : b * stride] = True
    return mask


def _envelopes(x, fs, period):
    width = _window(fs, period)
    # Local peak-to-peak excursion preserves flat plateaus at any strap position.
    env = maximum_filter1d(x, width) - minimum_filter1d(x, width)
    series = pd.Series(env)
    base = series.rolling(_window(fs, 90), center=True, min_periods=1).quantile(0.65).to_numpy()
    base = np.maximum(base, np.finfo(float).eps * max(abs(x).max(), 1.0))
    return env, base


def _low_intervals(y, fs, period, sensor, ratio, base):
    # A centred range erodes the edges of a flat event by up to half a breath.
    # Short-window range localises a flat dwell independently of slow attenuation.
    short = _window(fs, 0.6)
    flat = (maximum_filter1d(y, short) - minimum_filter1d(y, short)) < 0.035 * base
    if sensor == "airflow":
        flat &= abs(y) <= 0.08 * base
    flat_windows = []
    for i, j in _runs(flat):
        if j - i < (4 - 0.5) * fs and j - i < 2.2 * period * fs:
            continue
        i, j = max(0, i - short // 2), min(len(y), j + short // 2)
        if (j - i) / fs < min(4, 2.2 * period):
            continue
        flat_windows.append((i, j))
    intervals = [(i, j, True) for i, j in flat_windows]
    # Refine the edges of reduced (still cycling) ventilation on a
    # phase-insensitive amplitude proxy. A fixed padding can promote
    # an eight-second dip into a ten-second event.
    speed = gaussian_filter1d(y, max(0.6, 0.08 * fs), order=1) * fs * period / (2 * np.pi)
    amplitude = np.hypot(y - uniform_filter1d(y, _window(fs, period)), speed)
    for i, j in _runs(ratio <= 0.70):
        if (j - i) / fs < 10 - period or any(i < v and j > u for u, v in flat_windows):
            continue
        radius = _window(fs, period)
        interior = amplitude[i + radius // 2 : j - radius // 2]
        if not len(interior):
            continue
        low = np.mean(interior)
        boundaries = []
        for edge, direction in ((i, -1), (j, 1)):
            left, right = max(0, edge - radius), min(len(y), edge + radius)
            outside = (
                amplitude[max(0, left - 2 * radius) : left]
                if direction == -1
                else amplitude[right : right + 2 * radius]
            )
            if len(outside) < radius:
                boundaries.append(edge)
                continue
            high = np.mean(outside)
            # Moving the split trades one low-amplitude residual for a normal one.
            residual = (amplitude[left:right] - high) ** 2 - (amplitude[left:right] - low) ** 2
            loss = np.r_[0, np.cumsum(residual)]
            boundaries.append(left + (np.argmin(loss) if direction == -1 else np.argmax(loss)))
        start, stop = boundaries
        stop = min(len(y), stop + 1)
        if stop - start >= np.ceil(fs * 10):
            intervals.append((start, stop, False))
    return intervals


def _sample_mask(t, left, right, mask):
    total = np.r_[0, np.cumsum(mask)]
    return total[t.searchsorted(right, side="right")] > total[t.searchsorted(left)]


def detect_events(
    signal: np.ndarray,
    fs: float,
    *,
    sensor: str = "belt",
    time_s: np.ndarray | None = None,
    breaths: pd.DataFrame | None = None,
    summary: dict | None = None,
    clip_mask: np.ndarray | None = None,
    loose_mask: np.ndarray | None = None,
    rip_chest: np.ndarray | None = None,
    rip_abdomen: np.ndarray | None = None,
    spo2: np.ndarray | None = None,
    spo2_fs: float | None = None,
    motion: np.ndarray | None = None,
    polarity_known: str = "unknown",
    use_phrenic_model: bool = False,
) -> EventResult:
    """Detect research event candidates. Airflow is inspiration-positive flow in L/s.

    Supply synchronised auxiliary channels on the primary grid, or SpO2 samples
    starting at the first primary sample at spo2_fs. An explicit loose_mask
    distinguishes known strap failure from independently observed low excursion.
    """
    x = np.asarray(signal, float)
    if x.ndim != 1 or not len(x) or not np.isfinite(fs) or fs <= 0 or sensor not in SENSORS:
        raise ValueError("Expected a non-empty waveform, recognised sensor and positive sample rate")
    t = np.arange(len(x)) / fs if time_s is None else np.asarray(time_s, float)
    if t.shape != x.shape or not np.isfinite(t).all() or (np.diff(t) <= 0).any():
        raise ValueError("Expected strictly increasing sample times on the signal grid")

    def channel(values, dtype):
        if values is None:
            return np.zeros(len(x), dtype)
        v = np.asarray(values, dtype)
        if v.shape != x.shape:
            raise ValueError("Auxiliary channel must match the signal grid")
        return v.copy()

    rail, loose = channel(clip_mask, bool), channel(loose_mask, bool)
    external = channel(motion, float) > 0.5
    if (rip_chest is None) != (rip_abdomen is None):
        raise ValueError("Provide both chest and abdomen for effort classification")
    chest = channel(rip_chest, float) if rip_chest is not None else None
    abdomen = channel(rip_abdomen, float) if rip_abdomen is not None else None
    sat = np.asarray(spo2, float) if spo2 is not None else None
    if sat is not None:
        if sat.ndim != 1 or (spo2_fs is None and sat.shape != x.shape):
            raise ValueError("Provide spo2_fs for a separate saturation grid")
        if spo2_fs is not None and (not np.isfinite(spo2_fs) or spo2_fs <= 0):
            raise ValueError("Expected a positive saturation sample rate")
        sat_t = t if spo2_fs is None else t[0] + np.arange(len(sat)) / spo2_fs

    info = dict(summary or {})
    model = (
        _phrenic_step_response(info.get("ac_highpass_hz"))
        if use_phrenic_model and sensor in {"belt", "ac_belt", "rip"}
        else None
    )
    if model is not None:
        # The forward model saturates at an ADC limit. A known rail identifies
        # even a single clipped sample which empirical plateau QC can miss.
        for key, compare in (("belt_upper_rail", np.greater_equal), ("lower_rail", np.less_equal)):
            if info.get(key) is not None:
                rail |= compare(x, info[key])
    finite = np.isfinite(x)
    spans = []
    for a, b in _runs(finite):
        cuts = np.flatnonzero(np.diff(t[a:b]) > 1.5 / fs) + a + 1
        edges = np.r_[a, cuts, b]
        spans.extend(itertools.pairwise(edges))
    swallow = np.zeros(len(x), bool)
    moving = external.copy()
    frames = []
    for a, b in spans:
        if b - a < max(5, fs * 2):
            continue
        if breaths is None or summary is None:
            frame, inferred_rail, inferred_loose = _extract(
                x[a:b], fs, t[a], sensor, polarity_known, loose_mask is not None
            )
            frames.append(frame)
            if clip_mask is None:
                rail[a:b] |= inferred_rail
            if loose_mask is None:
                loose[a:b] |= inferred_loose
        swallow[a:b], moving[a:b] = _transients(x[a:b], fs, sensor, external[a:b])
    btab = (
        breaths.copy()
        if breaths is not None
        else pd.concat(frames, ignore_index=True)
        if frames
        else pd.DataFrame()
    )
    invalid = ~finite | loose
    if len(btab):
        btab["clipped"] = btab.get("clipped", False) | _sample_mask(t, btab.start_s, btab.end_s, rail)
        btab["event_unusable"] = _sample_mask(t, btab.start_s, btab.end_s, invalid | moving | swallow)
        for left, right in zip(t[:-1][np.diff(t) > 1.5 / fs], t[1:][np.diff(t) > 1.5 / fs]):
            btab["event_unusable"] |= (btab.start_s < right) & (btab.end_s > left)
    fraction = max(float(info.get("clip_fraction") or 0), rail.sum() / max(1, finite.sum()))
    btab = annotate_breaths(btab, sensor=sensor, clip_fraction=fraction)
    censored = bool(fraction or btab.event_censored.any() or info.get("sigh_rate_censored"))
    traces = {k: np.zeros(len(t)) for k in ("sigh_prob", "burst_prob", "pause_prob", "periodic_prob")}
    rows = []

    def emit(start, stop, kind, subtype, tier, confidence, ratio=np.nan, count=0, reason=None):
        rows.append(
            (start, stop, stop - start, kind, subtype, confidence, tier, reason, sensor, ratio, count)
        )

    for row in btab[btab.is_sigh].itertuples():
        tier = "clipped_timing_only" if row.event_censored else "breath_depth"
        emit(
            row.start_s,
            row.end_s,
            "sigh",
            "isolated_sigh",
            tier,
            row.sigh_confidence,
            row.depth_ratio,
            1,
            "rail_clipping" if row.event_censored else None,
        )
        traces["sigh_prob"][t.searchsorted(row.start_s) : t.searchsorted(row.end_s)] = row.sigh_confidence
    taper_support = np.zeros(len(t), bool)
    for _, g in btab[btab.in_burst].groupby("burst_id"):
        taper_support[t.searchsorted(g.start_s.iloc[0]) : t.searchsorted(g.end_s.iloc[-1])] = True
        emit(
            g.start_s.iloc[0],
            g.end_s.iloc[-1],
            "tapering_burst",
            "descending_envelope",
            "breath_depth",
            0.85,
            g.depth_ratio.max(),
            len(g),
        )
    period = np.clip(btab.duration_s.median(), 2, 8) if len(btab) else 4.0
    counts = {"apnoea": 0, "hypopnoea": 0}
    effective = finite & ~loose & ~rail & ~moving
    for left, right in spans:
        for a, b in _runs((moving | swallow)[left:right] & ~invalid[left:right] & ~rail[left:right]):
            a, b = a + left, b + left
            kind = "motion" if moving[a:b].any() else "swallow"
            emit(t[a], t[b - 1] + 1 / fs, "swallow_or_motion", kind, "waveform_transient", 0.75)
        for lo, hi in _runs(effective[left:right]):
            a, b = left + lo, left + hi
            y = x[a:b]
            if len(y) < fs * max(8, period * 2) or np.ptp(y) == 0:
                continue
            env, base = _envelopes(y, fs, period)
            ratio = env / base
            if len(y) > fs * 30 and fs > 0.21 and fraction <= 0.05:
                centre = uniform_filter1d(y, _window(fs, period), mode="nearest")
                rms = np.sqrt(np.maximum(0, uniform_filter1d((y - centre) ** 2, _window(fs, 6))))
                filt = butter(2, [0.02, 0.10], fs=fs, btype="bandpass", output="sos")
                if len(y) > 18:
                    band = sosfiltfilt(filt, rms)
                    power = np.sqrt(np.maximum(0, uniform_filter1d(band**2, _window(fs, 12))))
                    damper = maximum_filter1d(traces["sigh_prob"][a:b], _window(fs, 12))
                    morphology = gaussian_filter1d(taper_support[a:b].astype(float), max(0.5, fs))
                    traces["burst_prob"][a:b] = np.maximum(
                        0.8 * morphology, np.clip(4 * power / base, 0, 1)
                    ) * (1 - damper)
            periodic = (
                _periodic(env, fs, np.median(base))
                if len(y) >= fs * 60 and fraction <= 0.05
                else np.zeros(len(y), bool)
            )
            for i, j in _runs(periodic):
                emit(
                    t[a + i],
                    t[a + j - 1] + 1 / fs,
                    "periodic_breathing",
                    "crescendo_decrescendo",
                    "envelope_modulation",
                    0.8,
                )
            traces["periodic_prob"][a:b] = 0.8 * periodic
            traces["burst_prob"][a:b][periodic] *= 0.2

            intervals = _low_intervals(y, fs, period, sensor, ratio, base)
            if sensor in {"belt", "ac_belt"}:
                pauses = _ac_pauses(y, fs, period)
                # On AC belts a raw flat/decaying level alone is ambiguous.
                # Keep partial reductions separately from oscillation arrests.
                reductions = [
                    (i, j, False)
                    for i, j, flat in intervals
                    if not flat
                    and not any(i < stop and j > start for start, stop, _ in pauses)
                    and not _decay(y, fs, i, j, np.median(base), model)
                ]
                intervals = pauses + reductions
            for i, j, is_flat in intervals:
                start, stop = t[a + i], t[a + j - 1] + 1 / fs
                dur = stop - start
                if not is_flat and (dur < 10 - 1e-8 or periodic[i:j].any() or fraction > 0.05):
                    continue
                # A partial reduction requires a sustained low plateau. A
                # gradual dip that immediately recovers is modulation.
                if not is_flat:
                    core = ratio[i + _window(fs, period / 2) : j - _window(fs, period / 2)]
                    if len(core) < fs * 4 or (
                        np.ptp(np.quantile(core, [0.1, 0.9])) > 0.27 and np.median(core) > 0.15
                    ):
                        continue
                desat = False
                if sat is not None:
                    pre = sat[(sat_t >= start - 20) & (sat_t < start) & np.isfinite(sat)]
                    nadir = sat[(sat_t >= start + 10) & (sat_t <= start + 45) & np.isfinite(sat)]
                    desat = bool(len(pre) and len(nadir) and np.median(pre) - nadir.min() >= 3)
                effort = _effort(chest, abdomen, a + i, a + j, fs)
                airway = sensor in {"airflow", "capnogram", "thermistor"}
                supported = airway or effort is not None or desat
                tier = (
                    "confirmed_spo2"
                    if desat
                    else "airway_signal"
                    if airway
                    else "dual_rip"
                    if effort
                    else "belt_only_unconfirmed"
                )
                r = float(np.median(ratio[i:j] if is_flat else core))
                if is_flat:
                    subtype = (
                        ("confirmed_hold" if dur >= 8 else "prolonged_pause")
                        if supported
                        else "flat_belt_candidate"
                    )
                    emit(start, stop, "pause_or_hold", subtype, tier, 0.85 if supported else 0.4, r)
                    traces["pause_prob"][a + i : a + j] = 0.85 if supported else 0.4
                if dur >= 10 - 1e-8:
                    category = "apnoea" if r <= 0.15 else "hypopnoea"
                    subtype = (
                        ((category if effort == "reduced_effort" else effort) or category)
                        if supported
                        else "flat_belt_candidate"
                    )
                    emit(start, stop, "apnoea_hypopnoea", subtype, tier, 0.8 if supported else 0.4, r)
                    if supported:
                        counts[category] += 1
    # A prolonged cycle can flag a pause even when the dwell boundaries
    # are unresolved. AC-coupled timing alone also fits instrument decay.
    if sensor in {"airflow", "capnogram", "rip", "thermistor"}:
        prolonged = btab.duration_ratio.ge(2.2) & ~btab.is_sigh & ~btab.event_censored
        for row in btab[prolonged].itertuples():
            i, j = t.searchsorted([row.start_s, row.end_s])
            if i == j or not effective[i:j].all() or row.event_unusable or traces["pause_prob"][i:j].any():
                continue
            emit(
                row.start_s,
                row.end_s,
                "pause_or_hold",
                "prolonged_cycle_candidate",
                "cycle_timing",
                0.4,
                count=1,
            )
            traces["pause_prob"][i:j] = 0.4
    events = pd.DataFrame(rows, columns=EVENT_COLUMNS).sort_values(
        "onset_s", kind="stable", ignore_index=True
    )
    span = float((finite & ~loose).sum() / fs)

    def rate(n, seconds):
        return float(n * seconds / span) if span else None

    kinds = events.event_type
    depth_ok = bool(btab.depth_ratio.notna().any() and not censored)
    scores = {
        "sigh_rate_per_min": rate((kinds == "sigh").sum(), 60) if depth_ok else None,
        "sigh_score": float(traces["sigh_prob"][finite & ~loose].mean()) if depth_ok and span else None,
        "burst_rate_per_min": rate((kinds == "tapering_burst").sum(), 60) if depth_ok else None,
        "burst_occupancy": rate(events.duration_s[kinds == "tapering_burst"].sum(), 1)
        if depth_ok
        else None,
        "burst_score": rate(traces["burst_prob"].sum() / fs, 1) if depth_ok else None,
        "pause_rate_per_min": rate((kinds == "pause_or_hold").sum(), 60),
        "apnoea_index_per_hr": rate(counts["apnoea"], 3600),
        "hypopnoea_index_per_hr": rate(counts["hypopnoea"], 3600),
        "periodic_occupancy": rate(events.duration_s[kinds == "periodic_breathing"].sum(), 1)
        if fraction <= 0.05
        else None,
        "swallow_rate_per_min": rate((events.subtype == "swallow").sum(), 60),
        "motion_fraction": rate((moving & finite & ~loose).sum() / fs, 1),
        "depth_censored": censored,
    }
    if sensor not in {"airflow", "capnogram", "thermistor"} and chest is None and sat is None:
        scores["apnoea_index_per_hr"] = scores["hypopnoea_index_per_hr"] = None
    for trace in traces.values():
        trace[invalid] = np.nan
    info.update(
        source_sensor=sensor,
        observed_s=span,
        sampling_rate_hz=float(fs),
        clip_fraction=float(fraction),
        depth_censored=censored,
        phrenic_model_used=model is not None,
    )
    return EventResult(events, btab, scores, {"time_s": t, **traces}, info)


def _harp_frame(rows, columns):
    """Use nullable measures so to_dict('records') gives HARP None for missing values."""
    types = dict.fromkeys(columns, "string")
    for key in ("score", "onset_sd_s", "severity"):
        if key in types:
            types[key] = "Float64"
    types.update(event_number="Int64", onset_s="float64", duration_s="float64")
    if "evidence_channels" in types:
        types["evidence_channels"] = "object"
    frame = pd.DataFrame.from_records(rows, columns=columns).astype(types)
    frame = frame.sort_values("onset_s", kind="stable", ignore_index=True)
    if "source_channel" in frame:
        frame["event_number"] = frame.groupby("source_channel", sort=False).cumcount() + 1
    else:
        frame["event_number"] = np.arange(1, len(frame) + 1, dtype=np.int64)
    return frame


def to_harp_event_tables(
    result: EventResult,
    run_id: str,
    *,
    source_channel: str | None = None,
    evidence_channels: tuple[str, ...] | list[str] | None = None,
    source_clock_id: str | None = None,
    time_reference_id: str | None = None,
    clip_mask: np.ndarray | None = None,
    loose_mask: np.ndarray | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return HARP respiratory and sensor event records on the input sample clock.

    Pass either frame's to_dict("records") to the corresponding HARP writer.
    HARP serialises the evidence-channel list and accepts periodic_breathing with
    strict_kinds=False. Onset uncertainty and artefact severity are unmeasured.
    """
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("run_id must be a non-empty string")
    if evidence_channels is not None and (
        not isinstance(evidence_channels, (list, tuple))
        or not all(isinstance(c, str) and c.strip() for c in evidence_channels)
    ):
        raise ValueError("evidence_channels must be a list or tuple of channel names")
    provenance = {
        "run_id": run_id,
        "time_reference_id": time_reference_id or run_id,
        "detector": "neuroresp.events",
        "detector_version": __version__,
    }
    primary = source_channel or result.summary.get("source_sensor")
    resp_rows, sensor_rows = [], []
    mapping = {"sigh": "sigh", "tapering_burst": "burst", "periodic_breathing": "periodic_breathing"}
    for row in result.events.itertuples(index=False):
        channel = source_channel or row.source_sensor or primary
        subtype = row.subtype
        fields = ("subtype", "evidence_tier", "censored_reason", "peak_ratio", "n_breaths")
        motion = row.event_type == "swallow_or_motion" and subtype == "motion"
        details = {}
        for field in fields + (("confidence",) if motion else ()):
            value = getattr(row, field)
            if isinstance(value, np.generic):
                value = value.item()
            details[field] = None if pd.isna(value) else value
        common = {**provenance, "onset_s": row.onset_s, "duration_s": row.duration_s,
                  "details": json.dumps(details, allow_nan=False)}
        if motion:
            sensor_rows.append(
                {
                    **common,
                    "kind": "motion_spike",
                    "source_channel": channel,
                    "source_clock_id": source_clock_id,
                }
            )
            continue
        if row.event_type == "pause_or_hold":
            kind = "breath_hold" if row.duration_s >= 8 or "hold" in subtype else "pause"
        elif row.event_type == "apnoea_hypopnoea":
            kind = "hypopnoea" if "hypopnoea" in subtype else "apnoea"
        elif row.event_type == "swallow_or_motion" and subtype == "swallow":
            kind = "swallow"
        elif row.event_type in mapping:
            kind = mapping[row.event_type]
        else:
            raise ValueError(f"Unknown event {row.event_type!r} with subtype {subtype!r}")
        channels = [channel] if evidence_channels is None else list(evidence_channels)
        resp_rows.append(
            {
                **common,
                "kind": kind,
                "score": row.confidence,
                "evidence_channels": channels,
            }
        )

    for mask, kind in ((clip_mask, "rail_clip"), (loose_mask, "strap_loose")):
        if mask is None:
            continue
        t = np.asarray(result.traces["time_s"], dtype=float)
        active = np.asarray(mask, dtype=bool)
        if t.ndim != 1 or active.shape != t.shape:
            raise ValueError("Event masks must match the time_s grid")
        if not active.any():
            continue
        if primary is None:
            sources = result.events.source_sensor.dropna().unique()
            if len(sources) != 1:
                raise ValueError("A source_channel is required for these sensor masks")
            primary = sources[0]
        rate = result.summary.get("sampling_rate_hz")
        steps = np.diff(t)
        if not np.isfinite(t).all() or (steps <= 0).any():
            raise ValueError("Expected finite, increasing event mask timestamps")
        dt = 1 / rate if rate else np.median(steps) if len(steps) else np.nan
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("A sample interval is required to time the sensor masks")
        # End at the next sample, or one nominal sample after a gap edge or final sample.
        gaps = np.flatnonzero(steps > 1.5 * dt) + 1
        widths = np.r_[np.where(steps > 1.5 * dt, dt, steps), dt]
        for start, stop in _runs(active):
            edges = np.r_[start, gaps[(gaps > start) & (gaps < stop)], stop]
            for i, j in itertools.pairwise(edges):
                sensor_rows.append(
                    {
                        **provenance,
                        "source_channel": primary,
                        "kind": kind,
                        "onset_s": t[i],
                        "duration_s": t[j - 1] - t[i] + widths[j - 1],
                        "source_clock_id": source_clock_id,
                        "details": "{}",
                    }
                )

    key = ("run_id", "event_number")
    interval = ("kind", "onset_s", "duration_s")
    detector = ("detector", "detector_version")
    tail = ("time_reference_id", "details")
    resp_columns = key + interval + ("onset_sd_s", "score", "evidence_channels") + detector + tail
    sensor_columns = key + ("source_channel",) + interval + ("severity",) + detector + ("source_clock_id",) + tail
    return _harp_frame(resp_rows, resp_columns), _harp_frame(sensor_rows, sensor_columns)
