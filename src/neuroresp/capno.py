"""Breath-resolved expired CO2 and end-tidal regressors on the acquisition clock."""
from __future__ import annotations

import argparse
import gzip
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, correlate, sosfiltfilt

from . import __version__
from .belt import _physio_metadata
from .io import check_output_collisions, respiration_table
from .signal import _runs
from .types import RespSeries


def estimate_capno_delay(co2, ref_resp, fs_hz, *, max_delay_s=15., reference_kind="flow"):
    """Effective positive gas lag (seconds) behind an inspiration-positive reference.

    Flow is compared directly to inverted gas. For a belt, compare its rate of
    expansion (reference_kind="belt"). Includes airway washout, sensor response
    and reference phase. Regular pacing can give cycle aliases. Limit the search
    using acquisition knowledge. Returns NaN for unsupported or weak alignment.
    """
    x, y = (np.asarray(v, dtype=float) for v in (co2, ref_resp))
    if (x.ndim != 1 or x.shape != y.shape or not np.isfinite(fs_hz) or fs_hz <= 2
            or not np.isfinite(max_delay_s) or max_delay_s <= 0):
        raise ValueError("Expected synchronous vectors, fs_hz > 2 and a positive search window")
    if reference_kind not in ("flow", "belt"):
        raise ValueError("reference_kind must be flow or belt")
    nl = round(fs_hz * max_delay_s)
    if nl >= x.size or not nl:
        return np.nan
    score = np.zeros(nl + 1)
    support = 0
    sos = butter(2, (.04, min(.95, fs_hz * .45)), fs=fs_hz, btype="bandpass", output="sos")
    for a, b in _runs(np.isfinite(x) & np.isfinite(y)):
        if b-a < max(22, 2*nl + 1, fs_hz*15):
            continue
        if np.ptp(x[a:b]) == 0 or np.ptp(y[a:b]) == 0:
            continue
        gas, ref = (sosfiltfilt(sos, v[a:b]) for v in (-x, y))
        if reference_kind == "belt":
            ref = np.gradient(ref)
        # Equal length overlap at every lag. Clip isolated spikes before scoring.
        gas, ref = (np.clip(v, *np.percentile(v, [1, 99])) for v in (gas, ref))
        ref = ref[:len(ref)-nl]
        ref -= ref.mean()
        m = len(ref)
        sums = np.r_[0., gas.cumsum()]
        squares = np.r_[0., (gas**2).cumsum()]
        power = squares[m:]-squares[:-m] - (sums[m:]-sums[:-m])**2/m
        norm = np.sqrt(np.maximum(power, 0)) * np.linalg.norm(ref)
        if np.min(norm) <= 0:
            continue
        score += m * correlate(gas, ref, mode="valid", method="fft") / norm
        support += m
    if not support or score.max()/support < .25:
        return np.nan
    # Prefer the earliest local maximum equivalent within 0.01 correlation.
    peaks = np.flatnonzero((score >= np.r_[-np.inf, score[:-1]])
                           & (score >= np.r_[score[1:], -np.inf]))
    return float(peaks[score[peaks] >= score.max() - .01*support][0] / fs_hz)


def _cycles(x, fs, calibrated, check):
    """Use each measured expiratory lobe and its two flanking inspiratory downstrokes."""
    gas = gaussian_filter1d(x, max(.4, .035*fs), mode="nearest")
    span = float(np.ptp(np.percentile(gas, [3, 97])))
    # Sample moving low and high levels so inspired-gas challenges retain cycles.
    step = max(1, round(fs))
    anchors = np.unique(np.r_[np.arange(0, len(x), step), len(x)-1])
    width = round(6*fs)
    bounds = np.array([np.percentile(gas[max(0,i-width):i+width+1], [10, 90])
                       for i in anchors])
    level = np.interp(np.arange(len(x)), anchors, bounds.mean(axis=1))
    floor = max(.8 if calibrated else 0., .05*span)
    near_zero = np.abs(x) <= max(.7 if calibrated else 0., .035*span)
    hold = np.zeros(len(x), bool)
    for a, b in _runs(near_zero):
        if b-a >= np.ceil(4*fs):
            hold[a:b] = True
    lobes = []
    for a, b in _runs(gas > level):
        if a == 0 or b == len(x) or b-a < max(3, .18*fs):
            continue
        peak = a + np.argmax(gas[a:b])
        height = gas[peak] - min(gas[a-1], gas[b])
        if height <= floor:
            continue
        # Exclude the Phase II upstroke and the start of inspiratory washout.
        high = np.flatnonzero(gas[a:b] >= gas[peak] - .15 * height) + a
        end = high[-1]
        left = max(high[0], a + round(.50 * (end-a)))
        slope = np.nan
        end -= round(.08 * (end-a))  # Stay clear of inspiratory downstroke curvature.
        if end-left >= max(2, .1*fs):
            slope = float(np.polyfit(np.arange(end-left+1)/fs, gas[left:end+1], 1)[0])
        peak = left + np.argmax(gas[left:high[-1]+1])
        lobes.append((a, b, peak, left, gas[peak], slope))
    rows = []
    for previous, (up, end, peak, plateau, et, slope) in itertools.pairwise(lobes):
        start = previous[1]
        if up-start < max(1, .12*fs):
            continue
        baseline = np.percentile(gas[start:up], 10)
        if et-baseline <= floor:
            continue
        # Elevated inspired CO2 may reflect delivered gas, rebreathing or offset.
        raised = bool(baseline > .15*et) if check and calibrated else None
        rows.append((start, up, plateau, peak, end, et, slope, baseline, raised))
    return gas, hold, rows


def analyse_capnogram(co2, fs_hz, *, start_time_s=0.0, units="auto", barometric_mmhg=760.0,
                      delay_s=0.0, dead_space_check=True):
    """Extract complete downstroke-to-downstroke cycles and a linear EtCO2 envelope.

    Timing landmarks use gas transitions, so durations include dead-space washout.
    Four seconds near zero flags a candidate hold, including possible sensor loss.
    Across a hold the envelope interpolates between measured expirations; the
    stillness mask marks the unmeasured interval. Missing samples split the trace.
    Uncalibrated input keeps native amplitudes and leaves mmHg fields missing.
    """
    x = np.asarray(co2, dtype=float)
    if (x.ndim != 1 or not x.size or not np.isfinite(fs_hz) or fs_hz <= 0
            or not np.isfinite([start_time_s, delay_s, barometric_mmhg]).all()
            or delay_s < 0 or barometric_mmhg <= 0):
        raise ValueError("Expected one channel, positive fs and pressure, finite time and non-negative delay")
    observed = np.isfinite(x)
    if units == "auto":
        units = "%" if observed.any() and np.percentile(x[observed], 95) <= 12 else "mmHg"
    if units not in ("%", "mmHg", "a.u."):
        raise ValueError("units must be auto, %, mmHg or a.u.")
    calibrated = units != "a.u."
    out_unit = "mmHg" if calibrated else "a.u."
    x = np.where(observed, x * (barometric_mmhg / 100 if units == "%" else 1.), np.nan)
    time = start_time_s-delay_s + np.arange(len(x))/fs_hz
    wave, rv, rvt, phase, envelope = (np.full(len(x), np.nan) for _ in range(5))
    hold = np.zeros(len(x), bool)
    peaks, troughs, rows = [], [], []
    for a, b in _runs(observed):
        smooth, hold[a:b], cycles = _cycles(x[a:b], fs_hz, calibrated, dead_space_check)
        wave[a:b] = -smooth
        rv[a:b] = pd.Series(smooth).rolling(max(1, round(fs_hz*6)), center=True, min_periods=1).std(ddof=0)
        for start, up, plateau, peak, end, et, slope, base, raised in cycles:
            start, up, plateau, peak, end = (a+i for i in (start, up, plateau, peak, end))
            peaks.append(up)
            troughs.append(start)
            duration = (end-start)/fs_hz
            held = bool(hold[start:end].any())
            if not held:
                phase[start:up] = np.linspace(0, np.pi, up-start, endpoint=False)
                rvt[start:end] = (et-base)/duration
            phase[up:end] = np.linspace(-np.pi, 0, end-up, endpoint=False)
            rows.append((time[start], time[up], time[plateau], time[peak], time[end], duration,
                         np.nan if held else (up-start)/fs_hz, (end-up)/fs_hz,
                         np.nan if held else 60/duration, et, slope, base, raised, held))
    columns = ["start_s", "exp_start_s", "phase3_start_s", "etco2_time_s", "end_s", "duration_s",
               "insp_duration_s", "exp_duration_s", "inst_rate_bpm", "etco2", "phase3_slope",
               "inspired_co2", "elevated_inspired_co2", "contains_hold"]
    breaths = pd.DataFrame(rows, columns=columns)
    breaths["etco2_mmhg"] = breaths.etco2.astype(float) if calibrated else np.nan
    breaths["phase3_slope_mmhg_s"] = breaths.phase3_slope.astype(float) if calibrated else np.nan
    events = breaths.etco2_time_s.to_numpy(float)
    for a, b in _runs(observed):
        lo = events.searchsorted(time[a], side="left")
        hi = events.searchsorted(time[b-1], side="right")
        if hi > lo:
            envelope[a:b] = np.interp(time[a:b], events[lo:hi], breaths.etco2.iloc[lo:hi])
    z = wave.copy()
    if observed.any():
        z[observed] = (wave[observed]-wave[observed].mean()) / (wave[observed].std() or 1.)
    qc = {"units": out_unit, "polarity_known": "true", "coverage_frac": float(observed.mean()),
              "gap_frac": float(1-observed.mean()), "etco2_mmhg": envelope if calibrated else np.full(len(x), np.nan)}
    resp = RespSeries(time, fs_hz, x, wave, z, phase, hold, np.zeros(len(x), bool),
                      np.asarray(peaks, int), np.asarray(troughs, int), rv, rvt, qc)
    def median(column):
        values = breaths[column].dropna()
        return float(values.median()) if len(values) else None
    summary = {"neuroresp_version": __version__, "units_in": units, "units": out_unit, "polarity_known": "true",
                   "barometric_mmhg": barometric_mmhg, "delay_s": delay_s, "n_breaths": len(rows),
                   "etco2_median_mmhg": median("etco2_mmhg"), "rate_median_bpm": median("inst_rate_bpm"),
                   "phase3_slope_median_mmhg_s": median("phase3_slope_mmhg_s"),
                   "candidate_hold_count": sum(1 for _ in _runs(hold)), "candidate_hold_s": float(hold.sum()/fs_hz)}
    return {"resp": resp, "breaths": breaths, "etco2_trace": envelope,
                "etco2_interp_mmhg": qc["etco2_mmhg"], "summary": summary}


def build_etco2_confounds(capno_result, target_times_s, *, lags_s=(0.0,), include_derivative=True):
    """Sample end-tidal gas at t minus each lag, with derivatives in native units/s."""
    time = capno_result["resp"].time_s
    gas = capno_result["etco2_trace"]
    grid = np.asarray(target_times_s, float)
    lags = np.asarray(lags_s, float)
    if (grid.ndim != 1 or not len(grid) or not np.isfinite(grid).all() or np.any(np.diff(grid) <= 0)
            or lags.ndim != 1 or not lags.size or not np.isfinite(lags).all() or len(np.unique(lags)) != len(lags)):
        raise ValueError("Expected finite increasing target times and distinct finite lags")
    columns = {}
    for lag in lags:
        name = f"etco2_lag_{float(lag)}s"
        out = np.full(len(grid), np.nan)
        derivative = out.copy()
        t = grid-lag
        for a, b in _runs(np.isfinite(gas)):
            use = (t >= time[a]) & (t <= time[b-1])
            out[use] = np.interp(t[use], time[a:b], gas[a:b])
            if include_derivative and b-a > 1:
                derivative[use] = np.interp(t[use], time[a:b], np.gradient(gas[a:b], time[a:b]))
        columns[name] = out
        if include_derivative:
            columns[name+"_derivative"] = derivative
    return pd.DataFrame(columns)


def cli_run(argv=None):
    parser = argparse.ArgumentParser(prog="neuroresp capno", description=__doc__)
    parser.add_argument("input", type=Path, help="CSV, TSV or BIDS physio CO2 recording")
    parser.add_argument("--out", type=Path, required=True, help="Output directory")
    parser.add_argument("--sidecar", type=Path, help="JSON sidecar with sampling rate and column metadata")
    parser.add_argument("--column", help="CO2 column name or zero-based index")
    parser.add_argument("--fs", type=float, help="Sampling rate in Hz (overrides sidecar)")
    parser.add_argument("--units", choices=["auto", "%", "mmHg", "a.u."], default="auto",
                        help="Input units (auto uses sidecar units or waveform amplitude)")
    parser.add_argument("--delay-s", type=float, default=0., help="Gas transport delay to subtract from timestamps (default 0 s)")
    parser.add_argument("--barometric-mmhg", type=float, default=760., help="Pressure for %% CO2 conversion (default 760 mmHg)")
    parser.add_argument("--no-plot", action="store_true", help="Skip qc.png")
    args = parser.parse_args(argv)
    base = args.input.name.removesuffix(".gz").rsplit(".", 1)[0].removesuffix("_physio")
    stem = "_".join(e for e in base.split("_") if not e.startswith("desc-")) + "_desc-capno_physio"
    outputs = ["respiration.csv", "breaths.tsv", "etco2.csv", "summary.json", "metadata.json",
               stem+".tsv.gz", stem+".json"] + ([] if args.no_plot else ["qc.png"])
    paths = [args.out / n for n in outputs]
    check_output_collisions([args.input, args.sidecar], paths)
    for path in paths:
        if path.exists():
            raise FileExistsError(f"Output already exists: {path}")
    meta = _physio_metadata(args.input, args.sidecar)
    with (gzip.open if args.input.suffix == ".gz" else open)(args.input, "rt") as stream:
        first = stream.readline().rstrip("\r\n")
    sep = "," if ".csv" in args.input.suffixes else ("\t" if "\t" in first else r"\s+")
    names = meta.get("Columns")
    header = None
    if names is None:
        fields = first.split(",") if sep == "," else first.split()
        try:
            np.array(fields, dtype=float)
        except ValueError:
            header = 0
    frame = pd.read_csv(args.input, sep=sep, header=header, na_values=["n/a"], skip_blank_lines=False)
    if names is not None:
        if len(names) != frame.shape[1] or len(set(names)) != len(names):
            raise ValueError("Sidecar Columns must uniquely name every physio column")
        frame.columns = names
    col = args.column
    if col is None:
        matches = [n for n in frame if any(k in str(n).lower() for k in ("co2", "capno", "carbon_dioxide"))]
        if len(matches) == 1:
            col = matches[0]
        elif frame.shape[1] == 1:
            col = frame.columns[0]
        else:
            raise ValueError("Select the gas waveform with --column")
    elif col not in frame and col.isdigit() and int(col) < frame.shape[1]:
        col = frame.columns[int(col)]
    if col not in frame:
        raise ValueError(f"Unknown gas column {col}")
    meta["SelectedColumn"] = str(col)
    raw = frame[col].to_numpy(float)
    fs = float(args.fs if args.fs is not None else meta.get("SamplingFrequency", np.nan))
    start = float(meta.get("StartTime", 0.))
    units = args.units
    if units == "auto":
        native = meta.get(meta["SelectedColumn"], {}).get("Units", "")
        if native:
            units = {"%co2": "%", "percent": "%", "mmhg": "mmHg"}.get(native.lower(), native)
    result = analyse_capnogram(raw, fs, start_time_s=start, units=units,
                               delay_s=args.delay_s, barometric_mmhg=args.barometric_mmhg)
    resp, breaths, summary = (result[k] for k in ("resp", "breaths", "summary"))
    args.out.mkdir(exist_ok=True, parents=True)
    table = respiration_table(resp)
    et_name = "etco2_interp_mmhg" if summary["units"] == "mmHg" else "etco2_interp_au"
    table[et_name] = result["etco2_trace"]
    table.to_csv(paths[0], index=False)
    breaths.to_csv(paths[1], sep="\t", index=False, na_rep="n/a")
    table[["time_s", et_name]].to_csv(paths[2], index=False)
    physio = table.drop(columns=["time_s", "respiration_z", "peak", "trough"]).rename(
        columns={"raw_pe_mm": "co2", "respiration": "respiratory"})
    for mask in ("stillness_mask", "observed_mask", "motion_spike_mask"):
        physio[mask] = physio[mask].astype(int)
    physio.to_csv(paths[5], sep="\t", header=False, index=False, na_rep="n/a")
    unit = summary["units"]
    side = dict(SamplingFrequency=fs, StartTime=float(resp.time_s[0]), Columns=list(physio),
                PolarityKnown="true", DelayCorrectionSeconds=args.delay_s, phase_rad={"Units": "rad"},
                rvt={"Units": unit+"/s"}, **{k: {"Units": unit} for k in ["co2", "respiratory", et_name, "rv_amp"]})
    qc = {k: v for k, v in resp.qc.items() if k != "etco2_mmhg"}
    metadata = dict(input_column=meta["SelectedColumn"], sampling_rate_hz=fs, qc=qc, **summary)
    for path, data in [(paths[3], summary), (paths[4], metadata), (paths[6], side)]:
        path.write_text(json.dumps(data, allow_nan=False, indent=2)+"\n")
    if not args.no_plot:
        from matplotlib.figure import Figure
        fig = Figure(figsize=(10, 8), layout="constrained")
        axes = fig.subplots(4, sharex=True)
        for ax, y, label in zip(axes[:3], (resp.raw_pe_mm, result["etco2_trace"], resp.phase_rad),
                                (f"CO₂ ({unit})", f"End-tidal ({unit})", "Phase (rad)")):
            ax.plot(resp.time_s, y, lw=.8)
            ax.set_ylabel(label)
        axes[0].scatter(breaths.etco2_time_s, breaths.etco2, s=7, color="C1")
        axes[3].plot(breaths.start_s, breaths.phase3_slope, ".")
        axes[3].set(ylabel=f"Phase III ({unit}/s)", xlabel="Corrected time (s)")
        fig.savefig(paths[-1], dpi=120)
    return 0
