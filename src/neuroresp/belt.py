"""Hardware-belt cleaning, respiratory cycle measurements and BIDS export."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from scipy.stats import rankdata

from . import __version__
from .belt_states import segment_belt_states
from .breaths import segment_breaths, summarize_respiration
from .io import check_output_collisions, respiration_table
from .signal import _events_and_rvt, _runs
from .types import RespSeries


def _samples(raw, fs):
    raw = np.asarray(raw, dtype=float)
    if raw.ndim != 1 or not len(raw) or not np.isfinite(fs) or fs <= 0:
        raise ValueError("Expected one belt channel and a positive finite sampling rate")
    return raw


def detect_belt_clipping(raw, fs, *, lower_rail=None, upper_rail=None, flat_min_s=0.08,
                         extrema_margin_frac=0.01, empirical=True) -> np.ndarray:
    """Mark explicit ADC rails and sustained near-flat runs at empirical extrema."""
    x = _samples(raw, fs)
    valid = np.isfinite(x)
    mask = np.zeros(len(x), bool)
    if not valid.any():
        return mask
    low, high = np.min(x[valid]), np.max(x[valid])
    if lower_rail is not None:
        mask |= valid & (x <= lower_rail)
    if upper_rail is not None:
        mask |= valid & (x >= upper_rail)
    if not empirical or high == low or (lower_rail is not None and upper_rail is not None):
        return mask
    margin = extrema_margin_frac * (high - low)
    near = valid & (((lower_rail is None) & (x <= low + margin))
                    | ((upper_rail is None) & (x >= high - margin)))
    tolerance = max(8 * np.spacing(max(abs(low), abs(high))), 1e-4 * (high - low) / fs)
    flat = near[:-1] & near[1:] & (np.abs(np.diff(x)) <= tolerance)
    # A plateau containing four 50-Hz samples occupies four sample periods.
    for a, b in _runs(flat):
        if b + 1 - a >= np.ceil(flat_min_s * fs):
            mask[a:b + 1] = True
    return mask


def detect_loose_belt(raw, fs, *, rel_thresh=0.15, min_s=4.0) -> np.ndarray:
    """Flag sustained collapse in local excursion, including complete flatlines."""
    x = _samples(raw, fs)
    loose = np.zeros(x.size, bool)
    half = max(1, round(fs / 2))
    for a, b in _runs(np.isfinite(x)):
        series = pd.Series(x[a:b])
        window = series.rolling(2 * half + 1, center=True, min_periods=1)
        excursion = (window.max() - window.min()).to_numpy()
        threshold = rel_thresh * np.percentile(excursion, 90)
        for i, j in _runs(excursion <= threshold):
            left, right = max(0, i - half), min(b - a, j + half)
            if right - left >= min_s * fs:
                loose[a + left:a + right] = True
    return loose


def clean_belt(raw, fs, *, start_time=0.0, lower_rail=None, upper_rail=None,
               band_hz=(0.05, 1.00), rv_window_s=6.0, polarity_known="unknown", loose_min_s=4.0,
               compute_shape=False, dc_coupled=False, states=False):
    """Return a tracker, complete cycles, descriptives and sensor-quality masks.

    The tracker's respiration column contains native belt units. Flatline and
    clipping are sensor QC; a flat belt alone cannot identify apnoea.
    Set compute_shape=True to describe belt rise/fall asymmetry. Chest-wall
    motion and sensor coupling can shift these times relative to airway flow.
    Set states=True to attach chest-wall states to resp.belt_states. DC-coupled
    recordings use explicit rails only, preserving real plateaus.
    """
    x = _samples(raw, fs)
    if polarity_known not in ("true", "false", "unknown") or not np.isfinite(start_time) or rv_window_s <= 0:
        raise ValueError("Invalid polarity, start time or RV window")
    low, high = band_hz
    if not 0 < low < high < fs / 2:
        raise ValueError("The requested band must lie below belt Nyquist")
    time = start_time + np.arange(len(x)) / fs
    if not np.isfinite(loose_min_s):
        raise ValueError("loose_min_s must be finite")
    rail = detect_belt_clipping(x, fs, lower_rail=lower_rail, upper_rail=upper_rail,
                               empirical=not dc_coupled)
    low_excursion = (detect_loose_belt(x, fs, min_s=loose_min_s)
                     if loose_min_s > 0 else np.zeros(len(x), bool))
    loose = low_excursion & ~rail
    observed = np.isfinite(x) & ~loose
    # Disabling loose-strap detection does not disable sustained rail loss.
    rail_loss_s = loose_min_s if loose_min_s > 0 else 4.0
    for a, b in _runs(rail):
        if b - a >= np.ceil(rail_loss_s * fs):
            observed[a:b] = False
    # Preserve upper harmonics of the belt for cycle excursion.
    lowpass = butter(4, min(2.0, 0.45 * fs), fs=fs, output="sos")
    bandpass = butter(4, (low, high), btype="bandpass", fs=fs, output="sos")
    shape = np.full(len(x), np.nan)
    wave = np.full(len(x), np.nan)
    direction = np.full(len(x), np.nan)
    rv = np.full(len(x), np.nan)
    for a, b in _runs(observed):
        if b - a <= 3 * (2 * len(bandpass) + 1):
            continue
        segment = x[a:b]
        shape[a:b] = sosfiltfilt(lowpass, segment)
        wave[a:b] = sosfiltfilt(bandpass, segment)
        direction[a:b] = np.sign(np.gradient(wave[a:b]))
        rv[a:b] = pd.Series(wave[a:b]).rolling(max(1, round(rv_window_s * fs)),
                                               center=True, min_periods=1).std(ddof=0)
    phase = np.full(len(x), np.nan)
    active = np.isfinite(direction)
    z = np.where(np.isfinite(wave), 0.0, np.nan)
    if active.any():
        phase[active] = np.pi * rankdata(wave[active]) / active.sum() * direction[active]
        if wave[active].std() > 0:
            z[active] = (wave[active] - wave[active].mean()) / wave[active].std()
    spikes = np.zeros(len(x), bool)
    still = np.zeros(len(x), bool)  # A failed sensor provides no evidence of a breath hold.
    peaks, troughs, rvt = _events_and_rvt(wave, time, fs, still, spikes, observed)
    resp = RespSeries(time, fs, np.where(observed, x, np.nan), wave, z, phase,
                      still, spikes, peaks, troughs, rv, rvt)
    breaths = segment_breaths(wave, time, fs, source="belt", polarity_known=polarity_known,
                             observed=observed, lowpass_waveform=shape, turning_points=(peaks, troughs),
                             compute_shape=compute_shape)
    # Clipped cycles can retain timing, but plateau width obscures inspiratory shape.
    cumulative = np.r_[0, np.cumsum(rail)]
    left = time.searchsorted(breaths.start_s.to_numpy(float))
    right = time.searchsorted(breaths.end_s.to_numpy(float), side="right")
    breaths["clipped"] = cumulative[right] > cumulative[left]
    breaths.loc[breaths.clipped, "rise_fraction"] = np.nan
    clip_fraction = float(rail[observed].mean()) if observed.any() else None
    summary = summarize_respiration(breaths, fs=fs, time_s=time, observed_mask=observed,
                                    stillness_mask=still, polarity_known=polarity_known,
                                    clip_fraction=clip_fraction, compute_shape=compute_shape)
    if rail.any():
        summary.update(sigh_rate_censored=True, sigh_rate_per_min=None)
    resp.qc = dict(band_hz=list(band_hz), coverage_frac=float(observed.mean()), gap_frac=float((~observed).mean()),
                   clip_fraction=clip_fraction, loose_fraction=float(loose.mean()))
    summary.update(resp.qc)
    if states:
        # Empirical extrema may be genuine chest-wall dwell. Retain them for
        # state segmentation, independently of the timing/depth QC masks.
        explicit_rail = detect_belt_clipping(x, fs, lower_rail=lower_rail,
                                             upper_rail=upper_rail, empirical=False)
        state_observed = np.isfinite(x) & ~low_excursion & ~explicit_rail
        resp.belt_states = segment_belt_states(x, fs, time_s=time,
                                               observed=state_observed,
                                               polarity_known=polarity_known)
        summary["belt_states"] = resp.belt_states.summary
    return resp, breaths, summary, {"rail_clipped": rail, "loose_belt": loose, "observed": observed}


def _physio_metadata(path, sidecar):
    if sidecar is not None:
        return json.loads(Path(sidecar).read_text())
    stem = path.name.removesuffix(".gz").rsplit(".", 1)[0]
    *entities, suffix = stem.split("_")
    adjacent = path.with_name(stem + ".json")
    if suffix != "physio":
        return json.loads(adjacent.read_text()) if adjacent.is_file() else {}
    parents = list(path.absolute().parents)
    root = next((p for p in parents if (p / "dataset_description.json").is_file()), None)
    if root is None:
        subject = next((p for p in parents if p.name.startswith("sub-")), None)
        root = subject.parent if subject else parents[0]
    meta = {}
    for directory in reversed(parents[:parents.index(root) + 1]):
        matches = [p for p in directory.glob("*physio.json")
                   if p.stem.split("_")[-1] == suffix and set(p.stem.split("_")[:-1]) <= set(entities)]
        if len(matches) > 1:
            raise ValueError(f"Ambiguous physio sidecars in {directory}")
        if matches:
            meta.update(json.loads(matches[0].read_text()))
    return meta


def load_bids_physio(path, sidecar=None, column=None, fs=None, start_time=None, *, second_column=None):
    """Read a BIDS headerless physio table or a delimited belt file with an explicit rate."""
    path = Path(path)
    meta = _physio_metadata(path, sidecar)
    fs = float(meta.get("SamplingFrequency", np.nan) if fs is None else fs)
    start = float(meta.get("StartTime", 0) if start_time is None else start_time)
    if not np.isfinite(fs) or fs <= 0 or not np.isfinite(start):
        raise ValueError("Supply a positive SamplingFrequency or --fs, and a finite StartTime")
    columns = meta.get("Columns")
    suffix = Path(path.name.removesuffix(".gz")).suffix
    sep = {".csv": ",", ".tsv": "\t"}.get(suffix, r"\s+")
    data = pd.read_csv(path, sep=sep, header=None, na_values=["n/a"], skip_blank_lines=False)
    if columns is not None:
        if len(columns) != data.shape[1] or len(set(columns)) != len(columns):
            raise ValueError("Sidecar Columns must uniquely name every physio column")
        data.columns = columns
    elif data.iloc[0].notna().any() and pd.to_numeric(data.iloc[0], errors="coerce").isna().all():
        data.columns = data.iloc[0].astype(str).tolist()
        data = data.iloc[1:]
    if column is None:
        candidates = [c for c in data if str(c).lower() in {"respiratory", "respiration", "belt", "resp"}]
        if not candidates:
            candidates = [c for c in data if any(tok in str(c).lower() for tok in ("resp", "belt"))]
        if len(candidates) == 1:
            column = candidates[0]
        elif data.shape[1] == 1:
            column = data.columns[0]
        else:
            raise ValueError("Select the respiratory channel with --column")
    def resolve_column(name):
        if name in data.columns:
            return name
        if str(name).isdigit() and int(name) < data.shape[1]:
            return data.columns[int(name)]
        raise ValueError(f"Unknown physio column {name}")

    column = resolve_column(column)
    x = data[column].to_numpy(dtype=float)
    meta = {**meta, "SelectedColumn": str(column)}
    if second_column is not None:
        second = resolve_column(second_column)
        if second == column:
            raise ValueError("Select two distinct belt channels")
        units = [meta.get(str(c), {}).get("Units") for c in (column, second)]
        if all(units) and units[0] != units[1]:
            raise ValueError("Dual-band channels must have matching units")
        y = data[second].to_numpy(dtype=float)
        joint = np.isfinite(x) & np.isfinite(y)
        if not joint.any():
            raise ValueError("Dual-band channels have no jointly finite samples")
        # Centre each channel separately and retain only joint observation.
        r = None
        if joint.sum() >= 2 and np.ptp(x[joint]) > 0 and np.ptp(y[joint]) > 0:
            r = float(np.corrcoef(x[joint], y[joint])[0, 1])
        x = np.where(joint, (x - np.median(x[np.isfinite(x)]))
                     + (y - np.median(y[np.isfinite(y)])), np.nan)
        meta.update(SecondColumn=str(second), dual_band_correlation=r,
                    dual_band_negative_correlation=r is not None and r < -0.2)
    return x, fs, start, meta


def cli_run(argv=None):
    parser = argparse.ArgumentParser(prog="neuroresp belt", description=__doc__)
    parser.add_argument("physio_file", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="Output directory")
    parser.add_argument("--sidecar", type=Path, help="Explicit BIDS JSON sidecar")
    parser.add_argument("--column", help="Belt channel name or zero-based index")
    parser.add_argument("--second-column", help="Second calibrated belt channel to centre and sum")
    parser.add_argument("--dc-coupled", action="store_true", help="Flag clipping only at explicit rails")
    parser.add_argument("--states", action="store_true", help="Measure four chest-wall movement states")
    parser.add_argument("--fs", type=float, help="Native sampling rate in Hz")
    parser.add_argument("--lower-rail", type=float, help="Known lower saturation limit in signal units")
    parser.add_argument("--upper-rail", type=float, help="Known upper saturation limit in signal units")
    parser.add_argument("--loose-min-s", type=float, default=4.0,
                        help="Minimum loose-strap duration in seconds (<= 0 disables detection)")
    parser.add_argument("--polarity-known", choices=("true", "false", "unknown"), default="unknown",
                        help="true when an increasing belt signal denotes inspiration (default: unknown)")
    parser.add_argument("--no-plot", action="store_true", help="Skip the QC figure")
    args = parser.parse_args(argv)
    out = args.out
    prefix = args.physio_file.name.removesuffix(".gz").rsplit(".", 1)[0].removesuffix("_physio")
    stem = prefix + "_desc-belt_physio"
    names = ["respiration.csv", "breaths.tsv", "summary.json", "metadata.json",
             stem + ".tsv.gz", stem + ".json"]
    if args.states:
        names += ["belt_states.tsv", "belt_state_runs.tsv"]
    if not args.no_plot:
        names.append("qc.png")
    check_output_collisions((args.physio_file, args.sidecar), (out / name for name in names))
    x, fs, start, meta = load_bids_physio(args.physio_file, args.sidecar, args.column, args.fs,
                                         second_column=args.second_column)
    lower = args.lower_rail if args.lower_rail is not None else meta.get("LowerRail")
    upper = args.upper_rail if args.upper_rail is not None else meta.get("UpperRail")
    resp, breaths, summary, masks = clean_belt(x, fs, start_time=start, lower_rail=lower,
                                              upper_rail=upper, polarity_known=args.polarity_known,
                                              dc_coupled=args.dc_coupled, states=args.states,
                                              loose_min_s=args.loose_min_s)
    if args.second_column is not None:
        dual_qc = {key: meta[key] for key in ("dual_band_correlation", "dual_band_negative_correlation")}
        resp.qc.update(dual_qc)
        summary.update(dual_qc)
    out.mkdir(parents=True, exist_ok=True)
    table = respiration_table(resp)
    table.to_csv(out / "respiration.csv", index=False)
    breaths.to_csv(out / "breaths.tsv", sep="\t", index=False, na_rep="n/a")
    physio = table[["raw_pe_mm", "respiration", "phase_rad", "rv_amp", "rvt"]].rename(
        columns={"raw_pe_mm": "raw_belt", "respiration": "respiratory"})
    for name, mask in masks.items():
        physio[name] = mask.astype(int)
    physio.to_csv(out / (stem + ".tsv.gz"), sep="\t", header=False, index=False, na_rep="n/a")
    units = meta.get(meta["SelectedColumn"], {}).get("Units", "a.u.")
    summary["units"] = units
    summary["neuroresp_version"] = __version__
    side = dict(SamplingFrequency=fs, StartTime=start, Columns=list(physio.columns),
                PolarityKnown=args.polarity_known, respiratory={"Units": units},
                raw_belt={"Units": units}, rv_amp={"Units": units}, rvt={"Units": f"{units}/s"},
                phase_rad={"Units": "rad"}, rail_clipped={"Description": "Detected sensor saturation"},
                loose_belt={"Description": "Sustained low belt excursion"},
                observed={"Description": "Finite belt sample with usable sensor coverage. Sustained sensor loss is excluded."})
    metadata = dict(source="belt", sampling_rate_hz=fs, start_time_s=start, units=units,
                    polarity_known=args.polarity_known, qc=resp.qc,
                    tracker_units=f"raw_pe_mm and respiration contain native belt units ({units}).")
    if args.loose_min_s != 4.0:
        metadata["loose_min_s"] = args.loose_min_s
    if args.dc_coupled:
        metadata["dc_coupled"] = side["DCCoupled"] = True
    if args.second_column is not None:
        metadata["belt_columns"] = [meta["SelectedColumn"], meta["SecondColumn"]]
        side["SourceBeltColumns"] = metadata["belt_columns"]
    if args.states:
        segmentation = resp.belt_states
        segmentation.cycles.to_csv(out / "belt_states.tsv", sep="\t", index=False, na_rep="n/a")
        segmentation.runs.to_csv(out / "belt_state_runs.tsv", sep="\t", index=False, na_rep="n/a")
        metadata["belt_states"] = segmentation.metadata
    for name, obj in (("summary.json", summary), ("metadata.json", metadata), (stem + ".json", side)):
        (out / name).write_text(json.dumps(obj, allow_nan=False, indent=2) + "\n")
    if not args.no_plot:
        from .report import save_belt_qc_figure

        save_belt_qc_figure(resp, summary, masks, out / "qc.png", belt_states=resp.belt_states)
    return 0


if __name__ == "__main__":
    raise SystemExit(cli_run())
