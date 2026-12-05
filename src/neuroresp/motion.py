"""Respiratory components of realignment, Power FD, and fast-TR breath tracking."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.signal import butter, hilbert, sosfiltfilt
from scipy.stats import rankdata

from . import __version__
from .breaths import segment_breaths, summarize_respiration
from .signal import _events_and_rvt, _motion_spikes, _stillness
from .types import RespSeries


def _motion(values):
    p = np.asarray(values, dtype=float)
    if p.ndim != 2 or p.shape[1] != 6 or len(p) < 2 or not np.isfinite(p).all():
        raise ValueError("Expected at least two finite motion rows [x, y, z, rx, ry, rz]")
    return p


_FORMATS = ("auto", "afni_1d", "hcp", "fmriprep", "spm", "plain_6")
_MOTION_COLUMNS = ("trans_x", "trans_y", "trans_z", "rot_x", "rot_y", "rot_z")


def _afni_indexed(p):
    return (p.shape[1] == 9 and len(p) >= 2
            and p[0, 0] in (0, 1)
            and np.array_equal(p[:, 0], p[0, 0] + np.arange(len(p))))


def _load_motion(path, rotation_units, fmt):
    path = Path(path)
    if rotation_units not in ("auto", "deg", "rad"):
        raise ValueError("rotation_units must be auto, deg or rad")
    if fmt not in _FORMATS:
        raise ValueError(f"motion format must be one of {', '.join(_FORMATS)}")
    # Named fMRIPrep columns, not the TSV extension, determine their order.
    if fmt in ("auto", "fmriprep"):
        header = pd.read_csv(path, sep=r"\s+", comment="#", nrows=0).columns
        if set(_MOTION_COLUMNS) <= set(header):
            fmt = "fmriprep"
        elif fmt == "fmriprep":
            raise ValueError("fMRIPrep motion requires named trans_x/y/z and rot_x/y/z columns")

    units = "deg"
    if fmt == "fmriprep":
        table = pd.read_csv(path, sep="\t", comment="#", usecols=list(_MOTION_COLUMNS))
        p = table[list(_MOTION_COLUMNS)].to_numpy(dtype=float, copy=True)
        units = "rad"
        input_columns = table.columns.tolist()
    else:
        if fmt == "auto" and ".par" in [suffix.lower() for suffix in path.suffixes]:
            raise ValueError("FSL MCFLIRT .par order is unsupported; convert to plain_6 (xyz, rx/ry/rz)")
        p = np.loadtxt(path, ndmin=2)
        if not np.isfinite(p).all():
            raise ValueError("Motion file must contain finite values")
        if fmt == "auto":
            if _afni_indexed(p):
                fmt = "afni_1d"
            elif p.shape[1] == 12 and path.name.lower() == "movement_regressors.txt":
                fmt = "hcp"
            elif p.shape[1] == 6:
                if path.name.lower().startswith("rp_"):
                    fmt = "spm"
                else:
                    fmt = "afni_1d" if ".1d" in [s.lower() for s in path.suffixes] else "plain_6"
            else:
                raise ValueError(f"Ambiguous or unsupported {p.shape[1]}-column motion file; specify --format")
        if fmt == "afni_1d":
            input_columns = ["roll", "pitch", "yaw", "dS", "dL", "dP"]
            if _afni_indexed(p):
                p = p[:, 1:7]
                input_columns = ["volume_index", *input_columns, "rmsold", "rmsnew"]
            elif p.shape[1] != 6:
                raise ValueError("AFNI requires six motion columns or nine columns with a sequential volume index")
            p = p[:, [4, 5, 3, 1, 2, 0]]
        elif fmt == "hcp":
            if p.shape[1] != 12:
                raise ValueError("HCP Movement_Regressors requires 12 columns (motion plus derivatives)")
            p = p[:, :6]
            input_columns = [*_MOTION_COLUMNS, *[f"{c}_derivative" for c in _MOTION_COLUMNS]]
        else:  # plain_6 or SPM
            if p.shape[1] != 6:
                raise ValueError(f"{fmt} requires exactly six columns: xyz translations, rx/ry/rz rotations")
            if fmt == "spm":
                units = "rad"
            input_columns = list(_MOTION_COLUMNS)
    units = units if rotation_units == "auto" else rotation_units
    p = _motion(p).copy()
    if units == "rad":
        p[:, 3:] = np.rad2deg(p[:, 3:])
    metadata = dict(format=fmt, input_columns=input_columns,
                    input_translation_units="mm", input_rotation_units=units,
                    output_columns=list(_MOTION_COLUMNS),
                    output_translation_units="mm", output_rotation_units="deg")
    return p, metadata


def load_motion(path, rotation_units="auto", fmt="auto"):
    """Return translations in mm followed by x/y/z rotations in degrees.

    Auto recognises named fMRIPrep tables, HCP Movement_Regressors.txt and
    indexed AFNI files. Six-column SPM rp_* files use translations in mm and
    rotations in radians. Six-column .1D files use AFNI order; other numeric
    six-column files use plain_6 (xyz then rx/ry/rz, degrees by default).
    Select fmt explicitly when a filename does not identify its convention.
    AFNI signs are retained with axes reordered to left/posterior/superior
    and pitch/yaw/roll. Paired runs must use the same physical axes and signs.
    """
    return _load_motion(path, rotation_units, fmt)[0]


def separate_polarities(positive, negative) -> tuple[np.ndarray, np.ndarray]:
    """Return polarity-reversing field and polarity-preserving motion components.

    Use matched gains for separately acquired runs. Sample-wise decomposition
    requires genuinely paired observations in a common coordinate system.
    """
    p, n = np.asarray(positive, dtype=float), np.asarray(negative, dtype=float)
    if p.shape != n.shape or not (np.isfinite(p).all() and np.isfinite(n).all()):
        raise ValueError("Opposite-polarity values must be finite and paired")
    return (p - n) / 2, (p + n) / 2


def field_energy_share(field, rigid, *, axis=None) -> np.ndarray:
    """Return the polarity-reversing energy fraction ||F||^2 / (||F||^2 + ||M||^2).

    Pass axis=0 for two-component (2, n_axes) in-phase and quadrature
    gain arrays returned by respiratory_gains(..., quadrature=True).
    """
    f, m = np.asarray(field, dtype=float), np.asarray(rigid, dtype=float)
    if f.shape != m.shape or not (np.isfinite(f).all() and np.isfinite(m).all()):
        raise ValueError("Field and rigid components must be finite with matching shapes")
    f_energy = np.square(f) if axis is None else np.sum(np.square(f), axis=axis)
    m_energy = np.square(m) if axis is None else np.sum(np.square(m), axis=axis)
    total = f_energy + m_energy
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(total > 0, f_energy / total, np.nan)


def displacement_to_ppb(displacement_mm, *, voxel_mm, pe_steps, effective_echo_spacing, larmor_mhz):
    """Field-equivalent PE displacement in ppb. Effective echo spacing is in seconds."""
    geometry = np.array([voxel_mm, pe_steps, effective_echo_spacing, larmor_mhz], dtype=float)
    displacement = np.asarray(displacement_mm, dtype=float)
    if not np.isfinite(geometry).all() or np.any(geometry <= 0) or not np.isfinite(displacement).all():
        raise ValueError("Expected finite displacement and positive finite readout geometry")
    return displacement * 1000 / np.prod(geometry)


def _pe(pe_axis):
    if not isinstance(pe_axis, (int, np.integer)) or pe_axis not in range(3):
        raise ValueError("pe_axis must be translation column 0, 1 or 2")
    return pe_axis


def _volume_times(n, tr):
    if not np.isfinite(tr) or tr <= 0:
        raise ValueError("tr_s must be positive and finite")
    return (np.arange(n) + 0.5) * tr


def _filter(x, tr, band, kind):
    sos = butter(4, band, fs=1 / tr, btype=kind, output="sos")
    return sosfiltfilt(sos, x, axis=0)


def _reference_segments(motion, reference, time, tr, band, edge, *, require_native_units=False):
    """Filter both signals separately within each contiguous, supported reference span."""
    if not isinstance(edge, (int, np.integer)) or edge < 1 or len(time) - 2 * edge < 5:
        raise ValueError("edge must leave at least five interior volumes and exclude lag boundaries")
    if isinstance(reference, (str, Path)):
        table = pd.read_csv(reference)
        if "time_s" not in table or not {"respiration", "respiration_z"}.intersection(table):
            raise ValueError("Expected a respiration.csv with time_s and a respiratory waveform")
        if require_native_units and "respiration" not in table:
            raise ValueError("Per-unit gains require the native waveform in respiration")
        column = "respiration" if "respiration" in table else "respiration_z"
        ref = table[column].to_numpy(float)
        clock = table["time_s"].to_numpy(float)
        if len(clock) < 2 or not np.isfinite(clock).all() or np.any(np.diff(clock) <= 0):
            raise ValueError("Reference sample times must be finite and strictly increasing")
    else:
        ref = np.asarray(reference, dtype=float)
        if ref.shape != time.shape:
            raise ValueError("Expected one reference sample per motion volume")
        clock = time

    tolerance = min(tr, np.median(np.diff(clock)))
    if time[0] < clock[0] - tolerance or time[-1] > clock[-1] + tolerance:
        raise ValueError("Reference recording does not cover the motion volume clock")
    indices = np.flatnonzero(np.isfinite(ref))
    dt_ref = float(np.median(np.diff(clock)))
    breaks = (np.diff(indices) > 1) | (np.diff(clock[indices]) > 1.5 * max(dt_ref, tr))
    sos = butter(4, band, fs=1 / tr, btype="bandpass", output="sos")
    # scipy's bandpass SOS padding, plus enough interior samples for the locked fit.
    minimum = max(3 * (2 * len(sos) + 1) + 1, 2 * edge + 5)
    segments = []
    for run in np.split(indices, np.flatnonzero(breaks) + 1):
        if len(run) < 2:
            continue
        start = 0 if run[0] == 0 else time.searchsorted(clock[run[0]])
        stop = len(time) if run[-1] == len(clock) - 1 else time.searchsorted(clock[run[-1]], side="right")
        if stop - start < minimum:
            continue
        span = slice(start, stop)
        b = np.interp(time[span], clock[run], ref[run])
        b = sosfiltfilt(sos, b - b.mean())
        x = sosfiltfilt(sos, motion[span], axis=0)
        segments.append((span, b, x))
    if not segments:
        raise ValueError("Insufficient contiguous reference coverage for filtering and edge trimming")
    if all(np.ptp(b[edge:-edge]) == 0 for _, b, _ in segments):
        raise ValueError("Reference has no variation on supported volumes")
    return segments


def respiratory_gains(motion, reference, tr_s, *, band_hz=(0.15, 0.50), edge=10,
                      standardize_reference: bool = True, quadrature: bool = False):
    """Respiratory slopes per reference SD (default) or per native unit.

    The SD uses supported, edge-trimmed volumes. Opposite-polarity comparisons
    per native unit require matching reference units and polarity in both runs.
    Set quadrature=True to return a (2, 6) array of in-phase and
    orthogonalised Hilbert-quadrature slopes, capturing coupling at any
    constant phase lag.
    """
    p = _motion(motion)
    time = _volume_times(len(p), tr_s)
    segments = _reference_segments(p, reference, time, tr_s, band_hz, edge,
                                   require_native_units=not standardize_reference)
    b = np.concatenate([b[edge:-edge] for _, b, _ in segments])
    x = np.concatenate([x[edge:-edge] for _, _, x in segments])
    b -= b.mean()
    if standardize_reference:
        b /= b.std()
    g_in = x.T @ b / (b @ b)
    if not quadrature:
        return g_in
    q = np.concatenate([hilbert(b_seg).imag[edge:-edge] for _, b_seg, _ in segments])
    q -= q.mean()
    q -= (q @ b) / (b @ b) * b
    q -= q.mean()
    if standardize_reference:
        q /= q.std()
    g_qu = x.T @ q / (q @ q)
    return np.vstack([g_in, g_qu])


def framewise_displacement(motion, *, radius_mm=50.0, rotation_units="deg"):
    """Power FD in mm; volume zero has no preceding displacement."""
    p = _motion(motion)
    if rotation_units not in ("deg", "rad") or not np.isfinite(radius_mm) or radius_mm <= 0:
        raise ValueError("Use deg or rad and a positive finite head radius")
    delta = np.abs(np.diff(p, axis=0, prepend=p[:1]))
    angular_scale = np.pi / 180 if rotation_units == "deg" else 1.0
    return delta[:, :3].sum(axis=1) + radius_mm * angular_scale * delta[:, 3:].sum(axis=1)


def censor_mask(fd, threshold_mm=0.2, pad_before=1, pad_after=2):
    """Flag FD strictly above threshold and expand each interval on the volume clock."""
    fd = np.asarray(fd, dtype=float)
    if fd.ndim != 1 or not np.isfinite(fd).all() or not np.isfinite(threshold_mm) or threshold_mm < 0:
        raise ValueError("Expected finite FD and a nonnegative finite threshold")
    for pad in (pad_before, pad_after):
        if not isinstance(pad, (int, np.integer)) or pad < 0:
            raise ValueError("Padding must be a nonnegative integer")
    flags = np.flatnonzero(fd > threshold_mm)
    delta = np.zeros(len(fd) + 1, dtype=int)
    np.add.at(delta, np.maximum(flags - min(pad_before, len(fd)), 0), 1)
    np.add.at(delta, np.minimum(flags + min(pad_after, len(fd)) + 1, len(fd)), -1)
    return np.cumsum(delta[:-1]) > 0


_METHODS = ("lowpass", "bandstop", "pe_bandstop", "no_pe", "pe", "field")


def decensor(motion, tr_s, *, method="lowpass", pe_axis=None, reference=None, field_axes=None,
             band_hz=(0.15, 0.50), cutoff_hz=0.10, edge=None, threshold_mm=0.2,
             raw_threshold_mm=None, rotation_units="deg"):
    """Return original frame indices, raw/adjusted FD, and padded censor masks.

    Reference-locked fits (`pe`, `field`) default to `edge=10` interior trimming
    around every contiguous reference span. Filter-only methods (`lowpass`,
    `bandstop`, `pe_bandstop`) and `no_pe` default to `edge=0` (all frames) so
    censor masks match the full run length, and honour any explicit `edge > 0`
    by trimming boundary frames from both ends. Pass `raw_threshold_mm` when
    comparing a rescaled adjusted threshold (for example low-pass FD at 0.02 to
    0.03 mm) against raw FD at 0.20 mm.
    """
    p = _motion(motion)
    time = _volume_times(len(p), tr_s)
    raw = framewise_displacement(p, rotation_units=rotation_units)
    raw_thresh = threshold_mm if raw_threshold_mm is None else raw_threshold_mm
    rows = slice(None)
    adjusted = p.copy()
    if method in ("lowpass", "bandstop"):
        trim = 0 if edge is None else edge
        if not isinstance(trim, (int, np.integer)) or trim < 0 or 2 * trim >= len(p):
            raise ValueError("edge must be a nonnegative integer leaving at least one interior volume")
        band = cutoff_hz if method == "lowpass" else band_hz
        adjusted = _filter(p, tr_s, band, method)
        if trim > 0:
            rows = slice(trim, len(p) - trim)
    elif method in ("pe_bandstop", "no_pe"):
        trim = 0 if edge is None else edge
        if not isinstance(trim, (int, np.integer)) or trim < 0 or 2 * trim >= len(p):
            raise ValueError("edge must be a nonnegative integer leaving at least one interior volume")
        axis = _pe(pe_axis)
        adjusted[:, axis] = (0 if method == "no_pe" else
                             _filter(p[:, axis], tr_s, band_hz, "bandstop"))
        if trim > 0:
            rows = slice(trim, len(p) - trim)
    elif method in ("pe", "field"):
        trim = 10 if edge is None else edge
        axes = [_pe(pe_axis)] if method == "pe" else field_axes
        if axes is None or not len(axes) or any(
            not isinstance(a, (int, np.integer)) or a not in range(6) for a in axes
        ):
            raise ValueError("Provide field_axes as motion column indices 0 through 5")
        segments = _reference_segments(p[:, axes], reference, time, tr_s, band_hz, trim)
        designs = []
        rows = np.zeros(len(p), dtype=bool)
        for span, b, _ in segments:
            # Neither Hilbert quadrature nor adjacent-volume lags cross a gap.
            design = np.column_stack([b, hilbert(b).imag, np.r_[b[0], b[:-1]], np.r_[b[1:], b[-1]]])
            designs.append(design)
            rows[span.start + trim:span.stop - trim] = True
        predictors = np.concatenate([d[trim:-trim] for d in designs])
        targets = np.concatenate([x[trim:-trim] for _, _, x in segments])
        gains = np.linalg.lstsq(predictors, targets, rcond=None)[0]
        for (span, _, _), design in zip(segments, designs):
            adjusted[span, axes] -= design @ gains
    else:
        raise ValueError(f"Unknown decensor method: {method}")
    fd = framewise_displacement(adjusted, rotation_units=rotation_units)
    return {"frame": np.arange(len(p))[rows], "raw_fd_mm": raw[rows], "adjusted_fd_mm": fd[rows],
            "raw_censored": censor_mask(raw, raw_thresh)[rows],
            "adjusted_censored": censor_mask(fd, threshold_mm)[rows]}


def track_breaths_from_motion(motion, tr_s, *, pe_axis, pe_sign=1, band_hz=(0.10, 0.50),
                              output_fs=25.0):
    """Return (RespSeries, breath table, summary) from volume-midpoint PE motion.

    The interpolated clock refines event times within the observable input band.
    Signed displacement has arbitrary inspiratory polarity.
    """
    trace = _motion(motion)[:, _pe(pe_axis)] * pe_sign
    t = _volume_times(len(trace), tr_s)
    low, high = band_hz
    if pe_sign not in (-1, 1) or not (0 < low < high < np.inf):
        raise ValueError("Use pe_sign +/-1 and a positive, ordered band_hz")
    upper = min(high, 0.95 * 0.5 / tr_s) if high >= 0.5 / tr_s else high
    if low >= upper or not np.isfinite(output_fs) or output_fs <= 2 * upper:
        raise ValueError("Volume and output clocks must resolve the respiratory band")
    spikes = _motion_spikes(t, trace, 1 / tr_s)
    if (~spikes).sum() < 4:
        raise ValueError("Too few usable PE motion samples")
    clean = np.interp(t, t[~spikes], trace[~spikes])
    filtered = _filter(clean, tr_s, (low, upper), "bandpass")
    grid = t[0] + np.arange(int(np.floor((t[-1] - t[0]) * output_fs + 1e-10)) + 1) / output_fs
    raw = CubicSpline(t, trace)(grid)
    wave = CubicSpline(t, filtered)(grid)
    native_index = np.clip(np.rint((grid - t[0]) / tr_s).astype(int), 0, len(t) - 1)
    spike_mask = spikes[native_index]
    quiet = _stillness(CubicSpline(t, clean)(grid), output_fs, 0.20, 3.0)
    wave[quiet] = 0
    active = ~(spike_mask | quiet)
    phase = np.full(len(wave), np.nan)
    z = np.zeros(len(wave))
    if active.any() and wave[active].std() > 0:
        z = (wave - wave[active].mean()) / wave[active].std()
        z[quiet] = 0
        phase[active] = np.pi * rankdata(wave[active]) / active.sum() * np.sign(np.gradient(wave)[active])
    observed = np.ones(len(grid), dtype=bool)
    peaks, troughs, rvt = _events_and_rvt(wave, grid, output_fs, quiet, spike_mask, observed)
    rv = pd.Series(wave).rolling(max(2, round(6 * output_fs)), center=True, min_periods=1).std(ddof=0)
    resp = RespSeries(grid, output_fs, raw, wave, z, phase, quiet, spike_mask, peaks, troughs,
                      rv.to_numpy(), rvt, {"source": "motion", "polarity_known": "false",
                      "band_hz": [low, upper], "upper_band_truncated": upper < high})
    breaths = segment_breaths(wave, grid, output_fs, source="motion", polarity_known="false",
                              quiet=quiet, spikes=spike_mask, observed=observed)
    summary = summarize_respiration(breaths, waveform=wave, time_s=grid, fs=output_fs,
                                    observed_mask=observed, stillness_mask=quiet, polarity_known="false")
    summary.update(resp.qc, units="mm")
    return resp, breaths, summary


def cli_run(argv=None):
    """Run neuroresp motion decensor, track, separate or ppb."""
    parser = argparse.ArgumentParser(prog="neuroresp motion", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fd = commands.add_parser("decensor", help="Compare raw and adjusted FD and censor masks")
    track = commands.add_parser("track", help="Track breaths from fast-TR PE translation")
    sep = commands.add_parser("separate", help="Decompose matched opposite-polarity gains")
    ppb = commands.add_parser("ppb", help="Convert apparent PE displacement to ppb")
    for sub in (fd, track, sep, ppb):
        sub.add_argument("--out", type=Path, required=True, help="Output directory")
    for sub in (fd, track):
        sub.add_argument("motion", type=Path)
        sub.add_argument("--tr", type=float, required=True, help="Volume TR in seconds")
        sub.add_argument("--pe-axis", type=int, choices=(0, 1, 2), required=sub is track)
    for sub in (fd, track, sep):
        sub.add_argument("--rotation-units", choices=("auto", "deg", "rad"), default="auto")
        sub.add_argument("--format", choices=_FORMATS, default="auto", help="Input motion-file convention")
        sub.add_argument("--band-hz", type=float, nargs=2, metavar=("LOW", "HIGH"),
                         default=(0.10 if sub is track else 0.15, 0.50))
    fd.add_argument("--method", choices=_METHODS, default="lowpass")
    fd.add_argument("--reference", type=Path, help="respiration.csv for pe or field fits")
    fd.add_argument("--field-axes", nargs="+", type=int, choices=range(6))
    fd.add_argument("--cutoff-hz", type=float, default=0.10)
    fd.add_argument("--threshold-mm", type=float, default=0.2,
                    help="Censor threshold in mm for adjusted FD (and raw FD unless --raw-threshold-mm is set)")
    fd.add_argument("--raw-threshold-mm", type=float, default=None,
                    help="Separate censor threshold in mm for raw FD (e.g. 0.20 when rescaling --threshold-mm for lowpass)")
    plots = fd.add_mutually_exclusive_group()
    plots.add_argument("--no-plot", action="store_true", help="Skip the QC figure")
    plots.add_argument("--plot", action="store_true", help="Write before/after FD plot to fd.png")
    fd.add_argument("--edge", type=int, default=None,
                    help="Boundary volumes trimmed from each end (default: 10 for pe/field, 0 otherwise)")
    track.add_argument("--pe-sign", choices=(-1, 1), type=int, default=1)
    track.add_argument("--output-fs", type=float, default=25.0)
    sep.add_argument("positive", type=Path, help="Matched numeric gains or positive-polarity motion")
    sep.add_argument("negative", type=Path, help="Matched numeric gains or negative-polarity motion")
    comparison_note = "Paired gains require matching reference units and polarity across runs."
    sep.add_argument("--standardize-reference", action="store_true",
                     help="Express gains per within-run reference SD (default: per native reference unit)")
    sep.add_argument("--quadrature", action="store_true",
                     help="Estimate 2D in-phase and orthogonalised Hilbert-quadrature gains (requires --references)")
    sep.add_argument("--references", nargs=2, type=Path, metavar=("POS_CSV", "NEG_CSV"),
                     help="Estimate each run's gains against its own respiratory reference. " + comparison_note)
    sep.add_argument("--tr", type=float, help="Volume TR for gain estimation")
    ppb.add_argument("displacement_mm", type=float, nargs="+")
    ppb.add_argument("--voxel-mm", type=float, required=True)
    ppb.add_argument("--pe-steps", type=int, required=True)
    ppb.add_argument("--effective-echo-spacing", type=float, required=True, help="Seconds")
    ppb.add_argument("--larmor-mhz", type=float, required=True)
    args = parser.parse_args(argv)

    motion_metadata = None
    out = args.out
    in_paths = set()
    planned_outputs = [out / "summary.json"]
    if args.command == "decensor":
        in_paths.add(args.motion.resolve())
        if args.reference is not None:
            in_paths.add(args.reference.resolve())
        planned_outputs.extend([out / "fd.tsv", out / "metadata.json"])
        if not args.no_plot:
            planned_outputs.append(out / "qc.png")
        if args.plot:
            planned_outputs.append(out / "fd.png")
    elif args.command == "track":
        in_paths.add(args.motion.resolve())
        planned_outputs.extend([out / "respiration.csv", out / "breaths.tsv", out / "metadata.json"])
    elif args.command == "separate":
        in_paths.update(p.resolve() for p in (args.positive, args.negative))
        if args.references:
            in_paths.update(p.resolve() for p in args.references)
        planned_outputs.extend([out / "components.tsv", out / "metadata.json"])
    else:
        planned_outputs.append(out / "field.tsv")
    if any(p.resolve() in in_paths for p in planned_outputs):
        raise ValueError("Choose an output directory that will not overwrite an input file")
    if args.command in ("decensor", "track"):
        motion, motion_metadata = _load_motion(args.motion, args.rotation_units, args.format)
    if args.command == "decensor":
        raw_thresh = args.threshold_mm if args.raw_threshold_mm is None else args.raw_threshold_mm
        actual_edge = (10 if args.method in ("pe", "field") else 0) if args.edge is None else args.edge
        result = decensor(motion, args.tr, method=args.method, pe_axis=args.pe_axis,
                          reference=args.reference, field_axes=args.field_axes,
                          band_hz=args.band_hz, cutoff_hz=args.cutoff_hz, edge=args.edge,
                          threshold_mm=args.threshold_mm, raw_threshold_mm=args.raw_threshold_mm)
        table = pd.DataFrame(result)
        table.insert(1, "time_s", (table.frame + 0.5) * args.tr)
        summary = dict(method=args.method, tr_s=args.tr, n_volumes=len(motion), n_evaluated=len(table),
                       threshold_mm=args.threshold_mm, raw_threshold_mm=raw_thresh, edge=actual_edge,
                       radius_mm=50, pe_axis=args.pe_axis,
                       field_axes=args.field_axes, band_hz=args.band_hz, cutoff_hz=args.cutoff_hz,
                       raw_censored=int(table.raw_censored.sum()),
                       adjusted_censored=int(table.adjusted_censored.sum()),
                       recovered=int((table.raw_censored & ~table.adjusted_censored).sum()),
                       newly_censored=int((~table.raw_censored & table.adjusted_censored).sum()))
        out.mkdir(exist_ok=True, parents=True)
        table.to_csv(out / "fd.tsv", sep="\t", index=False)
        if not args.no_plot:
            from .report import save_motion_qc_figure

            save_motion_qc_figure(result, summary, args.tr, args.threshold_mm, out / "qc.png",
                                  raw_threshold_mm=raw_thresh)
        if args.plot:
            from matplotlib.figure import Figure

            figure = Figure(figsize=(9, 3.5), layout="constrained")
            ax = figure.subplots()
            ax.plot(table.time_s, table.raw_fd_mm, label="Raw", color="0.6")
            ax.plot(table.time_s, table.adjusted_fd_mm, label=args.method, color="#17698d")
            if np.isclose(raw_thresh, args.threshold_mm):
                ax.axhline(args.threshold_mm, color="0.3", linestyle="--", label="Censor threshold")
            else:
                ax.axhline(raw_thresh, color="0.45", linestyle="--", label=f"Raw threshold ({raw_thresh:g} mm)")
                ax.axhline(args.threshold_mm, color="#17698d", linestyle=":", label=f"Adjusted threshold ({args.threshold_mm:g} mm)")
            ax.set(xlabel="Volume midpoint (s)", ylabel="Framewise displacement (mm)")
            ax.legend()
            figure.savefig(out / "fd.png", dpi=150)
    elif args.command == "track":
        from .io import respiration_table

        resp, breaths, summary = track_breaths_from_motion(
            motion, args.tr, pe_axis=args.pe_axis, pe_sign=args.pe_sign,
            band_hz=args.band_hz, output_fs=args.output_fs)
        summary.update(tr_s=args.tr, pe_axis=args.pe_axis, pe_sign=args.pe_sign,
                       sampling_rate_hz=resp.sampling_rate_hz, start_time_s=float(resp.time_s[0]),
                       units="mm")
        out.mkdir(exist_ok=True, parents=True)
        respiration_table(resp).to_csv(out / "respiration.csv", index=False)
        breaths.to_csv(out / "breaths.tsv", sep="\t", index=False, na_rep="n/a")
    elif args.command == "separate":
        if args.references:
            if args.tr is None:
                parser.error("--references requires --tr")
            loaded = [_load_motion(path, args.rotation_units, args.format)
                      for path in (args.positive, args.negative)]
            motion_metadata = dict(positive=loaded[0][1], negative=loaded[1][1])
            def _est(motion, ref):
                g = respiratory_gains(motion, ref, args.tr, band_hz=args.band_hz,
                                      standardize_reference=args.standardize_reference,
                                      quadrature=args.quadrature)
                return g if g.ndim == 2 else g[None, :]
            positive, negative = (_est(motion, ref) for (motion, _), ref in zip(loaded, args.references))
        else:
            if args.standardize_reference:
                parser.error("--standardize-reference requires --references")
            if args.quadrature:
                parser.error("--quadrature requires --references")
            positive, negative = (np.loadtxt(path, ndmin=2) for path in (args.positive, args.negative))
        field, rigid = separate_polarities(positive, negative)
        row, col = np.indices(field.shape)
        table = pd.DataFrame(dict(row=row.ravel(), column=col.ravel(), positive=positive.ravel(),
                                  negative=negative.ravel(), field=field.ravel(), rigid=rigid.ravel()))
        summary = dict(pairs=field.size, gain_estimation=bool(args.references),
                       positive_input=str(args.positive), negative_input=str(args.negative))
        out.mkdir(exist_ok=True, parents=True)
        if args.references:
            summary.update(standardize_reference=args.standardize_reference,
                           quadrature=args.quadrature,
                           gain_scale="per within-run reference SD" if args.standardize_reference else "per native reference unit",
                           reference_note=comparison_note)
            if args.quadrature:
                shares = field_energy_share(field, rigid, axis=0)
                summary["field_energy_share"] = {
                    name: (None if np.isnan(val) else float(val))
                    for name, val in zip(_MOTION_COLUMNS, shares)
                }
        table.to_csv(out / "components.tsv", sep="\t", index=False)
    else:
        geometry = dict(voxel_mm=args.voxel_mm, pe_steps=args.pe_steps,
                        effective_echo_spacing=args.effective_echo_spacing, larmor_mhz=args.larmor_mhz)
        fields = displacement_to_ppb(args.displacement_mm, **geometry)
        summary = dict(**geometry, echo_spacing_units="seconds", output_units="ppb")
        out.mkdir(exist_ok=True, parents=True)
        pd.DataFrame(dict(displacement_mm=args.displacement_mm, field_ppb=fields)).to_csv(
            out / "field.tsv", sep="\t", index=False)
    if motion_metadata is not None:
        meta_out = dict(motion_metadata, units="mm") if args.command == "track" else motion_metadata
        summary["motion_input"] = motion_metadata
        (out / "metadata.json").write_text(json.dumps(meta_out, indent=2, allow_nan=False) + "\n")
    summary["neuroresp_version"] = __version__
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(cli_run())
