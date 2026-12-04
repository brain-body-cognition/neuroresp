"""Respiratory nuisance regression at volume or native slice acquisition times."""

from __future__ import annotations

from dataclasses import replace
import gzip
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import warnings

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.signal import fftconvolve
from .signal import _runs, glover_phase

from .types import DenoiseDesign, RespSeries


def resolve_target_sidecar(sidecar_path=None, nifti_path=None, *, return_paths=False):
    """Read explicit or adjacent metadata; inherit JSONs only for BIDS BOLD names."""
    sources = ()
    if sidecar_path is not None:
        sources = (Path(sidecar_path),)
    elif nifti_path is not None:
        image = Path(nifti_path).expanduser()
        stem = image.name.removesuffix(".gz").removesuffix(".nii")
        if not stem.endswith("_bold"):
            # Generic target names have no BIDS suffix/entity semantics. An
            # ancestor's data.json, for example, is not their sidecar.
            adjacent = image.with_name(stem + ".json")
            if not adjacent.is_file():
                return ({}, ()) if return_paths else {}
            sources = (adjacent,)
        else:
            from .bids import resolve_bids_input

            # Denoising explicitly accepts preprocessed images; this warning is
            # relevant to native motion extraction only.
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Likely preprocessed or resampled BOLD file.*")
                try:
                    _, resolved = resolve_bids_input(image)
                except FileNotFoundError:
                    return ({}, ()) if return_paths else {}
            sources = resolved if isinstance(resolved, tuple) else (resolved,)
    else:
        return ({}, ()) if return_paths else {}
    metadata = {}
    for path in sources:
        fields = json.loads(path.read_text())
        if not isinstance(fields, dict):
            raise ValueError(f"The BOLD sidecar must be a JSON object: {path}")
        metadata.update(fields)
    return (metadata, tuple(sources)) if return_paths else metadata


def _volume_offset(tr_s, explicit, start_time):
    if explicit is not None:
        value, source = explicit, "explicit"
    elif start_time is not None:
        value, source = start_time, "sidecar_starttime"
    else:
        value, source = tr_s / 2, "midpoint_default"
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating))
            or not np.isfinite(value) or not 0 <= value < tr_s):
        raise ValueError("Volume offset must be finite and in [0, TR) seconds")
    if explicit is not None and start_time is not None and (
            not isinstance(start_time, (int, float, np.integer, np.floating)) or explicit != start_time):
        warnings.warn("Explicit volume offset overrides the target sidecar StartTime.", stacklevel=3)
    return float(value), source


def expand_motion_24(motion_6):
    """Friston-24 in lock order: rigid parameters, backward differences, squares of both."""
    m = np.asarray(motion_6, dtype=float)
    if m.ndim != 2 or m.shape[1] != 6 or not len(m) or not np.isfinite(m).all():
        raise ValueError("Expected six finite rigid-body parameters per retained volume")
    dm = np.diff(m, axis=0, prepend=m[:1])
    return np.column_stack((m, dm, m**2, dm**2))


def load_motion_table(path, expansion="auto"):
    """Load a headerless motion matrix or a named confounds table, one row per retained volume.

    Auto expands six columns or retains a 24-column model. '6' keeps the six
    rigid parameters, '24' requests the full model, and 'none' keeps the supplied
    numeric columns. Named fMRIPrep confounds are selected by parameter name.
    """
    if expansion not in ("auto", "6", "24", "none"):
        raise ValueError("motion expansion must be auto, 6, 24 or none")
    path = Path(path)
    sep = r"\s+"
    if ".tsv" in path.suffixes:
        sep = "\t"
    elif ".csv" in path.suffixes:
        sep = ","
    raw = pd.read_csv(path, sep=sep, comment="#", header=None)
    numeric = pd.to_numeric(raw.iloc[0], errors="coerce")
    if (raw.iloc[0].notna() & numeric.isna()).any():
        names = raw.iloc[0].tolist()
        if not all(isinstance(name, str) for name in names) or len(set(names)) != len(names):
            raise ValueError("Expected a unique motion table header")
        table = raw.iloc[1:].set_axis(names, axis=1).reset_index(drop=True)
    else:
        table = raw.set_axis([f"motion_{i + 1:02d}" for i in range(raw.shape[1])], axis=1)

    rigid = ["trans_x", "trans_y", "trans_z", "rot_x", "rot_y", "rot_z"]
    suffixes = ("", "_derivative1", "_power2", "_derivative1_power2")
    canonical = [name + suffix for suffix in suffixes for name in rigid]
    if set(rigid) <= set(table) and expansion != "none":
        # Full confounds files may also contain tissue signals and outlier flags.
        cols = canonical if expansion != "6" and set(canonical) <= set(table) else rigid
        table = table[cols].copy()
    if expansion != "none" and table.shape[1] not in (6, 24):
        raise ValueError("Expected a 6- or 24-column motion table")
    if expansion == "6":
        table = table.iloc[:, :6]
    table = table.apply(pd.to_numeric, errors="raise").astype(float)
    if table.empty:
        raise ValueError("Motion table contains no data")
    # fMRIPrep records the undefined initial derivative as n/a.
    deriv = table.columns.intersection(canonical[6:12] + canonical[18:])
    table.loc[0, deriv] = table.loc[0, deriv].fillna(0.0)
    if not np.isfinite(table.to_numpy()).all():
        raise ValueError("Motion table must contain finite values")
    if table.shape[1] == 6 and expansion in ("auto", "24"):
        names = [name + suffix for suffix in suffixes for name in table.columns]
        return pd.DataFrame(expand_motion_24(table), columns=names)
    return table


def _with_motion(design, motion):
    """Prepend volume-wise motion once to the table and to each slice's local model."""
    if motion is None:
        return design
    matrix = np.asarray(motion, dtype=float)
    if (matrix.ndim != 2 or matrix.shape[0] != len(design.confounds)
            or not matrix.shape[1] or not np.isfinite(matrix).all()):
        raise ValueError("Motion must have one finite row per retained volume")
    names = (list(map(str, motion.columns)) if isinstance(motion, pd.DataFrame)
             else [f"motion_{i + 1:02d}" for i in range(matrix.shape[1])])
    if (design.metadata.get("MotionColumns") or len(set(names)) != len(names)
            or set(names).intersection(design.confounds.columns)):
        raise ValueError("Motion can be added once and requires distinct column names")
    frame = pd.concat([pd.DataFrame(matrix, columns=names, index=design.confounds.index),
                       design.confounds], axis=1)
    slices = None
    if design.slice_designs is not None:
        slices = {}
        for offset in np.unique(design.slice_offsets_s):
            indices = np.flatnonzero(design.slice_offsets_s == offset)
            joint = np.column_stack((matrix, design.slice_designs[indices[0]]))
            slices.update(dict.fromkeys(indices, joint))
    return replace(design, confounds=frame, slice_designs=slices,
                   metadata={**design.metadata, "MotionColumns": names})


def build_design(
    resp: RespSeries,
    tr_s: float,
    n_volumes: int,
    discarded: int = 0,
    slice_timing_s=None,
    timing_mode="midpoint",
    retro_order: int = 2,
    include_slow=("rv",),
    motion=None,
    *,
    volume_offset_s=None,
    sidecar_start_time_s=None,
) -> DenoiseDesign:
    """Build harmonics on the tracker clock before sampling each requested offset.

    Tracker times are relative to the first acquired volume. `discarded` counts
    volumes removed from the target image. Slice offsets follow voxel-index order.
    In slice-exact mode, times_s gives volume onsets. Each column group's
    sampling offset and voxel indices are recorded in the metadata. Optional motion
    columns are included as supplied, with one row per retained volume.
    Midpoint mode uses the explicit volume offset, target sidecar StartTime,
    or TR/2 (in that order). Slice-exact offsets remain native acquisition times.
    """
    for value, name, minimum in (
        (n_volumes, "n_volumes", 1), (discarded, "discarded", 0),
        (retro_order, "retro_order", 0),
    ):
        if not isinstance(value, (int, np.integer)) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if not np.isfinite(tr_s) or tr_s <= 0:
        raise ValueError("tr_s must be positive and finite")
    if timing_mode not in ("midpoint", "slice-exact"):
        raise ValueError("timing_mode must be midpoint or slice-exact")
    if timing_mode == "slice-exact" and volume_offset_s is not None:
        raise ValueError("volume_offset_s applies to midpoint timing only")
    slow = (include_slow,) if isinstance(include_slow, str) else tuple(include_slow)
    if len(set(slow)) != len(slow) or set(slow) - {"rv", "rvt"}:
        raise ValueError("include_slow accepts rv and/or rvt, once each")
    if not slow and retro_order == 0:
        raise ValueError("Select at least one fast harmonic or slow predictor")
    t = np.asarray(resp.time_s, dtype=float)
    x = np.asarray(resp.respiration_mm, dtype=float)
    still = np.asarray(resp.stillness_mask, dtype=bool)
    fs = float(resp.sampling_rate_hz)
    if (t.ndim != 1 or t.size < 2 or not np.isfinite(t).all()
            or np.any(np.diff(t) <= 0) or not np.isfinite(fs) or fs <= 0):
        raise ValueError("Expected increasing finite tracker times and a positive sampling rate")
    if np.any(np.diff(t) > max(2.5 / fs, tr_s)):
        raise ValueError("Tracker clock contains omitted timestamp gaps; represent missing intervals with NaN rows on a regular clock")
    spikes = np.asarray(resp.motion_spike_mask, dtype=bool)
    if any(v.shape != t.shape for v in (x, still, spikes)):
        raise ValueError("Waveform and masks must match the tracker clock")

    # Trim unobserved edge padding on the original acquisition clock. Both
    # timing modes check their requested timestamps against this support below.
    clock_shape = t.shape
    support = slice(None)
    observed = np.flatnonzero(~np.isnan(x))
    if observed.size:
        support = slice(observed[0], observed[-1] + 1)
        t, x, still, spikes = t[support], x[support], still[support], spikes[support]
    if len(t) < 2 or np.isinf(x).any():
        raise ValueError("Expected a finite respiratory waveform within tracker coverage")
    obs_mask = np.isfinite(x)
    if obs_mask.sum() < 2:
        raise ValueError("Expected at least two finite respiratory samples within tracker coverage")
    unobserved_frac = float(np.mean(~obs_mask))

    # Glover's amplitude-rank phase distinguishes rising and falling respiration.
    active = obs_mask & ~(still | spikes)
    phase = glover_phase(x, t, active)
    fast = []
    names = []
    for h in range(1, retro_order + 1):
        for name, func in (("sin", np.sin), ("cos", np.cos)):
            fast.append(np.where(active, func(h * phase), 0.0))
            names.append(f"resp_{name}{h}")

    # A causal convolution requires equal time steps, even with uneven shot offsets.
    kernel_t = np.arange(0, 40, 1 / fs)
    kernel = (0.6 * kernel_t**2.1 * np.exp(-kernel_t / 1.6)
              - 0.0023 * kernel_t**3.54 * np.exp(-kernel_t / 4.25))
    grid = t[0] + np.arange(int(np.ceil((t[-1] - t[0]) * fs)) + 1) / fs
    slow_columns = []
    # Track unsupported source samples before filling. Ordinary interpolation
    # between adjacent valid samples on the uniform convolution grid is not a gap.
    imputed = np.zeros(len(grid), dtype=bool)
    max_gap_s = 0.0
    boundaries = t[:-1] + np.diff(t) / 2
    grid_source = np.searchsorted(boundaries, grid)
    for name in slow:
        predictor = np.asarray(resp.rv_amp if name == "rv" else resp.rvt, dtype=float)
        if predictor.shape != clock_shape:
            raise ValueError(f"{name} must match the tracker clock")
        predictor = predictor[support]
        pred_obs = np.isfinite(predictor)
        if pred_obs.sum() < 2 or (active.any() and not np.isfinite(predictor[active]).all()):
            raise ValueError(f"{name} is missing or undefined for part of this run. "
                             "Choose complete slow predictors with --slow, or use --slow none.")
        unsupported = ~(pred_obs & obs_mask)
        gap = unsupported[grid_source]
        # Also recognise omitted intervals on the original tracker clock. Use
        # the same generous gap threshold as shot-level waveform processing.
        for i in np.flatnonzero(np.diff(t) > max(2.5, 2.5 * tr_s)):
            gap |= (grid > t[i]) & (grid < t[i + 1])
        max_gap_s = max(max_gap_s, max((b - a for a, b in _runs(gap)), default=0) / fs)
        imputed |= gap
        u = np.interp(grid, t[pred_obs], predictor[pred_obs])
        if np.ptp(u) > 0:
            u = (u - u.mean()) / u.std()
        else:
            u = np.zeros_like(u)
        response = fftconvolve(u, kernel)[:len(grid)] / fs
        slow_columns.extend((response, np.gradient(response) * fs))
        names.extend((f"resp_{name}_rrf", f"resp_{name}_rrf_derivative"))

    starts = (np.arange(n_volumes) + discarded) * tr_s
    # The finite 40-s RRF spreads a missing input into later volumes; the
    # numerical derivative uses its adjacent samples as well. Count a retained
    # volume if any requested slow predictor at any slice offset is affected.
    affected = np.zeros(len(grid), dtype=bool)
    for a, b in _runs(imputed):
        affected[max(0, a - 1):min(len(grid), b + len(kernel_t))] = True
    imputed_volumes = np.zeros(n_volumes, dtype=bool)

    def sample(offset):
        times = starts + offset
        # A tracker sampled at volume onset ends before the final midpoint.
        # Permit nearest-endpoint sampling within one tracker step only.
        overhang_s = max(t[0] - times[0], times[-1] - t[-1])
        if overhang_s * fs >= 1 - 1e-7:
            raise ValueError("Tracker must cover the requested acquisition times. Check discarded volumes, TR and timing offset.")
        inactive = ~active[np.searchsorted(boundaries, times)]
        columns = [np.where(inactive, 0, np.interp(times, t, c)) for c in fast]
        columns.extend(np.interp(times, grid, c) for c in slow_columns)
        if slow:
            # A linearly sampled slow term can depend on both bracketing grid cells.
            right = np.clip(grid.searchsorted(times), 0, len(grid) - 1)
            left = np.maximum(right - (grid[right] > times), 0)
            imputed_volumes[:] |= affected[left] | affected[right]

        return np.column_stack(columns)

    offsets = slices = None
    metadata = {"TimingMode": timing_mode, "RepetitionTime": float(tr_s),
                "DiscardedVolumes": int(discarded), "RetroicorOrder": int(retro_order),
                "SlowPredictors": list(slow), "UnobservedFraction": unobserved_frac}
    if timing_mode == "slice-exact":
        offsets = np.asarray(slice_timing_s, dtype=float)
        if (offsets.ndim != 1 or not offsets.size or not np.isfinite(offsets).all()
                or np.any(offsets < 0) or np.any(offsets >= tr_s)):
            raise ValueError("slice-exact requires one SliceTiming offset in [0, TR) per slice")
        times = starts
        slices = {}
        groups = []
        for group, offset in enumerate(np.unique(offsets)):
            matrix = sample(offset)
            indices = np.flatnonzero(offsets == offset).tolist()
            slices.update(dict.fromkeys(indices, matrix))
            columns = [f"{name}_group{group:02d}" for name in names]
            groups.append(pd.DataFrame(matrix, columns=columns))
            for name in columns:
                metadata[name] = {"SamplingOffsetSeconds": float(offset), "SliceIndices": indices}
        frame = pd.concat(groups, axis=1)
    else:
        offset, source = _volume_offset(tr_s, volume_offset_s, sidecar_start_time_s)
        times = starts + offset
        frame = pd.DataFrame(sample(offset), columns=names)
        metadata.update(VolumeOffsetSec=offset, TimingSource=source)
        for name in names:
            metadata[name] = {"SamplingOffsetSeconds": offset}
    metadata.update(ImputedSlowFraction=float(imputed_volumes.mean()),
                    MaxImputedSlowGapSec=float(max_gap_s),
                    ImputedSlowVolumeIndices=np.flatnonzero(imputed_volumes).tolist())
    if max_gap_s > 10:
        metadata["SlowImputationWarning"] = (
            "Slow respiratory predictors span unsupported gaps longer than 10 seconds; "
            "the RRF can propagate imputation into subsequent volumes.")
        warnings.warn(metadata["SlowImputationWarning"], stacklevel=2)
    design = DenoiseDesign(times_s=times, confounds=frame, slice_offsets_s=offsets,
                           slice_designs=slices, metadata=metadata)
    return _with_motion(design, motion)


def _centred_basis(matrix):
    """Orthonormal basis for the nonconstant column space, including rank-deficient input."""
    matrix = np.asarray(matrix, dtype=float)
    centred = matrix - matrix[:1]
    centred -= centred.mean(axis=0)
    norms = np.linalg.norm(centred, axis=0)
    # Drop constant columns with floating-point jitter without discarding small genuine motion^2 terms.
    keep = norms > np.maximum(1e-12 * np.linalg.norm(matrix, axis=0), 1e-30)
    if not keep.any():
        return np.empty((len(matrix), 0), dtype=float)
    scaled = centred[:, keep] / norms[keep]
    u, s, _ = np.linalg.svd(scaled, full_matrices=False)
    return u[:, s > s.max(initial=0) * 1e-9]


def orthogonalise_matrix(X, rejected_components):
    """Return centred nuisance columns orthogonal to every rejected time course."""
    x = np.asarray(X, dtype=float)
    rejected = np.asarray(rejected_components, dtype=float)
    if rejected.ndim == 1:
        rejected = rejected[:, None]
    if (x.ndim != 2 or rejected.ndim != 2 or len(x) != len(rejected) or not len(x)
            or not np.isfinite(x).all() or not np.isfinite(rejected).all()):
        raise ValueError("Expected finite design and rejected matrices with matched time rows")
    q = _centred_basis(rejected)
    xc = x - x[:1]
    xc -= xc.mean(axis=0)
    residual = xc - q @ (q.T @ xc)
    # Remove floating-point and ASCII-TSV round-off when a nuisance column lies in the rejected space.
    tol = 1e-7 * np.linalg.norm(xc, axis=0)
    residual[:, np.linalg.norm(residual, axis=0) <= tol] = 0
    return residual


def orthogonalise_against_tedana(
    design: DenoiseDesign, mixing_tsv: Path, metrics_tsv: Path, motion=None
) -> DenoiseDesign:
    """Project all motion and respiratory columns together against rejected time courses."""
    design = _with_motion(design, motion)
    mixing = pd.read_csv(mixing_tsv, sep="\t")
    metrics = pd.read_csv(metrics_tsv, sep="\t")
    if not {"Component", "classification"}.issubset(metrics):
        raise ValueError("tedana metrics must include Component and classification")
    if len(mixing) != len(design.confounds):
        raise ValueError("tedana mixing rows must match the target volumes")
    ids = metrics["Component"]
    if ids.duplicated().any() or set(ids) != set(mixing.columns):
        raise ValueError("tedana metrics and mixing must have matching, unique component IDs")
    classes = metrics["classification"].str.strip().str.lower()
    if not classes.isin(["accepted", "rejected", "ignored"]).all():
        raise ValueError("Unrecognised tedana component classification")
    selected = ids[classes == "rejected"].tolist()
    rejected = mixing[selected].to_numpy()
    frame = pd.DataFrame(orthogonalise_matrix(design.confounds, rejected),
                         columns=design.confounds.columns, index=design.confounds.index)
    slices = None
    if design.slice_designs is not None:
        slices = {}
        shared = design.metadata.get("MotionColumns", [])
        for offset in np.unique(design.slice_offsets_s):
            columns = [name for name in frame if name not in shared
                       and design.metadata[name]["SamplingOffsetSeconds"] == offset]
            indices = design.metadata[columns[0]]["SliceIndices"]
            slices.update(dict.fromkeys(indices, frame[shared + columns].to_numpy()))
    return replace(design, confounds=frame, slice_designs=slices,
                   orthogonalised_against_tedana=True,
                   metadata={**design.metadata, "RejectedComponents": selected})


def write_confounds_tsv(design: DenoiseDesign, output_path: Path):
    """Write one row per retained volume, with column definitions in an adjacent JSON."""
    path = Path(output_path)
    if path.suffix != ".tsv":
        raise ValueError("Confounds output must end in .tsv")
    path.parent.mkdir(parents=True, exist_ok=True)
    sidecar = {**design.metadata, "OrthogonalisedAgainstTedana": design.orthogonalised_against_tedana}
    design.confounds.to_csv(path, sep="\t", index=False)
    path.with_suffix(".json").write_text(json.dumps(sidecar, indent=2, allow_nan=False) + "\n")


def denoise_nifti(
    image_path: Path, design: DenoiseDesign, output_path: Path, slice_axis: int = 2
):
    """Remove centred nuisance terms, preserving voxel means and input geometry."""
    source, output = Path(image_path), Path(output_path)
    if source.resolve() == output.resolve():
        raise ValueError("Input and output NIfTI paths must differ")
    if not output.name.endswith((".nii", ".nii.gz")):
        raise ValueError("Output must be a .nii or .nii.gz file")
    image = nib.load(source)
    if slice_axis not in (0, 1, 2) or len(image.shape) != 4:
        raise ValueError("Expected a 4D image and spatial slice_axis (0, 1 or 2)")
    if image.shape[3] != len(design.confounds):
        raise ValueError("Number of image volumes must match the design")
    slices = design.slice_designs
    if slices is not None and set(slices) != set(range(image.shape[slice_axis])):
        raise ValueError("SliceTiming count must match the native slice dimension")
    n_vol = image.shape[3]
    if slices is None:
        common_basis = _centred_basis(design.confounds.to_numpy(dtype=float)).astype(np.float32)
        if common_basis.shape[1] >= n_vol - 1:
            raise ValueError(
                f"Nuisance design uses {common_basis.shape[1]} orthogonal regressors for "
                f"{n_vol} volumes, leaving no residual temporal degrees of freedom"
            )
    else:
        for i in range(image.shape[slice_axis]):
            if _centred_basis(slices[i]).shape[1] >= n_vol - 1:
                raise ValueError(
                    f"Slice {i} nuisance design leaves no residual temporal degrees of freedom for {n_vol} volumes"
                )
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        work = Path(tmp)
        # Gzip is sequential. Inflate once to disk for random-access slice reads.
        if source.name.endswith(".gz"):
            with gzip.open(source, "rb") as stream, (work / "source.nii").open("wb") as dest:
                shutil.copyfileobj(stream, dest)
            image = nib.load(work / "source.nii")
        cleaned = np.memmap(work / "residual.bin", dtype=np.float32, mode="w+",
                            shape=image.shape, order="F")
        for i in range(image.shape[slice_axis]):
            key = [slice(None)] * 4
            key[slice_axis] = i
            key = tuple(key)
            slab = np.asarray(image.dataobj[key], dtype=np.float32)
            if not np.isfinite(slab).all():
                raise ValueError(f"Non-finite image values in slice {i}")
            y = slab.reshape(-1, image.shape[-1])
            q = common_basis if slices is None else _centred_basis(slices[i]).astype(np.float32)
            cleaned[key] = (y - (y @ q) @ q.T).reshape(slab.shape)
        result = type(image)(cleaned, image.affine, image.header.copy())
        result.set_data_dtype(np.float32)
        pending = work / ("result.nii.gz" if output.name.endswith(".gz") else "result.nii")
        nib.save(result, pending)
        pending.replace(output)
