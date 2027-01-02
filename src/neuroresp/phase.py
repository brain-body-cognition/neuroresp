"""Native EPI phase changes and a respiratory-band field proxy."""

from __future__ import annotations

import argparse
import json
import re
import warnings
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import signal

from .bids import resolve_bids_input


@dataclass
class PhaseResult:
    """Chronological shots, plus volume × native slice measurements."""

    time_s: np.ndarray
    field_hz: np.ndarray
    respiratory_band_hz: np.ndarray
    coefficients_hz: np.ndarray  # constant, in-plane gradients in Hz/mm
    phase_rad: np.ndarray  # final axis indexes echoes
    intercept_rad: np.ndarray
    coherence: np.ndarray
    voxels: np.ndarray
    metadata: dict

    def write(self, output_dir):
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        outputs = [out / name for name in ("phase.tsv", "phase_slices.npz", "phase.json")]
        if any(p.exists() or p.is_symlink() for p in outputs):
            raise ValueError("Phase output already exists. Choose a fresh output directory.")
        np.savetxt(
            outputs[0],
            np.column_stack((self.time_s, self.field_hz, self.respiratory_band_hz)),
            header="time_s\tfield_hz\trespiratory_band_hz",
            comments="",
            delimiter="\t",
        )
        np.savez_compressed(
            outputs[1],
            coefficients_hz=self.coefficients_hz,
            phase_rad=self.phase_rad,
            intercept_rad=self.intercept_rad,
            coherence=self.coherence,
            voxels=self.voxels,
        )
        outputs[2].write_text(json.dumps(self.metadata, indent=2, allow_nan=False) + "\n")
        return outputs


def _sidecar(path, override):
    # The package resolver normally advises magnitude registration on echo 1.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Using echo-.*for motion extraction.*")
        _, paths = resolve_bids_input(path, sidecar=override)
    meta = {}
    paths = paths if isinstance(paths, tuple) else (paths,)
    for p in paths:
        obj = json.loads(p.read_text())
        if not isinstance(obj, dict):
            raise ValueError(f"Expected JSON object in {p}")  # noqa: TRY004 - malformed file
        meta.update(obj)
    return meta, list(map(str, paths))


def _clock(img, meta):
    if len(img.shape) != 4 or img.shape[-1] < 2 or "VolumeTiming" in meta:
        raise ValueError("Expected native 4D data with a constant TR and at least two frames")
    tr, te = meta.get("RepetitionTime"), meta.get("EchoTime")
    if any(type(v) not in (float, int) or not np.isfinite(v) for v in (tr, te)) or not 0 < te < tr:
        raise ValueError("Require 0 < EchoTime < RepetitionTime in seconds")
    axis = img.header.get_dim_info()[2]
    sd = meta.get("SliceEncodingDirection", "ijk"[2 if axis is None else axis])
    if sd not in ("i", "j", "k", "i-", "j-", "k-"):
        raise ValueError("Invalid SliceEncodingDirection")
    if axis is not None and "ijk"[axis] != sd[0]:
        raise ValueError("SliceEncodingDirection conflicts with NIfTI")
    axis = "ijk".index(sd[0])
    unit, tu = img.header.get_xyzt_units()
    factor = {"sec": 1.0, "msec": 0.001, "usec": 1e-6}.get(tu)
    if factor and not np.isclose(img.header.get_zooms()[3] * factor, tr, atol=1e-5):
        raise ValueError("RepetitionTime conflicts with NIfTI")
    if unit not in ("mm", "unknown"):
        raise ValueError("Use native mm coordinates")
    offsets = np.asarray(meta.get("SliceTiming"))
    if (
        offsets.dtype.kind not in "ifu"
        or offsets.shape != (img.shape[axis],)
        or not np.all((offsets >= 0) & (offsets < tr))
    ):
        raise ValueError("Supply SliceTiming in seconds for every slice. No inferred slice order.")
    if sd.endswith("-"):
        offsets = offsets[::-1]
    _groups, counts = np.unique(offsets, return_counts=True)
    mb = meta.get("MultibandAccelerationFactor")
    if mb is not None and mb != counts.max():
        raise ValueError("MultibandAccelerationFactor disagrees with SliceTiming")
    return tr, te, axis, offsets.astype(float)


def _scale(img, meta, scale):
    """Choose a conversion *after* nibabel applies the NIfTI slope and intercept."""
    dtype = img.get_data_dtype()
    if dtype.kind == "c":
        if scale != "auto":
            raise ValueError("Complex NIfTI requires automatic angle conversion")
        return "complex"
    if scale == "auto":
        if (
            dtype.kind == "u"
            and dtype.itemsize == 2
            and img.dataobj.slope == 2
            and img.dataobj.inter == -4096
            and str(meta.get("Manufacturer", "")).strip().lower() == "siemens"
        ):
            return "counts4096"
        if dtype.kind == "f" and meta.get("Units") == "rad":
            return "rad"
        raise ValueError("Ambiguous phase scale. Verify the encoding and provide --scale explicitly.")
    if scale not in ("rad", "counts4096", "unsigned12"):
        raise ValueError("Unknown phase scale")
    return scale


def _read(img, mode, frames, axis):
    a = np.moveaxis(np.asarray(img.dataobj[..., frames]), axis, 2)
    if mode == "complex":
        if not np.isfinite(a).all():
            raise ValueError("Nonfinite complex input")
        return np.angle(a), np.abs(a)
    lo, hi = {"rad": (-2 * np.pi, 2 * np.pi), "counts4096": (-4096, 4096), "unsigned12": (0, 4095)}[mode]
    if not np.all(np.isfinite(a) & (a >= lo - 1e-5) & (a <= hi + 1e-5)):
        raise ValueError(f"Values outside {mode} range or nonfinite. Check NIfTI scaling and --scale.")
    a = a.astype(np.float32, copy=False)
    if mode == "unsigned12":
        a = 2 * a - 4096
    return a if mode == "rad" else a * (np.pi / 4096), None


def _match(ref, other):
    if ref.shape != other.shape or not np.allclose(ref.affine, other.affine, atol=1e-5):
        raise ValueError("Incompatible shape or native grid across images")


def _key(path):
    return re.sub(
        r"_echo-\d+(?=_)|_part-(phase|mag)(?=_)", "", path.name.removesuffix(".gz").removesuffix(".nii")
    )


def _measure(images, modes, mag, axis, mask):
    """Fit a circularly centred plane on fixed support. Read gzip in time chunks."""
    img = images[0]
    n = img.shape[-1]
    ns = img.shape[axis]
    nref = min(n, 12)
    base = slice(0, nref)
    ref, usable = [], np.moveaxis(mask, axis, 2).copy()
    for im, mode in zip(images, modes):
        a, amplitude = _read(im, mode, base, axis)
        ref.append(a[..., 0].copy())
        if amplitude is not None:
            mean = amplitude.mean(-1)
            usable &= mean > 0.35 * np.percentile(mean, 95)
        else:
            # Constant zero padding can otherwise dominate an unmasked slice.
            usable &= np.any(a != 0, axis=-1)
            if not mag and nref >= 6:
                # For phase-only input remove a common phase per frame before
                # screening incoherent background over the reference frames.
                for k in range(usable.shape[2]):
                    v = a[:, :, k, :]
                    z = np.exp(1j * (v - v[..., :1]))
                    centre = (z * usable[:, :, k, None]).sum(axis=(0, 1))
                    z *= np.exp(-1j * np.angle(centre))
                    usable[:, :, k] &= abs(z.mean(axis=-1)) >= 0.6
    for im in mag:
        m = np.asarray(im.dataobj[..., base], dtype=np.float32).mean(-1)
        if not np.isfinite(m).all() or np.any(m < 0):
            raise ValueError("Invalid magnitude reference")
        usable &= np.moveaxis(m, axis, 2) > 0.35 * np.percentile(m, 95)
    spacings = np.delete(np.asarray(img.header.get_zooms()[:3]), axis)
    xy = np.indices(usable.shape[:2]).reshape(2, -1).T * spacings
    planes = {}
    counts = usable.sum((0, 1))
    for k in range(ns):
        chosen = usable[:, :, k].ravel()
        points = xy[chosen]
        if len(points) < 9:
            continue
        design = np.column_stack((np.ones(len(points)), points - points.mean(0)))
        if np.linalg.matrix_rank(design) == 3:
            planes[k] = (chosen, np.linalg.pinv(design))
    if not planes:
        raise ValueError("Insufficient in-plane support for a linear fit")
    coeff = np.full((n, ns, len(images), 3), np.nan)
    coherence = np.zeros((n, ns, len(images)))
    for e, (im, mode) in enumerate(zip(images, modes)):
        for start in range(0, n, 32):
            frames = slice(start, min(n, start + 32))
            a, _ = _read(im, mode, frames, axis)
            delta = a - ref[e][..., None]
            for k, (chosen, inv) in planes.items():
                values = delta[:, :, k].reshape(-1, delta.shape[-1])[chosen]
                z = np.exp(1j * values)
                centre = z.mean(axis=0)
                coherence[frames, k, e] = abs(centre)
                wrapped = np.angle(z * centre.conj())
                fit = (inv @ wrapped).T
                fit[:, 0] += np.angle(centre)
                coeff[frames, k, e] = fit
    # Unwrap only the common angle along repeated observations of one slice.
    # Do not connect adjacent anatomical slices or unwrap across echoes.
    # An incoherent frame must not introduce a permanent 2π step. Reconnect
    # across gaps only on the nearest branch, which remains ambiguous for
    # field changes exceeding π between reliable measurements.
    for k in planes:
        good = coherence[:, k].min(axis=1) >= 0.5
        coeff[~good, k] = np.nan
        if good.any():
            coeff[good, k, :, 0] = np.unwrap(coeff[good, k, :, 0], axis=0)
            coeff[good, k] -= np.median(coeff[good, k], axis=0, keepdims=True)
    return coeff, coherence, counts


def _band(times, values, rate):
    out = np.full_like(times, np.nan)
    good = np.isfinite(values)
    if rate <= 1 or times[-1] - times[0] < 30 or good.sum() < 30:
        return out
    # A dropout should only cost the missing interval and short fragments.
    # Filter each stretch separately so a shift across a gap cannot ring into it.
    indices = np.flatnonzero(good)
    boundaries = np.flatnonzero(np.diff(times[indices]) > 1) + 1
    filt = signal.butter(3, [0.1, 0.5], btype="bandpass", fs=rate, output="sos")
    for ix in np.split(indices, boundaries):
        t = times[ix]
        if len(ix) < 30 or t[-1] - t[0] < 30 or (len(t) - 1) / (t[-1] - t[0]) <= 1:
            continue
        grid = np.arange(t[0], t[-1], 1 / rate)
        y = signal.sosfiltfilt(filt, np.interp(grid, t, values[ix]))
        out[ix] = np.interp(t, grid, y)
    return out


def extract_phase(
    images,
    *,
    magnitude=None,
    sidecars=None,
    mask=None,
    scale="auto",
    timing_tolerance_s=0.0,
    time_offset_s=None,
):
    """Estimate relative field-equivalent Hz. Echoes are sorted by EchoTime."""

    def paths(v):
        if v is None:
            return []
        return [Path(v)] if isinstance(v, (str, Path)) else list(map(Path, v))

    files, mags, overrides = paths(images), paths(magnitude), paths(sidecars)
    if not files or len(overrides) not in (0, len(files)):
        raise ValueError("Supply phase images and optionally one sidecar per image")
    if len({_key(p) for p in files + mags}) != 1:
        raise ValueError("Images must belong to one BIDS run")
    if not np.isfinite(timing_tolerance_s) or timing_tolerance_s < 0:
        raise ValueError("Invalid timing tolerance")
    data = [nib.load(p, keep_file_open=True) for p in files]
    meta, sources = zip(*[_sidecar(p, o) for p, o in zip(files, overrides or [None] * len(files))])
    modes = [_scale(im, m, scale) for im, m in zip(data, meta)]
    if any(mode != "complex" and "_part-phase_" not in p.name for mode, p in zip(modes, files)):
        raise ValueError("Real inputs must be BIDS part-phase images")
    clocks = [_clock(im, m) for im, m in zip(data, meta)]
    order = np.argsort([c[1] for c in clocks])
    tr, _, axis, offsets = clocks[order[0]]
    te = np.array([clocks[i][1] for i in order])
    if np.any(np.diff(te) <= 0):
        raise ValueError("Duplicate EchoTime")
    deviation = 0.0
    for im, (other_tr, _, other_axis, timing) in zip(data, clocks):
        _match(data[0], im)
        if other_axis != axis or other_tr != tr:
            raise ValueError("Incompatible slice axis or TR")
        deviation = max(deviation, float(np.max(abs(timing - offsets))))
        if deviation > timing_tolerance_s + 1e-10 or not np.array_equal(
            np.unique(timing, return_inverse=True)[1], np.unique(offsets, return_inverse=True)[1]
        ):
            raise ValueError("Inconsistent echo SliceTiming or simultaneous slice groups")
    mag = [nib.load(p) for p in mags]
    for p, im in zip(mags, mag):
        _match(data[0], im)
        if "_part-mag_" not in p.name or im.get_data_dtype().kind == "c":
            raise ValueError("Expected BIDS part-mag magnitude")
    support = np.ones(data[0].shape[:3], bool)
    if mask is not None:
        roi = nib.load(mask)
        if roi.shape != support.shape or not np.allclose(roi.affine, data[0].affine, atol=1e-5):
            raise ValueError("Mask differs from the native grid")
        support = np.asarray(roi.dataobj) > 0
    coeff, coherence, counts = _measure(
        [data[i] for i in order], [modes[i] for i in order], mag, axis, support
    )
    if len(te) == 1:
        hz = coeff[:, :, 0, :] / (2 * np.pi * te[0])
        intercept = np.full(hz.shape[:2], np.nan)
        delay = te[0] / 2
    else:
        weights = (te - te.mean()) / np.sum((te - te.mean()) ** 2)
        hz = np.einsum("vsec,e->vsc", coeff, weights) / (2 * np.pi)
        intercept = coeff[:, :, :, 0].mean(axis=-1) - 2 * np.pi * hz[:, :, 0] * te.mean()
        # Mean time of the interval kernel for a field changing linearly in time.
        delay = weights @ (te**2 / 2)
    if time_offset_s is not None:
        delay = float(time_offset_s)
    if not np.isfinite(delay) or delay < 0 or delay >= tr:
        raise ValueError("Invalid time offset")
    unique = np.unique(offsets)
    times = np.arange(hz.shape[0])[:, None] * tr + unique + delay
    valid = np.isfinite(hz[:, :, 0]) & (coherence.min(axis=2) >= 0.5)
    field = np.full(times.shape, np.nan)
    for j, off in enumerate(unique):
        w = valid * (counts * (offsets == off))
        np.divide((w * np.nan_to_num(hz[:, :, 0])).sum(1), w.sum(1), out=field[:, j], where=w.sum(1) > 0)
    if not np.isfinite(field[1:]).any():
        raise ValueError("No coherent phase support")
    times, field = times.ravel(), field.ravel()
    band = _band(times, field, len(unique) / tr)
    info = {
        "images": [str(files[i]) for i in order],
        "magnitude": list(map(str, mags)),
        "sidecars": [sources[i] for i in order],
        "mask": str(mask) if mask is not None else None,
        "scale": [modes[i] for i in order],
        "echo_times_s": te.tolist(),
        "tr_s": tr,
        "slice_axis": axis,
        "slice_timing_s": offsets.tolist(),
        "max_echo_clock_discrepancy_s": deviation,
        "sample_offset_s": float(delay),
        "shot_offsets_s": unique.tolist(),
        "nifti_scaling": [[float(data[i].dataobj.slope), float(data[i].dataobj.inter)] for i in order],
        "missing_shots": int(np.isnan(field).sum()),
        "band_available": bool(np.isfinite(band).any()),
        "polarity": "as encoded, inspiration unknown",
    }
    return PhaseResult(times, field, band, hz, coeff[:, :, :, 0], intercept, coherence, counts, info)


def cli_run(argv=None):
    parser = argparse.ArgumentParser(prog="neuroresp phase", description=__doc__)
    parser.add_argument("images", type=Path, nargs="+", help="BIDS part-phase or complex BOLD echoes")
    parser.add_argument("--magnitude", type=Path, nargs="+", help="Matched BIDS part-mag for fixed support")
    parser.add_argument(
        "--sidecars", type=Path, nargs="+", help="Replacement JSON for each input, in input order"
    )
    parser.add_argument("--mask", type=Path, help="Native 3D support mask")
    parser.add_argument(
        "--scale",
        choices=["auto", "rad", "counts4096", "unsigned12"],
        default="auto",
        help="Conversion after NIfTI scaling",
    )
    parser.add_argument(
        "--timing-tolerance-ms",
        type=float,
        default=0.0,
        help="Allow small SliceTiming discrepancies without changing shot membership",
    )
    parser.add_argument("--time-offset-s", type=float, help="Sampling delay from listed SliceTiming")
    parser.add_argument("--out", type=Path, required=True, help="Fresh run-specific output directory")
    args = parser.parse_args(argv)
    result = extract_phase(
        args.images,
        magnitude=args.magnitude,
        sidecars=args.sidecars,
        mask=args.mask,
        scale=args.scale,
        timing_tolerance_s=args.timing_tolerance_ms / 1000,
        time_offset_s=args.time_offset_s,
    )
    print(result.write(args.out)[0])
    return 0
