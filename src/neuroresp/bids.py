"""Resolve native BIDS BOLD runs and interpret their acquisition clocks."""

from __future__ import annotations

import json
from pathlib import Path
import re
import warnings

import numpy as np

from neuroresp.types import Acquisition


def _stem(path):
    return path.name.removesuffix(".gz").removesuffix(".nii")


DIRECTIONS = ("i", "j", "k", "i-", "j-", "k-")
_ECHO = re.compile(r"(?:^|_)echo-(\d+)(?=_|$)")


def resolve_bids_input(path, sidecar=None):
    """Return the NIfTI and its JSON path, or an ordered tuple of inherited paths."""
    path = Path(path).expanduser()
    if path.is_file() and path.name.endswith((".nii", ".nii.gz")):
        image = path
    else:
        directory = path if path.is_dir() else path.parent
        prefix = "" if path.is_dir() else path.name.removesuffix("_bold").rstrip("_")
        candidates = [
            p for p in directory.glob("*_bold.nii*")
            if p.is_file() and p.name.endswith((".nii", ".nii.gz"))
            and (not prefix or _stem(p).startswith(prefix + "_"))
        ]
        if not candidates:
            raise FileNotFoundError(f"No BOLD NIfTI found for {path}")
        runs = {_ECHO.sub("", _stem(p)) for p in candidates}
        if len(runs) != 1:
            raise ValueError(f"Multiple BOLD runs match {path}. Supply a run prefix or NIfTI.")
        if len(candidates) > 1:
            candidates = [p for p in candidates if (m := _ECHO.search(_stem(p))) and int(m[1]) == 1]
        if len(candidates) != 1:
            raise ValueError(f"Could not identify a unique echo-1 NIfTI for {path}")
        image = candidates[0]

    stem = _stem(image)
    echo = _ECHO.search(stem)
    if echo and int(echo[1]) > 1:
        warnings.warn(f"Using echo-{echo[1]} for motion extraction. Echo-1 is preferred.", stacklevel=2)
    if (re.search(r"(?:^|_)(?:space-|res-|desc-(?:preproc|denoised)|preproc|resampled|mcf)", stem, re.I)
            or "derivatives" in image.parts):
        warnings.warn("Likely preprocessed or resampled BOLD file. Native slice geometry is required.",
                      stacklevel=2)
    adjacent = image.with_name(stem + ".json")
    if sidecar is None:
        # Keep the BIDS location of a symlink (e.g. a git-annex data file).
        parents = list(image.absolute().parents)
        root = next((d for d in parents if (d / "dataset_description.json").is_file()), None)
        if root is None:
            # Staged subsets often retain the subject tree but omit the dataset marker.
            subject = next((d for d in parents if d.match("sub-*")), None)
            root = subject.parent if subject is not None else parents[min(3, len(parents) - 1)]
        *entities, suffix = stem.split("_")
        sources = []
        for directory in reversed(parents[:parents.index(root) + 1]):
            matches = []
            for candidate in directory.glob(f"*{suffix}.json"):
                *keys, candidate_suffix = candidate.stem.split("_")
                if candidate_suffix == suffix and set(keys).issubset(entities) and candidate.is_file():
                    matches.append(candidate)
            if len(matches) > 1:
                names = ", ".join(sorted(p.name for p in matches))
                raise ValueError(f"Ambiguous BIDS sidecars at the same directory level: {names}")
            sources.extend(matches)
        if sources:
            return image, sources[0] if len(sources) == 1 else tuple(sources)
    metadata = Path(sidecar).expanduser() if sidecar is not None else adjacent
    if not metadata.is_file():
        raise FileNotFoundError(f"Missing BIDS JSON sidecar: {metadata}")
    return image, metadata


def _positive_number(value, field):
    if type(value) not in (float, int) or not np.isfinite(value) or value <= 0:
        raise ValueError(f"{field} must be a positive finite number")
    return float(value)


def parse_acquisition(img, sidecar, mode="auto", polarity=1,
                      pe_direction: str | None = None, trust_sidecar_tr: bool = False,
                      slice_direction: str | None = None):
    """Resolve BIDS timing entries to ascending native voxel indices per shot."""
    if isinstance(sidecar, (str, Path, tuple)):
        sources = sidecar if isinstance(sidecar, tuple) else (sidecar,)
        sidecar = {}
        for source in sources:
            fields = json.loads(Path(source).read_text())
            if not isinstance(fields, dict):
                raise ValueError(f"The BIDS sidecar must be a JSON object: {source}")
            sidecar.update(fields)
    if not isinstance(sidecar, dict):
        raise ValueError("The BIDS sidecar must be a JSON object")
    if len(img.shape) != 4 or img.shape[3] < 2 or img.get_data_dtype().kind not in "fiu":
        raise ValueError("Expected a real-valued 4D NIfTI with at least two frames")
    if mode not in ("auto", "whole_volume", "multiband_stack", "single_band_2d", "interleaved_2pass"):
        raise ValueError(f"Unknown acquisition mode: {mode}")
    if polarity not in (-1, 1) or isinstance(polarity, bool):
        raise ValueError("polarity must be -1 or +1")
    notes = []
    tr = _positive_number(sidecar.get("RepetitionTime"), "RepetitionTime")
    if "VolumeTiming" in sidecar:
        raise ValueError("VolumeTiming is incompatible with fixed RepetitionTime")
    spatial_unit, time_unit = img.header.get_xyzt_units()
    if spatial_unit not in ("mm", "unknown"):
        raise ValueError("Expected spatial units in mm")
    time_factor = {"sec": 1, "msec": 1e-3, "usec": 1e-6}.get(time_unit)
    if time_factor and not np.isclose(tr, img.header.get_zooms()[3] * time_factor, atol=1e-5):
        if not trust_sidecar_tr:
            raise ValueError("RepetitionTime disagrees with the NIfTI header")
        notes.append("Sidecar RepetitionTime overrode the conflicting NIfTI header TR.")
    axes = img.affine[:3, :3]
    lengths = np.linalg.norm(axes, axis=0)
    if (not np.all(np.isfinite(img.affine)) or np.any(lengths <= 0)
            or not np.allclose((axes / lengths).T @ (axes / lengths), np.eye(3), atol=1e-4)):
        raise ValueError("Expected a finite orthogonal native voxel grid")

    _, header_pe, header_slice = img.header.get_dim_info()
    sd = sidecar.get("SliceEncodingDirection", "ijk"[2 if header_slice is None else header_slice])
    pd = sidecar.get("PhaseEncodingDirection")
    if slice_direction is not None:
        if not isinstance(slice_direction, str) or slice_direction not in DIRECTIONS:
            raise ValueError(f"Invalid slice_direction: expected one of {DIRECTIONS}")
        if "SliceEncodingDirection" not in sidecar:
            notes.append(f"Missing SliceEncodingDirection. Using explicit override {slice_direction}.")
        else:
            notes.append(f"Explicit override {slice_direction} for sidecar SliceEncodingDirection {sd}.")
        sd = slice_direction
    if sd not in DIRECTIONS:
        raise ValueError("Invalid SliceEncodingDirection")
    if pe_direction is not None:
        if not isinstance(pe_direction, str) or pe_direction not in DIRECTIONS:
            raise ValueError(f"Invalid pe_direction: expected one of {DIRECTIONS}")
        if pd is None:
            notes.append(f"Missing PhaseEncodingDirection. Using explicit override {pe_direction}.")
        elif pd != pe_direction:
            notes.append(f"Explicit override {pe_direction} replaced sidecar PhaseEncodingDirection {pd}.")
        pd = pe_direction
    elif "PhaseEncodingDirection" not in sidecar and header_pe is not None and "ijk"[header_pe] != sd[0]:
        pd = "ijk"[header_pe]
        notes.append(f"PhaseEncodingDirection inferred from NIfTI dim_info ({pd}). Sign is unverified.")
    if pd not in DIRECTIONS:
        raise ValueError("Missing or invalid PhaseEncodingDirection")
    sa, pa = "ijk".index(sd[0]), "ijk".index(pd[0])
    if header_slice is not None and sa != header_slice:
        raise ValueError("SliceEncodingDirection disagrees with NIfTI slice axis")
    if header_pe is not None and pa != header_pe:
        raise ValueError("PhaseEncodingDirection disagrees with NIfTI phase axis")
    if sa == pa:
        raise ValueError("PhaseEncodingDirection must be in the slice plane")
    ra = 3 - sa - pa
    ns = img.shape[sa]
    declared = sidecar.get("MultibandAccelerationFactor")
    if declared is not None and (type(declared) not in (int, float) or not np.isfinite(declared)
                                 or declared != int(declared) or not 1 <= declared <= ns):
        raise ValueError("Invalid MultibandAccelerationFactor")
    timing = sidecar.get("SliceTiming")
    try:
        timing = np.asarray(timing)
    except (ValueError, TypeError):  # Ragged JSON arrays have no numeric slice clock.
        timing = np.array([])
    usable = (timing.shape == (ns,) and timing.dtype.kind in "iuf" and np.isfinite(timing).all()
              and np.all((timing >= 0) & (timing < tr)))
    if usable:
        if sd.endswith("-"):
            timing = timing[::-1]
        offsets = tuple(map(float, np.unique(timing)))
        groups = tuple(tuple(map(int, np.flatnonzero(timing == off))) for off in offsets)
        mb = max(map(len, groups))
        if declared is not None and mb != declared:
            raise ValueError("MultibandAccelerationFactor disagrees with SliceTiming")
        if mode in ("auto", "interleaved_2pass"):
            # Native odd and even slices must form two separate acquisition passes.
            passes = [np.arange(0, ns, 2), np.arange(1, ns, 2)]
            two_pass = False
            if mb == 1 and min(map(len, passes)) >= 4:
                passes.sort(key=lambda indices: timing[indices].min())
                early, late = (timing[indices] for indices in passes)
                two_pass = early.max() < late.min()
            if two_pass:
                mode = "interleaved_2pass"
                offsets = tuple(float(np.median(timing[indices])) for indices in passes)
                groups = tuple(tuple(map(int, indices)) for indices in passes)
            elif mode == "interleaved_2pass":
                raise ValueError("interleaved_2pass requires MB = 1 and disjoint even/odd passes of at least four slices each")
            else:
                mode = "multiband_stack" if mb >= 2 else "single_band_2d"
    else:
        reason = ("Missing SliceTiming" if "SliceTiming" not in sidecar else
                  "SliceTiming must contain one finite offset in [0, TR) per slice")
        if mode in ("single_band_2d", "multiband_stack", "interleaved_2pass"):
            raise ValueError(f"{reason}. Cannot use {mode}.")
        notes.append(f"{reason}. Using mid-TR whole-volume timestamps.")
        mode = "whole_volume"
        mb = int(declared or 1)
        offsets = (tr / 2,)
    if mode == "multiband_stack" and mb < 2:
        raise ValueError("multiband_stack requires simultaneous slices (MB >= 2)")
    if mode == "single_band_2d" and mb != 1:
        raise ValueError("single_band_2d requires MB = 1")
    if mode == "whole_volume":
        offsets, groups = (float(np.mean(offsets)),), (tuple(range(ns)),)
    te = sidecar.get("EchoTime")
    if te is not None:
        te = _positive_number(te, "EchoTime")
    return Acquisition(tr_s=tr, slice_direction=sd, phase_direction=pd, offsets_s=offsets,
                       slice_groups=groups, slice_axis=sa, pe_axis=pa, ro_axis=ra,
                       pe_sign=-1 if pd.endswith("-") else 1, n_frames=img.shape[3],
                       n_slices=ns, multiband_factor=mb, mode=mode, echo_time_s=te,
                       polarity=polarity, warnings=tuple(notes),
                       slice_timing_s=tuple(map(float, timing)) if usable else None)
