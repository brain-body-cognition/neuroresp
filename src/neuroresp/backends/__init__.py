"""Registration backends for MRI respiratory extraction."""

from concurrent.futures import ThreadPoolExecutor
import warnings

import nibabel as nib
import numpy as np
import pandas as pd

from neuroresp.bids import parse_acquisition, resolve_bids_input
from neuroresp.types import ExtractionResult


def run_extraction(image_path, sidecar_path=None, backend="python2d", mode="auto", polarity=1,
                   skip_initial=5, reference="median", whole_volume=False, jobs=4,
                   afni_exe="3dvolreg", pe_direction: str | None = None,
                   trust_sidecar_tr: bool = False, slice_direction: str | None = None) -> ExtractionResult:
    """Estimate apparent image displacement relative to a native-grid reference.

    tx_mm and ty_mm follow the two in-plane voxel axes in ascending axis order.
    rz_deg is counterclockwise in that plane. pe_mm additionally applies the
    BIDS PE direction sign and user polarity. Frame indices and timestamps
    refer to the full input series, including reference-excluded dummy scans.
    """
    path, sidecar = resolve_bids_input(image_path, sidecar_path)
    img = nib.load(path)
    acq = parse_acquisition(img, sidecar, mode, polarity, pe_direction, trust_sidecar_tr,
                            slice_direction=slice_direction)
    if type(jobs) is not int or jobs < 1:
        raise ValueError("jobs must be a positive integer")
    if type(skip_initial) is not int or skip_initial < 0:
        raise ValueError("skip_initial must be a nonnegative integer")
    if reference not in ("frame0", "median"):
        raise ValueError("reference must be 'median' or 'frame0'")
    if reference == "median" and skip_initial >= acq.n_frames:
        raise ValueError("skip_initial leaves no frames for the temporal median")

    if backend == "afni":
        from .afni import find_afni, register_afni
        executable = find_afni(afni_exe)
    elif backend == "python2d":
        from .python2d import prepare_python_registration
    else:
        raise ValueError(f"Unknown registration backend: {backend}")

    data = img.get_fdata(dtype=np.float32, caching="unchanged")
    if not np.isfinite(data).all():
        raise ValueError("Image contains nonfinite intensities")
    plane = sorted((acq.pe_axis, acq.ro_axis))
    oriented = data.transpose(*plane, acq.slice_axis, 3)
    ref = np.empty(oriented.shape[:3], dtype=np.float32)
    for z in range(acq.n_slices):
        ref[:, :, z] = (oriented[:, :, z, 0] if reference == "frame0" else
                        np.median(oriented[:, :, z, skip_initial:], axis=-1))

    if backend == "python2d":
        register, acq = prepare_python_registration(oriented, ref, nib.affines.voxel_sizes(img.affine)[plane], acq)
    else:
        native_ref = ref.transpose(np.argsort([*plane, acq.slice_axis]))
        register = register_afni(executable, img, data, native_ref, acq)

    def table_for(task):
        shot, offset, slices = task
        params = register(slices)
        table = pd.DataFrame(params, columns=["tx_mm", "ty_mm", "rz_deg"])
        table["inplane_rot_deg"] = table["rz_deg"]
        table["pe_mm"] = params[:, plane.index(acq.pe_axis)] * acq.pe_sign * acq.polarity
        table["ro_mm"] = params[:, plane.index(acq.ro_axis)]
        table["frame"] = np.arange(acq.n_frames)
        table["shot"] = table["stack"] = shot
        table["offset_s"] = offset
        table["time_s"] = table.frame * acq.tr_s + offset
        return table

    tasks = [(i, off, group) for i, (off, group) in
             enumerate(zip(acq.offsets_s, acq.slice_groups, strict=True))]
    with ThreadPoolExecutor(max_workers=min(jobs, len(tasks))) as pool:
        shots = pd.concat(pool.map(table_for, tasks), ignore_index=True)
    missing = shots["pe_mm"].isna()
    if missing.all():
        raise ValueError("No shots contained enough in-plane structure to estimate rigid motion")
    if missing.any():
        warnings.warn(f"{missing.sum()} unmeasurable shots retained with NaN displacement.",
                      stacklevel=2)
    shots = shots.sort_values(["frame", "shot"], ignore_index=True)
    # Whole-volume timing follows the original acquisitions, including when
    # individual slice times were pooled into two pass medians for extraction.
    whole_offset = (float(np.mean(np.unique(acq.slice_timing_s)))
                    if acq.slice_timing_s is not None else acq.tr_s / 2)
    whole = None
    if acq.mode == "whole_volume":
        whole = shots.copy()
    elif whole_volume:
        whole = table_for((0, whole_offset, tuple(range(acq.n_slices))))
    sources = sidecar if isinstance(sidecar, tuple) else (sidecar,)
    metadata = {
        "source_image": str(path), "source_sidecar": str(sources[-1]),
        "source_sidecars": [str(source) for source in sources],
        "whole_volume_offset_s": whole_offset,
        "whole_volume_time_convention": "Volume onset plus mean shot offset, or mid-TR when SliceTiming is unavailable.",
        "unmeasurable_shots": int(missing.sum()),
        "skip_initial": skip_initial, "in_plane_axes": ["ijk"[a] for a in plane],
        "translation_convention": "Apparent image displacement from the reference, in native mm",
    }
    if slice_direction is not None:
        metadata["slice_direction_override"] = slice_direction
    if pe_direction is not None:
        metadata["pe_direction_override"] = pe_direction
    if trust_sidecar_tr:
        metadata["trust_sidecar_tr"] = True
    return ExtractionResult(acq, backend, reference, shots, whole, metadata)


__all__ = ["run_extraction"]
