"""Optional 3dvolreg registration of regular sparse stacks or full volumes."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import warnings

import nibabel as nib
import numpy as np


def find_afni(executable):
    found = shutil.which(executable)
    if found is None:
        raise FileNotFoundError(f"AFNI 3dvolreg executable {executable!r} was not found. "
                                "Install AFNI or select backend='python2d'.")
    return found


def register_afni(executable, image, data, reference, acquisition):
    """Return a shot registration callable with tx, ty, rz in the native plane."""
    if acquisition.mode == "single_band_2d":
        raise ValueError("AFNI 3dvolreg needs 3D stacks. Use python2d for single_band_2d.")
    if acquisition.mode == "multiband_stack" and acquisition.multiband_factor == 2:
        warnings.warn(
            "AFNI 3dvolreg can be poorly conditioned on two-slice (MB = 2) stacks; prefer backend='python2d'.",
            stacklevel=2,
        )
    axes = [*sorted((acquisition.ro_axis, acquisition.pe_axis)), acquisition.slice_axis]
    oriented = data.transpose(*axes, 3)
    ref = reference.transpose(axes)
    zooms = nib.affines.voxel_sizes(image.affine)[axes]

    def register(slices):
        steps = np.diff(slices)
        if not len(steps) or not np.all(steps == steps[0]):
            raise ValueError("AFNI needs regularly spaced 3D stacks. Use python2d for this geometry.")
        z = slice(slices[0], slices[-1] + 1, int(steps[0]))
        stack = oriented[:, :, z, :]
        spacing = zooms * [1, 1, steps[0]]
        # Express the grid in a local frame. AFNI's DICOM axes then coincide
        # with our ascending voxel axes and the centre of the stack is at zero.
        affine = np.diag([*([-1, -1, 1] * spacing), 1.0])
        affine[:3, 3] = -affine[:3, :3] @ ((np.array(stack.shape[:3]) - 1) / 2)
        with tempfile.TemporaryDirectory(prefix="neuroresp-afni-") as tmp:
            work = Path(tmp)
            series = nib.Nifti1Image(stack, affine)
            series.header.set_zooms((*spacing, acquisition.tr_s))
            series.header.set_xyzt_units("mm", "sec")
            nib.save(series, work / "series.nii")
            base = nib.Nifti1Image(ref[:, :, z], affine)
            base.header.set_xyzt_units("mm", "sec")
            nib.save(base, work / "base.nii")
            cmd = [executable, "-base", "base.nii", "-nomaxdisp", "-prefix", "NULL",
                   "-1Dmatrix_save", "motion.1D", "series.nii"]
            run = subprocess.run(cmd, cwd=work, capture_output=True, text=True,
                                 env={**os.environ, "OMP_NUM_THREADS": "1"})
            if run.returncode:
                raise RuntimeError(f"3dvolreg failed for slices {slices}: {run.stderr.strip()}")
            transforms = np.loadtxt(work / "motion.1D", ndmin=2)
        if transforms.shape != (acquisition.n_frames, 12) or not np.isfinite(transforms).all():
            raise ValueError("Invalid 3dvolreg affine matrix output")
        # 3dvolreg saves base-to-input matrices. Translation at the centre is
        # the final column. The projected 2x2 polar rotation gives in-plane rz.
        mat = transforms.reshape(-1, 3, 4)
        angle = np.arctan2(mat[:, 1, 0] - mat[:, 0, 1], mat[:, 0, 0] + mat[:, 1, 1])
        return np.column_stack((mat[:, 0, 3], mat[:, 1, 3], np.rad2deg(angle)))

    return register
