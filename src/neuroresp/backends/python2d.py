"""Joint in-plane rigid registration of EPI slices grouped by shot or acquisition pass."""

from dataclasses import replace

import numpy as np
from scipy import ndimage
from scipy.interpolate import RectBivariateSpline
from scipy.ndimage import maximum_filter


def prepare_python_registration(data, reference, spacing, acquisition):
    """Return the shot solver and acquisition QC for the selected mode.

    The dispatcher supplies the two in-plane voxel axes in ascending order.
    Single-band fits estimate native PE displacement with RO and rotation fixed
    at zero. The dispatcher applies the BIDS and calibration signs to PE.
    """
    if acquisition.mode != "single_band_2d":
        return register_python(data, reference, spacing), acquisition
    pe_axis = 0 if acquisition.pe_axis < acquisition.ro_axis else 1
    nx, ny, _, nt = data.shape
    voxel_mm = spacing[pe_axis]
    # Use one 3-D tissue mask so air slices and disconnected islands are excluded.
    threshold = 0.20 * np.percentile(reference, 98)
    labels, n_components = ndimage.label(ndimage.binary_opening(reference > threshold))
    mask = np.zeros(reference.shape, dtype=bool)
    if n_components:
        largest = 1 + np.argmax(np.bincount(labels.ravel())[1:])
        mask = ndimage.binary_erosion(ndimage.binary_fill_holes(labels == largest))
    min_pixels = min(100, max(16, 0.05 * nx * ny))
    supported = mask.sum(axis=(0, 1)) >= min_pixels

    def register(group):
        # The optional full-volume comparison still uses the joint rigid solver.
        if len(group) != 1:
            return register_python(data, reference, spacing)(group)
        z, = group
        result = np.full((nt, 3), np.nan)
        if not supported[z]:
            return result
        tissue = mask[:, :, z]
        coords = np.array(np.nonzero(tissue), dtype=float)
        ref = reference[:, :, z].astype(float)
        values = ref[tissue]
        gradient = np.gradient(ref, axis=pe_axis)[tissue] / voxel_mm
        design = np.column_stack((gradient, values, np.ones(len(values))))
        if np.linalg.matrix_rank(design) < 3:
            return result
        pinv = np.linalg.pinv(design)
        min_norm = 0.01 * np.linalg.norm(values)
        warped_coords = coords.copy()
        for frame in range(nt):
            moving = data[:, :, z, frame]
            measured = moving[tissue]
            if np.linalg.norm(measured.astype(float)) <= min_norm or np.ptp(measured) == 0:
                continue
            coefficients = ndimage.spline_filter(moving, order=3)
            displacement = 0.0
            for _ in range(6):
                warped_coords[pe_axis] = coords[pe_axis] + displacement / voxel_mm
                sampled = ndimage.map_coordinates(coefficients, warped_coords, order=3,
                                                  prefilter=False, mode="nearest")
                translation, gain, _ = pinv @ sampled
                step = np.clip(-translation / max(0.25, gain), -voxel_mm, voxel_mm)
                displacement += step
                if abs(step) < 0.001:
                    break
            result[frame] = 0.0
            result[frame, pe_axis] = displacement
        return result

    n_supported = int(supported.sum())
    if 2 * n_supported < acquisition.n_slices:
        note = f"Only {n_supported} of {acquisition.n_slices} slices have sufficient brain foreground."
        acquisition = replace(acquisition, warnings=(*acquisition.warnings, note))
    return register, acquisition


def register_python(data, reference, spacing):
    """Prepare independent 2D splines, then fit one rigid transform per shot.

    Model the moving image at fixed pixels by inverse-warping each reference
    slice. All slices contribute residuals to a shared least-squares problem.
    The fourth fitted parameter absorbs multiplicative intensity change.
    """
    nx, ny, nz, nt = data.shape
    if min(nx, ny) < 4:
        raise ValueError("Cubic in-plane registration needs at least 4 voxels per in-plane axis")
    x_grid = (np.arange(nx) - (nx - 1) / 2) * spacing[0]
    y_grid = (np.arange(ny) - (ny - 1) / 2) * spacing[1]
    threshold = 0.10 * np.percentile(np.abs(reference), 99)
    planes = {}
    for z in range(nz):
        ref = reference[:, :, z]
        # Include both sides of tissue boundaries. Ignore air-only slices.
        mask = maximum_filter(np.abs(ref), size=3) > threshold
        mask[[0, -1], :] = False
        mask[:, [0, -1]] = False
        i, j = np.nonzero(mask)
        if len(i) < 8:
            continue
        spline = RectBivariateSpline(x_grid, y_grid, ref)
        planes[z] = (i, j, x_grid[i], y_grid[j], spline)

    def register(group):
        selected = [z for z in group if z in planes]
        result = np.full((nt, 3), np.nan)
        if not selected:
            return result
        rows = sum(len(planes[z][0]) for z in selected)
        jac = np.empty((rows, 4))
        # Norms use the same fitted pixels on both sides, in native intensity units.
        ref_values = np.concatenate([reference[planes[z][0], planes[z][1], z] for z in selected])
        min_norm = 0.01 * np.linalg.norm(ref_values.astype(np.float64))
        for frame in range(nt):
            moving = np.concatenate([data[planes[z][0], planes[z][1], z, frame] for z in selected])
            # A collapsed shot allows a near-zero fitted gain at any displacement.
            if np.linalg.norm(moving.astype(np.float64)) <= min_norm or np.ptp(moving) == 0:
                continue
            tx, ty, angle, gain = 0., 0., 0., 1.
            for _ in range(12):
                c, s = np.cos(angle), np.sin(angle)
                start = 0
                for z in selected:
                    i, j, x, y, spline = planes[z]
                    segment = slice(start, start + len(i))
                    start += len(i)
                    u = c * (x - tx) + s * (y - ty)
                    v = -s * (x - tx) + c * (y - ty)
                    values = spline.ev(u, v)
                    gx = gain * spline.ev(u, v, dx=1)
                    gy = gain * spline.ev(u, v, dy=1)
                    jac[segment, 0] = -c * gx + s * gy
                    jac[segment, 1] = -s * gx - c * gy
                    jac[segment, 2] = gx * v - gy * u
                    jac[segment, 3] = values
                residual = moving - gain * jac[:, 3]
                delta, _, rank, _ = np.linalg.lstsq(jac, residual, rcond=None)
                if rank != 4:
                    break
                tx, ty, angle, gain = np.array([tx, ty, angle, gain]) + delta
                if np.linalg.norm(delta[:2]) < 0.0001 and abs(delta[2]) < 1e-5:
                    break
            if rank == 4:
                result[frame] = tx, ty, np.rad2deg(angle)
        return result

    return register
