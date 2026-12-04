"""Shared synthetic fMRI and MEG fixtures for neuroresp tests."""

from __future__ import annotations

import nibabel as nib
import numpy as np
import pytest
from scipy.ndimage import shift as nd_shift


@pytest.fixture(scope="session")
def _synthetic_multiband_scan_data():
    """Create a 4D multiband EPI with planted sub-TR PE respiratory oscillation."""
    rng = np.random.default_rng(42)
    nx, ny, nz, nt = 24, 28, 12, 80
    tr_s = 1.6
    # MB=3, 4 shots per TR -> 2.5 Hz effective shot rate (Nyquist 1.25 Hz)
    offsets = [0.0, 0.4, 0.8, 1.2]
    slice_timing = [offsets[z % 4] for z in range(nz)]
    affine = np.diag([2.0, 2.0, 2.5, 1.0])

    # Smooth anatomical-like ellipsoid with internal structure
    gx, gy, gz = np.meshgrid(
        np.linspace(-1, 1, nx), np.linspace(-1, 1, ny), np.linspace(-1, 1, nz), indexing="ij"
    )
    r2 = (gx / 0.72) ** 2 + (gy / 0.78) ** 2 + (gz / 0.85) ** 2
    base = np.where(r2 < 1.0, 1000.0 * (1.0 - 0.35 * r2 + 0.18 * np.sin(4 * gx) * np.cos(4 * gy)), 0.0)
    base = base.astype(np.float32)

    resp_hz = 0.27  # 16.2 bpm
    amp_mm = 0.35
    pe_zoom_mm = 2.0
    data = np.zeros((nx, ny, nz, nt), dtype=np.float32)
    for t in range(nt):
        for z in range(nz):
            ts = t * tr_s + slice_timing[z]
            dy_mm = amp_mm * np.sin(2.0 * np.pi * resp_hz * ts)
            sl = nd_shift(base[:, :, z], shift=(0.0, dy_mm / pe_zoom_mm), order=3, mode="nearest")
            data[:, :, z, t] = sl + rng.normal(0, 3.0, size=sl.shape)

    sidecar = {
        "RepetitionTime": tr_s,
        "SliceTiming": slice_timing,
        "SliceEncodingDirection": "k",
        "PhaseEncodingDirection": "j",
        "EchoTime": 0.012,
        "MultibandAccelerationFactor": 3,
    }
    return data, affine, tr_s, sidecar, {"resp_hz": resp_hz, "amp_mm": amp_mm}


@pytest.fixture
def synthetic_multiband_scan(_synthetic_multiband_scan_data):
    """Return a mutable per-test copy of the session-cached synthetic 4D EPI."""
    data, affine, tr_s, sidecar, truth = _synthetic_multiband_scan_data
    img = nib.Nifti1Image(data.copy(), affine.copy())
    img.header.set_xyzt_units("mm", "sec")
    img.header.set_zooms((2.0, 2.0, 2.5, tr_s))
    return img, {**sidecar, "SliceTiming": list(sidecar["SliceTiming"])}, dict(truth)
