"""Breath timing from CTF continuous head localisation (HLC) fiducial channels.

CTF systems record each head coil's device position (metres) as three channels:
HLC0011-13 nasion, HLC0021-23 left ear (LPA) and HLC0031-33 right ear (RPA).
The three coils define an anatomical frame (x right, y anterior, z up), so the
device coordinate convention cancels. Poses feed the same pitch+AP tracker,
gross-movement masking and QC as Elekta cHPI.
"""

from __future__ import annotations

import re
from fractions import Fraction

import numpy as np
from scipy import ndimage, signal
from scipy.spatial.transform import Rotation

from .chpi import ChpiError, respiration_from_chpi

HLC_NAMES = tuple(f"HLC00{coil}{axis}" for coil in (1, 2, 3) for axis in (1, 2, 3))
POSE_HZ = 10.0
RIGID_TOL_M = 0.003
STEP_GLITCH_M = 0.002
TRIANGLE_MM = (40.0, 250.0)
MIN_NASION_OFFSET_MM = 30.0
STATIC_SD_M = 1e-6
MIN_STRETCH_S = 30.0
MAX_GAP_S = 0.4


def is_ctf(raw, path=None) -> bool:
    """A CTF dataset directory or any recording carrying HLC channels."""
    if path is not None and str(path).rstrip("/").lower().endswith(".ds"):
        return True
    return any(re.match(r"HLC00[123][123]", name) for name in raw.ch_names)


def read_hlc(raw):
    """Return (n, 3 coils, 3 axes) positions in metres and the native rate from an MNE Raw."""
    found = {}
    for name in raw.ch_names:
        match = re.match(r"(HLC00[123][123])(?:-.*)?$", name)
        if match:
            found.setdefault(match.group(1), name)
    missing = [name for name in HLC_NAMES if name not in found]
    if missing:
        raise ChpiError(f"CTF head localisation needs all 9 HLC channels; found {9 - len(missing)} "
                        f"(missing {', '.join(missing)}). Continuous head localisation was not recorded.")
    data = raw.get_data(picks=[found[name] for name in HLC_NAMES])
    return data.T.reshape(-1, 3, 3), float(raw.info["sfreq"]), [found[name] for name in HLC_NAMES]


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _distances(coils):
    nas, lpa, rpa = coils[:, 0], coils[:, 1], coils[:, 2]
    return np.column_stack([np.linalg.norm(a - b, axis=1) for a, b in ((nas, lpa), (nas, rpa), (lpa, rpa))])


def hlc_to_motion(coils, ok=None):
    """Convert nasion/LPA/RPA device positions (n, 3, 3; metres) to 6-DOF head motion.

    Returns (n, 6): LR, AP, SI translation of the ear midpoint (mm) and the rotation vector (deg;
    pitch about LR, roll about AP, yaw about SI), both in the median head frame of the samples in ok.
    Samples outside ok take the interpolated coil positions of their neighbours.
    """
    coils = np.asarray(coils, dtype=float)
    if coils.ndim != 3 or coils.shape[1:] != (3, 3) or len(coils) < 2:
        raise ValueError("Expected HLC positions shaped (samples, 3 coils, 3 axes)")
    ok = np.isfinite(coils).all(axis=(1, 2)) if ok is None else np.asarray(ok, dtype=bool)
    if ok.shape != (len(coils),) or ok.sum() < 2:
        raise ValueError("At least two valid HLC samples are required")
    t = np.arange(len(coils))
    filled = np.empty_like(coils)
    for c in range(3):
        for j in range(3):
            filled[:, c, j] = np.interp(t, t[ok], coils[ok, c, j])
    nas, lpa, rpa = filled[:, 0], filled[:, 1], filled[:, 2]
    origin = (lpa + rpa) / 2
    x = _unit(rpa - lpa)
    y = nas - origin
    y = _unit(y - (y * x).sum(axis=1, keepdims=True) * x)
    axes = np.stack([x, y, np.cross(x, y)], axis=2)  # columns are head axes in device coordinates
    u, _, vt = np.linalg.svd(np.median(axes[ok], axis=0))
    ref = u @ vt
    translation = 1000 * (origin - np.median(origin[ok], axis=0)) @ ref
    rotation = Rotation.from_matrix(ref.T @ axes).as_rotvec(degrees=True)
    return np.column_stack([translation, rotation])


def _diagnostics():
    keys = ("native_hz", "finite_frac", "coil_sd_um", "triangle_mm", "nasion_offset_mm",
            "step_glitches", "rigid_frac", "usable_frac", "usable_s")
    return {"eligible": False, "reason": None, "hardware": "ctf_hlc", "hlc_channels": [], **dict.fromkeys(keys)}


def _survey(coils, fs, skip, min_usable_s, diagnostics):
    """Gate the HLC record and return the per-sample validity mask."""
    coils = np.asarray(coils, dtype=float)
    if coils.ndim == 2 and coils.shape[1] == 9:
        coils = coils.reshape(-1, 3, 3)
    if coils.ndim != 3 or coils.shape[1:] != (3, 3):
        raise ValueError("Expected HLC positions shaped (samples, 9) or (samples, 3, 3)")
    if not (np.isfinite(fs) and fs >= 2 * POSE_HZ and np.isfinite(skip) and skip >= 0 and min_usable_s > 0):
        raise ValueError(f"HLC tracking needs a sampling rate of at least {2 * POSE_HZ:g} Hz and a valid start")
    n = len(coils)
    diagnostics["native_hz"] = float(fs)
    duration = n / fs
    if duration - skip < min_usable_s:
        raise ChpiError(f"At least {min_usable_s:g} s of HLC data are required after the start offset.")
    # CTF writes zeros for a coil that is off; treat those samples like missing positions.
    finite = np.isfinite(coils).all(axis=(1, 2)) & (np.abs(coils).sum(axis=2) > 0).all(axis=1)
    diagnostics["finite_frac"] = float(finite.mean())
    if finite.sum() < 2:
        raise ChpiError("HLC channels contain no finite, nonzero coil positions.")
    sd = coils[finite].std(axis=0)
    diagnostics["coil_sd_um"] = [float(1e6 * v) for v in np.linalg.norm(sd, axis=1)]
    if (sd < STATIC_SD_M).all():
        raise ChpiError("HLC channels are constant: continuous head localisation was off or not recorded.")

    dist = _distances(np.where(finite[:, None, None], coils, np.nan))
    median = np.nanmedian(dist[finite], axis=0)
    origin = coils[finite, 1:].mean(axis=1)
    lr = _unit(coils[finite, 2] - coils[finite, 1])
    to_nas = coils[finite, 0] - origin
    offset = np.linalg.norm(to_nas - (to_nas * lr).sum(axis=1, keepdims=True) * lr, axis=1)
    diagnostics.update(triangle_mm=[float(1000 * v) for v in median],
                       nasion_offset_mm=float(1000 * np.median(offset)))
    lo, hi = TRIANGLE_MM
    if not ((1000 * median >= lo) & (1000 * median <= hi)).all():
        raise ChpiError(f"Implausible fiducial triangle {np.round(1000 * median, 1).tolist()} mm "
                        f"(expected {lo:g}-{hi:g} mm per side; HLC positions must be in metres).")
    if diagnostics["nasion_offset_mm"] < MIN_NASION_OFFSET_MM:
        raise ChpiError(f"Nasion lies {diagnostics['nasion_offset_mm']:.1f} mm from the ear axis; "
                        "the coils do not form a plausible head triangle.")

    # Coils are rigid on the head, and no head moves 2 mm between native samples.
    ok = finite & (dist > 0.01).all(axis=1) & (np.abs(dist - median) < RIGID_TOL_M).all(axis=1)
    diagnostics["rigid_frac"] = float(ok.mean())
    jump = np.zeros(n, bool)
    step = np.linalg.norm(np.diff(coils, axis=0), axis=2).max(axis=1) > STEP_GLITCH_M
    jump[1:] |= step
    jump[:-1] |= step
    diagnostics["step_glitches"] = int(step.sum())
    ok &= ~jump
    edge = max(1, round(0.1 * fs))
    ok[:edge] = ok[-edge:] = False
    ok = ndimage.binary_erosion(ok, np.ones(2 * edge + 1, bool))
    ok[: int(np.ceil(skip * fs))] = False
    usable = _usable_seconds(ok, fs)
    diagnostics.update(usable_s=float(usable), usable_frac=float(ok.sum() / max(1, n - int(np.ceil(skip * fs)))))
    if usable < min_usable_s:
        raise ChpiError(f"Only {usable:.0f} s of HLC samples pass the rigid-geometry and step-glitch checks "
                        f"in stretches of at least {MIN_STRETCH_S:g} s ({diagnostics['step_glitches']} glitches); "
                        f"at least {min_usable_s:g} s are required.")
    diagnostics.update(eligible=True, reason="pass")
    return coils, ok


def _usable_seconds(ok, fs):
    """Seconds of valid samples inside stretches the tracker can filter (gaps up to 0.4 s bridged)."""
    idx = np.flatnonzero(ok)
    if not len(idx):
        return 0.0
    breaks = np.flatnonzero(np.diff(idx) > MAX_GAP_S * fs) + 1
    total = 0
    for part in np.split(idx, breaks):
        if (part[-1] - part[0] + 1) / fs >= MIN_STRETCH_S:
            total += len(part)
    return total / fs


def preflight_ctf_hlc(coils, fs=None, *, skip_start_s=0.0, min_usable_s=60.0) -> dict:
    """Check HLC presence, motion, fiducial geometry, glitches and usable duration without raising.

    Accepts an MNE Raw or a (samples, 9 | 3x3) array in metres with its sampling rate.
    """
    diagnostics = _diagnostics()
    try:
        if hasattr(coils, "info"):
            coils, fs, diagnostics["hlc_channels"] = read_hlc(coils)
        _survey(coils, fs, skip_start_s, min_usable_s, diagnostics)
    except ChpiError as exc:
        diagnostics["reason"] = str(exc)
    return diagnostics


def _pose_stream(motion, ok, fs):
    """Anti-alias native poses to 10 Hz; keep a pose only if every native sample within 50 ms passed."""
    ratio = Fraction(POSE_HZ / fs).limit_denominator(1000)
    poses = signal.resample_poly(motion, ratio.numerator, ratio.denominator, axis=0, padtype="line")
    times = np.arange(len(poses)) / POSE_HZ
    bad = np.r_[0, np.cumsum(~ok)]
    lo = np.ceil((times - 0.05) * fs).astype(int)
    hi = np.floor((times + 0.05) * fs).astype(int) + 1
    inside = (lo >= 0) & (hi <= len(ok))
    keep = np.zeros(len(times), bool)
    keep[inside] = bad[hi[inside]] == bad[lo[inside]]
    return times[keep], poses[keep]


def respiration_from_hlc(coils, fs=None, *, skip_start_s=0.0, min_usable_s=60.0, method="pitch_ap",
                         ecg_wave=None, ecg_valid=None, **options) -> dict:
    """Track breathing from CTF HLC fiducials (an MNE Raw, or positions in metres plus their rate).

    Output shares the recording clock and the outputs and QC of respiration_from_chpi.
    """
    diagnostics = _diagnostics()
    if hasattr(coils, "info"):
        coils, fs, diagnostics["hlc_channels"] = read_hlc(coils)
    coils, ok = _survey(coils, fs, skip_start_s, min_usable_s, diagnostics)
    times, poses = _pose_stream(hlc_to_motion(coils, ok), ok, fs)
    resp = respiration_from_chpi(poses, times, duration_s=len(coils) / fs, method=method,
                                 ecg_wave=ecg_wave, ecg_valid=ecg_valid, **options)
    resp["qc"]["hardware"] = "ctf_hlc"
    resp["qc"]["preflight"] = dict(diagnostics, used_poses=len(times))
    return resp
