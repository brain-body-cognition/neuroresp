"""Continuous-wave SNIRF intensity, optical density and apparent concentrations."""

import re

import numpy as np
import pandas as pd


def optical_density(intensity):
    """Natural-log OD relative to each channel median. Invalid channels are NaN."""
    valid = np.all(np.isfinite(intensity) & (intensity > 0), axis=0)
    od = np.full(intensity.shape, np.nan)
    od[:, valid] = -np.log(intensity[:, valid] / np.median(intensity[:, valid], axis=0))
    return od


# Prahl, https://omlc.org/spectra/hemoglobin/summary.html (decadic M^-1 cm^-1, 5 nm grid).
# fmt: off
_HBO = [
    368, 340.4, 319.6, 305.6, 294, 283.8, 277.6, 273.6, 276,
    280.6, 290, 300.4, 314, 328.6, 348, 368.2, 390, 413.2,
    446, 480.4, 518, 555.2, 586, 616.4, 650, 683.2, 710,
    735.4, 756, 779.2, 816, 840, 864, 883.6, 916, 950.6,
    974, 996.4, 1022, 1046.4, 1058, 1069.4, 1092, 1114.8, 1128,
    1140.2, 1154, 1167.6, 1178, 1188, 1198, 1207.6, 1214,
    1219.8, 1224, 1227, 1222, 1216.4, 1214, 1211.4, 1204,
]
_HBR = [
    3750.12, 3481.42, 3226.56, 3010.82, 2795.12, 2591.02, 2407.92, 2224.86, 2051.96,
    1923.3, 1794.28, 1661.12, 1540.48, 1432.84, 1325.88, 1224.06, 1102.2, 1101.98,
    1115.88, 1236.72, 1405.24, 1551.12, 1548.52, 1435.04, 1311.88, 1188.28, 1075.44,
    977.04, 890.8, 815.88, 761.72, 733.68, 717.08, 703.96, 693.76, 693.4,
    693.04, 692.7, 692.36, 691.86, 691.32, 690.76, 694.32, 698.98, 705.84,
    716.14, 726.44, 734.9, 743.6, 752.7, 761.84, 768.62, 774.56,
    778.22, 777.36, 774.5, 763.84, 730.22, 693.44, 650.8, 602.24,
]

# fmt: on


def beer_lambert(od, wavelengths, distances, dpf):
    """Convert T × pairs × wavelengths to HbO and HbR in micromolar."""
    if len(wavelengths) < 2 or min(wavelengths) < 650 or max(wavelengths) > 950:
        raise ValueError("MBLL requires distinct wavelengths between 650 and 950 nm")
    grid = np.arange(650, 951, 5)
    extinction = np.column_stack([np.interp(wavelengths, grid, c) for c in (_HBO, _HBR)])
    extinction *= np.log(10) / 1000  # natural-log OD, mM^-1 cm^-1
    return (od @ np.linalg.pinv(extinction).T) * (10000 / (dpf * distances[None, :, None]))


def _unit(tags, key, default, factors):
    value = np.asarray(tags[key]).item() if key in tags else default
    if isinstance(value, bytes):
        value = value.decode()
    if value not in factors:
        raise ValueError(f"Unsupported {key}: {value}")
    return factors[value]


def load_snirf(path, *, short_max_mm=15.0, dpf=6.0):
    """Read one regular CW block. Columns are sorted by source, detector, wavelength.

    channels describes intensity and OD columns; pairs describes HbO/HbR/HbT
    columns (micromolar). Source and detector IDs retain SNIRF's one-based indexing.
    """
    try:
        import h5py
    except ImportError as exc:
        raise ImportError("SNIRF input requires neuroresp[fnirs]") from exc

    if not np.isfinite([short_max_mm, dpf]).all() or min(short_max_mm, dpf) <= 0:
        raise ValueError("short_max_mm and dpf must be positive")
    with h5py.File(path) as file:
        groups = [k for k in file if re.fullmatch(r"nirs\d*", k)]
        if len(groups) != 1:
            raise ValueError("Expected one SNIRF recording")
        nirs = file[groups[0]]
        blocks = [k for k in nirs if re.fullmatch(r"data\d*", k)]
        if len(blocks) != 1:
            raise ValueError("Expected one continuous SNIRF data block")
        data, probe = nirs[blocks[0]], nirs["probe"]
        raw = np.asarray(data["dataTimeSeries"], dtype=float)
        if raw.ndim != 2 or len(raw) < 3 or not raw.shape[1]:
            raise ValueError("Expected a time-by-measurement intensity matrix")
        if "dataOffset" in data:
            raw += np.asarray(data["dataOffset"]).ravel()
        tags = nirs.get("metaDataTags", {})
        mm = _unit(tags, "LengthUnit", "mm", {"mm": 1, "cm": 10, "m": 1000})
        sec = _unit(tags, "TimeUnit", "s", {"s": 1, "ms": 0.001, "us": 1e-6})
        t = np.asarray(data["time"]).ravel() * sec
        if len(t) == 2:
            t = t[0] + np.arange(len(raw)) * t[1]
        dt = np.diff(t)
        if (
            len(t) != len(raw)
            or not np.isfinite(t).all()
            or min(dt) <= 0
            or not np.allclose(dt, np.median(dt), rtol=0.001)
        ):
            raise ValueError("Extraction requires a regular, increasing SNIRF clock")
        dim = "3D" if "sourcePos3D" in probe and "detectorPos3D" in probe else "2D"
        sources = np.asarray(probe["sourcePos" + dim])
        detectors = np.asarray(probe["detectorPos" + dim])
        wl = np.asarray(probe["wavelengths"]).ravel()
        fields = ["sourceIndex", "detectorIndex", "wavelengthIndex", "dataType"]
        if "measurementLists" in data:
            rows = zip(*(np.asarray(data["measurementLists"][k]).ravel() for k in fields), strict=True)
        else:
            rows = (
                [np.asarray(data[f"measurementList{i + 1}"][k]).item() for k in fields]
                for i in range(raw.shape[1])
            )
        info = []
        for s, d, w, kind in rows:
            if kind != 1 or not (1 <= s <= len(sources) and 1 <= d <= len(detectors) and 1 <= w <= len(wl)):
                raise ValueError("Expected CW intensity with valid probe indices")
            distance = float(np.linalg.norm(sources[s - 1] - detectors[d - 1]) * mm)
            if not np.isfinite(distance) or distance <= 0:
                raise ValueError("Source-detector distance must be positive")
            info.append((s, d, wl[w - 1], distance, distance <= short_max_mm))
    channels = pd.DataFrame(info, columns=["source", "detector", "wavelength_nm", "distance_mm", "is_short"])
    channels = channels.sort_values(["source", "detector", "wavelength_nm"])
    wavelengths = np.unique(channels.wavelength_nm)
    pairs = channels.drop_duplicates(["source", "detector"]).drop(columns="wavelength_nm")
    if (
        len(info) != raw.shape[1]
        or len(info) != len(pairs) * len(wavelengths)
        or channels.duplicated(["source", "detector", "wavelength_nm"]).any()
    ):
        raise ValueError("Expected the same distinct wavelengths at each optode pair")
    raw = raw[:, channels.index]
    od = optical_density(raw)
    hb = beer_lambert(od.reshape(len(raw), len(pairs), -1), wavelengths, pairs.distance_mm.to_numpy(), dpf)
    return {
        "intensity": raw,
        "optical_density": od,
        "channels": channels.reset_index(drop=True),
        "pairs": pairs.reset_index(drop=True),
        "time_s": t,
        "fs_hz": float(1 / np.median(dt)),
        "start_time_s": float(t[0]),
        "hbo": hb[..., 0],
        "hbr": hb[..., 1],
        "hbt": hb.sum(axis=2),
    }
