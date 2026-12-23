"""Continuous-wave and time-domain moments SNIRF optical and aux-pulse loaders."""

import re

import numpy as np
import pandas as pd

_SNIRF_PULSE_NAMES = {
    "cardiac",
    "nirs-physio_counts",
    "photoplethysmograph",
    "pleth",
    "ppg",
    "pulse",
}
_TOF_UNIT_RE = re.compile(r"(?:p|n|u|µ|m)?s(?:\^?[2-9])?$", re.IGNORECASE)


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


def _text(value):
    arr = np.asarray(value)
    item = arr.item() if arr.ndim == 0 or arr.size == 1 else value
    return item.decode() if isinstance(item, bytes) else str(item)


def _unit(tags, key, default, factors):
    value = _text(tags[key]) if key in tags else default
    if value not in factors:
        raise ValueError(f"Unsupported {key}: {value}")
    return factors[value]


def _regular_clock(time_node, n_samples, sec):
    t = np.asarray(time_node, dtype=float).ravel() * sec
    if len(t) == 2 and n_samples != 2:
        t = t[0] + np.arange(n_samples) * t[1]
    dt = np.diff(t)
    if (
        len(t) != n_samples
        or n_samples < 3
        or not np.isfinite(t).all()
        or min(dt) <= 0
        or not np.allclose(dt, np.median(dt), rtol=0.001)
    ):
        raise ValueError("Extraction requires a regular, increasing SNIRF clock")
    return t, float(1 / np.median(dt))


def _read_aux_pulse(nirs, sec, *, column=None, strict=True):
    aux_keys = sorted(
        (k for k in nirs if re.fullmatch(r"aux\d+", k)),
        key=lambda k: int(k.removeprefix("aux")),
    )
    entries = []
    for key in aux_keys:
        group = nirs[key]
        name = _text(group["name"]).strip() if "name" in group else key
        entries.append((key, name, group))
    if column is None:
        matches = [e for e in entries if e[1].lower() in _SNIRF_PULSE_NAMES]
        if len(matches) != 1:
            if strict:
                raise ValueError("Select one SNIRF aux pulse channel with --column")
            return None
        key, name, group = matches[0]
    else:
        target = str(column).strip()
        exact = [e for e in entries if target in (e[0], e[1])]
        ci = [e for e in entries if target.lower() in (e[0].lower(), e[1].lower())]
        matches = exact or ci
        if len(matches) != 1:
            if strict:
                raise ValueError(f"Unknown or ambiguous SNIRF aux channel: {column}")
            return None
        key, name, group = matches[0]
    if "dataTimeSeries" not in group or "time" not in group:
        if strict:
            raise ValueError(f"SNIRF {key} is missing dataTimeSeries or time")
        return None
    raw = np.asarray(group["dataTimeSeries"], dtype=float)
    if raw.ndim == 2 and raw.shape[1] == 1:
        raw = raw[:, 0]
    if raw.ndim != 1 or len(raw) < 3:
        if strict:
            raise ValueError(f"Expected a 1D SNIRF aux pulse series in {key}")
        return None
    if "dataOffset" in group:
        raw = raw + float(np.asarray(group["dataOffset"]).ravel()[0])
    try:
        t, fs = _regular_clock(group["time"], len(raw), sec)
    except ValueError:
        if strict:
            raise
        return None
    return {
        "aux_group": key,
        "name": name,
        "signal": raw,
        "time_s": t,
        "fs_hz": fs,
        "start_time_s": float(t[0]),
    }


def load_snirf_pulse(path, *, column=None):
    """Read one regular 1D pulse waveform from a SNIRF aux group."""
    try:
        import h5py
    except ImportError as exc:
        raise ImportError("SNIRF input requires neuroresp[fnirs]") from exc

    with h5py.File(path) as file:
        groups = [k for k in file if re.fullmatch(r"nirs\d*", k)]
        if len(groups) != 1:
            raise ValueError("Expected one SNIRF recording")
        nirs = file[groups[0]]
        tags = nirs.get("metaDataTags", {})
        sec = _unit(tags, "TimeUnit", "s", {"s": 1, "ms": 0.001, "us": 1e-6})
        pulse = _read_aux_pulse(nirs, sec, column=column, strict=True)
    return (
        pulse["signal"],
        pulse["fs_hz"],
        pulse["start_time_s"],
        {"SelectedColumn": pulse["name"], "AuxGroup": pulse["aux_group"]},
    )


def load_snirf(path, *, short_max_mm=15.0, dpf=6.0):
    """Read one regular CW (dataType 1) or TD-moments (dataType 301) SNIRF block.

    For TD-moments exports (such as Kernel Flow2 SNIRF Moments), retains the
    0th-moment integrated photon-count (sum) channels by excluding time-of-flight
    units (ps, ps^2, ...) or selecting the lowest moment index when unitless.
    Columns are sorted by source, detector, wavelength. channels describes
    intensity and OD columns; pairs describes HbO/HbR/HbT columns (micromolar).
    Source and detector IDs retain SNIRF's one-based indexing.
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
        t, fs_hz = _regular_clock(data["time"], len(raw), sec)
        dim = "3D" if "sourcePos3D" in probe and "detectorPos3D" in probe else "2D"
        sources = np.asarray(probe["sourcePos" + dim])
        detectors = np.asarray(probe["detectorPos" + dim])
        wl = np.asarray(probe["wavelengths"]).ravel()
        fields = ("sourceIndex", "detectorIndex", "wavelengthIndex", "dataType")
        if "measurementLists" in data:
            mls = data["measurementLists"]
            cols = [np.asarray(mls[k]).ravel() for k in fields]
            dti = (
                [int(v) for v in np.asarray(mls["dataTypeIndex"]).ravel()]
                if "dataTypeIndex" in mls
                else [None] * raw.shape[1]
            )
            units = (
                [_text(u) for u in np.asarray(mls["dataUnit"]).ravel()]
                if "dataUnit" in mls
                else [""] * raw.shape[1]
            )
            rows = list(zip(*cols, dti, units, strict=True))
        else:
            rows = []
            for i in range(raw.shape[1]):
                ml = data[f"measurementList{i + 1}"]
                vals = [int(np.asarray(ml[k]).item()) for k in fields]
                idx_val = int(np.asarray(ml["dataTypeIndex"]).item()) if "dataTypeIndex" in ml else None
                unit_val = _text(ml["dataUnit"]) if "dataUnit" in ml else ""
                rows.append((*vals, idx_val, unit_val))
        kinds = {int(r[3]) for r in rows}
        if kinds == {1}:
            data_type = "cw"
            selected = [(col, int(s), int(d), int(w)) for col, (s, d, w, *_) in enumerate(rows)]
        elif kinds == {301}:
            data_type = "td_moments"
            candidates = [
                (col, int(s), int(d), int(w), idx_val)
                for col, (s, d, w, _, idx_val, unit) in enumerate(rows)
                if not _TOF_UNIT_RE.fullmatch(unit.strip())
            ]
            if not candidates:
                raise ValueError("TD-moments SNIRF requires a 0th-moment intensity or counts channel")
            keys = [(s, d, w) for _, s, d, w, _ in candidates]
            if len(set(keys)) < len(keys):
                if any(idx_val is None for *_, idx_val in candidates):
                    raise ValueError("Ambiguous TD-moments SNIRF channels without dataUnit or dataTypeIndex")
                min_idx = {}
                for _, s, d, w, idx_val in candidates:
                    key = (s, d, w)
                    min_idx[key] = idx_val if key not in min_idx else min(min_idx[key], idx_val)
                candidates = [c for c in candidates if c[4] == min_idx[(c[1], c[2], c[3])]]
            selected = [(col, s, d, w) for col, s, d, w, _ in candidates]
        else:
            raise ValueError("Expected CW intensity (dataType 1) or TD moments (dataType 301)")
        info = []
        keep_cols = []
        for col, s, d, w in selected:
            if not (1 <= s <= len(sources) and 1 <= d <= len(detectors) and 1 <= w <= len(wl)):
                raise ValueError("Expected valid SNIRF probe and wavelength indices")
            distance = float(np.linalg.norm(sources[s - 1] - detectors[d - 1]) * mm)
            if not np.isfinite(distance) or distance <= 0:
                raise ValueError("Source-detector distance must be positive")
            keep_cols.append(col)
            info.append((s, d, wl[w - 1], distance, distance <= short_max_mm))
        raw = raw[:, keep_cols]
        aux_pulse = _read_aux_pulse(nirs, sec, column=None, strict=False)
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
        "fs_hz": fs_hz,
        "start_time_s": float(t[0]),
        "hbo": hb[..., 0],
        "hbr": hb[..., 1],
        "hbt": hb.sum(axis=2),
        "data_type": data_type,
        "aux_pulse": aux_pulse,
    }
