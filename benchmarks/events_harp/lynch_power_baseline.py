"""Respiratory priors from Lynch et al. (2020), doi:10.1038/s41467-020-18974-9.

The published final burst_gain and both tot*auc indices incorporate BOLD. Our
belt-only burst trace stops at sliding template covariance, before that gain.
"""

import posixpath
import re
from fractions import Fraction
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy import signal
from scipy.io import loadmat
from scipy.ndimage import uniform_filter1d
from scipy.stats import norm

TR = 0.72
SHEETS = {"onsets_deep": "deep_breath", "onsets_bursts": "burst", "onsets_motion": "motion"}


def load_table_s1_onsets(path):
    """Read the three named sheets, resolving shared strings and workbook relationships."""
    rows = []
    with ZipFile(path) as z:
        strings = []
        if "xl/sharedStrings.xml" in z.namelist():
            strings = ["".join(s.itertext()) for s in ET.fromstring(z.read("xl/sharedStrings.xml"))]
        sheets = ET.fromstring(z.read("xl/workbook.xml")).findall(".//{*}sheet")
        rel = {r.get("Id"): r.get("Target") for r in ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))}
        if not SHEETS.keys() <= {s.get("name") for s in sheets}:
            raise ValueError("Expected the three Table S1 onset sheets")
        for sheet in sheets:
            event = SHEETS.get(sheet.get("name"))
            if event is None:
                continue
            rid = next(v for k, v in sheet.attrib.items() if k.endswith("}id"))
            member = posixpath.normpath(posixpath.join("xl", rel[rid])).lstrip("/")
            header = None
            for row in ET.fromstring(z.read(member)).findall(".//{*}sheetData/{*}row"):
                values = {}
                for cell in row.findall("{*}c"):
                    value = cell.findtext("{*}v")
                    if cell.get("t") == "inlineStr":
                        value = "".join(cell.find("{*}is").itertext())
                    if value is not None:
                        col = re.sub(r"\d+", "", cell.get("r"))
                        values[col] = strings[int(value)] if cell.get("t") == "s" else value
                if not values:
                    continue
                if header is None:
                    header = {v.strip(): k for k, v in values.items()}
                    continue
                subject, run, tr = (values[header[key]] for key in ("HCPID", "Run", "TR"))
                run, tr = int(run), int(tr)
                if not subject or not 1 <= run <= 4 or tr < 0:
                    raise ValueError("Invalid Table S1 event")
                rows.append((subject, run, tr, tr * TR, event))
    return pd.DataFrame(rows, columns=["subject_id", "run_index", "tr", "onset_s", "event_class"])


def load_fig4_rater_scores(zip_or_mat_path):
    """JDP/CJL binary calls and their mean (0, 0.5, 1). AUC columns repeat subject totals."""
    path = Path(zip_or_mat_path)
    if path.suffix.lower() == ".zip":
        with ZipFile(path) as z, z.open("Figure4/fig4simple.mat") as member:
            data = loadmat(member, simplify_cells=True)
    else:
        data = loadmat(path, simplify_cells=True)
    data = data.get("tot", data)
    n, runs = np.atleast_2d(data["bmat1"]).shape
    ids = np.atleast_1d(data["hcpsubjectid"])
    # Methods: subjects 1–399 independently scored, 400–440 used for training.
    if runs != 4 or (len(ids) != n and (len(ids), n) != (440, 399)) or len(set(ids)) != len(ids):
        raise ValueError("Unexpected Figure 4 subject or run dimensions")
    frame = pd.DataFrame(
        {"subject_id": np.repeat(ids[:n].astype(str), 4), "run_index": np.tile(np.arange(1, 5), n)}
    )
    for label, prefix in [("burst", "b"), ("deep", "d")]:
        for rater in (1, 2):
            values = np.atleast_2d(data[f"{prefix}mat{rater}"])
            if values.shape != (n, 4) or not np.isin(values, [0, 1]).all():
                raise ValueError("Unexpected binary rating matrix")
            frame[f"{label}_rater{rater}"] = values.ravel()
        frame[f"{label}_consensus"] = frame[[f"{label}_rater1", f"{label}_rater2"]].mean(axis=1)
        frame[f"lynch_{label}_auc"] = np.repeat(np.asarray(data[f"tot{label}auc"]).reshape(n), 4)
    male = np.asarray(data["males"]).reshape(n).astype(bool)
    female = np.asarray(data["females"]).reshape(n).astype(bool)
    frame["sex"] = np.repeat(np.select([male & ~female, female & ~male], ["M", "F"], default="unknown"), 4)
    return frame


def prepare_hcp_resp_trace(resp, fs):
    """One-second moving median/MAD despiking, quadratic Savitzky–Golay smoothing, sample z score."""
    x = np.asarray(resp, dtype=float)
    if x.ndim == 2 and x.shape[1] >= 2:
        x = x[:, 1]
    if x.ndim != 1 or not np.isfinite(fs) or fs <= 0.2 or len(x) < max(5, 2 * fs):
        raise ValueError("Expected a respiratory trace at a known sampling rate")
    if not np.isfinite(x).all():
        raise ValueError("The Lynch baseline needs a continuous finite belt trace")
    width = max(3, round(fs))
    # Chunk windows so memory usage is independent of scan length.
    padded = np.pad(x, (width // 2, (width - 1) // 2), constant_values=np.nan)
    windows = np.lib.stride_tricks.sliding_window_view(padded, width)
    good = np.empty(len(x), bool)
    for start in range(0, len(x), 2048):
        block = windows[start : start + 2048]
        middle = np.nanmedian(block, axis=1)
        mad = np.nanmedian(abs(block - middle[:, None]), axis=1)
        sl = slice(start, start + len(block))
        good[sl] = abs(x[sl] - middle) <= 3 * 1.482602 * mad
    idx = np.arange(len(x))
    if not good.any():
        raise ValueError("No valid belt samples after despiking")
    x = np.interp(idx, idx[good], x[good])
    x = signal.savgol_filter(x, width, 2)
    return (x - x.mean()) / max(x.std(ddof=1), np.finfo(float).eps)


def respiratory_baseline(resp, fs, template_path=None):
    """Return 0.72-s traces. Frame times follow MATLAB's one-based frame loop.

    Burst covariance uses the published 400-Hz templates or a labelled
    analytic decaying envelope aligned at the same putative onset.
    """
    x = prepare_hcp_resp_trace(resp, fs)
    samples = np.arange(len(x))
    edges = np.rint(np.arange(int(len(x) / fs / TR) + 1) * TR * fs).astype(int)
    if len(edges) < 3 or np.any(np.diff(edges) < 1):
        raise ValueError("Insufficient samples per frame")
    times = np.arange(len(edges) - 1) * TR
    width = max(3, round(5 * fs))
    kernel = signal.windows.gaussian(width, std=(width - 1) / 5)
    smooth = signal.fftconvolve(x, kernel, mode="same") / signal.fftconvolve(
        np.ones_like(x), kernel, mode="same"
    )
    peaks, properties = signal.find_peaks(smooth, distance=max(1, round(2 * fs)), prominence=(None, None))
    # Fourth MATLAB findpeaks output is prominence, despite the authors' variable name.
    env = 2 * np.sqrt(np.maximum(0, uniform_filter1d(x**2, max(1, round(6 * fs)), mode="nearest")))
    deep = np.zeros_like(times)
    if len(peaks) >= 3:
        duration = np.diff(peaks) / fs
        peaks = peaks[:-1]
        height = properties["prominences"][:-1]
        raw = duration - np.median(duration)
        boost = env[peaks] - np.median(env[peaks])
        mask = (boost > 0.5) & (raw > 1.3)
        raw[mask] = duration[mask] + 0.25 * boost[mask]
        raw[height < np.median(height) + 0.1 + 0.15 * duration.std(ddof=1)] = 0
        interp = np.interp(samples, peaks, np.maximum(0, (raw - 1.5) * height), left=np.nan, right=np.nan)
        sums = np.diff(np.r_[0, np.nancumsum(interp)][edges])
        counts = np.diff(np.r_[0, np.cumsum(np.isfinite(interp))][edges])
        deep = np.sqrt(np.divide(sums, counts, out=np.zeros_like(times), where=counts > 0))

    sos = signal.butter(2, [0.02, 0.10], fs=fs, btype="bandpass", output="sos")
    filtered = signal.sosfiltfilt(sos, env, padlen=min(15, len(env) - 1))
    damp = 0.8 * signal.convolve(deep, norm.pdf(np.arange(-6, 7), scale=5), mode="same")
    # The MATLAB loop updates the maximum in place, including wraparound.
    for shift in range(-8, 9):
        damp = np.maximum(damp, np.roll(damp, shift))
    damp = np.maximum(0, 1 - damp)
    ratio = Fraction(float(fs * TR)).limit_denominator(10_000)
    up = signal.resample_poly(damp, ratio.numerator, ratio.denominator, padtype="line")
    last = min(len(x), len(up), round(times[-1] * fs) + 1)
    filtered[:last] *= up[:last]
    filtered[last:] = 0
    anchor = round(30 / TR) * TR
    if template_path is not None:
        templates = np.atleast_2d(loadmat(template_path)["resp_template_burst_env"])
        mean_template = templates.mean(axis=0)  # filtering and covariance are linear
        template_time = np.arange(len(mean_template)) / 400
    else:
        template_time = np.arange(0, 91, 1 / 400)
        elapsed = np.maximum(0, template_time - anchor)
        mean_template = (1 - np.exp(-elapsed / 1.5)) * np.exp(-elapsed / 11)
    # Filter on the native template clock before interpolation to the belt clock.
    filtered_template = signal.sosfiltfilt(
        signal.butter(2, [0.02, 0.10], fs=400, btype="bandpass", output="sos"), mean_template
    )
    lo = (round(30 / TR) - 25) * TR - 1 / 400
    window = np.interp(lo + np.arange(round(50.4 * fs) + 1) / fs, template_time, filtered_template)
    burst = np.zeros_like(times)
    if len(filtered) >= len(window):
        cov = signal.correlate(filtered, window - window.mean(), mode="valid", method="fft") / (
            len(window) - 1
        )
        starts = np.floor((times + TR - 18) * fs).astype(int) - 1
        valid = (starts >= 0) & (starts < len(cov)) & (times + TR + 32.4 < len(x) / fs)
        burst[valid] = cov[starts[valid]]
    return {
        "time_s": times,
        "deep_breath_prob": deep,
        "burst_prob": burst,
        "template": "published" if template_path is not None else "analytic",
    }
