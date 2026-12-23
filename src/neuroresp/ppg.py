"""Estimate breathing from beat amplitude and interbeat intervals in a pulse waveform."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal as sp

from . import __version__
from ._snirf import load_snirf_pulse
from .belt import _physio_metadata, load_bids_physio
from .breaths import segment_breaths, summarize_respiration
from .fnirs import _band, _orient, _pulse_floors, _pulse_modulation, _rate
from .io import check_output_collisions, respiration_table
from .meg import FS_FEAT, _modulation_quality
from .signal import _events_and_rvt, _runs
from .types import RespSeries

_PULSE_NAMES = {
    "cardiac",
    "nirs-physio_counts",
    "photoplethysmograph",
    "pleth",
    "ppg",
    "pulse",
}


def _recover_span(x, fs, band, orient):
    """Recover a continuous span on the existing 4 Hz beat-feature clock."""
    t = np.arange(len(x)) / fs
    grid = np.arange(int(t[-1] * FS_FEAT) + 1) / FS_FEAT
    card = _band(x - np.median(x), fs, 0.55, min(5.0, 0.45 * fs))
    scale = np.ptp(np.percentile(card, [10, 90]))
    if scale <= np.finfo(float).eps * np.max(np.abs(x)):
        return None
    card /= scale
    # Keep the sharper systolic lobe positive even on inverted optical exports.
    if -np.percentile(card, 5) > np.percentile(card, 95):
        card *= -1
    cues, hr = _pulse_modulation(card, t, grid)
    if not cues or 0.45 * hr <= band[0]:
        return None
    f, power = sp.welch(card, fs, nperseg=min(len(card), round(16 * fs)))
    cardiac_band = (f >= 0.65) & (f <= min(2.5, 0.45 * fs))
    fundamental = cardiac_band & (abs(f - hr) < 0.22)
    background = cardiac_band & ~fundamental
    if (
        not fundamental.any()
        or not background.any()
        or power[fundamental].max() < 4 * np.median(power[background])
    ):
        return None
    upper = min(band[1], 0.45 * hr)
    rate = _rate(cues, FS_FEAT, (band[0], upper))
    # Require modulation in physical units before normalising either cue.
    floors = _pulse_floors(card, fs, hr, cues, check_harmonic_fold=True)
    quality, ok = _modulation_quality(cues, rate, floors)
    if not ok:
        return None
    timed = {}
    for name, cue in cues.items():
        if quality[name]["supported"]:
            filtered = _band(
                cue, FS_FEAT, max(band[0] * 0.8, rate * 0.60), min(upper + 0.05, rate * 1.5)
            )
            timed[name] = filtered / filtered.std()
    confidence, polarity, polarity_source = 0.0, "false", "none"
    if "amplitude" in timed and "rsa" in timed:
        sign, margin = _orient(timed["amplitude"], timed["rsa"], FS_FEAT, rate)
        # Align the cues before averaging. Only the RSA orientation carries
        # a proposed physiological sign, and its independence requires RIAV.
        wave = (timed["amplitude"] + sign * timed["rsa"]) / 2
        if orient:
            wave *= sign
            confidence = float(np.clip(margin, 0, 1))
            polarity = "approximate" if confidence >= 0.20 else "ambiguous"
            polarity_source = "rsa"
    else:
        cue_name, wave = next(iter(timed.items()))
        if orient:
            if cue_name == "amplitude":
                # Negative intrathoracic pressure during spontaneous inspiration
                # lowers left-ventricular preload and pulse height (RIAV).
                wave = -wave
                q = quality["amplitude"]
                floor = max(q["sampling_floor"], q["noise_floor"])
                confidence = float(np.clip(1.0 - floor / max(q["rms"], np.finfo(float).eps), 0, 1))
                polarity = "approximate" if q["strong"] and confidence >= 0.20 else "ambiguous"
                polarity_source = "riav"
            elif cue_name == "rsa":
                polarity = "ambiguous"
                polarity_source = "rsa"
    return (
        grid,
        wave,
        {
            "f_resp_hz": rate,
            "heart_rate_bpm": 60 * hr,
            "cues": list(timed),
            "polarity_known": polarity,
            "polarity_confidence": confidence,
            "polarity_source": polarity_source,
        },
    )


def respiration_from_ppg(
    signal, fs_hz, *, start_time_s=0.0, band_hz=(0.10, 0.50), output_fs=4.0, orient_polarity=True
):
    """Recover a RespSeries, complete cycles and a run summary from one raw PPG.

    Pulse amplitude and midpoint negative RR contribute only when their
    respiratory modulation exceeds the physical and spectral noise floors.
    Missing samples and flat signal losses split the recording. A span needs
    at least 24 seconds and 20 identifiable beats. No usable span raises
    ValueError. With orient_polarity=True, positive peaks are approximately
    end-inspiratory via RSA when both cues pass, or via inverted pulse
    amplitude (-RIAV) when amplitude modulation passes without RSA.
    """
    x = np.asarray(signal, dtype=float)
    band = np.asarray(band_hz, dtype=float)
    if (
        x.ndim != 1
        or band.shape != (2,)
        or not np.isfinite([fs_hz, start_time_s, output_fs, *band]).all()
        or fs_hz < 5
        or not 0 < band[0] < band[1] <= 0.60
        or band[1] >= output_fs / 2
    ):
        raise ValueError(
            "Expected a 1D pulse sampled at >=5 Hz and a respiratory band "
            "within (0, 0.60] Hz below output Nyquist"
        )
    if len(x) < 24 * fs_hz:
        raise ValueError("PPG requires at least 24 seconds of pulse data")
    t = np.arange(int((len(x) - 1) / fs_hz * output_fs) + 1) / output_fs
    wave = np.full(len(t), np.nan)
    phase = np.full(len(t), np.nan)
    rv = np.full(len(t), np.nan)
    finite = np.isfinite(x)
    # Exclude sustained holds at an ADC rail rather than inferring RR through them.
    for a, b in _runs((x[1:] == x[:-1]) & finite[1:]):
        if b - a >= 2 * fs_hz:
            finite[a : b + 1] = False
    spans, weights = [], []
    for a, b in _runs(finite):
        if b - a < 24 * fs_hz:
            continue
        recovered = _recover_span(x[a:b], fs_hz, band, orient_polarity)
        if recovered is None:
            continue
        grid, values, info = recovered
        grid += a / fs_hz
        sl = slice(t.searchsorted(grid[0]), t.searchsorted(grid[-1], side="right"))
        wave[sl] = np.interp(t[sl], grid, values)
        phase[sl] = np.angle(sp.hilbert(wave[sl]))
        rv[sl] = (
            pd.Series(wave[sl])
            .rolling(max(2, round(6 * output_fs)), center=True, min_periods=2)
            .std(ddof=0)
        )
        spans.append(info)
        weights.append(sl.stop - sl.start)
    if not spans:
        raise ValueError("No usable pulse train with measurable respiratory modulation")
    observed = np.isfinite(wave)
    known = {s["polarity_known"] for s in spans}
    polarity = next(iter(known)) if len(known) == 1 else "ambiguous"
    sources = {s["polarity_source"] for s in spans}
    polarity_source = next(iter(sources)) if len(sources) == 1 else "mixed"
    qc = {
        "fs_hz": float(fs_hz),
        "pulse_quality_ok": True,
        "coverage_frac": float(observed.mean()),
        "band_hz": band.tolist(),
        "f_resp_hz": float(np.average([s["f_resp_hz"] for s in spans], weights=weights)),
        "heart_rate_bpm": float(np.average([s["heart_rate_bpm"] for s in spans], weights=weights)),
        "polarity_confidence": min(s["polarity_confidence"] for s in spans),
        "polarity_known": polarity,
        "polarity_source": polarity_source,
        "cues": sorted({name for s in spans for name in s["cues"]}),
    }
    t += start_time_s
    zero = np.zeros(len(t), bool)
    peaks, troughs, rvt = _events_and_rvt(wave, t, output_fs, zero, zero, observed)
    resp = RespSeries(
        t,
        output_fs,
        wave.copy(),
        wave,
        (wave - np.nanmean(wave)) / np.nanstd(wave),
        phase,
        zero,
        zero.copy(),
        peaks,
        troughs,
        rv,
        rvt,
        qc,
    )
    breaths = segment_breaths(
        wave,
        t,
        output_fs,
        source="ppg",
        polarity_known=polarity,
        observed=observed,
        turning_points=(peaks, troughs),
    )
    summary = summarize_respiration(
        breaths, time_s=t, fs=output_fs, observed_mask=observed, polarity_known=polarity
    )
    summary.update(qc, units="a.u.", neuroresp_version=__version__)
    return resp, breaths, summary


def _read_pulse(path, column, fs):
    path = Path(path)
    if path.suffix.lower() == ".snirf":
        if fs is not None:
            raise ValueError("Omit --fs for SNIRF inputs; sampling rate is read from the aux clock")
        return load_snirf_pulse(path, column=column)
    meta = _physio_metadata(path, None)
    if column is None:
        names = meta.get("Columns")
        if names is None:
            sep = "," if path.name.removesuffix(".gz").endswith(".csv") else "\t"
            first = pd.read_csv(path, sep=sep, nrows=1, header=None).iloc[0]
            names = first.astype(str).tolist()
        matches = [name for name in names if str(name).strip().lower() in _PULSE_NAMES]
        if len(matches) == 1:
            column = matches[0]
        elif len(names) == 1:
            column = "0"
        else:
            raise ValueError("Select one pulse waveform with --column")
    return load_bids_physio(path, column=column, fs=fs)


def _plot(resp, summary, path):
    from .report import (
        _add_bpm_axis,
        _card,
        _page,
        _save,
        _zoom_window,
        orange,
        slate,
        teal,
    )

    fig, (trace, spectrum, variation, card) = _page(
        "Pulse-derived breathing",
        ["Breath timing", "Respiratory spectrum", "Six-second respiratory variation", "Pulse quality"],
    )
    t, z = resp.time_s, resp.respiration_z
    trace.plot(t, z, color=teal, lw=1)
    trace.scatter(t[resp.troughs_idx], z[resp.troughs_idx], s=12, color=orange)
    lo, hi, _ = _zoom_window(t, np.isfinite(z))
    trace.set(xlim=(lo, hi), xlabel="Time (s)", ylabel="Respiration (z)")
    for a, b in _runs(np.isfinite(z)):
        f, p = sp.welch(
            z[a:b], resp.sampling_rate_hz, nperseg=min(b - a, round(64 * resp.sampling_rate_hz))
        )
        spectrum.plot(f, p, color=slate, lw=1)
    spectrum.axvline(summary["f_resp_hz"], color=orange)
    spectrum.set(xlim=(0, 0.65), xlabel="Frequency (Hz)", ylabel="Power density")
    _add_bpm_axis(spectrum)
    variation.plot(t, resp.rv_amp, color=teal, lw=1)
    variation.set(xlabel="Time (s)", ylabel="Variation (a.u.)")
    _card(
        card,
        [
            ("Heart rate (bpm)", summary["heart_rate_bpm"], ".1f"),
            ("Respiratory rate (breaths/min)", summary["f_resp_hz"] * 60, ".1f"),
            ("Cues", ", ".join(summary["cues"]), ""),
            ("Coverage", summary["coverage_frac"], ".1%"),
            ("Polarity", summary["polarity_known"], ""),
        ],
    )
    _save(fig, path)


def cli_run(argv=None):
    parser = argparse.ArgumentParser(prog="neuroresp ppg", description=__doc__)
    parser.add_argument("input", type=Path, help="CSV, TSV, BIDS physio or SNIRF (.snirf) pulse recording")
    parser.add_argument("--out", required=True, type=Path, help="Output directory")
    parser.add_argument("--column", help="Pulse column or SNIRF aux channel name/group")
    parser.add_argument("--fs", type=float, help="Sampling rate in Hz for a delimited recording")
    parser.add_argument("--no-plot", action="store_true", help="Skip qc.png")
    args = parser.parse_args(argv)
    base = (
        args.input.name.removesuffix(".gz")
        .rsplit(".", 1)[0]
        .removesuffix("_physio")
        .removesuffix("_nirs")
    )
    stem = "_".join(e for e in base.split("_") if not e.startswith("desc-")) + "_desc-ppg_physio"
    names = [
        "respiration.csv",
        "breaths.tsv",
        "metadata.json",
        "summary.json",
        stem + ".tsv.gz",
        stem + ".json",
    ]
    if not args.no_plot:
        names.append("qc.png")
    paths = [args.out / name for name in names]
    sidecar = args.input.with_name(args.input.name.removesuffix(".gz").rsplit(".", 1)[0] + ".json")
    check_output_collisions([args.input, sidecar], paths)
    for path in paths:
        if path.exists():
            raise FileExistsError(f"Output already exists: {path}")
    pulse, fs, start, input_meta = _read_pulse(args.input, args.column, args.fs)
    resp, breaths, summary = respiration_from_ppg(pulse, fs, start_time_s=start)
    table = respiration_table(resp)
    physio = table[["respiration", "phase_rad", "rv_amp", "rvt", "observed_mask"]].rename(
        columns={"respiration": "respiratory", "observed_mask": "observed"}
    )
    physio["observed"] = physio.observed.astype(int)
    metadata = {
        "source": "ppg",
        "selected_column": input_meta["SelectedColumn"],
        "start_time_s": start,
        "sampling_rate_hz": resp.sampling_rate_hz,
        "units": "a.u.",
        "qc": resp.qc,
        "polarity_known": summary["polarity_known"],
        "neuroresp_version": __version__,
    }
    side = {
        "StartTime": start,
        "SamplingFrequency": resp.sampling_rate_hz,
        "Columns": list(physio),
        "PolarityKnown": summary["polarity_known"],
        "respiratory": {"Units": "a.u."},
        "phase_rad": {"Units": "rad"},
        "rv_amp": {"Units": "a.u."},
        "rvt": {"Units": "a.u./s"},
    }
    args.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(paths[0], index=False)
    breaths.to_csv(paths[1], sep="\t", index=False, na_rep="n/a")
    physio.to_csv(args.out / (stem + ".tsv.gz"), sep="\t", header=False, index=False, na_rep="n/a")
    for name, data in [("summary.json", summary), ("metadata.json", metadata), (stem + ".json", side)]:
        (args.out / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    if not args.no_plot:
        _plot(resp, summary, args.out / "qc.png")
    return 0
