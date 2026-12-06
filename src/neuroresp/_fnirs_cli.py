"""File interfaces for optical respiration and haemoglobin cleanup."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import welch

from .io import check_output_collisions, load_resp_csv, respiration_table


def _qc(resp, summary, path):
    from .report import _add_bpm_axis, _card, _page, _save, orange, slate, teal

    fig, (trace, spectrum, rv, card) = _page(
        "Optical respiratory tracking",
        ["Recovered breaths", "Waveform spectrum", "Six-second respiratory variation", "Run quality"],
    )
    t = resp.time_s
    trace.plot(t, resp.respiration_z, color=teal, lw=1)
    trace.scatter(t[resp.troughs_idx], resp.respiration_z[resp.troughs_idx], color=orange, s=12)
    trace.set(xlim=(t[0], min(t[-1], t[0] + 60)), xlabel="Time (s)", ylabel="Respiration (z)")
    f, power = welch(
        resp.respiration_z, resp.sampling_rate_hz, nperseg=min(len(t), round(64 * resp.sampling_rate_hz))
    )
    spectrum.plot(f, power, color=slate)
    spectrum.axvline(summary["f_resp_hz"], color=orange)
    spectrum.set(xlim=(0, 0.65), xlabel="Frequency (Hz)", ylabel="Power density")
    _add_bpm_axis(spectrum)
    rv.plot(t, resp.rv_amp, color=teal)
    rv.set(xlabel="Time (s)", ylabel="Respiratory variation (a.u.)")
    _card(
        card,
        [
            ("Native sampling (Hz)", summary["fs_hz"], ".2f"),
            ("SCI-passing optode pairs", summary["n_good_channels"], "d"),
            ("Timing source", "Head PPG" if summary["head_ppg_used"] else "Direct optical", ""),
            ("Polarity", summary["polarity_known"], ""),
            ("Low sampling rate", summary["low_sampling_rate_warning"], ""),
        ],
    )
    _save(fig, path)


def cli_run(argv=None):
    from .fnirs import denoise_fnirs, load_snirf, respiration_from_fnirs

    parser = argparse.ArgumentParser(
        prog="neuroresp fnirs",
        description="Recover breathing and clean fast respiratory variance in SNIRF optical recordings.",
    )
    commands = parser.add_subparsers(dest="action", required=True)
    extract = commands.add_parser("extract", help="Recover breathing from raw SNIRF optical intensities")
    denoise = commands.add_parser("denoise", help="Run SSR-PCA plus orthogonalised optical respiratory cleanup")
    for sub in (extract, denoise):
        sub.add_argument("input", type=Path, help="Input SNIRF (.snirf) file")
        sub.add_argument("--out", type=Path, required=True, help="Output directory")
        sub.add_argument("--short-max-mm", type=float, default=15.0, help="Short-channel distance cutoff in mm (default 15)")
    extract.add_argument("--sci-min", type=float, default=0.70, help="Minimum cardiac Scalp Coupling Index (default 0.70)")
    extract.add_argument("--no-plot", action="store_true", help="Skip qc.png")
    denoise.add_argument("--resp", type=Path, required=True, help="Extraction directory or respiration.csv")
    denoise.add_argument("--n-short-pcs", type=int, default=6, help="Maximum joint short-channel PCs (default 6)")
    denoise.add_argument("--include-slow-rv", action="store_true", help="Also include slow RV-RRF regressors (opt-in for long runs)")
    args = parser.parse_args(argv)
    out = args.out
    data = load_snirf(args.input, short_max_mm=args.short_max_mm)
    ch = data["channels"]
    if args.action == "extract":
        stem = args.input.stem.removesuffix("_nirs") + "_desc-fnirs_physio"
        names = [
            "respiration.csv",
            "breaths.tsv",
            "summary.json",
            "metadata.json",
            stem + ".json",
            stem + ".tsv.gz",
        ]
        if not args.no_plot:
            names.append("qc.png")
        inputs = [args.input]
    else:
        tracker = args.resp / "respiration.csv" if args.resp.is_dir() else args.resp
        names = ["hbo_clean.tsv.gz", "hbr_clean.tsv.gz", "confounds.tsv", "summary.json"]
        inputs = [args.input, tracker, tracker.with_name("summary.json"), tracker.with_name("metadata.json")]
    check_output_collisions(inputs, [out / name for name in names])
    for name in names:
        if (out / name).exists():
            raise FileExistsError(f"Output already exists: {out / name}")
    if args.action == "extract":
        resp, breaths, summary = respiration_from_fnirs(
            data["intensity"],
            data["fs_hz"],
            wavelengths_nm=ch.wavelength_nm,
            distances_mm=ch.distance_mm,
            is_short=ch.is_short,
            start_time_s=data["start_time_s"],
            sci_min=args.sci_min,
        )
        table = respiration_table(resp)
        physio = table[["respiration", "phase_rad", "rv_amp", "rvt", "observed_mask"]].rename(
            columns={"respiration": "respiratory", "observed_mask": "observed"}
        )
        physio["observed"] = physio.observed.astype(int)
        metadata = {
            "source": "fnirs",
            "units": "a.u.",
            "sampling_rate_hz": resp.sampling_rate_hz,
            "start_time_s": data["start_time_s"],
            "qc": resp.qc,
            "sci_min": args.sci_min,
            "short_max_mm": args.short_max_mm,
            "polarity_known": summary["polarity_known"],
        }
        side = {
            "StartTime": data["start_time_s"],
            "SamplingFrequency": resp.sampling_rate_hz,
            "Columns": list(physio),
            "PolarityKnown": summary["polarity_known"],
            "respiratory": {"Units": "a.u."},
            "phase_rad": {"Units": "rad"},
            "rv_amp": {"Units": "a.u."},
            "rvt": {"Units": "a.u./s"},
        }
        out.mkdir(parents=True, exist_ok=True)
        table.to_csv(out / "respiration.csv", index=False)
        breaths.to_csv(out / "breaths.tsv", sep="\t", index=False, na_rep="n/a")
        physio.to_csv(out / (stem + ".tsv.gz"), sep="\t", header=False, index=False, na_rep="n/a")
        objects = {"metadata.json": metadata, stem + ".json": side, "summary.json": summary}
        if not args.no_plot:
            _qc(resp, summary, out / "qc.png")
    else:
        resp = load_resp_csv(tracker)
        if not np.isclose(resp.time_s[0], data["start_time_s"], rtol=0, atol=1e-6):
            raise ValueError("Tracker and optical run must share a start time")
        pairs = data["pairs"]
        finite = np.isfinite(data["hbo"]).all(axis=0) & np.isfinite(data["hbr"]).all(axis=0)
        short = pairs.is_short.to_numpy() & finite
        long = ~pairs.is_short.to_numpy() & finite
        result = denoise_fnirs(
            data["hbo"][:, long],
            data["hbr"][:, long],
            resp,
            data["fs_hz"],
            short_hbo=data["hbo"][:, short],
            short_hbr=data["hbr"][:, short],
            n_short_pcs=args.n_short_pcs,
            include_slow_rv=args.include_slow_rv,
        )
        labels = [f"S{p.source}_D{p.detector}" for p in pairs[long].itertuples()]
        out.mkdir(parents=True, exist_ok=True)
        for name in ("hbo_clean", "hbr_clean"):
            pd.DataFrame(result[name], columns=labels).to_csv(out / (name + ".tsv.gz"), sep="\t", index=False)
        result["confounds"].to_csv(out / "confounds.tsv", sep="\t", index=False)
        result["summary"].update(units="uM", excluded_nonfinite_pairs=int((~finite).sum()))
        objects = {"summary.json": result["summary"]}
    for name, obj in objects.items():
        (out / name).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    return 0
