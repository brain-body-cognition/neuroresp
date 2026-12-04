"""CLI entry point for neuroresp simulate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .api import simulate_respiration
from .presets import MECHANICS_PRESETS


def _interval(value):
    try:
        start, duration = value.split(":")
        return float(start), float(duration)
    except ValueError:
        raise argparse.ArgumentTypeError("expected START:DURATION in seconds") from None


def _sigh_times(value):
    try:
        return tuple(float(token) for token in value.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError("expected comma-separated sigh times in seconds") from None


def cli_run(argv=None):
    parser = argparse.ArgumentParser(
        prog="neuroresp simulate",
        description="Coupled, one-dimensional synthetic respiratory recordings.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--out", type=Path, required=True, help="Directory for the simulated recordings")
    parser.add_argument("--model", choices=("analytic", "mechanics"), default=None,
                        help="Waveform engine: analytic lobes (default) or nonlinear RC + Konno-Mead mechanics")
    parser.add_argument("--preset", choices=tuple(MECHANICS_PRESETS), default=None,
                        help="Named physiology, lung-mechanics, or sleep preset (implies --model mechanics)")
    parser.add_argument("--resistance", dest="resistance_cmh2o_s_l", type=float, default=None,
                        help="Inspiratory linear airway resistance R1 in cmH2O*s/L (mechanics model)")
    parser.add_argument("--rohrer-k2", type=float, default=None,
                        help="Quadratic Rohrer resistance R2 in cmH2O*s^2/L^2 (mechanics model)")
    parser.add_argument("--compliance", dest="compliance_l_cmh2o", type=float, default=None,
                        help="Respiratory system compliance C in L/cmH2O (mechanics model)")
    parser.add_argument("--exp-resistance-ratio", type=float, default=None,
                        help="Expiratory-to-inspiratory resistance ratio R_exp/R_insp (mechanics model)")
    parser.add_argument("--volume-resistance-slope", type=float, default=None,
                        help="Inverse-volume resistance gain near FRC for bronchoconstriction (mechanics model)")
    parser.add_argument("--insp-drive-exp", type=float, default=None,
                        help="Inspiratory drive shape exponent controlling tPTIF/Ti and plateau flatness (mechanics model)")
    parser.add_argument("--braking-tau-s", type=float, default=None,
                        help="Post-inspiratory muscle relaxation time constant in s (mechanics model)")
    parser.add_argument("--ventilation-heterogeneity", type=float, default=None,
                        help="Two-unit parallel lung heterogeneity in [0, 1) for shark-fin capnography (mechanics model)")
    parser.add_argument("--capno-delay-s", type=float, default=2.0,
                        help="Sidestream capnography tubing transport delay in s (0 for mainstream)")
    parser.add_argument("--dead-space-l", type=float, default=0.15,
                        help="Anatomical dead space volume in litres for capnogram washout")
    parser.add_argument("--etco2-mmhg", type=float, default=38.0,
                        help="Baseline end-tidal CO2 plateau level in mmHg")
    parser.add_argument("--oral-leak-frac", type=float, default=0.0,
                        help="Fraction of airflow routed through the mouth [0, 1], attenuating nasal cannula pressure")
    parser.add_argument("--thermistor-tau-s", type=float, default=0.70,
                        help="Sleep-lab nasal/oral thermistor thermal lag in seconds")
    parser.add_argument("--peak-pmus", dest="peak_pmus_cmh2o", type=float, default=None,
                        help="Fixed baseline peak P_mus in cmH2O; overrides vt_l calibration (mechanics model)")
    parser.add_argument("--rc-fraction", type=float, default=None,
                        help="Ribcage share of total chest-wall volume (mechanics model)")
    parser.add_argument("--rc-ab-lag-s", type=float, default=None,
                        help="Ribcage lead relative to abdomen in seconds (mechanics model)")
    parser.add_argument("--ar1-phi", type=float, default=None,
                        help="Breath-to-breath timing AR(1) persistence in [0, 1) (mechanics model)")
    parser.add_argument("--ar1-phi-depth", type=float, default=None,
                        help="Breath-to-breath depth AR(1) persistence in [0, 1) (defaults to preset or --ar1-phi)")
    parser.add_argument("--drift-amp-frac", type=float, default=None,
                        help="Minute-scale slow ventilation drift fraction (mechanics model)")
    parser.add_argument("--post-sigh-pause-s", type=float, default=None,
                        help="Extra post-sigh expiratory pause in seconds (mechanics model)")
    parser.add_argument("--post-sigh-scale", type=float, default=None,
                        help="Drive scale applied to the recovery breath after a sigh (mechanics model)")
    parser.add_argument("--periodic-cycle-s", type=float, default=None,
                        help="Cheyne-Stokes waxing-waning cycle period in seconds (mechanics model)")
    parser.add_argument("--periodic-apnoea-frac", type=float, default=None,
                        help="Central apnoea fraction of each periodic cycle (mechanics model)")
    parser.add_argument("--obstructive", dest="obstructive_intervals_s", type=_interval, action="append",
                        metavar="START:DURATION", help="Obstructive apnoea window in seconds (repeatable, mechanics model)")
    parser.add_argument("--swallow-times", dest="swallow_times_s", type=_sigh_times, default=(),
                        help="Comma-separated swallow times in seconds causing ~0.6 s glottic pauses (mechanics model)")
    parser.add_argument("--duration-s", type=float, default=180., help="Recording length in seconds")
    parser.add_argument("--fs", type=float, default=100., help="Airway and belt sampling frequency in Hz")
    parser.add_argument("--rate-bpm", type=float, default=None, help="Mean breathing rate in breaths/min (default 14 or preset)")
    parser.add_argument("--rate-sd-bpm", type=float, default=None, help="Between-breath rate SD (default 1 or preset)")
    parser.add_argument("--duty-cycle", type=float, default=.40, help="Active inspiratory fraction")
    parser.add_argument("--inh-pause-s", type=float, default=.15, help="End-inspiratory pause in seconds")
    parser.add_argument("--exp-pause-s", type=float, default=.40, help="End-expiratory pause in seconds")
    parser.add_argument("--vt-l", type=float, default=None, help="Mean tidal volume in litres (default 0.50 or preset)")
    parser.add_argument("--vt-cv", type=float, default=None, help="Tidal volume coefficient of variation (default 0.08 or preset)")
    parser.add_argument("--sigh-times", dest="sigh_times_s", type=_sigh_times, default=(),
                        help="Comma-separated times selecting breaths to deepen")
    parser.add_argument("--sigh-scale", type=float, default=2.2, help="Sigh depth multiplier")
    parser.add_argument("--hold", dest="hold_intervals_s", type=_interval, action="append",
                        metavar="START:DURATION", help="Hold window in seconds (repeatable)")
    parser.add_argument("--hold-phase", choices=("trough", "peak"), default="trough")
    parser.add_argument("--ac-highpass-hz", type=float, default=.05, help="AC belt high-pass cutoff")
    parser.add_argument("--belt-clip-quantile", type=float, help="Clip the AC belt at this quantile")
    parser.add_argument("--loose", dest="loose_intervals_s", type=_interval, action="append",
                        metavar="START:DURATION", help="Freeze the AC belt in this window (repeatable)")
    parser.add_argument("--motion", dest="motion_intervals_s", type=_interval, action="append",
                        metavar="START:DURATION", help="Head fidget/movement window hitting MRI, MEG, PPG, and impedance (repeatable)")
    parser.add_argument("--mri-tr-s", type=float, default=1.5, help="Volume repetition time in seconds")
    parser.add_argument("--mri-shots-per-tr", type=int, default=8, help="Shot samples per volume")
    parser.add_argument("--mri-pe-scale", dest="mri_pe_scale_mm_per_l", type=float, default=1.2,
                        help="Phase-encoding displacement in mm per litre")
    parser.add_argument("--mri-polarity", type=int, choices=(-1, 1), default=1)
    parser.add_argument("--ecg-fs", type=float, default=500., help="ECG sampling frequency in Hz")
    parser.add_argument("--heart-rate-bpm", type=float, default=68., help="Baseline heart rate in beats/min")
    parser.add_argument("--ectopic-rate-per-min", type=float, default=0.0,
                        help="Premature beat rate per minute of eligible rhythm (default 0)")
    parser.add_argument("--rsa-amp-bpm", type=float, default=None, help="Breath-linked heart rate amplitude (default 3 mechanics, 6 analytic)")
    parser.add_argument("--mayer-amp-bpm", type=float, default=None,
                        help="Broadband ~0.1 Hz Mayer-wave HR amplitude in bpm (default 0 analytic, 2.5 mechanics)")
    parser.add_argument("--qrs-mod-depth", type=float, default=.20, help="Fractional QRS gain modulation")
    parser.add_argument("--ppg-pwa-scale", type=float, default=None,
                        help="Multiplier on respiratory PPG pulse-wave amplitude modulation (default 1.0 or preset)")
    parser.add_argument("--noise-level", type=float, default=.01, help="Relative sensor noise")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--no-plot", action="store_true", help="Skip overview.png")
    parser.set_defaults(hold_intervals_s=[], loose_intervals_s=[], obstructive_intervals_s=[], motion_intervals_s=[])
    params = vars(parser.parse_args(argv))
    out = params.pop("out")
    plot = not params.pop("no_plot")
    sim = simulate_respiration(**params)
    out.mkdir(parents=True, exist_ok=True)
    sim["truth"].to_csv(out / "truth.tsv", sep="\t", index=False)
    for filename, clock, column, values in (
        ("flow", "time_s", "flow_l_s", "flow_l_s"),
        ("nasal_pressure", "time_s", "nasal_pressure", "nasal_pressure"),
        ("mri_subtr", "mri_subtr_time_s", "pe_mm", "mri_subtr_pe_mm"),
        ("mri_vol", "mri_vol_time_s", "pe_mm", "mri_vol_pe_mm"),
    ):
        pd.DataFrame({"time_s": sim[clock], column: sim[values]}).to_csv(out / f"{filename}.csv", index=False)
    for desc, signal, units in (("rip", "rip_volume", "L"), ("acbelt", "ac_belt", "arbitrary units")):
        stem = f"sub-sim_task-rest_desc-{desc}_physio"
        pd.Series(sim[signal]).to_csv(out / (stem + ".tsv.gz"), index=False, header=False)
        meta = {"Columns": ["respiratory"], "StartTime": 0., "SamplingFrequency": sim["fs"],
                "respiratory": {"Units": units}}
        if desc == "acbelt" and sim["belt_upper_rail"] is not None:
            meta["UpperRail"] = sim["belt_upper_rail"]
        (out / (stem + ".json")).write_text(json.dumps(meta, indent=2) + "\n")
    if sim["params"]["model"] == "mechanics":
        dual_stem = "sub-sim_task-rest_desc-ripdual_physio"
        pd.DataFrame({
            "chest": sim["rip_chest_volume"],
            "abdomen": sim["rip_abdomen_volume"],
        }).to_csv(out / (dual_stem + ".tsv.gz"), sep="\t", index=False, header=False)
        dual_meta = {
            "Columns": ["chest", "abdomen"],
            "StartTime": 0.0,
            "SamplingFrequency": sim["fs"],
            "chest": {"Units": "L"},
            "abdomen": {"Units": "L"},
        }
        (out / (dual_stem + ".json")).write_text(json.dumps(dual_meta, indent=2) + "\n")
        pd.DataFrame({
            "time_s": sim["time_s"],
            "pmus_cmh2o": sim["pmus_cmh2o"],
            "alveolar_pressure_cmh2o": sim["alveolar_pressure_cmh2o"],
            "rip_chest_l": sim["rip_chest_volume"],
            "rip_abdomen_l": sim["rip_abdomen_volume"],
        }).to_csv(out / "mechanics.csv", index=False)
        pd.DataFrame({"time_s": sim["time_s"], "ppg": sim["ppg"]}).to_csv(out / "ppg.csv", index=False)
        pd.DataFrame({
            "time_s": sim["time_s"],
            "capnogram_mmhg": sim["capnogram_mmhg"],
            "thermistor": sim["thermistor"],
            "thoracic_impedance": sim["thoracic_impedance"],
            "meg_chpi_ap_mm": sim["meg_chpi_ap_mm"],
            "meg_chpi_pitch_deg": sim["meg_chpi_pitch_deg"],
        }).to_csv(out / "sensors_extra.csv", index=False)
        pd.DataFrame({
            "time_s": sim["mri_vol_time_s"],
            "bold_rv_rrf": sim["bold_rv_rrf"],
        }).to_csv(out / "bold_rrf.csv", index=False)
    np.savez_compressed(out / "ecg.npz", ecg=sim["ecg"], fs_ecg=sim["ecg_fs"])
    (out / "metadata.json").write_text(json.dumps(sim["params"], indent=2) + "\n")
    if plot:
        from ..report import save_simulation_figure
        save_simulation_figure(sim, out / "overview.png")
    print(out)
    return 0
