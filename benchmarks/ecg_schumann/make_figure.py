#!/usr/bin/env python3
"""Generate README ECG validation figure from Schumann benchmark outputs."""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import neurokit2 as nk
import neuroresp.meg as nm
import numpy as np
import pandas as pd
from scipy import signal

DATA_ROOT = Path(os.path.expanduser(os.environ.get(
    "BRAIN_BODY_COGNITION_DATA_ROOT", "~/projects/brain-body-cognition-data"
)))
SCH_RAW = DATA_ROOT / "schumann" / "raw"
BENCH_DIR = Path(__file__).resolve().parent
OUT_FIG = BENCH_DIR.parents[1] / "docs" / "figures" / "readme_ecg_schumann.png"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 200,
})


def main() -> None:
    sum_df = pd.read_csv(BENCH_DIR / "summary.csv")
    rt_df = pd.read_csv(BENCH_DIR / "retest.csv")

    # Representative 60 s overlay from an older adult (age 68, S04 session 2)
    arr = np.loadtxt(SCH_RAW / "04_2.txt")
    ecg, belt = arr[:, 1].astype(float), arr[:, 2].astype(float)
    b_sos = signal.butter(2, [0.08, 0.60], btype="bandpass", fs=1000.0, output="sos")
    belt_4 = signal.resample_poly(signal.sosfiltfilt(b_sos, belt - belt.mean()), 1, 250)
    nr = nm.respiration_from_ecg(ecg, fs=1000.0)

    ecg_cl = nk.ecg_clean(ecg, sampling_rate=1000)
    _, info = nk.ecg_peaks(ecg_cl, sampling_rate=1000)
    rate_100 = nk.signal_rate(info["ECG_R_Peaks"], sampling_rate=1000, desired_length=len(ecg))[::10]
    nk_edr = nk.ecg_rsp(rate_100, sampling_rate=100, method="sarkar2015")[::25]

    t0_s = 60
    i0, i1 = t0_s * 4, (t0_s + 60) * 4
    t_win = np.arange(i1 - i0) / 4.0
    z = lambda x: (x - np.mean(x)) / (np.std(x) + 1e-12)
    w_belt = z(belt_4[i0:i1])
    w_nr = z(nr["wave"][i0:i1])
    w_nk = z(nk_edr[i0:i1])

    r_nr = float(np.corrcoef(w_nr, w_belt)[0, 1])
    r_nk = float(np.corrcoef(w_nk, w_belt)[0, 1])

    fig = plt.figure(figsize=(13.5, 4.7), facecolor="white")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.55, 1.0], wspace=0.22)

    # Panel A: 60 s overlay
    ax = fig.add_subplot(gs[0])
    ax.axhline(0, color="#cbd5e1", lw=0.8, zorder=0)
    ax.plot(t_win, w_nk, color="#94a3b8", ls="--", lw=1.4, label=f"NeuroKit2 RSA (sarkar2015, r = {r_nk:.2f})", zorder=1)
    ax.plot(t_win, w_belt, color="#006d77", lw=2.1, label="Physical chest belt", zorder=2)
    ax.plot(t_win, w_nr, color="#b45309", lw=1.9, label=f"neuroresp ECG (QRS + RSA, r = {r_nr:.2f})", zorder=3)
    ax.set_xlim(0, 60)
    ax.set_ylim(-2.7, 4.3)
    ax.set_xlabel("Representative 60-second window (s), older adult (age 68)", fontsize=10.5)
    ax.set_ylabel("z-score", fontsize=10.5)
    ax.set_title("A   ECG vs. chest belt", loc="left", fontweight="bold", fontsize=12.2, color="#0f172a", pad=12)
    ax.text(1.0, 1.04, "12.2 bpm  ·  N = 51  ·  1-wk retest = belt", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=9.5, fontweight="bold", color="#334155")
    ax.legend(loc="upper left", frameon=False, ncol=1, fontsize=9.0)

    # Panel B: Lin's CCC across Young, Older, and 1-Week Retest
    ax2 = fig.add_subplot(gs[1])
    methods = [
        ("nr_fusion_bpm", "neuroresp\n(QRS + RSA)"),
        ("nk_sarkar2015_peaks_bpm", "NeuroKit2\nsarkar2015"),
        ("nk_vangent2019_peaks_bpm", "NeuroKit2\nvangent2019"),
        ("nk_charlton2016_peaks_bpm", "NeuroKit2\ncharlton2016"),
    ]
    x = np.arange(len(methods))
    w = 0.25
    young = sum_df[sum_df["age_group"] == "Young (19-39)"].set_index("estimator")
    older = sum_df[sum_df["age_group"] == "Older (50-73)"].set_index("estimator")
    ret = rt_df.set_index("estimator")

    vals_y = [float(young.loc[k, "ccc"]) for k, _ in methods]
    vals_o = [float(older.loc[k, "ccc"]) for k, _ in methods]
    vals_r = [float(ret.loc[k, "ccc"]) for k, _ in methods]
    belt_rt = float(ret.loc["belt_rate_bpm", "ccc"])

    b1 = ax2.bar(x - w, vals_y, w, color="#475569", label="Young (19–39)")
    b2 = ax2.bar(x, vals_o, w, color="#b45309", label="Older (50–73)")
    b3 = ax2.bar(x + w, vals_r, w, color="#006d77", label="1-wk retest (N = 47)")

    ax2.axhline(belt_rt, color="#006d77", ls=":", lw=1.3, alpha=0.85)
    ax2.text(len(methods) - 0.52, belt_rt + 0.02, f"Belt retest ({belt_rt:.2f})", ha="right", va="bottom",
             fontsize=8.2, color="#006d77", fontweight="bold")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.018, f"{h:.2f}",
                     ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#334155")

    ax2.set_xticks(x, [lbl for _, lbl in methods], fontsize=9.2)
    ax2.set_ylim(0, 1.18)
    ax2.set_ylabel("Lin's concordance (CCC)", fontsize=10.5)
    ax2.set_title("B   Autonomic Aging rate accuracy & retest", loc="left", fontweight="bold", fontsize=12.5, color="#0f172a", pad=12)
    ax2.legend(loc="upper right", frameon=False, fontsize=8.6)

    fig.subplots_adjust(left=0.055, right=0.985, top=0.86, bottom=0.14)
    fig.savefig(OUT_FIG, dpi=200)
    plt.close(fig)
    print(f"Saved {OUT_FIG}")


if __name__ == "__main__":
    main()

