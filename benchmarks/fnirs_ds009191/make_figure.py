"""Generate README TD-fNIRS rate comparison figure from OpenNeuro ds009191 outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

BENCH_DIR = Path(__file__).resolve().parent
OUT_FIG = BENCH_DIR.parents[1] / "docs" / "figures" / "readme_fnirs_ds009191.png"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 200,
    }
)


def main() -> None:
    df = pd.read_csv(BENCH_DIR / "summary.csv")
    wf = pd.read_csv(BENCH_DIR / "waveform.csv")

    t_win = wf["time_s"].to_numpy()
    w_ppg = wf["ppg_z"].to_numpy()
    w_fnirs = wf["fnirs_z"].to_numpy()
    r_win = float(wf["fnirs_z"].corr(wf["ppg_z"]))

    passed = df[df["ppg_passed"]].copy()
    conc = passed[passed["abs_rate_diff_bpm"] <= 2.5]
    divergent = passed[passed["abs_rate_diff_bpm"] > 2.5]

    fig = plt.figure(figsize=(13.5, 4.7), facecolor="white")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.52, 1.0], wspace=0.23)

    # Panel A: 60 s real-data signed overlay in a 79-year-old adult
    ax = fig.add_subplot(gs[0])
    ax.axhline(0, color="#cbd5e1", lw=0.8, zorder=0)
    ax.plot(
        t_win,
        w_ppg,
        color="#006d77",
        lw=2.1,
        label="Pulse channel (9.52 Hz)",
        zorder=2,
    )
    ax.plot(
        t_win,
        w_fnirs,
        color="#b45309",
        lw=1.9,
        label=f"TD-fNIRS (4.76 Hz), window r = {r_win:.2f}",
        zorder=3,
    )
    ax.set_xlim(0, 60)
    ax.set_ylim(-2.6, 3.8)
    ax.set_xlabel("Highest-correlating 60-second window (s), age 79", fontsize=10.5)
    ax.set_ylabel("z-score (signed)", fontsize=10.5)
    ax.set_title(
        "A   TD-fNIRS vs. aux PPG",
        loc="left",
        fontweight="bold",
        fontsize=12.2,
        color="#0f172a",
        pad=12,
    )
    ax.text(
        1.0,
        1.035,
        "Full recording r = 0.88",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=9.2,
        fontweight="bold",
        color="#334155",
    )
    ax.legend(loc="upper left", frameon=False, ncol=1, fontsize=9.0)

    # Panel B: Paired rate estimates
    ax2 = fig.add_subplot(gs[1])
    lims = [6.5, 33.2]
    ax2.plot(lims, lims, "--", color="#94a3b8", lw=1.2, zorder=1, label="Equal rates")
    sc = ax2.scatter(
        conc["ppg_rate_bpm"],
        conc["fnirs_rate_bpm"],
        c=conc["age"],
        cmap="viridis",
        vmin=20,
        vmax=80,
        s=58,
        edgecolors="white",
        linewidths=0.7,
        zorder=3,
        label=f"Within 2.5 breaths/min (n = {len(conc)})",
    )
    ax2.scatter(
        divergent["ppg_rate_bpm"],
        divergent["fnirs_rate_bpm"],
        facecolors="none",
        edgecolors="#b45309",
        s=68,
        linewidths=1.7,
        zorder=4,
        label=f"Over 2.5 breaths/min (n = {len(divergent)})",
    )
    cb = fig.colorbar(sc, ax=ax2, pad=0.025, fraction=0.046)
    cb.set_label("Age (yr)", fontsize=9.2)
    cb.ax.tick_params(labelsize=8.5)
    ax2.set_xlim(lims)
    ax2.set_ylim(lims)
    ax2.set_xlabel("Companion aux PPG rate (breaths/min)", fontsize=10.5)
    ax2.set_ylabel("TD-fNIRS rate (breaths/min)", fontsize=10.5)
    ax2.set_title(
        "B   Breathing rates in 25 paired recordings",
        loc="left",
        fontweight="bold",
        fontsize=12.2,
        color="#0f172a",
        pad=12,
    )
    ax2.text(
        0.04,
        0.96,
        f"48 adults aged 20–80 yr\nMedian absolute difference = {passed['abs_rate_diff_bpm'].median():.2f} bpm",
        transform=ax2.transAxes,
        ha="left",
        va="top",
        fontsize=8.7,
        fontweight="bold",
        color="#334155",
    )
    ax2.legend(loc="lower right", frameon=False, fontsize=8.3)

    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.subplots_adjust(left=0.055, right=0.955, top=0.86, bottom=0.14)
    fig.savefig(OUT_FIG, dpi=200)
    plt.close(fig)
    print(f"Saved {OUT_FIG}")


if __name__ == "__main__":
    main()
