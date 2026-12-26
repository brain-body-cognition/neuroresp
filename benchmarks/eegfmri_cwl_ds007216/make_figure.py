"""Generate the OpenNeuro ds007216 CWL vs. MB3 fMRI benchmark figure."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BENCH_DIR = Path(__file__).resolve().parent
OUT_FIG = BENCH_DIR.parents[1] / "docs" / "figures" / "readme_cwl_ds007216.png"

TEAL = "#006d77"
ORANGE = "#b45309"
SLATE = "#334155"
MUTED = "#94a3b8"
LIGHT = "#cbd5e1"
BLUE = "#2563eb"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 200,
    }
)


def main() -> None:
    df = pd.read_csv(BENCH_DIR / "summary.csv")
    wf = pd.read_csv(BENCH_DIR / "waveform.csv")

    t_win = wf["time_s"].to_numpy()
    fmri_z = wf["fmri_z"].to_numpy()
    cwl_int = wf["cwl2_int_z"].to_numpy()
    cwl_raw = wf["cwl2_raw_z"].to_numpy()
    r_int = float(np.corrcoef(cwl_int, fmri_z)[0, 1])
    r_raw = float(np.corrcoef(cwl_raw, fmri_z)[0, 1])

    fig = plt.figure(figsize=(14.4, 4.75), facecolor="white")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.55, 0.92, 1.15], wspace=0.30)

    # Panel A: 60 s real-data overlay (sub-014 ses-001 GradCPT)
    ax_a = fig.add_subplot(gs[0])
    ax_a.axhline(0, color=LIGHT, lw=0.8, zorder=0)
    ax_a.plot(
        t_win,
        cwl_raw,
        color=MUTED,
        lw=1.1,
        ls="--",
        alpha=0.85,
        label=f"Raw CWL2 (dΦ/dt, r = {r_raw:+.2f})",
        zorder=1,
    )
    ax_a.plot(
        t_win,
        fmri_z,
        color=TEAL,
        lw=2.1,
        label="MB3 fMRI shot PE (13.5 Hz)",
        zorder=2,
    )
    ax_a.plot(
        t_win,
        cwl_int,
        color=ORANGE,
        lw=1.8,
        label=f"Integrated ∫CWL2 dt (r = {r_int:.2f})",
        zorder=3,
    )
    ax_a.set_xlim(0, 60)
    ax_a.set_ylim(-2.9, 3.6)
    ax_a.set_xlabel("Best 60-second window (s), sub-014 ses-001 GradCPT", fontsize=9.8)
    ax_a.set_ylabel("z-score (sign-aligned)", fontsize=9.8)
    ax_a.set_title(
        "A   Faraday integration recovers fMRI phase",
        loc="left",
        fontweight="bold",
        fontsize=11.4,
        color="#0f172a",
        pad=14,
    )
    ax_a.legend(loc="upper left", frameon=False, ncol=1, fontsize=8.3, borderaxespad=0.3)

    # Panel B: Polar phase-offset plot (raw CWL2 ~90 deg vs integrated ~0/180 deg)
    ax_b = fig.add_subplot(gs[1], projection="polar")
    raw_rad = np.deg2rad(df["cwl2_raw_fmri_phase_deg"].to_numpy())
    int_rad = np.deg2rad(df["cwl2_int_fmri_phase_deg"].to_numpy())
    raw_plv = df["cwl2_raw_fmri_plv"].to_numpy()
    int_plv = df["cwl2_int_fmri_plv"].to_numpy()

    ax_b.scatter(raw_rad, raw_plv, color=MUTED, s=22, alpha=0.80, edgecolors="white", linewidths=0.4,
                 label="Raw CWL2", zorder=2)
    ax_b.scatter(int_rad, int_plv, color=ORANGE, s=24, alpha=0.85, edgecolors="white", linewidths=0.4,
                 label="∫CWL2 dt", zorder=3)
    # Circular guidelines for 0/180 deg (displacement) and ±90 deg (quadrature)
    for ang in (0, np.pi):
        ax_b.plot([ang, ang], [0, 1.0], color=TEAL, lw=1.0, ls=":", zorder=1)
    for ang in (np.pi / 2, -np.pi / 2):
        ax_b.plot([ang, ang], [0, 1.0], color=MUTED, lw=1.0, ls="--", zorder=1)
    ax_b.set_theta_zero_location("E")
    ax_b.set_theta_direction(1)
    ax_b.set_thetagrids([0, 90, 180, 270], labels=["0°", "+90°", "±180°", "−90°"], fontsize=8.5, color=SLATE)
    ax_b.set_ylim(0, 1.03)
    ax_b.set_yticks([0.4, 0.7, 1.0])
    ax_b.set_yticklabels(["0.4", "0.7", "1.0"], fontsize=7.5, color=SLATE)
    ax_b.set_rlabel_position(135)
    ax_b.grid(color=LIGHT, lw=0.6)
    ax_b.spines["polar"].set_color(LIGHT)
    ax_b.set_title(
        "B   Phase offset vs. fMRI (n = 59)",
        loc="left",
        fontweight="bold",
        fontsize=11.4,
        color="#0f172a",
        pad=16,
    )
    ax_b.legend(loc="lower center", bbox_to_anchor=(0.5, -0.22), frameon=False, ncol=2, fontsize=8.3)

    # Panel C: Cross-sensor PLV across all 59 runs (E11 vs XA30)
    ax_c = fig.add_subplot(gs[2])
    methods = [
        ("cwl3_int_fmri", "CWL3\n(∫dt)"),
        ("cwl2_int_fmri", "CWL2\n(∫dt)"),
        ("ecg_rsa_fmri", "ECG\nRSA"),
        ("ecg_edr_fmri", "ECG\nEDR"),
    ]
    rng = np.random.default_rng(2026)
    e11 = df["scanner_sw"].to_numpy() == "E11"
    xa30 = ~e11

    for i, (pfx, _label) in enumerate(methods):
        vals = df[f"{pfx}_plv"].to_numpy()
        null_p95 = float(np.nanmedian(df[f"{pfx}_plv_null_p95"]))
        jit = rng.uniform(-0.18, 0.18, size=len(vals))
        ax_c.scatter(i + jit[e11], vals[e11], color=TEAL, s=22, alpha=0.65, edgecolors="white",
                     linewidths=0.35, label="E11 (n = 53)" if i == 0 else None, zorder=2)
        ax_c.scatter(i + jit[xa30], vals[xa30], color=ORANGE, marker="D", s=26, alpha=0.90,
                     edgecolors="white", linewidths=0.45, label="XA30 (n = 6)" if i == 0 else None, zorder=3)
        med = float(np.nanmedian(vals))
        ax_c.plot([i - 0.28, i + 0.28], [med, med], color="#0f172a", lw=2.3, zorder=4)
        ax_c.plot([i - 0.26, i + 0.26], [null_p95, null_p95], color=MUTED, lw=1.2, ls="--",
                  label="Null p95" if i == 0 else None, zorder=1)
        ax_c.text(i, 1.015, f"{med:.2f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=SLATE)

    ax_c.set_xticks(range(len(methods)))
    ax_c.set_xticklabels([m[1] for m in methods], fontsize=9.2)
    ax_c.set_xlim(-0.5, len(methods) - 0.5)
    ax_c.set_ylim(0.0, 1.09)
    ax_c.set_ylabel("Phase-locking value (PLV) vs. MB3 fMRI", fontsize=9.8)
    ax_c.set_title(
        "C   Cross-sensor PLV across 59 runs",
        loc="left",
        fontweight="bold",
        fontsize=11.4,
        color="#0f172a",
        pad=14,
    )
    ax_c.legend(loc="center right", bbox_to_anchor=(1.0, 0.49), frameon=True, facecolor="white",
                edgecolor="none", fontsize=8.0)

    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.subplots_adjust(left=0.048, right=0.985, top=0.84, bottom=0.19)
    fig.savefig(OUT_FIG, dpi=200)
    plt.close(fig)
    print(f"Saved {OUT_FIG}")


if __name__ == "__main__":
    main()
