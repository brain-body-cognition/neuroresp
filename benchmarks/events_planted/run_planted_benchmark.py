"""Planted respiratory events on Phrenic waveforms. Run with --out DIR.

Airflow is paired with two effort straps and oximetry, dual RIP uses summed
chest-wall displacement, AC conditions have no confirmatory channel. Synthetic
truth and the scoring tolerance are defined here independently of the detector.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from phrenic import simulate_respiration, simulate_sensors_from_flow

from neuroresp import detect_events

FAMILIES = (
    "sigh",
    "tapering_burst",
    "pause_or_hold",
    "apnoea_hypopnoea",
    "periodic_breathing",
    "swallow_or_motion",
)
CONDITIONS = ("airflow", "dual_rip", "clean_ac", "clipped_ac", "loose_ac")


def planted_run(seed):
    fs = 25
    s = simulate_respiration(
        duration_s=710,
        fs=fs,
        rate_bpm=15,
        rate_sd_bpm=0.45,
        vt_cv=0.045,
        noise_level=0,
        seed=seed,
        ecg_fs=50,
    )
    cycles = s["truth"]
    t = s["time_s"]
    # Plant both a depth-only sigh and a long, deep sigh. Stretch one
    # cycle on the clock and conserve its inspired volume under resampling.
    left, right = cycles.loc[32, ["start_s", "end_s"]]
    stretch = 1.65

    def warped(clock):
        return clock + (stretch - 1) * np.clip(clock - left, 0, right - left)

    native = np.interp(t, warped(t), t)
    q = np.interp(native, t, s["flow_l_s"])
    q[(native >= left) & (native < right)] /= stretch
    cycles = cycles.assign(start_s=warped(cycles.start_s), end_s=warped(cycles.end_s))
    truths, controls = [], []

    def span(index, count):
        return cycles.start_s.iloc[index], cycles.end_s.iloc[index + count - 1]

    def mark(kind, subtype, bounds):
        truths.append((kind, subtype, *bounds))

    def scale_cycle(index, gain):
        lo, hi = span(index, 1)
        q[(t >= lo) & (t < hi)] *= gain

    for index in (10, 32):
        scale_cycle(index, 2.35)
        mark("sigh", "isolated_sigh", span(index, 1))
    for index in (18, 41):
        for k, gain in enumerate((2.05, 1.77, 1.52, 1.30, 1.12)):
            scale_cycle(index + k, gain)
        mark("tapering_burst", "descending_envelope", span(index, 5))

    holds = []
    for index, label in ((52, "hold"), (65, "central"), (77, "obstructive")):
        start = cycles.start_s.iloc[index]
        stop = start + 15
        # Use a fixed 15 s zero-flow interval; chest effort is planted independently below.
        q[(t >= start) & (t < stop)] = 0
        recovery = (t >= stop) & (t < stop + 0.40)
        q[recovery] *= np.sin(0.5 * np.pi * (t[recovery] - stop) / 0.40) ** 2
        holds.append((start, stop, label))
        mark("pause_or_hold", label, (start, stop))
        mark("apnoea_hypopnoea", label if label != "hold" else "central", (start, stop))
    for i in range(87, 91):
        scale_cycle(i, 0.45)
    mark("apnoea_hypopnoea", "hypopnoea", span(87, 4))

    start = cycles.start_s.iloc[96]
    stop = start + 150
    window = (t >= start) & (t < stop)
    # Three complete 50 s ventilation cycles with preserved breathing.
    q[window] *= 1 - 0.78 * (1 - np.cos(2 * np.pi * (t[window] - start) / 50)) / 2
    mark("periodic_breathing", "crescendo_decrescendo", (start, stop))
    sw = cycles.start_s.iloc[140] + 0.50
    q[(t >= sw) & (t < sw + 0.44)] = 0
    mark("swallow_or_motion", "swallow", (sw, sw + 0.44))

    start, stop = span(148, 22)
    window = (t >= start) & (t < stop)
    q[window] *= 1 + 0.24 * np.sin(2 * np.pi * 0.03 * (t[window] - start))
    controls.append(("symmetric_0.03_Hz", start, stop))
    render = simulate_sensors_from_flow(
        q, fs, baseline_correct=False, noise_level=0.002, ecg_fs=50, seed=seed
    )
    chest = render["rip_chest_volume"].copy()
    abdomen = render["rip_abdomen_volume"].copy()
    sat = np.full(len(t), 97.0)
    for start, stop, label in holds:
        take = (t >= start) & (t < stop)
        displacement = (
            0.11 * np.sin(2 * np.pi * 0.25 * (t[take] - start)) if label == "obstructive" else 0.0
        )
        chest[take] = chest[t.searchsorted(start)] + displacement
        abdomen[take] = abdomen[t.searchsorted(start)] - displacement
        if label != "hold":
            sat -= 4 * np.exp(-0.5 * ((t - stop - 8) / 4) ** 2)
    sat -= 4 * np.exp(-0.5 * ((t - span(87, 4)[1] - 8) / 4) ** 2)
    ac = render["ac_belt"]
    rail = np.quantile(ac, 0.94)
    loose = (t >= 24) & (t < 36)
    loose_ac = ac.copy()
    loose_ac[loose] = ac[t.searchsorted(24) - 1]
    common = {"fs": fs}
    cases = {
        "airflow": (q, {"sensor": "airflow", "rip_chest": chest, "rip_abdomen": abdomen, "spo2": sat}),
        "dual_rip": (
            chest + abdomen,
            {
                "sensor": "rip",
                "rip_chest": chest,
                "rip_abdomen": abdomen,
                "loose_mask": np.zeros(len(t), bool),
            },
        ),
        "clean_ac": (ac, {"sensor": "ac_belt"}),
        "clipped_ac": (np.minimum(ac, rail), {"sensor": "ac_belt"}),
        "loose_ac": (loose_ac, {"sensor": "ac_belt", "loose_mask": loose}),
    }
    runs = []
    for name, (x, kwargs) in cases.items():
        x = x.copy()
        neg = list(controls)
        if name == "loose_ac":
            neg.append(("loose_freeze", 24, 36))
        if name == "clipped_ac":
            # Select an ordinary pre-event cycle with an actual ADC plateau.
            for cycle in range(1, 9):
                left, right = span(cycle, 1)
                if (ac[(t >= left) & (t < right)] >= rail).any():
                    neg.append(("upper_rail", left, right))
                    break
            else:
                raise ValueError("No rail exposure in the intended negative control")
        if name.endswith("_ac"):
            # First-order transducer response after a displacement step.
            for lo, hz in ((108, 0.05), (236, 0.12)):
                region = (t >= lo) & (t < lo + 14)
                elapsed = t[region] - lo
                edge = np.minimum(np.clip(elapsed, 0, 1), np.clip(14 - elapsed, 0, 1))
                weight = np.sin(0.5 * np.pi * edge) ** 2
                x[region] = (1 - weight) * x[region] + weight * 0.35 * np.exp(-2 * np.pi * hz * elapsed)
                neg.append((f"AC_decay_{hz}_Hz", lo, lo + 14))
        lo = cycles.start_s.iloc[145]
        region = (t >= lo) & (t < lo + 1)
        x[region] += 2 * np.sin(2 * np.pi * 4 * (t[region] - lo))
        neg.append(("motion", lo, lo + 1))
        truth = truths + [("swallow_or_motion", "motion", lo, lo + 1)]
        runs.append((name, detect_events(x, **common, **kwargs), truth, neg))
    return runs


def measure(records, truth):
    """One-to-one, largest interval-overlap matches, minimum IoU .20.

    Match the exact transient subtype. Apnoea family matching evaluates candidate
    localisation; effort subtype agreement is reported separately.
    """
    pairs = []
    for i, r in enumerate(records):
        for j, (kind, sub, a, b) in enumerate(truth):
            if r.event_type != kind or (kind == "swallow_or_motion" and r.subtype != sub):
                continue
            overlap = min(b, r.end_s) - max(a, r.onset_s)
            iou = overlap / (max(b, r.end_s) - min(a, r.onset_s))
            if iou >= 0.2:
                pairs.append((iou, i, j))
    hits, found, errors, subtypes = set(), set(), [], []
    for _, i, j in sorted(pairs, reverse=True):
        if i not in found and j not in hits:
            found.add(i)
            hits.add(j)
            errors.append(abs(records[i].onset_s - truth[j][2]))
            subtypes.append((truth[j][1], records[i].subtype))
    return len(hits), len(records) - len(found), len(truth) - len(hits), errors, subtypes


def metrics(count):
    tp, fp, fn, err = count
    return {
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
        "onset_mae_s": err / tp if tp else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path.cwd())
    parser.add_argument("--seeds", type=int, nargs="+", default=[47, 83, 101])
    args = parser.parse_args()
    totals = defaultdict(lambda: np.zeros(4))
    controls = defaultdict(lambda: [0, 0])
    subtypes = defaultdict(int)
    for seed in args.seeds:
        for name, result, truth, neg in planted_run(seed):
            records = list(result.events.itertuples())
            for kind in FAMILIES:
                counts = measure(
                    [r for r in records if r.event_type == kind], [e for e in truth if e[0] == kind]
                )
                tp, fp, fn, err, matches = counts
                for group in (name, "pooled"):
                    totals[group, kind] += [tp, fp, fn, sum(err)]
                if kind == "apnoea_hypopnoea":
                    for expected, actual in matches:
                        subtypes[name, expected, actual] += 1
            for control, a, b in neg:
                # Motion itself is the correct label for the motion challenge.
                false = any(r.subtype != "motion" and r.onset_s < b and r.end_s > a for r in records)
                for group in (name, "pooled"):
                    counts = controls[group, control]
                    counts[0] += int(false)
                    counts[1] += 1

    scores = {group: {k: metrics(totals[group, k]) for k in FAMILIES} for group in (*CONDITIONS, "pooled")}
    negative = {
        group: {
            k: {"false_positive_windows": v[0], "windows": v[1], "fpr": v[0] / v[1]}
            for (g, k), v in controls.items()
            if g == group
        }
        for group in scores
    }
    payload = {
        "seeds": args.seeds,
        "metrics": scores,
        "negative_controls": negative,
        "apnoea_subtypes": [
            {"condition": k[0], "truth": k[1], "detected": k[2], "count": v}
            for k, v in sorted(subtypes.items())
        ],
    }
    lines = [
        "# Planted respiratory event benchmark",
        "",
        f"Seeds {args.seeds}. Each sensor sees the same physiology. An unobservable plant counts as a miss.",
        "Family metrics use one-to-one interval overlap (IoU ≥ 0.20). Apnoea includes unconfirmed candidates.",
        "Transient matching requires the correct subtype. Onset error uses matched events only.",
        "",
        "| Condition | Event | TP | FP | FN | Precision | Recall | F1 | Onset MAE (s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for g, items in scores.items():
        for k, m in items.items():
            vals = [str(m[p]) for p in ("tp", "fp", "fn")]
            vals += [
                f"{m[p]:.3f}" if m[p] is not None else "—"
                for p in ("precision", "recall", "f1", "onset_mae_s")
            ]
            lines.append("| " + " | ".join([g, k, *vals]) + " |")
    lines.extend(
        [
            "",
            "### Negative controls",
            "",
            "Fraction of challenge windows overlapping a false respiratory event.",
            "",
            "| Condition | Control | False-positive windows | Windows | FPR |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for g, items in negative.items():
        for k, m in items.items():
            lines.append(f"| {g} | {k} | {m['false_positive_windows']} | {m['windows']} | {m['fpr']:.3f} |")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "planted_benchmark_summary.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n"
    )
    (args.out / "planted_benchmark_report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
