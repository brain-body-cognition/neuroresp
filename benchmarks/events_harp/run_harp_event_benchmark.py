"""Aggregate event benchmarks for HARP v0.4. Requires neuroresp, DuckDB and PyArrow."""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from itertools import combinations
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import signal, stats
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching

if __package__:
    from .lynch_power_baseline import (
        TR,
        load_fig4_rater_scores,
        load_table_s1_onsets,
        respiratory_baseline,
    )
else:
    from lynch_power_baseline import (
        TR,
        load_fig4_rater_scores,
        load_table_s1_onsets,
        respiratory_baseline,
    )

GROUPS = {
    "lynch_hcp": ("hcp",),
    "landmarks": ("capnobase", "canterbury", "cpap", "peep", "schumann", "fantasia"),
    "holds": ("ds000030", "nki_rockland"),
    "psg_ipa": ("psg_ipa",),
    "spirometry": ("cpap", "peep"),
    "ucddb": ("ucddb",),
    "capslpdb": ("capslpdb",),
}
NAMES = {
    "belt": "respiratory_belt respiration respiratory inductance_belt force_belt piezoelectric_belt belt ac_belt",
    "flow": "airflow flow_l_s rawflow nasal_airflow nasal_pressure nasal_thermal nasal_1 flusso flow termistore canula cannula",
    "chest": "chest_displacement thoracic_effort thorax torace toracico ribcage rip_chest",
    "abdomen": "abdominal_displacement abdominal_effort abdomen abdo addome adddome rip_abdomen",
    "co2": "carbon_dioxide capnogram co2 capnography",
    "ecg": "ecg electrocardiogram ecg_ii lead_ii ecg_lead_ii ekg",
    "ppg": "ppg pleth photoplethysmograph pulse cardiac",
    "spo2": "oxygen_saturation spo2 sao2",
    "trigger": "trigger volume_trigger scanner_trigger",
}
KINDS = {"deep_breath": ("sigh", 15), "burst": ("tapering_burst", 25)}
TABLE_COLS = [
    "dataset",
    "comparison",
    "metric",
    "value",
    "n_units",
    "unit",
    "n_observations",
    "numerator",
    "denominator",
]


def intervals(frame):
    return frame[["onset_s", "end_s"]].to_numpy(float)


def calls(result, kind):
    ev = result.events
    return ev[(ev.event_type == kind) & ev.censored_reason.isna()].reset_index(drop=True)


def match_events(ref, pred, tolerance=None):
    """Maximum one-to-one matches, then best timing or overlap. Interval IoU >= 0.30."""
    ref, pred = np.asarray(ref).reshape(-1, 2), np.asarray(pred).reshape(-1, 2)
    if not len(ref) or not len(pred):
        return np.array([], int), np.array([], int)
    rows, cols, costs = [], [], []
    for i, (a, b) in enumerate(ref):
        if tolerance is None:
            overlap = np.maximum(0, np.minimum(b, pred[:, 1]) - np.maximum(a, pred[:, 0]))
            quality = overlap / np.maximum(b - a + pred[:, 1] - pred[:, 0] - overlap, 1e-12)
            eligible = np.flatnonzero(quality >= 0.30)
            loss = 1 - quality[eligible]
        else:
            error = abs(a - pred[:, 0])
            eligible = np.flatnonzero(error <= tolerance)
            loss = error[eligible] / tolerance
        rows.extend([i] * len(eligible))
        cols.extend(eligible)
        costs.extend(1 + loss)
    # Private dummy column per reference. Missing one match costs more than all timing tie-breaks.
    rows.extend(range(len(ref)))
    cols.extend(len(pred) + np.arange(len(ref)))
    costs.extend([3 + len(ref)] * len(ref))
    graph = csr_matrix((costs, (rows, cols)), shape=(len(ref), len(pred) + len(ref)))
    left, right = min_weight_full_bipartite_matching(graph)
    return left[right < len(pred)], right[right < len(pred)]


class Results:
    """Keep IDs in memory only. Ratios pool observable events across eligible recordings."""

    def __init__(self):
        self.cells = defaultdict(list)
        self.rows = []
        self.errors = defaultdict(list)

    def add(self, ds, label, metric, unit, num, den):
        if den > 0 and np.isfinite(num) and pd.notna(unit):
            self.cells[ds, label, metric].append((unit, num, den))

    def compare(self, ds, label, unit, refs, preds):
        refs, preds = np.asarray(refs).reshape(-1, 2), np.asarray(preds).reshape(-1, 2)
        left, right = match_events(refs, preds)
        n = len(left)
        for metric, num, den in [
            ("precision", n, len(preds)),
            ("recall", n, len(refs)),
            ("f1", 2 * n, len(refs) + len(preds)),
            ("mean_absolute_onset_error_s", abs(refs[left, 0] - preds[right, 0]).sum(), n),
        ]:
            self.add(ds, label, metric, unit, num, den)
        return left, right

    def row(self, ds, label, metric, value, units, observations, numerator=None, denominator=None):
        minimum = 2 if ds in {"psg_ipa", "ucddb", "capslpdb", "cpap", "peep", "synthetic"} else 10
        if units >= minimum and np.isfinite(value):
            self.rows.append(
                dict(
                    zip(
                        TABLE_COLS,
                        (
                            ds,
                            label,
                            metric,
                            float(value),
                            int(units),
                            "night" if ds == "psg_ipa" else "participant",
                            int(observations),
                            numerator,
                            denominator,
                        ),
                        strict=True,
                    )
                )
            )

    def timings(self, ds, label, unit, refs, preds):
        # Point references have no duration. Retain individual matched errors for the pooled median.
        refs, preds = np.asarray(refs, float), np.asarray(preds, float)
        ir, ip = np.flatnonzero(np.isfinite(refs)), np.flatnonzero(np.isfinite(preds))
        left, right = match_events(
            np.repeat(refs[ir, None], 2, axis=1), np.repeat(preds[ip, None], 2, axis=1), tolerance=0.5
        )
        self.add(ds, label, "precision", unit, len(left), len(ip))
        self.add(ds, label, "recall", unit, len(left), len(ir))
        self.add(ds, label, "f1", unit, 2 * len(left), len(ir) + len(ip))
        left, right = ir[left], ip[right]
        errors = 1000 * abs(refs[left] - preds[right])
        self.add(ds, label, "mean_absolute_onset_error_ms", unit, errors.sum(), len(errors))
        if len(errors):
            self.errors[ds, label].append((unit, errors))
        return left, right

    def merge(self, other):
        for key, records in other.cells.items():
            self.cells[key].extend(records)
        for key, records in other.errors.items():
            self.errors[key].extend(records)

    def finish(self):
        for (ds, label), records in self.errors.items():
            errors = np.concatenate([v for _, v in records])
            self.row(
                ds,
                label,
                "median_absolute_onset_error_ms",
                np.median(errors),
                len({unit for unit, _ in records}),
                len(errors),
            )
        for (ds, label, metric), records in self.cells.items():
            self.row(
                ds,
                label,
                metric,
                sum(r[1] for r in records) / sum(r[2] for r in records),
                len({r[0] for r in records}),
                len(records),
                sum(r[1] for r in records),
                sum(r[2] for r in records),
            )
        return (
            pd.DataFrame(self.rows, columns=TABLE_COLS)
            .astype({"numerator": "Float64", "denominator": "Float64"})
            .sort_values(TABLE_COLS[:3])
        )


def ranking_metrics(results, data):
    """Paired evaluable runs. Disputed consensus labels enter rank correlation only."""
    for (pattern, system, rater), group in data.groupby(["pattern", "system", "rater"]):
        label = f"{pattern} / {system} vs {rater}"
        y, score = group.truth.to_numpy(), group.score.to_numpy()

        def publish(metric, value, mask, label=label, group=group):
            results.row("hcp", label, metric, value, group.person[mask].nunique(), mask.sum())

        all_rows = np.ones(len(y), bool)
        if np.unique(y).size > 1 and np.unique(score).size > 1:
            publish("spearman_rho", stats.spearmanr(y, score).statistic, all_rows)
        binary = y != 0.5
        if min(group.person[y == k].nunique() for k in (0, 1)) < 10:
            continue
        truth, score = y[binary], score[binary]
        positives = truth.sum()
        auc = (stats.rankdata(score)[truth == 1].sum() - positives * (positives + 1) / 2) / (
            positives * (len(truth) - positives)
        )
        order = np.argsort(-score, kind="stable")
        end = np.r_[np.diff(score[order]) != 0, True]
        tp = np.cumsum(truth[order])[end]
        precision = tp / np.arange(1, len(score) + 1)[end]
        publish("roc_auc", auc, binary)
        publish("pr_auc_average_precision", np.dot(np.diff(np.r_[0, tp]), precision) / positives, binary)
        detected = group.present.to_numpy()[binary]
        chance = truth.mean() * detected.mean() + (1 - truth.mean()) * (1 - detected.mean())
        if chance < 1:
            publish("cohen_kappa", ((truth == detected).mean() - chance) / (1 - chance), binary)


def hcp_run_index(condition):
    match = re.fullmatch(r"(?:rfmri_)?rest([12])_(lr|rl)", str(condition).lower())
    return 2 * (int(match[1]) - 1) + 1 + int(match[2] == "rl") if match else None


def discovery_subjects(path):
    split = pd.read_csv(path, dtype=str)
    split.columns = split.columns.str.lower()
    key = next((c for c in ("subject", "subject_id", "participant_id", "hcpid") if c in split), None)
    arm = next((c for c in ("sample", "split", "partition") if c in split), None)
    if not key or not arm:
        raise ValueError("Split CSV requires a subject identifier and sample/split/partition column")
    subjects = split[key].str.removeprefix("hcp_")
    if subjects.isna().any() or subjects.duplicated().any():
        raise ValueError("Expected a unique partition for each subject")
    return set(subjects[split[arm].str.strip().str.lower() == "discovery"])


def hcp_scores(run, belt, result, onsets, rating, template, results, rankings, backend):
    x, fs, start = belt
    base = respiratory_baseline(x, fs, template) if np.isfinite(x).all() else None
    both = {}
    for pattern, (kind, tol) in KINDS.items():
        key = "sigh_score" if pattern == "deep_breath" else "burst_score"
        score = result.scores[key]
        scorable = score is not None and np.isfinite(score)
        predictions = {}
        if scorable:
            predictions[backend] = (calls(result, kind).onset_s.to_numpy(), score)
        if base is not None:
            trace = base[f"{pattern}_prob"]
            med = np.median(trace)
            floor = (
                0 if pattern == "deep_breath" else max(1e-8, med + 3 * 1.4826 * np.median(abs(trace - med)))
            )
            peaks, _ = signal.find_peaks(
                trace, height=np.nextafter(floor, np.inf), distance=max(1, round(tol / TR))
            )
            predictions["lynch_belt"] = (start + base["time_s"][peaks], np.maximum(0, trace).mean())
        for method in (backend, "lynch_belt"):
            n_anchors = onsets.event_class.eq(pattern).sum()
            results.add(
                "hcp",
                f"{pattern} / {method}",
                "aligned_anchor_coverage",
                run.participant_id,
                n_anchors * int(method in predictions),
                n_anchors,
            )
            if rating is not None:
                results.add(
                    "hcp",
                    f"{pattern} / {method}",
                    "rated_run_coverage",
                    run.participant_id,
                    int(method in predictions),
                    1,
                )
        paired_rating = rating is not None and len(predictions) == 2
        if paired_rating:
            prefix = "deep" if pattern == "deep_breath" else "burst"
            jdp, cjl = (rating[f"{prefix}_rater{i}"] for i in (1, 2))
            rankings.append((run.participant_id, pattern, "JDP (paired runs)", "CJL", cjl, jdp, bool(jdp)))
        for method, (times, index) in predictions.items():
            both[method, pattern] = times
            anchors = onsets.loc[onsets.event_class == pattern, "onset_s"].to_numpy()
            hits, _ = match_events(np.column_stack((anchors, anchors)), np.column_stack((times, times)), tol)
            results.add(
                "hcp", f"{pattern} / {method}", "sensitivity", run.participant_id, len(hits), len(anchors)
            )
            if paired_rating:
                for col, name in [("rater1", "JDP"), ("rater2", "CJL"), ("consensus", "consensus")]:
                    prefix = "deep" if pattern == "deep_breath" else "burst"
                    rankings.append(
                        (
                            run.participant_id,
                            pattern,
                            method,
                            name,
                            rating[f"{prefix}_{col}"],
                            index,
                            bool(len(times)),
                        )
                    )
    motion = onsets.loc[onsets.event_class == "motion", "onset_s"].to_numpy()
    if len(motion):
        motion_calls = calls(result, "swallow_or_motion")
        times = motion_calls.loc[motion_calls.subtype.str.contains("motion", na=False), "onset_s"].to_numpy()
        hits, _ = match_events(
            np.repeat(motion[:, None], 2, axis=1), np.repeat(times[:, None], 2, axis=1), 15
        )
        results.add(
            "hcp",
            f"motion / {backend}",
            "motion_call_sensitivity",
            run.participant_id,
            len(hits),
            len(motion),
        )
    for method in (backend, "lynch_belt"):
        if all((method, pat) in both for pat in KINDS):
            fp = sum(
                any(np.any(abs(both[method, pat] - t) <= tol) for pat, (_, tol) in KINDS.items())
                for t in motion
            )
            for metric, count in [("motion_fpr", fp), ("motion_specificity", len(motion) - fp)]:
                results.add("hcp", method, metric, run.participant_id, count, len(motion))


def union(interval_list, votes=1):
    """Continuous time with >= votes simultaneous intervals. Merge touching regions."""
    points = defaultdict(int)
    for a, b in interval_list:
        if np.isfinite(a + b) and b > a:
            points[a] += 1
            points[b] -= 1
    output, active, start = [], 0, 0.0
    for t, delta in sorted(points.items()):
        if active < votes <= active + delta:
            start = t
        if active >= votes > active + delta:
            output.append((start, t))
        active += delta
    return np.asarray(output, dtype=float).reshape(-1, 2)


def holds(events):
    kinds = events.kind.str.lower().str.strip()
    if not kinds.eq("h1").any():
        return intervals(events[kinds.isin(["hold", "hold_ons", "breath_hold", "breathhold", "bht"])])
    parts = events[kinds.str.fullmatch("h[1-6]")].sort_values("onset_s")
    blocks = []
    for _, g in parts.groupby(parts.kind.str.lower().eq("h1").cumsum()):
        if g.kind.str.lower().tolist() == [f"h{i}" for i in range(1, 7)]:
            blocks.append((g.onset_s.iloc[0], g.end_s.iloc[-1]))
    return np.asarray(blocks).reshape(-1, 2)


def score_psg(events, predictions, night, results, backend="neuroresp"):
    parts = events.kind.str.lower().str.extract(r"^scorer(1[0-2]|[1-9]):(.*)$")
    annotated = parts[1].str.contains(r"apn[o]?ea|hypopn[o]?ea", na=False)
    scorers = {}
    for i in range(1, 13):
        mask = parts[0].eq(str(i))
        if mask.any():
            scorers[i] = intervals(events[mask & annotated])
    if len(scorers) != 12:
        return
    # Experts scored only time in bed. Restrict to lights-off/on markers when present.
    off = events.loc[parts[1].str.contains(r"lights?[\s_-]*off", na=False), "onset_s"]
    on = events.loc[parts[1].str.contains(r"lights?[\s_-]*on", na=False), "onset_s"]
    if len(off) and len(on):
        predictions = predictions[(predictions[:, 0] >= off.min()) & (predictions[:, 0] < on.max())]
    for i, refs in scorers.items():
        results.compare("psg_ipa", f"{backend} vs scorer {i}", night, refs, predictions)
    for a, b in combinations(scorers, 2):
        ix, _ = match_events(scorers[a], scorers[b])
        results.add(
            "psg_ipa",
            "human inter-rater (66 pairs)",
            "f1",
            night,
            2 * len(ix),
            len(scorers[a]) + len(scorers[b]),
        )
    unique_votes = np.concatenate([union(v) for v in scorers.values()])
    for threshold in (4, 6, 9):
        results.compare(
            "psg_ipa", f"{backend} vs {threshold}/12", night, union(unique_votes, threshold), predictions
        )


def score_ucddb(events, result, unit, results, dual):
    labels = events.kind.str.lower().str.extract(r"^respevt:([^:]+)(?::(.*))?$")
    # UCDDB combines the subtype and HYP for some events (e.g. HYP-C).
    code = labels[0].fillna("")
    apnoea = code.str.fullmatch(r"(?:apn[o]?ea|hyp|[com])(?:[- ](?:[com]|hyp))?")
    refs = intervals(events[apnoea])
    pred = calls(result, "apnoea_hypopnoea")
    left, right = results.compare("ucddb", "apnoea/hypopnoea", unit, refs, intervals(pred))
    truth = (
        code[apnoea]
        .iloc[left]
        .str.extract(r"(?:^|[- ])([co])(?:$|[- ])", expand=False)
        .map({"c": "central", "o": "obstructive"})
        .to_numpy()
    )
    eligible = pd.notna(truth)
    if dual:
        # Include unknown/mixed outputs as incorrect on matched central/obstructive events.
        results.add(
            "ucddb",
            "matched central/obstructive events",
            "dual_rip_accuracy",
            unit,
            (
                pred.subtype.iloc[right]
                .str.replace(r"_(?:apnoea|hypopnoea)$", "", regex=True)
                .to_numpy()[eligible]
                == truth[eligible]
            ).sum(),
            eligible.sum(),
        )
    periodic = code.str.fullmatch(r"(?:pb|cs)(?: event)?") | labels[1].isin(["pb", "cs"])
    results.compare(
        "ucddb",
        "periodic breathing",
        unit,
        union(intervals(events[periodic])),
        intervals(calls(result, "periodic_breathing")),
    )


def score_cap(events, result, unit, results):
    t = result.traces["time_s"]
    finite = np.isfinite(result.traces["pause_prob"])
    for level in (1, 2, 3):
        windows = intervals(events[events.kind.str.strip().str.upper() == f"MCAP-A{level}"])
        if not len(windows):
            continue
        # Count onsets within the annotated arousal or its 5-s flanks. Correct for time at risk.
        diff = np.zeros(len(t) + 1, int)
        for a, b in union(windows + np.array([-5, 5])):
            diff[t.searchsorted(a)] += 1
            diff[t.searchsorted(b)] -= 1
        inside = diff[:-1].cumsum() > 0
        exposure = (inside & finite).sum()
        total = finite.sum()
        if not 0 < exposure < total:
            continue
        for kind in ("sigh", "tapering_burst", "pause_or_hold"):
            ix = t.searchsorted(calls(result, kind).onset_s).clip(0, len(t) - 1)
            ix = ix[finite[ix]]
            # Observed/expected under a within-night uniform-on-observable-time null.
            results.add(
                "capslpdb",
                f"MCAP-A{level} / {kind}",
                "onset_enrichment",
                unit,
                inside[ix].sum(),
                len(ix) * exposure / total,
            )


def read_wave(root, row):
    """HARP physical units: mask digital missing codes before scale and offset."""
    values = pd.read_parquet(root / row.waveform, columns=[row.channel])[row.channel].to_numpy(
        float, copy=True
    )
    if pd.notna(row.missing_code):
        values[values == row.missing_code] = np.nan
    if pd.notna(row.scale):
        values *= row.scale
        values += row.offset if pd.notna(row.offset) else 0.0
    return values, float(row.fs_hz), float(row.start_s) if pd.notna(row.start_s) else 0.0


def clock(wave):
    x, fs, start = wave
    return start + np.arange(len(x)) / fs


def run_detector(wave, sensor, backend, extras=None):
    if backend == "phrenic":
        from phrenic import annotate_respiration as annotate
    else:
        from neuroresp.events import detect_events as annotate
    return annotate(wave[0], wave[1], time_s=clock(wave), sensor=sensor, **(extras or {}))


def landmark_breaths(wave, sensor, backend):
    x, fs, start = wave
    if backend == "phrenic":
        from phrenic import extract_landmarks

        return extract_landmarks(x, fs, sensor=sensor, time_s=clock(wave)).breaths
    if sensor == "capnogram":
        from neuroresp.capno import analyse_capnogram

        breaths = analyse_capnogram(x, fs, start_time_s=start)["breaths"]
    else:
        from neuroresp.airflow import analyse_airflow

        breaths = analyse_airflow(x, fs, start_time=start, calibrated=True)["breaths"]
    return breaths.assign(insp_start_s=breaths.start_s)


def reference_sign(row):
    evidence = str(getattr(row, "polarity_evidence", "")).lower()
    if "unverified" in evidence or "unknown" in evidence:
        return None
    if re.search(r"inspiration negative|negative inspiration|expansion negative", evidence):
        return -1
    if re.search(r"inspiration positive|positive inspiration|expansion positive", evidence):
        return 1
    return None


def score_polarity(ds, site, unit, wave, sensor, sign, cardiac, results, infer):
    x, fs, _ = wave
    for mode, extra in [("waveform alone", {}), ("with ECG", cardiac)]:
        if extra is None:
            continue
        decisions = []
        for flip in (1, -1):
            label = f"{site} / {mode} / {'native' if flip == 1 else 'inverted'}"
            estimate = infer(flip * x, fs, time_s=clock(wave), sensor=sensor, **extra)
            choice = estimate.polarity if estimate.status != "unknown" else None
            decisions.append(choice)
            results.add(ds, label, "coverage_pct", unit, 100 * int(choice is not None), 1)
            results.add(ds, label, "reference_sign_coverage", unit, int(sign is not None), 1)
            if sign is None or choice is None:
                continue
            correct = int(choice == sign * flip)
            confidence = estimate.confidence
            results.add(ds, label, "accuracy_among_resolved", unit, correct, 1)
            results.add(ds, label, "confidence_brier_score", unit, (confidence - correct) ** 2, 1)
            band = min(4, int(5 * confidence))
            bin_label = f"{label} / confidence {band / 5:.1f}–{(band + 1) / 5:.1f}"
            results.add(ds, bin_label, "observed_accuracy", unit, correct, 1)
            results.add(ds, bin_label, "mean_confidence", unit, confidence, 1)
        if None not in decisions:
            results.add(
                ds,
                f"{site} / {mode}",
                "opposite_sign_on_inversion",
                unit,
                int(decisions[0] == -decisions[1]),
                1,
            )


def evaluate_run(root, run, channels, events, results, lookup, rankings, backend):
    ds, unit = run.dataset, run.participant_id
    rows = {str(c.standard_name).lower(): c for c in channels.itertuples()}

    def channel(family):
        return next((rows[name] for name in NAMES[family].split() if name in rows), None)

    def get(family):
        row = channel(family)
        if row is None:
            return None
        x, fs, start = read_wave(root, row)
        if family == "flow" and ds in {"canterbury", "cpap", "peep"}:
            units = str(row.unit).lower().replace(" ", "")
            factor = {"l/s": 1.0, "l/min": 1 / 60, "ml/s": 0.001}.get(units)
            if factor is None:
                raise ValueError("Unrecognised spirometry flow unit")
            x *= factor * (reference_sign(row) or 1)
        return x, fs, start

    if ds in {"capnobase", "canterbury"}:
        capno = ds == "capnobase"
        primary = get("co2" if capno else "flow")
        if primary is None:
            return
        breaths = landmark_breaths(primary, "capnogram" if capno else "airflow", backend)
        labels = (
            (("rater:co2_startinsp", "insp_start_s"), ("rater:co2_startexp", "exp_start_s"))
            if capno
            else (("publisher_inspiratory_index", "insp_start_s"),)
        )
        for label, column in labels:
            refs = events.loc[events.kind == label, "onset_s"]
            if len(refs):
                results.timings(ds, label, unit, refs, breaths[column])
        return

    if ds in {"schumann", "fantasia"}:
        if backend != "phrenic":
            return
        from phrenic import infer_polarity

        belt, ecg = get("belt"), get("ecg")
        if belt is None:
            return
        cardiac = None
        if ecg is not None:
            # Keep ECG on its native grid, aligned to the first respiratory sample.
            grid = belt[2] + np.arange(int(np.ceil(len(belt[0]) * ecg[1] / belt[1]))) / ecg[1]
            cardiac = {
                "ecg": np.interp(grid, clock(ecg), ecg[0], left=np.nan, right=np.nan),
                "ecg_fs": ecg[1],
            }
        score_polarity(
            ds, "belt", unit, belt, "belt", reference_sign(channel("belt")), cardiac, results, infer_polarity
        )
        return

    if ds == "hcp":
        belt = get("belt")
        if belt is None:
            return
        anchors, rating, template = lookup
        # Volume timestamps refer to scanner start. HARP v0.4 HCP belt time zero is recording start.
        trigger = get("trigger") if len(anchors) else None
        origin = None
        if trigger is not None:
            v, fs, t0 = trigger
            edges = np.flatnonzero(np.diff((v > 0.5).astype(int), prepend=0) == 1)
            if len(edges) >= 2 and np.max(abs(np.diff(edges) - TR * fs)) <= 1.01:
                origin = t0 + edges[0] / fs
        if origin is None and pd.notna(offset := getattr(run, "first_sample_to_scan_start_s", None)):
            origin = belt[2] - float(offset)
        for pattern, group in anchors.groupby("event_class"):
            results.add(
                ds,
                f"Table S1 / {pattern}",
                "clock_alignment_coverage",
                unit,
                len(group) if origin is not None else 0,
                len(group),
            )
        anchors = anchors.assign(onset_s=anchors.onset_s + origin) if origin is not None else anchors.iloc[:0]
        # Use a common anti-aliased belt grid for respiratory-only scores. Trigger edges use native samples.
        ceiling = run.hcp_analysis_hz
        if ceiling and belt[1] > ceiling and np.isfinite(belt[0]).all():
            factor = int(np.ceil(belt[1] / ceiling))
            belt = (signal.resample_poly(belt[0], 1, factor, padtype="line"), belt[1] / factor, belt[2])
        hcp_scores(
            run,
            belt,
            run_detector(belt, "belt", backend),
            anchors,
            rating,
            template,
            results,
            rankings,
            backend,
        )
        return
    if ds in GROUPS["holds"]:
        from neuroresp.ppg import respiration_from_ppg

        refs = holds(events)
        if not len(refs):
            return
        belt, ppg = get("belt"), get("ppg")
        predictions = {}
        if belt is not None:
            predictions["belt"] = calls(run_detector(belt, "belt", backend), "pause_or_hold")
        if ppg is not None:
            x, fs, start = ppg
            try:
                series, _, _ = respiration_from_ppg(x, fs, start_time_s=start, output_fs=10)
            except ValueError as exc:
                if not any(s in str(exc) for s in ("No usable pulse train", "at least 24 seconds")):
                    raise
            else:
                derived = (series.respiration, series.sampling_rate_hz, series.time_s[0])
                predictions["PPG-derived respiration"] = calls(
                    run_detector(derived, "belt", backend), "pause_or_hold"
                )
        for name, pred in predictions.items():
            label = f"{name} vs cued hold"
            _, right = results.compare(ds, label, unit, refs, intervals(pred))
            subtype = pred.subtype.iloc[right]
            insp = subtype.isin(["insp_hold", "flat_belt_insp_hold", "insp_pause"])
            exp = subtype.isin(["exp_hold", "flat_belt_exp_hold", "exp_pause"])
            for phase, mask in [("insp_hold", insp), ("exp_hold", exp), ("unclassified_hold", ~(insp | exp))]:
                results.add(ds, label, f"matched_{phase}_fraction", unit, mask.sum(), len(right))
        if len(predictions) == 2:
            results.compare(
                ds, "PPG-derived respiration vs belt", unit, *(intervals(p) for p in predictions.values())
            )
        return
    flow, chest, abdomen = get("flow"), get("chest"), get("abdomen")
    if ds in GROUPS["spirometry"]:
        if flow is None or not np.isfinite(flow[0]).any():
            return
        grid = clock(flow)
        ref = run_detector(flow, "airflow", backend)
        results.add(ds, "airflow", "breaths_per_recording", unit, len(ref.breaths), 1)
        for kind in ("sigh", "tapering_burst", "pause_or_hold"):
            results.add(ds, f"airflow / {kind}", "calls_per_recording", unit, len(calls(ref, kind)), 1)
        for site, displacement in [("chest", chest), ("abdomen", abdomen)]:
            if displacement is None:
                continue
            wave = np.interp(grid, clock(displacement), displacement[0], left=np.nan, right=np.nan)
            common = np.isfinite(flow[0]) & np.isfinite(wave)
            if not common.any():
                continue
            pair_ref = (
                ref
                if np.array_equal(common, np.isfinite(flow[0]))
                else run_detector((np.where(common, flow[0], np.nan), *flow[1:]), "airflow", backend)
            )
            rip = (np.where(common, wave, np.nan), *flow[1:])
            # The displacement channels measure circumference in mm (positive expansion).
            if backend == "phrenic":
                from phrenic import infer_polarity

                sign = reference_sign(channel(site)) or 1
                score_polarity(ds, site, unit, rip, "rip", sign, None, results, infer_polarity)
                pred = run_detector(rip, "rip", backend, {"polarity": sign})
                rb, pb = pair_ref.landmarks.breaths, pred.landmarks.breaths
                label = f"{site} RIP vs airflow"
                left, right = results.timings(ds, label, unit, rb.insp_start_s, pb.insp_start_s)
                for col in ("peak_dwell_s", "trough_dwell_s"):
                    diff = rb[col].to_numpy(float)[left] - pb[col].to_numpy(float)[right]
                    valid = np.isfinite(diff)
                    results.add(ds, label, f"{col}_mae_ms", unit, 1000 * abs(diff[valid]).sum(), valid.sum())
            else:
                pred = run_detector(rip, "rip", backend)
            for kind in ("sigh", "tapering_burst", "pause_or_hold"):
                results.compare(
                    ds,
                    f"{site} RIP vs airflow / {kind}",
                    unit,
                    intervals(calls(pair_ref, kind)),
                    intervals(calls(pred, kind)),
                )
        return
    preferred = (chest, abdomen, flow) if ds == "capslpdb" else (flow, chest, abdomen)
    primary = next((w for w in preferred if w is not None), None)
    is_airway = primary is flow
    if primary is None:
        return
    # Keep long PSG recordings tractable. Anti-alias before decimation, preserve start and gaps.
    x, fs, start = primary
    factor = max(1, int(np.ceil(fs / 32)))
    if factor > 1:
        primary = (signal.resample_poly(x, 1, factor), fs / factor, start)
    time = clock(primary)
    aux = {}
    for name, wave in [("rip_chest", chest), ("rip_abdomen", abdomen)]:
        if chest is not None and abdomen is not None:
            aux[name] = np.interp(time, clock(wave), wave[0], left=np.nan, right=np.nan)
    sat = get("spo2")
    if sat is not None:
        aux["spo2"] = np.interp(time, clock(sat), sat[0], left=np.nan, right=np.nan)
    sensor = "thermistor" if is_airway else "rip"
    if ds == "psg_ipa" and is_airway:
        from neuroresp.airflow import analyse_airflow

        # Analyse the pressure transducer in relative flow units, including its square-root transform.
        q = analyse_airflow(
            primary[0],
            primary[1],
            sensor="nasal_pressure",
            calibrated=False,
            start_time=start,
            upsample_hz=primary[1],
        )
        primary = (q["flow"], primary[1], start)
        if backend == "neuroresp":
            aux.update(breaths=q["breaths"], summary=q["summary"])
        aux.update(
            clip_mask=q["masks"]["rail_clipped"],
            loose_mask=q["masks"]["flatline"],
        )
        sensor = "airflow"
    result = run_detector(primary, sensor, backend, aux)
    if ds == "psg_ipa":
        score_psg(events, intervals(calls(result, "apnoea_hypopnoea")), run.run_id, results, backend)
    elif ds == "ucddb":
        score_ucddb(events, result, unit, results, "rip_chest" in aux and "rip_abdomen" in aux)
    else:
        score_cap(events, result, unit, results)


def archive(root):
    import duckdb

    db = root / "resp_archive.duckdb"
    if db.exists():
        con = duckdb.connect(str(db), read_only=True)
        con.execute("SET VARIABLE resp_archive_root = ?", [str(root.resolve())])
        return con
    con = duckdb.connect()
    directory = root / "parquet" if (root / "parquet").is_dir() else root
    for name in ("runs", "channels", "events"):
        con.read_parquet(str(directory / f"{name}.parquet")).create_view(name)
    return con


def load_lynch(root):
    def locate(*names):
        for name in names:
            if (root / name).is_file():
                return root / name
        raise FileNotFoundError(f"Lynch archive requires {names[0]}")

    s1 = load_table_s1_onsets(locate("Table_S1_onsets.xlsx", "41467_2020_18974_MOESM3_ESM.xlsx"))
    rated = load_fig4_rater_scores(
        locate("41467_2020_18974_MOESM10_ESM.zip", "Figure4/fig4simple.mat", "fig4simple.mat")
    )
    template = root / "resp_template_burst_env.mat"
    rated = rated.set_index(["subject_id", "run_index"])
    if not rated.index.is_unique:
        raise ValueError("Expected one Figure 4 rating pair per run")
    return s1, rated, template if template.exists() else None


def score_run(task):
    root, run, channels, events, lookup, backend = task
    results, rankings = Results(), []
    evaluate_run(root, run, channels, events, results, lookup, rankings, backend)
    return results, rankings


def benchmark(
    root,
    datasets,
    lookup,
    discovery,
    limit,
    hcp_limit=0,
    workers=1,
    backend="phrenic",
    polarity_references=None,
    hcp_analysis_hz=50,
):
    results, rankings, status = Results(), [], {}
    with ExitStack() as stack:
        con = stack.enter_context(archive(root))
        pool = (
            stack.enter_context(ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")))
            if workers > 1
            else None
        )
        for ds in datasets:
            if ds in {"schumann", "fantasia"} and backend == "neuroresp":
                status[ds] = "neuroresp has no unknown-polarity inference for these comparisons"
                continue
            if ds == "hcp" and lookup is None:
                status[ds] = "Lynch reference files not supplied"
                continue
            runs = con.execute(
                "SELECT * FROM runs WHERE dataset = ? ORDER BY participant_id, run_id", [ds]
            ).df()
            if ds == "hcp":
                onset, rated, _ = lookup
                wanted = set(rated.index) | set(zip(onset.subject_id, onset.run_index))
                subject = runs.participant_id.str.removeprefix("hcp_")
                keys = list(zip(subject, runs.condition.map(hcp_run_index)))
                runs = (
                    runs[[k in wanted and (discovery is None or k[0] in discovery) for k in keys]]
                    if keys
                    else runs
                )
                runs = runs.assign(run_index=runs.condition.map(hcp_run_index))
                if runs.duplicated(["participant_id", "run_index"]).any():
                    raise ValueError("Ambiguous initial HCP rest acquisition")
                if hcp_limit:
                    # Spread capped samples across participants; prioritise timestamped acquisitions.
                    exact = set(zip(onset.subject_id, onset.run_index))
                    keys = zip(runs.participant_id.str.removeprefix("hcp_"), runs.run_index)
                    runs = runs.assign(annotated=[k in exact for k in keys])
                    runs = runs.sort_values(["annotated", "run_index"], ascending=[False, True])
                    runs = runs.assign(repeat=runs.groupby("participant_id").cumcount())
                    runs = runs.sort_values(
                        ["annotated", "repeat", "run_id"], ascending=[False, True, True]
                    ).head(hcp_limit)
                chosen = set(zip(runs.participant_id.str.removeprefix("hcp_"), runs.run_index))
                for (person, index), rating in rated.iterrows():
                    if discovery is not None and person not in discovery:
                        continue
                    results.add(
                        ds,
                        "Figure 4 reference",
                        "selected_run_fraction",
                        person,
                        int((person, index) in chosen),
                        1,
                    )
                    for prefix, pattern in [("deep", "deep_breath"), ("burst", "burst")]:
                        jdp, cjl = (rating[f"{prefix}_rater{i}"] for i in (1, 2))
                        rankings.append(
                            (person, pattern, "JDP (reference panel)", "CJL", cjl, jdp, bool(jdp))
                        )
                for event in onset.itertuples():
                    if discovery is None or event.subject_id in discovery:
                        results.add(
                            ds,
                            f"Table S1 / {event.event_class}",
                            "selected_anchor_fraction",
                            event.subject_id,
                            int((event.subject_id, event.run_index) in chosen),
                            1,
                        )
            else:
                if ds in GROUPS["holds"]:
                    runs = runs[runs.condition.str.contains("hold|bht", case=False, na=False)]
                if ds == "psg_ipa":
                    # HARP keys SN1..SN5 are respiration nights. Other tasks have a task prefix.
                    runs = runs[runs.run_id.str.fullmatch(r"psg_ipa_SN\d+", case=False)]
                if ds != "psg_ipa":
                    runs = runs.dropna(subset=["participant_id"])
                # Spread the cap across participants before taking additional acquisitions.
                runs = runs.assign(repeat=runs.groupby("participant_id", dropna=False).cumcount())
                runs = runs.sort_values(["repeat", "run_id"]).head(limit) if limit else runs
            status[ds] = "evaluated; see reportable cells" if len(runs) else "no eligible recordings"
            # Query the selected metadata once per cohort, including eventless recordings.
            keys_table = runs[["run_id"]]
            con.register("selected_runs", keys_table)
            channels = con.sql("SELECT c.* FROM channels c JOIN selected_runs USING(run_id)").df()
            events = con.sql(
                "SELECT e.run_id, kind, onset_s, onset_s+duration_s AS end_s "
                "FROM events e JOIN selected_runs USING(run_id) WHERE duration_s >= 0"
            ).df()
            con.unregister("selected_runs")
            if polarity_references is not None and ds in {"schumann", "fantasia"}:
                channels = channels.merge(
                    polarity_references, on=["run_id", "channel"], how="left", validate="one_to_one"
                )
                for sign, evidence in ((1, "inspiration positive"), (-1, "inspiration negative")):
                    channels.loc[channels.reference_polarity == sign, "polarity_evidence"] = evidence
            cg, eg = channels.groupby("run_id"), events.groupby("run_id")
            tasks = []
            for run in runs.itertuples():
                if run.run_id not in cg.groups:
                    continue
                ev = eg.get_group(run.run_id) if run.run_id in eg.groups else events.iloc[:0]
                run_lookup = None
                if ds == "hcp":
                    key = (str(run.participant_id).removeprefix("hcp_"), run.run_index)
                    anchors = onset[(onset.subject_id == key[0]) & (onset.run_index == key[1])]
                    run_lookup = anchors, rated.loc[key] if key in rated.index else None, lookup[2]
                # pandas itertuples classes are not picklable. Send only necessary run metadata.
                info = SimpleNamespace(
                    dataset=ds,
                    run_id=run.run_id,
                    participant_id=run.participant_id,
                    hcp_analysis_hz=hcp_analysis_hz,
                    first_sample_to_scan_start_s=getattr(run, "first_sample_to_scan_start_s", None),
                )
                tasks.append((root, info, cg.get_group(run.run_id), ev, run_lookup, backend))
            scored = pool.map(score_run, tasks, chunksize=1) if pool else map(score_run, tasks)
            for part, ranked in scored:
                results.merge(part)
                rankings.extend(ranked)
    if rankings:
        ranking_metrics(
            results,
            pd.DataFrame(
                rankings, columns=["person", "pattern", "system", "rater", "truth", "score", "present"]
            ),
        )
    table = results.finish()
    for ds in datasets:
        if status[ds].startswith("evaluated") and ds not in set(table.dataset):
            status[ds] = "selected recordings yielded no reportable metrics"
    return table, status


def synthetic(root, datasets):
    """A small disposable HARP edition using the same waveform reader and scorers as real data."""
    runs, channels, events, anchors, ratings = [], [], [], [], []
    for ds in datasets:
        for i in range(12 if ds in {"hcp", *GROUPS["holds"], *GROUPS["landmarks"]} else 4):
            person = f"{ds}_fixture{i}"
            rid = f"psg_ipa_SN{i + 1}" if ds == "psg_ipa" else person
            condition = "rfMRI_REST1_LR" if ds == "hcp" else "breathhold" if ds in GROUPS["holds"] else "rest"
            runs.append((rid, ds, None if ds == "psg_ipa" else person, condition))
            fs, start = 20.0, -2.0 if ds in GROUPS["holds"] else 0.0
            t = start + np.arange(int(150 * fs)) / fs
            belt = (1 + 0.05 * np.sin(t / 7 + i)) * np.sin(2 * np.pi * (t / 4 + i / 20))
            belt *= 1 + 2 * np.exp(-(((t - 65) / 3) ** 2))
            belt[(t > 75) & (t < 90)] = 0.01
            pulse = (1 + 0.12 * belt) * np.sin(2 * np.pi * t * 1.1)
            physical = {
                "respiratory_belt": belt,
                "pulse": pulse,
                "airflow": np.gradient(belt) * fs,
                "thoracic_effort": belt,
                "abdominal_effort": belt,
                "oxygen_saturation": 97 + 0 * belt,
            }
            if ds == "capnobase":
                physical["carbon_dioxide"] = 40 / (1 + np.exp(8 * np.cos(2 * np.pi * (t / 4 + i / 20))))
            if ds in {"schumann", "fantasia"}:
                # Heart rate accelerates during inspiratory expansion.
                phase = np.cumsum(1.1 + 0.12 * np.cos(2 * np.pi * (t / 4 + i / 20))) / fs
                physical["ecg"] = np.exp(-(((phase % 1 - 0.5) / 0.07) ** 2))
            if ds == "peep":
                physical["airflow"] = (physical["airflow"] + 0.5) * 60
            if ds == "hcp":
                physical["trigger"] = (np.mod(t, TR) < 0.08).astype(float)
            filename = f"{rid}.parquet"
            pd.DataFrame(physical).to_parquet(root / filename, index=False)
            for name in physical:
                unit = ("L/min" if ds == "peep" else "L/s") if name == "airflow" else "a.u."
                sign = "inspiration positive" if name in {"respiratory_belt", "airflow"} else None
                channels.append((rid, name, name, fs, start, filename, 1.0, 0.0, None, unit, sign))
            if ds == "hcp":
                anchors.extend(
                    [
                        (f"fixture{i}", 1, tt, kind)
                        for tt, kind in [(65.0, "deep_breath"), (75.0, "burst"), (25.0, "motion")]
                    ]
                )
                r = {"subject_id": f"fixture{i}", "run_index": 1}
                for name in ("burst", "deep"):
                    r.update({f"{name}_rater1": i % 2, f"{name}_rater2": i % 2, f"{name}_consensus": i % 2})
                ratings.append(r)
            elif ds in {"capnobase", "canterbury"}:
                marks = (
                    [("rater:co2_startinsp", 3.0), ("rater:co2_startexp", 1.0)]
                    if ds == "capnobase"
                    else [("publisher_inspiratory_index", 3.0)]
                )
                for label, phase_s in marks:
                    events.extend(
                        (rid, label, time, 0.0) for time in np.arange(phase_s - i / 5, 149, 4) if time >= 0
                    )
            elif ds in GROUPS["holds"]:
                events.append((rid, "hold_ons", 75.0, 15.0))
            elif ds == "psg_ipa":
                events.extend(
                    (rid, f"scorer{j}:Obstructive apnea", 75.0 + 0.1 * j, 15.0) for j in range(1, 13)
                )
            elif ds == "ucddb":
                events.extend([(rid, "respevt:O", 75.0, 15.0), (rid, "respevt:PB EVENT", 30.0, 35.0)])
            elif ds == "capslpdb":
                events.extend((rid, f"MCAP-A{j}", 20.0 * j, 5.0) for j in (1, 2, 3))
    for name, data, cols in [
        ("runs", runs, ["run_id", "dataset", "participant_id", "condition"]),
        (
            "channels",
            channels,
            [
                "run_id",
                "channel",
                "standard_name",
                "fs_hz",
                "start_s",
                "waveform",
                "scale",
                "offset",
                "missing_code",
                "unit",
                "polarity_evidence",
            ],
        ),
        ("events", events, ["run_id", "kind", "onset_s", "duration_s"]),
    ]:
        pd.DataFrame(data, columns=cols).to_parquet(root / f"{name}.parquet", index=False)
    if ratings:
        return (
            pd.DataFrame(anchors, columns=["subject_id", "run_index", "onset_s", "event_class"]),
            pd.DataFrame(ratings).set_index(["subject_id", "run_index"]),
            None,
        )
    return None


METHODS = """Lynch and Power comparisons use initial REST1 LR/RL, then REST2 LR/RL. Table S1 time is TR × 0.72 s relative to the scanner origin from the volume trigger train or documented scan offset.
Sensitivity uses one-to-one onset matches within 15 s for deep breaths and 25 s for bursts. Motion specificity is
the fraction of marked motion events with neither respiratory call. Motion-call sensitivity uses a 15-s onset window. It does not estimate specificity in all quiet time.
Continuous HCP belts share an anti-aliased analysis grid for both systems. Gapped belts retain native samples.
The belt baseline uses peaks of the positive deep-breath prior and burst covariance peaks above the within-run
median plus three scaled MADs (floor 1e-8). These event thresholds are benchmark choices. Run scores are mean
positive prior or the annotator's supplied score. Kappa uses any event as run-positive. Run rankings use the same
scorable runs for both systems. Human agreement is reported on those runs and the full eligible Figure 4 panel. Consensus uses concordant ratings for binary metrics and both votes for Spearman correlation.
The published BOLD-dependent participant AUCs are excluded from all detector comparisons.

Interval matches maximise one-to-one matches with intersection/union ≥ 0.30. Precision, recall and F1 pool event
counts. Onset error averages absolute errors over matched events. PPG uses the recovered respiratory waveform.
Airflow–RIP transfer measures agreement. Clinical channels share a clock, with primary PSG rates limited to 32 Hz.
The PSG-IPA respiratory task contains five of the twenty recordings. Continuous consensus intervals require
simultaneous votes from distinct manual scorers. Human F1 pools all 66 scorer pairs. UCDDB subtype accuracy
includes unclassified predictions on matched central and obstructive events. CAP enrichment divides observed
onsets by expected onsets given observable time in each night's arousal windows (both flanks 5 s).
Landmark F1 uses one-to-one onset matches within 500 ms. Mean and median absolute timing errors pool matched
landmarks in milliseconds. Peak and trough dwell duration errors use the same matched breaths. Hold phase
fractions describe matched cue intervals. Polarity coverage includes abstentions in its denominator. Accuracy
and confidence calibration use resolved estimates with independently known signs. Native and inverted copies
are reported separately. For CPAP/PEEP increasing circumference represents expansion. Other belts require
documented orientation. ECG is aligned on its native sample grid. Confidence bins have width 0.2.
DUA metrics require at least ten distinct contributing participants. For public PSG-IPA, units are nights.
Absent cells have insufficient support or an undefined denominator. n_observations counts run summaries (individual references for selection coverage),
or run/pair contributions for human inter-rater F1."""


def main(argv=None):
    from tempfile import TemporaryDirectory

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--harp-dir", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--lynch-dir", type=Path)
    parser.add_argument("--cohorts", default="all")
    parser.add_argument("--hcp-split-csv", type=Path)
    parser.add_argument(
        "--max-per-cohort",
        type=int,
        default=60,
        help="Maximum non-HCP runs per dataset (default 60, 0 = all).",
    )
    parser.add_argument("--backend", choices=["phrenic", "neuroresp"], default="phrenic")
    parser.add_argument("--hcp-max-runs", type=int, default=0, help="HCP panel cap (default 0 = all)")
    parser.add_argument(
        "--hcp-analysis-hz",
        type=int,
        default=50,
        help="Upper analysis rate for continuous HCP belts (default 50 Hz; 0 = native)",
    )
    parser.add_argument("--workers", type=int, default=8, help="Concurrent per-recording workers")
    parser.add_argument(
        "--polarity-reference-csv",
        type=Path,
        help="Independent sign references, columns run_id, channel, reference_polarity (+1/-1)",
    )
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args(argv)
    groups = list(GROUPS) if args.cohorts == "all" else args.cohorts.split(",")
    if (
        set(groups) - GROUPS.keys()
        or min(args.max_per_cohort, args.hcp_max_runs, args.hcp_analysis_hz) < 0
        or args.workers < 1
    ):
        parser.error("Invalid cohort list, run limit or worker count")
    if not args.synthetic and not args.harp_dir:
        parser.error("--harp-dir is required for human data")
    datasets = list(dict.fromkeys(ds for g in groups for ds in GROUPS[g]))
    discovery = discovery_subjects(args.hcp_split_csv) if args.hcp_split_csv else None
    limit, hcp_limit = args.max_per_cohort, args.hcp_max_runs
    refs = None
    if args.polarity_reference_csv:
        refs = pd.read_csv(
            args.polarity_reference_csv,
            usecols=["run_id", "channel", "reference_polarity"],
            dtype={"run_id": str, "channel": str},
        )
        if refs.duplicated(["run_id", "channel"]).any() or not refs.reference_polarity.isin([1, -1]).all():
            parser.error("Expected one independently established sign (+1 or -1) per reference channel")
    options = {
        "hcp_limit": hcp_limit,
        "workers": args.workers,
        "backend": args.backend,
        "polarity_references": refs,
        "hcp_analysis_hz": args.hcp_analysis_hz,
    }
    if args.synthetic:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            lookup = synthetic(root, datasets)
            table, status = benchmark(root, datasets, lookup, discovery, limit, **options)
    else:
        lookup = load_lynch(args.lynch_dir) if args.lynch_dir and "hcp" in datasets else None
        table, status = benchmark(args.harp_dir, datasets, lookup, discovery, limit, **options)
    summary = {
        "mode": "synthetic" if args.synthetic else "human",
        "datasets": status,
        "hcp_split": "discovery" if discovery is not None else "all eligible",
        "burst_template": ("published" if lookup[2] else "analytic") if lookup else None,
        "backend": args.backend,
        "workers": args.workers,
        "max_non_hcp_runs": limit,
        "max_hcp_runs": hcp_limit,
        "hcp_analysis_hz_ceiling": args.hcp_analysis_hz,
        "min_n_dua": 10,
        "metrics": table.to_dict("records"),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    table.to_parquet(args.out / "event_benchmark_tables.parquet", index=False)
    (args.out / "event_benchmark_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    lines = [
        f"# Respiratory event benchmark ({summary['mode']})",
        "",
        METHODS,
        "",
        f"HCP belt analysis: {str(args.hcp_analysis_hz) + ' Hz ceiling' if args.hcp_analysis_hz else 'native rate'}. Annotator: {args.backend}. Burst template: {summary['burst_template']}. HCP split: {summary['hcp_split']}.",
        "",
        *(f"- {ds}: {state}" for ds, state in status.items()),
        "",
        "| Dataset | Comparison | Metric | Value | Units | Observations | Numerator | Denominator |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    lines.extend(
        f"| {r.dataset} | {r.comparison} | {r.metric} | {r.value:.4g} | {r.n_units} | {r.n_observations} | {r.numerator if pd.notna(r.numerator) else '-'} | {r.denominator if pd.notna(r.denominator) else '-'} |"
        for r in table.itertuples()
    )
    (args.out / "event_benchmark_report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
