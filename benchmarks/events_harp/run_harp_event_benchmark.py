"""Aggregate event benchmarks for HARP v0.4. Requires neuroresp, DuckDB and PyArrow."""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from itertools import combinations
from pathlib import Path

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

    def finish(self):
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


def hcp_scores(run, belt, result, onsets, rating, template, results, rankings):
    x, fs, start = belt
    if not np.isfinite(x).all():
        return
    base = respiratory_baseline(x, fs, template)
    both = {}
    for pattern, (kind, tol) in KINDS.items():
        key = "sigh_score" if pattern == "deep_breath" else "burst_score"
        score = result.scores[key]
        scorable = score is not None and np.isfinite(score)
        if rating is not None:
            results.add("hcp", pattern, "paired_rated_run_coverage", run.participant_id, int(scorable), 1)
        anchors_n = onsets.event_class.eq(pattern).sum()
        results.add(
            "hcp",
            pattern,
            "paired_timestamp_coverage",
            run.participant_id,
            int(scorable) * anchors_n,
            anchors_n,
        )
        if not scorable:
            continue
        trace = base[f"{pattern}_prob"]
        # Operational event conversion for continuous priors, fixed before scoring.
        med = np.median(trace)
        floor = 0 if pattern == "deep_breath" else max(1e-8, med + 3 * 1.4826 * np.median(abs(trace - med)))
        peaks, _ = signal.find_peaks(
            trace, height=np.nextafter(floor, np.inf), distance=max(1, round(tol / TR))
        )
        predictions = {
            "neuroresp": (calls(result, kind).onset_s.to_numpy(), score),
            "lynch_belt": (start + base["time_s"][peaks], np.maximum(0, trace).mean()),
        }
        for method, (times, index) in predictions.items():
            both[method, pattern] = times
            anchors = onsets.loc[onsets.event_class == pattern, "onset_s"].to_numpy()
            hits, _ = match_events(np.column_stack((anchors, anchors)), np.column_stack((times, times)), tol)
            results.add(
                "hcp", f"{pattern} / {method}", "sensitivity", run.participant_id, len(hits), len(anchors)
            )
            if rating is not None:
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
        if rating is not None:
            prefix = "deep" if pattern == "deep_breath" else "burst"
            jdp, cjl = (rating[f"{prefix}_rater{i}"] for i in (1, 2))
            rankings.append((run.participant_id, pattern, "JDP", "CJL", cjl, jdp, bool(jdp)))
    motion = onsets.loc[onsets.event_class == "motion", "onset_s"].to_numpy()
    for method in ("neuroresp", "lynch_belt"):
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


def score_psg(events, predictions, night, results):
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
        results.compare("psg_ipa", f"neuroresp vs scorer {i}", night, refs, predictions)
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
            "psg_ipa", f"neuroresp vs {threshold}/12", night, union(unique_votes, threshold), predictions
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
            (pred.subtype.iloc[right].to_numpy()[eligible] == truth[eligible]).sum(),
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


def run_detector(wave, sensor, extras=None):
    from neuroresp.events import detect_events

    x, fs, _ = wave
    return detect_events(x, fs, time_s=clock(wave), sensor=sensor, **(extras or {}))


def evaluate_run(root, run, channels, events, results, lookup, rankings):
    from neuroresp.ppg import respiration_from_ppg

    ds, unit = run.dataset, run.participant_id
    rows = {str(c.standard_name).lower(): c for c in channels.itertuples()}

    def get(family):
        for name in NAMES[family].split():
            if name in rows:
                return read_wave(root, rows[name])
        return None

    if ds == "hcp":
        belt = get("belt")
        if belt is None:
            return
        onsets, ratings, template = lookup
        key = (str(unit).removeprefix("hcp_"), hcp_run_index(run.condition))
        anchors = onsets[(onsets.subject_id == key[0]) & (onsets.run_index == key[1])]
        rating = ratings.loc[key] if key in ratings.index else None
        # Volume timestamps refer to scanner start. HARP v0.4 HCP belt time zero is recording start.
        trigger = get("trigger")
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
        hcp_scores(run, belt, run_detector(belt, "belt"), anchors, rating, template, results, rankings)
        return
    if ds in GROUPS["holds"]:
        refs = holds(events)
        if not len(refs):
            return
        belt, ppg = get("belt"), get("ppg")
        predictions = {}
        if belt is not None:
            predictions["belt"] = intervals(calls(run_detector(belt, "belt"), "pause_or_hold"))
        if ppg is not None:
            x, fs, start = ppg
            try:
                series, _, _ = respiration_from_ppg(x, fs, start_time_s=start, output_fs=10)
            except ValueError as exc:
                if not any(s in str(exc) for s in ("No usable pulse train", "at least 24 seconds")):
                    raise
            else:
                derived = (series.respiration, series.sampling_rate_hz, series.time_s[0])
                predictions["PPG-derived respiration"] = intervals(
                    calls(run_detector(derived, "belt"), "pause_or_hold")
                )
        for name, pred in predictions.items():
            results.compare(ds, f"{name} vs cued hold", unit, refs, pred)
        if len(predictions) == 2:
            results.compare(ds, "PPG-derived respiration vs belt", unit, *predictions.values())
        return
    flow, chest, abdomen = get("flow"), get("chest"), get("abdomen")
    if ds in GROUPS["spirometry"]:
        if any(w is None for w in (flow, chest, abdomen)):
            return
        grid = clock(flow)
        stacks = [np.interp(grid, clock(w), w[0], left=np.nan, right=np.nan) for w in (chest, abdomen)]
        common = np.isfinite(flow[0]) & np.isfinite(stacks).all(axis=0)
        if not common.any():
            return
        ref = run_detector((np.where(common, flow[0], np.nan), *flow[1:]), "airflow")
        for site, wave in zip(("chest", "abdomen"), stacks):
            pred = run_detector((np.where(common, wave, np.nan), *flow[1:]), "rip")
            for kind in ("sigh", "tapering_burst", "pause_or_hold"):
                results.compare(
                    ds,
                    f"{site} RIP vs airflow / {kind}",
                    unit,
                    intervals(calls(ref, kind)),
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
    if chest is not None and abdomen is not None:
        for name, wave in [("rip_chest", chest), ("rip_abdomen", abdomen)]:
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
        aux.update(
            breaths=q["breaths"],
            summary=q["summary"],
            clip_mask=q["masks"]["rail_clipped"],
            loose_mask=q["masks"]["flatline"],
        )
        sensor = "airflow"
    result = run_detector(primary, sensor, aux)
    if ds == "psg_ipa":
        score_psg(events, intervals(calls(result, "apnoea_hypopnoea")), run.run_id, results)
    elif ds == "ucddb":
        score_ucddb(events, result, unit, results, "rip_chest" in aux)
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


def benchmark(root, datasets, lookup, discovery, limit, hcp_limit=0):
    results, rankings, status = Results(), [], {}
    with archive(root) as con:
        for ds in datasets:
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
            cg, eg = channels.groupby("run_id"), events.groupby("run_id")
            for run in runs.itertuples():
                if run.run_id not in cg.groups:
                    continue
                ev = eg.get_group(run.run_id) if run.run_id in eg.groups else events.iloc[:0]
                evaluate_run(root, run, cg.get_group(run.run_id), ev, results, lookup, rankings)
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
        for i in range(12 if ds in {"hcp", *GROUPS["holds"]} else 4):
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
            if ds == "hcp":
                physical["trigger"] = (np.mod(t, TR) < 0.08).astype(float)
            filename = f"{rid}.parquet"
            pd.DataFrame(physical).to_parquet(root / filename, index=False)
            for name in physical:
                channels.append((rid, name, name, fs, start, filename, 1.0, 0.0, None))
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
the fraction of marked motion events with neither respiratory call. It does not estimate specificity in all quiet time.
The belt baseline uses peaks of the positive deep-breath prior and burst covariance peaks above the within-run
median plus three scaled MADs (floor 1e-8). These event thresholds are benchmark choices. Run scores are mean
positive prior or neuroresp's supplied score. Kappa uses any event as run-positive. Comparisons use paired
scorable runs. Consensus uses concordant ratings for binary metrics and both votes for Spearman correlation.
The published BOLD-dependent participant AUCs are excluded from all detector comparisons.

Interval matches maximise one-to-one matches with intersection/union ≥ 0.30. Precision, recall and F1 pool event
counts. Onset error averages absolute errors over matched events. PPG uses the recovered respiratory waveform.
Airflow–RIP transfer measures agreement. Clinical channels share a clock, with primary PSG rates limited to 32 Hz.
The PSG-IPA respiratory task contains five of the twenty recordings. Continuous consensus intervals require
simultaneous votes from distinct manual scorers. Human F1 pools all 66 scorer pairs. UCDDB subtype accuracy
includes unclassified predictions on matched central and obstructive events. CAP enrichment divides observed
onsets by expected onsets given observable time in each night's arousal windows (both flanks 5 s).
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
        help="Explicit limit per dataset (0 = all). Default: full HCP panel and 60 runs per other dataset.",
    )
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args(argv)
    groups = list(GROUPS) if args.cohorts == "all" else args.cohorts.split(",")
    if set(groups) - GROUPS.keys() or (args.max_per_cohort is not None and args.max_per_cohort < 0):
        parser.error("Invalid cohort list or negative run limit")
    if not args.synthetic and not args.harp_dir:
        parser.error("--harp-dir is required for human data")
    datasets = list(dict.fromkeys(ds for g in groups for ds in GROUPS[g]))
    discovery = discovery_subjects(args.hcp_split_csv) if args.hcp_split_csv else None
    limit = 60 if args.max_per_cohort is None else args.max_per_cohort
    hcp_limit = args.max_per_cohort or 0
    if args.synthetic:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            lookup = synthetic(root, datasets)
            table, status = benchmark(root, datasets, lookup, discovery, limit, hcp_limit)
    else:
        lookup = load_lynch(args.lynch_dir) if args.lynch_dir and "hcp" in datasets else None
        table, status = benchmark(args.harp_dir, datasets, lookup, discovery, limit, hcp_limit)
    summary = {
        "mode": "synthetic" if args.synthetic else "human",
        "datasets": status,
        "hcp_split": "discovery" if discovery is not None else "all eligible",
        "burst_template": ("published" if lookup[2] else "analytic") if lookup else None,
        "max_non_hcp_runs": limit,
        "max_hcp_runs": hcp_limit,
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
        f"Burst template: {summary['burst_template']}. HCP split: {summary['hcp_split']}.",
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
