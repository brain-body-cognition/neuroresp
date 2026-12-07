"""HARP event benchmark I/O, signal priors, reference matching and aggregate disclosure."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest
from scipy.io import savemat

SCRIPTS = Path(__file__).resolve().parents[1] / "benchmarks" / "events_harp"
sys.path.insert(0, str(SCRIPTS))
import lynch_power_baseline as lp
import run_harp_event_benchmark as bench


def test_table_s1_relationships_and_shared_strings(tmp_path):
    ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    book = ET.Element("workbook", xmlns=ns)
    sheets = ET.SubElement(book, "sheets")
    relationships = ET.Element("Relationships")
    path = tmp_path / "onsets.xlsx"
    with ZipFile(path, "w") as z:
        strings = ET.Element("sst", xmlns=ns)
        for value in ("TR", "HCPID", "Run"):
            ET.SubElement(ET.SubElement(strings, "si"), "t").text = value
        z.writestr("xl/sharedStrings.xml", ET.tostring(strings))
        for j, label in enumerate(reversed(lp.SHEETS), 1):
            rid = f"r{j}"
            ET.SubElement(sheets, "sheet", {"name": label, f"{{{rel}}}id": rid})
            name = f"worksheets/sheet{4 - j}.xml"
            ET.SubElement(relationships, "Relationship", Id=rid, Target=name)
            sheet = ET.Element("worksheet", xmlns=ns)
            data = ET.SubElement(sheet, "sheetData")
            header = ET.SubElement(data, "row")
            row = ET.SubElement(data, "row")
            for idx, (col, value) in enumerate(zip("BCD", ("20", "fixture-alpha", str(j)))):
                ET.SubElement(ET.SubElement(header, "c", r=f"{col}1", t="s"), "v").text = str(idx)
                cell = ET.SubElement(row, "c", r=f"{col}2")
                if col == "C":
                    cell.set("t", "inlineStr")
                    ET.SubElement(ET.SubElement(cell, "is"), "t").text = value
                else:
                    ET.SubElement(cell, "v").text = value
            z.writestr("xl/" + name, ET.tostring(sheet))
        z.writestr("xl/workbook.xml", ET.tostring(book))
        z.writestr("xl/_rels/workbook.xml.rels", ET.tostring(relationships))
    result = lp.load_table_s1_onsets(path)
    assert result.subject_id.tolist() == ["fixture-alpha"] * 3
    assert result.event_class.tolist() == ["motion", "burst", "deep_breath"]
    np.testing.assert_allclose(result.onset_s, 14.4)
    assert result.run_index.tolist() == [1, 2, 3]


def test_fig4_tidy_and_archive(tmp_path):
    matrix = np.array([[0, 1, 0, 1], [1, 1, 0, 0]])
    source = {
        "hcpsubjectid": [-1, -2],
        "bmat1": matrix,
        "bmat2": 1 - matrix,
        "dmat1": 1 - matrix,
        "dmat2": matrix,
        "totburstauc": [0.2, 0.7],
        "totdeepauc": [0.3, 0.4],
        "males": [1, 0],
        "females": [0, 1],
    }
    stream = io.BytesIO()
    savemat(stream, {"tot": source})
    raw = tmp_path / "fig4simple.mat"
    raw.write_bytes(stream.getvalue())
    archive = tmp_path / "source.zip"
    with ZipFile(archive, "w") as z:
        z.writestr("Figure4/fig4simple.mat", stream.getvalue())
    result = lp.load_fig4_rater_scores(archive)
    pd.testing.assert_frame_equal(result, lp.load_fig4_rater_scores(raw))
    assert result.run_index.tolist() == [1, 2, 3, 4] * 2
    assert result.sex.tolist() == ["M"] * 4 + ["F"] * 4
    np.testing.assert_array_equal(result.burst_rater1, matrix.ravel())
    np.testing.assert_array_equal(result.deep_consensus, 0.5)
    np.testing.assert_allclose(result.lynch_deep_auc, [0.3] * 4 + [0.4] * 4)


def test_publisher_supplement_when_available():
    location = os.getenv("LYNCH_DIR")
    if not location or not Path(location).is_dir():
        pytest.skip("Set LYNCH_DIR to the local publisher supplements")
    onsets, ratings, _ = bench.load_lynch(Path(location))
    assert onsets.groupby("event_class").size().to_dict() == {"deep_breath": 35, "burst": 35, "motion": 35}
    assert ratings.shape[0] == 1596
    assert ratings.index.is_unique
    assert ratings.groupby(level=0).size().eq(4).all()
    # Published run-wise human kappas: also catches rearranged voter matrices.
    for kind, target in [("burst", 0.73), ("deep", 0.78)]:
        a, b = ratings[f"{kind}_rater1"], ratings[f"{kind}_rater2"]
        chance = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
        assert ((a == b).mean() - chance) / (1 - chance) == pytest.approx(target, abs=0.015)


@pytest.mark.parametrize("fs", [12.5, 25.0])
@pytest.mark.parametrize("use_template", [False, True])
def test_belt_priors_localise_planted_events(tmp_path, fs, use_template):
    t = np.arange(round(360 * fs)) / fs
    phase = t / 4 - np.clip(t - 108, 0, 8) / 8
    wave = np.sin(2 * np.pi * phase) * (1 + 3 * np.exp(-(((t - 110) / 3) ** 2)))
    elapsed = np.maximum(t - 240, 0)
    wave *= 1 + 4 * (1 - np.exp(-elapsed / 1.5)) * np.exp(-elapsed / 11)
    path = None
    if use_template:
        elapsed = np.maximum(np.arange(36000) / 400 - 30, 0)
        template = (1 - np.exp(-elapsed / 1.5)) * np.exp(-elapsed / 11)
        path = tmp_path / "template.mat"
        savemat(path, {"resp_template_burst_env": np.stack([template, 2 * template])})
    result = lp.respiratory_baseline(wave, fs, path)
    for name, expected in [("deep_breath_prob", 110), ("burst_prob", 240)]:
        values = result[name]
        assert np.isfinite(values).all() and values.max() > 0.01
        assert result["time_s"][values.argmax()] == pytest.approx(expected, abs=5)
    assert result["template"] == ("published" if path else "analytic")


def test_clocks_discovery_and_holds(tmp_path):
    assert [bench.hcp_run_index(f"rfMRI_REST{d}_{p}") for d in (1, 2) for p in ("LR", "RL")] == [1, 2, 3, 4]
    assert bench.hcp_run_index("retest_rfMRI_REST1_LR") is None
    split = tmp_path / "split.csv"
    split.write_text("subject,sample\nfixture-a,confirmation\nfixture-b,discovery\n")
    assert bench.discovery_subjects(split) == {"fixture-b"}
    events = pd.DataFrame(
        {"kind": [f"H{i}" for i in range(1, 7)], "onset_s": np.arange(6) - 1, "end_s": np.arange(6)}
    )
    np.testing.assert_array_equal(bench.holds(events), [[-1, 5]])


def test_maximum_matching_and_distinct_voters():
    left, right = bench.match_events([[8, 8], [0, 0]], [[2, 2], [13, 13]], 7)
    assert set(zip(left, right)) == {(0, 1), (1, 0)}
    voters = [bench.union([[0, 12], [5, 15]]), bench.union([[7, 17]])]
    np.testing.assert_array_equal(bench.union(np.concatenate(voters), 2), [[7, 15]])


def test_ucddb_source_codes_and_unknown_subtype():
    truth = pd.DataFrame(
        {
            "onset_s": [10, 40, 90],
            "end_s": [23, 55, 106],
            "kind": ["respevt:APNEA-C", "respevt:HYP-O", "respevt:PB EVENT"],
        }
    )
    pred = truth.assign(
        event_type=["apnoea_hypopnoea"] * 2 + ["periodic_breathing"],
        censored_reason=None,
        subtype=["central", "unclassified", "periodic"],
    )
    results = bench.Results()
    for unit in ["alpha", "beta"]:
        bench.score_ucddb(truth, SimpleNamespace(events=pred), unit, results, True)
    frame = results.finish()
    assert frame.loc[frame.metric == "dual_rip_accuracy", "value"].item() == 0.5
    assert (frame.loc[frame.metric == "f1", "value"] == 1.0).all()


def test_disclosure_counts_people_and_ranking_ties():
    results = bench.Results()
    for _ in range(15):
        results.add("hcp", "small", "sensitivity", "one-person", 1, 1)
    data = pd.DataFrame(
        [(f"p{i}", "burst", "model", "JDP", i % 2, 0.5, False) for i in range(24)],
        columns=["person", "pattern", "system", "rater", "truth", "score", "present"],
    )
    bench.ranking_metrics(results, data)
    table = results.finish()
    assert "small" not in set(table.comparison)
    assert table.loc[table.metric == "roc_auc", "value"].item() == 0.5
    assert table.loc[table.metric == "pr_auc_average_precision", "value"].item() == 0.5


def test_synthetic_cli(tmp_path):
    pytest.importorskip("neuroresp.events")
    pytest.importorskip("duckdb")
    pytest.importorskip("pyarrow")
    subprocess.run(
        [
            sys.executable,
            "-B",
            str(SCRIPTS / "run_harp_event_benchmark.py"),
            "--synthetic",
            "--out",
            str(tmp_path),
        ],
        check=True,
    )
    summary = json.loads((tmp_path / "event_benchmark_summary.json").read_text())
    table = pd.read_parquet(tmp_path / "event_benchmark_tables.parquet")
    report = (tmp_path / "event_benchmark_report.md").read_text()
    assert set(table.dataset) == set().union(*bench.GROUPS.values())
    assert summary["mode"] == "synthetic" and summary["metrics"] == table.to_dict("records")
    assert set(table.columns) == set(bench.TABLE_COLS)
    assert "fixture" not in json.dumps(summary) and "fixture" not in report
    assert table.loc[table.dataset == "hcp", "n_units"].min() >= 10
    assert {
        "neuroresp vs 4/12",
        "neuroresp vs 6/12",
        "neuroresp vs 9/12",
        "human inter-rater (66 pairs)",
    } <= set(table.comparison)


def test_read_only_duckdb_archive_and_native_channel_scaling(tmp_path):
    duckdb = pytest.importorskip("duckdb")
    pytest.importorskip("pyarrow")
    import os

    # Same relocatable view expression used by HARP. Run from outside the archive root.
    pd.DataFrame(
        {
            "channel": ["belt"],
            "standard_name": ["respiratory_belt"],
            "waveform": ["wave.parquet"],
            "scale": [0.25],
            "offset": [2.0],
            "fs_hz": [8.0],
            "start_s": [-3.0],
            "missing_code": [-999],
        }
    ).to_parquet(tmp_path / "channels.parquet", index=False)
    pd.DataFrame({"belt": [0, 4, -999]}).to_parquet(tmp_path / "wave.parquet", index=False)
    with duckdb.connect(str(tmp_path / "resp_archive.duckdb")) as con:
        con.execute("SET VARIABLE resp_archive_root = ?", [os.fspath(tmp_path)])
        con.execute(
            "CREATE VIEW channels AS SELECT * FROM read_parquet(getvariable('resp_archive_root') || '/channels.parquet')"
        )
    with bench.archive(tmp_path) as con:
        row = next(con.sql("SELECT * FROM channels").df().itertuples())
        wave = bench.read_wave(tmp_path, row)
    np.testing.assert_allclose(wave[0], [2.0, 3.0, np.nan])
    np.testing.assert_allclose(bench.clock(wave), [-3.0, -2.875, -2.75])


def test_psg_consensus_thresholds_and_human_pairs():
    # Six of twelve score a second event. Duplicating a label by one scorer does not add a vote.
    labels = [(f"scorer{i}:Hypopnea", 20.0, 40.0) for i in range(1, 13)]
    labels += [(f"scorer{i}:Mixed apnea", 60.0, 75.0) for i in range(1, 7)]
    labels += [("scorer1:Mixed apnea", 62.0, 72.0), ("scorer12:EEG arousal", 70.0, 72.0)]
    events = pd.DataFrame(labels, columns=["kind", "onset_s", "end_s"])
    results = bench.Results()
    for night in ("a", "b"):
        bench.score_psg(events, np.array([[20, 40], [60, 75]]), night, results)
    tab = results.finish()
    select = tab[tab.metric.eq("f1")].set_index("comparison")
    assert select.loc["neuroresp vs 6/12", "value"] == 1.0
    assert select.loc["neuroresp vs 9/12", "value"] == pytest.approx(2 / 3)
    assert select.loc["human inter-rater (66 pairs)", "n_observations"] == 132


def test_hcp_scan_origin_and_discovery_limit(tmp_path, monkeypatch):
    pytest.importorskip("duckdb")
    pytest.importorskip("pyarrow")
    lookup = bench.synthetic(tmp_path, ["hcp"])
    allowed = {"fixture2", "fixture8"}
    observed = []
    # Offset the trigger on its native clock, independently of the belt's time origin.
    channels = pd.read_parquet(tmp_path / "channels.parquet")
    channels.loc[channels.channel.eq("trigger"), "start_s"] = 2.0
    channels.to_parquet(tmp_path / "channels.parquet", index=False)

    def capture(run, belt, result, anchors, rating, template, results, rankings):
        observed.append(
            (run.participant_id.removeprefix("hcp_"), anchors.onset_s.tolist(), rating is not None)
        )

    monkeypatch.setattr(bench, "hcp_scores", capture)
    monkeypatch.setattr(bench, "run_detector", lambda *args: None)
    table, _ = bench.benchmark(tmp_path, ["hcp"], lookup, allowed, 60, hcp_limit=1)
    assert len(observed) == 1 and observed[0][0] in allowed
    assert observed[0][1:] == ([67.0, 77.0, 27.0], True)
    assert table.empty
