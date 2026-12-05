"""Chest-wall states preserve DC holds and remain separate from airway timing."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure
from matplotlib.image import imread
from scipy.stats import spearmanr

from neuroresp import BeltStateConfig, analyse_airflow, segment_belt_states
from neuroresp.belt import clean_belt, load_bids_physio
from neuroresp.cli import main


FS = 100


def trapezoid(seconds=60):
    t = np.arange(seconds * FS) / FS
    x = np.interp(t % 4, [0, 1.2, 1.8, 3.2, 4], [0, 1, 1, 0, 0])
    return t, x


def test_four_durations_and_fractions():
    t, x = trapezoid()
    noise = np.random.default_rng(73).standard_normal(len(x))
    estimates = []
    for amplitude in (0., .0025, .005, .01):
        states = segment_belt_states(x + amplitude*noise, FS, start_time=-2.)
        c = states.cycles
        assert len(c) >= 12
        np.testing.assert_allclose(c.cycle_s, 4, atol=.1)
        np.testing.assert_allclose(c.inst_rate_bpm, 15, atol=.4)
        durations = c[["expansion_s", "recoil_s", "peak_dwell_s", "trough_dwell_s"]]
        # The smoothed slope boundaries have an expected three-grid-step bias
        # on these artificial sharp corners, regardless of the noise level.
        np.testing.assert_allclose(durations.median(), [1.2, 1.4, .6, .8], atol=.31)
        estimates.append(durations.median().to_numpy())
        np.testing.assert_allclose(c.peak_dwell_fraction, c.peak_dwell_s / c.cycle_s)
        np.testing.assert_allclose(c.trough_dwell_fraction, c.trough_dwell_s / c.cycle_s)
        np.testing.assert_allclose(c.expansion_recoil_ratio, c.expansion_s / c.recoil_s)
    assert np.max(np.abs(np.diff(estimates, axis=0))) <= .1 + 1e-9
    assert states.time_s[0] == -2
    assert set(states.states) == {-1, 0, 1, 2, 999}
    assert states.summary["state_semantics"] == "chest_wall_movement"
    assert states.summary["n_state_cycles"] == len(c)
    assert states.summary["n_state_segments"] == 1
    assert states.summary["known_state_fraction"] > .95
    reversed_states = segment_belt_states(-(x+.01*noise), FS, start_time=-2.,
                                          config=BeltStateConfig(polarity=-1))
    np.testing.assert_array_equal(states.states, reversed_states.states)
    np.testing.assert_allclose(states.signal, reversed_states.signal)
    np.testing.assert_allclose(states.cleaned, reversed_states.cleaned)


def test_antialias_high_rate_belt():
    fs = 500
    t = np.arange(60 * fs) / fs
    x = np.interp(t % 4, [0, 1.2, 1.8, 3.2, 4], [0, 1, 1, 0, 0])
    clean = segment_belt_states(x, fs)
    noisy = segment_belt_states(x + .1*np.sin(2*np.pi*52*t), fs)
    # Check suppression in the resampled contour as well as exact parity of
    # cycle rate and dwell timing; no 2 Hz alias masquerading as movement.
    np.testing.assert_allclose(noisy.signal[10:-10], clean.signal[10:-10], atol=.001)
    columns = ["cycle_s", "inst_rate_bpm", "peak_dwell_s", "trough_dwell_s"]
    np.testing.assert_allclose(noisy.cycles[columns], clean.cycles[columns], atol=1e-9)
    np.testing.assert_allclose(noisy.cycles.inst_rate_bpm, 15, atol=1e-9)
    np.testing.assert_allclose(noisy.cycles[["peak_dwell_s", "trough_dwell_s"]].median(),
                               [.6, .8], atol=.31)


def test_dc_holds_and_explicit_rails():
    t, x = trapezoid()
    _, _, _, ac = clean_belt(x, FS)
    assert ac["rail_clipped"][x == 1].all()
    resp, _, summary, dc = clean_belt(x, FS, states=True, dc_coupled=True, polarity_known="true")
    assert not dc["rail_clipped"].any()
    assert summary["belt_states"]["peak_dwell_s"] == pytest.approx(.6, abs=.31)
    assert resp.belt_states.summary == summary["belt_states"]
    # The timing QC retains empirical clipping, but state analysis ignores it.
    single, _, _, ac_states = clean_belt(x, FS, states=True, polarity_known="true")
    np.testing.assert_array_equal(ac_states["rail_clipped"], ac["rail_clipped"])
    pd.testing.assert_frame_equal(single.belt_states.cycles, resp.belt_states.cycles)
    clipped, _, _, rails = clean_belt(x, FS, dc_coupled=True, states=True, upper_rail=1., polarity_known="true")
    assert rails["rail_clipped"][x == 1].all()
    assert not rails["rail_clipped"][x == 0].any()
    grid = clipped.belt_states.time_s
    plateau = (grid % 4 > 1.25) & (grid % 4 < 1.75)
    assert (clipped.belt_states.states[plateau] == 999).all()
    assert np.isnan(clipped.belt_states.cleaned[plateau]).all()
    ac_clipped, _, _, _ = clean_belt(x, FS, states=True, upper_rail=1., polarity_known="true")
    assert np.isnan(ac_clipped.belt_states.cleaned[plateau]).all()


@pytest.mark.parametrize("gap_kind", ["mask", "nan", "timestamp", "sub-grid"])
def test_gap_splits_segments(gap_kind):
    t, x = trapezoid()
    gap = (t >= 28) & (t < 30)
    if gap_kind == "sub-grid":
        gap = (t >= 28.02) & (t < 28.03)
    if gap_kind in ("mask", "sub-grid"):
        state = segment_belt_states(x, FS, observed=~gap)
    elif gap_kind == "nan":
        state = segment_belt_states(np.where(gap, np.nan, x), FS)
    else:
        state = segment_belt_states(x[~gap], FS, time_s=t[~gap])
    assert state.cycles.segment.nunique() == 2
    assert not ((state.cycles.start_s < t[gap].max()) &
                (state.cycles.end_s > t[gap].min())).any()
    assert np.isnan(state.cleaned[(state.time_s > 28) & (state.time_s < 30)]).any()
    assert (state.runs.loc[state.runs.state == 999, "segment"] == -1).all()


def test_loose_sensor_and_empty_summary():
    t, x = trapezoid()
    x[(t >= 25) & (t < 35)] = .5
    resp, _, _, masks = clean_belt(x, FS, states=True, dc_coupled=True, polarity_known="true")
    assert masks["loose_belt"][(t > 26) & (t < 34)].all()
    assert resp.belt_states.summary["n_state_segments"] == 2
    empty = segment_belt_states(np.full_like(x, np.nan), FS)
    assert empty.cycles.empty
    assert empty.summary["n_state_cycles"] == 0
    assert empty.summary["known_state_fraction"] == 0
    assert empty.summary["expansion_s"] is None


def test_interruption_is_not_an_extra_cycle():
    t = np.arange(60 * FS) / FS
    knots = [0, .8, 1.4, 2.2, 2.8, 3.6, 4.2, 5, 5.8]
    x = np.interp(t % 5.8, knots, [0, .5, .5, 1, 1, .5, .5, 0, 0])
    state = segment_belt_states(x, FS)
    c = state.cycles
    assert len(c) >= 8
    np.testing.assert_allclose(c.cycle_s, 5.8, atol=.1)
    for key, expected in (("expansion_interruption_s", .6), ("recoil_interruption_s", .6),
                          ("peak_dwell_s", .6), ("trough_dwell_s", .8)):
        np.testing.assert_allclose(c[key], expected, atol=.31)
        assert (c[key] > 0).all()
    # Active and flat times partition the cycle, without counting resumed
    # expansion twice.
    np.testing.assert_allclose(c.expansion_s+c.peak_dwell_s+c.expansion_interruption_s,
                               2.8, atol=.1)
    np.testing.assert_allclose(c.recoil_s+c.trough_dwell_s+c.recoil_interruption_s,
                               3.0, atol=.1)
    flat = state.runs[state.runs.state.isin([0, 2])]
    assert {"expansion_interruption", "recoil_interruption", "peak_dwell", "trough_dwell"} <= set(flat.context)
    assert flat.state_name.equals(flat.context)


def test_polarity_guard():
    _, x = trapezoid()
    for polarity in ("false", "unknown"):
        with pytest.raises(ValueError, match="known polarity"):
            segment_belt_states(x, FS, polarity_known=polarity)
        with pytest.raises(ValueError, match="known polarity"):
            clean_belt(x, FS, states=True, polarity_known=polarity)
    with pytest.raises(ValueError, match="known polarity"):
        clean_belt(x, FS, states=True)
    resp, breaths, summary, _ = clean_belt(x, FS)
    assert resp.belt_states is None
    assert summary["polarity_known"] == "unknown"
    assert set(breaths["polarity_known"]) == {"unknown"}


def test_dual_band_and_cli_states(tmp_path, monkeypatch):
    t, x = trapezoid()
    chest, abdomen = 123 + .6*x, -45 + .4*x
    chest[(t >= 28) & (t < 29)] = np.nan
    path = tmp_path / "rip.csv"
    pd.DataFrame({"chest": chest, "abdomen": abdomen}).to_csv(path, index=False)
    combined, _, _, metadata = load_bids_physio(path, column="chest", fs=FS, second_column="abdomen")
    expected = chest - np.nanmedian(chest) + abdomen - np.nanmedian(abdomen)
    np.testing.assert_allclose(combined, expected, atol=1e-12)
    assert metadata["SecondColumn"] == "abdomen"
    with pytest.raises(ValueError, match="distinct"):
        load_bids_physio(path, column="chest", fs=FS, second_column="chest")
    save = Figure.savefig

    def check_figure(fig, *args, **kwargs):
        _, trace, _, card = fig.axes[:4]
        assert {"Peak dwell", "Trough dwell", "Timing peaks", "Timing troughs"} <= {
            artist.get_label() for artist in trace.collections}
        contour = next(line for line in trace.lines if line.get_label() == "Chest-wall contour")
        span = contour.get_xdata() % 4
        plateau = contour.get_ydata()[(span > 1.3) & (span < 1.7)]
        assert np.nanstd(plateau) < .02
        labels = [item.get_text() for item in card.texts]
        assert labels[labels.index("Peak dwell share") + 1] == "7.5%"
        assert labels[labels.index("Trough dwell share") + 1] == "12.5%"
        assert all(c.get_zorder() == 3 for c in trace.collections
                   if c.get_label() in {"Timing peaks", "Timing troughs"})
        return save(fig, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", check_figure)
    out = tmp_path / "states"
    assert main(["belt", str(path), "--column", "chest", "--second-column", "abdomen",
                 "--fs", str(FS), "--states", "--dc-coupled", "--polarity-known", "true",
                 "--out", str(out)]) == 0
    cycles = pd.read_csv(out / "belt_states.tsv", sep="\t")
    runs = pd.read_csv(out / "belt_state_runs.tsv", sep="\t")
    assert cycles.segment.nunique() == 2
    assert cycles.peak_dwell_s.median() == pytest.approx(.6, abs=.31)
    assert "uncertain" in set(runs.state_name)
    summary = json.loads((out / "summary.json").read_text())
    meta = json.loads((out / "metadata.json").read_text())
    assert meta["dc_coupled"] and meta["belt_columns"] == ["chest", "abdomen"]
    assert meta["belt_states"]["state_semantics"] == "chest_wall_movement"
    assert summary["belt_states"]["n_state_cycles"] == len(cycles)
    assert summary["clip_fraction"] == 0
    assert summary["dual_band_correlation"] == pytest.approx(1.)
    assert summary["dual_band_negative_correlation"] is False
    image = imread(out / "qc.png")
    assert image.shape[:2] == (1512, 2160)
    assert image.std() > .04
    default = tmp_path / "default"
    assert main(["belt", str(path), "--column", "chest", "--fs", str(FS), "--no-plot",
                 "--out", str(default)]) == 0
    assert not (default / "belt_states.tsv").exists()
    assert "belt_states" not in json.loads((default / "summary.json").read_text())


def test_dual_band_no_overlap_and_negative_correlation(tmp_path):
    t, x = trapezoid()
    path = tmp_path / "rip.csv"
    pd.DataFrame({"chest": np.where(t < 30, x, np.nan),
                  "abdomen": np.where(t >= 30, x, np.nan)}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="no jointly finite samples"):
        load_bids_physio(path, column="chest", fs=FS, second_column="abdomen")
    pd.DataFrame({"chest": 12 + x, "abdomen": -5 - .4*x}).to_csv(path, index=False)
    out = tmp_path / "inverted"
    assert main(["belt", str(path), "--column", "chest", "--second-column", "abdomen",
                 "--fs", str(FS), "--no-plot", "--out", str(out)]) == 0
    summary = json.loads((out / "summary.json").read_text())
    qc = json.loads((out / "metadata.json").read_text())["qc"]
    for data in (summary, qc):
        assert data["dual_band_negative_correlation"] is True
        assert data["dual_band_correlation"] == pytest.approx(-1.)


def test_long_holds_loose_min_s(tmp_path):
    t = np.arange(70*FS)/FS
    x = np.interp(t % 10, [0, 1.5, 6.5, 8, 10], [0, 1, 1, 0, 0])
    default, _, _, masks = clean_belt(x, FS, states=True, dc_coupled=True, polarity_known="true")
    assert masks["loose_belt"].any()
    assert default.belt_states.cycles.empty
    for minimum in (8, 0, -1):
        resp, _, _, masks = clean_belt(x, FS, states=True, dc_coupled=True, loose_min_s=minimum,
                                       polarity_known="true")
        assert not masks["loose_belt"].any()
        assert resp.belt_states.summary["peak_dwell_s"] == pytest.approx(5., abs=.31)
    path = tmp_path / "hold.csv"
    pd.DataFrame({"belt": x}).to_csv(path, index=False)
    out = tmp_path / "holds"
    assert main(["belt", str(path), "--fs", str(FS), "--states", "--dc-coupled",
                 "--polarity-known", "true", "--loose-min-s", "0", "--no-plot", "--out", str(out)]) == 0
    summary = json.loads((out / "summary.json").read_text())
    assert summary["loose_fraction"] == 0
    assert summary["belt_states"]["peak_dwell_s"] == pytest.approx(5., abs=.31)
    # Disabling loose detection still excludes explicit saturation from both
    # state segmentation and timing coverage for long rail runs.
    resp, _, _, masks = clean_belt(x, FS, states=True, dc_coupled=True,
                                  loose_min_s=0, upper_rail=1., polarity_known="true")
    assert not masks["observed"][x == 1].any()
    plateau = (resp.belt_states.time_s % 10 > 2) & (resp.belt_states.time_s % 10 < 6)
    assert (resp.belt_states.states[plateau] == 999).all()


@pytest.mark.realdata
def test_cpap_normal_to_deep_within_person():
    root = Path("/Users/sl/projects/breathalyse/data/raw/pressure-flow-circum-cpap-legacy/processed-data")
    if not all((root / f"0cmH2O_{mode}").is_dir() for mode in ("norm", "deep")):
        pytest.skip("Breathalyse CPAP recordings not staged")
    rows = []
    for normal in sorted((root / "0cmH2O_norm").glob("*.csv")):
        deep = root / "0cmH2O_deep" / normal.name.replace("_norm_", "_deep_")
        if not deep.is_file():
            continue
        conditions = []
        for path in (normal, deep):
            d = pd.read_csv(path)
            fs = 1 / np.median(np.diff(d["Time [s]"]))
            chest, abdomen = d["Chest [mm]"].to_numpy(), d["Abd [mm]"].to_numpy()
            flow = analyse_airflow(d["Flow [L/s]"], fs, calibrated=True, baseline="none")["breaths"]
            dual = chest - np.nanmedian(chest) + abdomen - np.nanmedian(abdomen)
            summaries = [segment_belt_states(x, fs).summary for x in (chest, dual)]
            conditions.append([flow.ti_s.median(), flow.exp_pause_s.median()] +
                              [s[key] for s in summaries for key in ("expansion_s", "trough_dwell_s")])
        rows.append(np.asarray(conditions[1], float) - np.asarray(conditions[0], float))
    deltas = np.asarray(rows)
    assert len(deltas) >= 10
    assert np.isfinite(deltas).all(axis=1).sum() >= 10
    for expansion, dwell in ((2, 3), (4, 5)):
        assert spearmanr(deltas[:, 0], deltas[:, expansion], nan_policy="omit").statistic > .6
        assert spearmanr(deltas[:, 1], deltas[:, dwell], nan_policy="omit").statistic > .4
