"""Event consistency, sensor physics and belt-to-denoise integration."""

import json

import numpy as np
import pandas as pd
import pytest
from scipy.signal import sawtooth

from neuroresp.belt import clean_belt, detect_belt_clipping, detect_loose_belt, load_bids_physio
from neuroresp.breaths import detect_turning_points, segment_breaths, summarize_respiration
from neuroresp.cli import main
from neuroresp.io import load_resp_csv, write_extraction_outputs
from neuroresp.signal import process_extraction
from neuroresp.types import Acquisition, ExtractionResult


def test_brisk_mri_breaths_match_exported_tracker(tmp_path):
    fs, hz = 12, 0.60
    t = np.arange(240 * fs) / fs
    x = np.sin(2 * np.pi * hz * t)
    peaks, troughs = detect_turning_points(x, t, fs)
    assert len(peaks) == len(troughs) == 144
    acq = Acquisition(1.0, "k", "j", tuple(np.arange(fs)/fs), tuple((i,) for i in range(fs)),
                      2, 1, 0, 1, 240, fs, 1, "single_band_2d")
    result = ExtractionResult(acq, "synthetic", "median",
                              pd.DataFrame(dict(pe_mm=x, time_s=t, stack=np.arange(len(t)) % fs)))
    resp = process_extraction(result, band_hz=(0.10, 0.8))
    paths = write_extraction_outputs(tmp_path, result, resp, "sub-01_task-rest")
    tracker = pd.read_csv(paths["respiration_csv"])
    cycles = pd.read_csv(paths["breaths_tsv"], sep="\t")
    assert len(cycles) >= 140
    for column, event in (("start_s", "trough"), ("end_s", "trough"), ("mid_turning_s", "peak")):
        assert set(cycles[column]) <= set(tracker.loc[tracker[event], "time_s"])
    assert cycles.rise_fraction.isna().all()
    stats = json.loads(paths["summary_json"].read_text())
    assert stats["cycle_rate_median_bpm"] == pytest.approx(36)
    assert stats["ie_ratio_median"] is None


def test_belt_clipping_and_loose_strap_are_distinct():
    fs = 100
    t = np.arange(90 * fs) / fs
    normal = np.sin(2 * np.pi * 0.25 * t)
    assert not detect_belt_clipping(normal, fs).any()
    x = np.clip(normal, -0.76, 0.76)
    x[(t >= 30) & (t < 40)] = 0.0
    rail = detect_belt_clipping(x, fs)
    np.testing.assert_array_equal(rail, np.abs(x) == 0.76)
    loose = detect_loose_belt(x, fs)
    assert loose[(t >= 31) & (t < 39)].all()
    assert not loose[t < 28].any()
    resp, _, stats, masks = clean_belt(x, fs)
    assert np.isnan(resp.phase_rad[(t >= 31) & (t < 39)]).all()
    np.testing.assert_array_equal(masks["rail_clipped"], rail)
    assert not np.any(masks["loose_belt"] & rail)
    assert stats["n_breaths"] > 10 and stats["depth_valid"] is False
    for key in ("excursion_median", "slow_depth_share", "sigh_rate_per_min", "amp_lsd"):
        assert stats[key] is None
    y = np.linspace(-0.8, 0.8, 100)
    y[10:18] = 1
    y[50:57] = 1
    assert detect_belt_clipping(y, fs)[10:18].all()
    assert not detect_belt_clipping(y, fs)[50:57].any()
    assert detect_belt_clipping(y, fs, upper_rail=1)[50:57].all()


def test_segment_safe_timing_and_sensor_switch():
    fs = 20
    t = np.arange(120 * fs) / fs
    t[t >= 30] += 1
    quiet = (t >= 50) & (t < 57)
    observed = ~((t >= 80) & (t < 90))
    x = np.sin(2 * np.pi * 0.25 * t)
    cycles = segment_breaths(x, t, fs, quiet=quiet, observed=observed)
    assert cycles.segment.nunique() == 4
    for split in [30, 52, 85]:
        assert not ((cycles.start_s < split) & (cycles.end_s > split)).any()

    # Sensor A returns after sensor B using the same local segment number.
    durations = np.repeat([3., 6., 4.], 6)
    ends = durations.cumsum()
    cycles = pd.DataFrame(dict(start_s=ends - durations, end_s=ends, duration_s=durations,
                               excursion=np.arange(1., 19), rise_fraction=np.nan, segment=0,
                               source=np.repeat(["belt", "mri", "belt"], 6)))
    stats = summarize_respiration(cycles, mixed_units=True)
    assert stats["n_segments"] == 3
    assert stats["duration_rmssd_s"] == stats["innov_sd_ar1_s"] == 0
    assert stats["slow_interval_share"] is stats["slow_depth_share"] is None
    assert stats["depth_valid"] is False and stats["excursion_median"] is None


def test_slow_interval_and_depth_share_and_sigh_exposure():
    d, t = [], 0.
    while t < 600:
        d.append(3 + 0.4 * np.sin(2 * np.pi * 0.03 * t))
        t += d[-1]
    d = np.array(d)
    start = d.cumsum() - d
    depth = 1 + 0.2 * np.sin(2 * np.pi * 0.03 * start)
    df = pd.DataFrame(dict(start_s=start, end_s=start + d, duration_s=d, excursion=depth,
                           rise_fraction=np.nan, source="belt", segment=0))
    stats = summarize_respiration(df)
    assert stats["slow_interval_share"] > 0.9
    assert stats["slow_depth_share"] > 0.9
    df.loc[10, "excursion"] = 3
    observed = np.ones(610, bool)
    observed[-10:] = False
    quiet = np.zeros(610, bool)
    quiet[20:25] = quiet[120:130] = True
    stats = summarize_respiration(df, observed_mask=observed, stillness_mask=quiet, fs=1)
    assert stats["sigh_rate_per_min"] == pytest.approx(0.1)
    assert stats["stillness_bouts"] == 2
    assert stats["stillness_fraction"] == pytest.approx(15 / 600)


def test_slow_belt_cycles_follow_fundamental():
    fs = 50
    t = np.arange(300 * fs) / fs
    phase = 2 * np.pi * (4.6 / 60) * t
    x = np.sin(phase) + 0.15 * np.sin(2 * phase)
    _, cycles, stats, _ = clean_belt(x, fs)
    assert len(cycles) == 22  # 23 periods, with a partial cycle at each end
    assert stats["cycle_rate_median_bpm"] == pytest.approx(4.6, abs=0.05)


def test_shape_defaults_to_direct_airflow_with_known_polarity():
    fs = 50
    t = np.arange(120 * fs) / fs
    x = sawtooth(2 * np.pi * 0.25 * t, width=0.3)
    _, cycles, stats, _ = clean_belt(x, fs)
    assert cycles.rise_fraction.isna().all()
    assert stats["rise_fraction_median"] is stats["ie_ratio_median"] is None
    # This asymmetric cycle represents volume integrated from direct airflow.
    air = segment_breaths(x, t, fs, source="airflow", polarity_known="true", lowpass_waveform=x)
    air_stats = summarize_respiration(air, polarity_known="true")
    assert air_stats["rise_fraction_median"] == pytest.approx(0.30, abs=0.01)
    assert air_stats["ie_ratio_median"] == pytest.approx(0.3 / 0.7, abs=0.02)
    assert summarize_respiration(air, polarity_known="false")["ie_ratio_median"] is None
    for source in ("belt", "mri", "motion", "ecg", "chpi"):
        neutral = segment_breaths(x, t, fs, source=source, polarity_known="true", lowpass_waveform=x)
        assert neutral.rise_fraction.isna().all()
        # Ignore pre-existing values in cycle tables written by older versions.
        assert summarize_respiration(air.assign(source=source), polarity_known="true")["ie_ratio_median"] is None
    for polarity, shape in (("true", None), ("false", x)):
        neutral = segment_breaths(x, t, fs, source="airflow", polarity_known=polarity, lowpass_waveform=shape)
        assert neutral.rise_fraction.isna().all()
    _, cycles, stats, _ = clean_belt(x, fs, compute_shape=True, polarity_known="true")
    assert cycles.rise_fraction.notna().any()
    assert stats["ie_ratio_median"] == pytest.approx(0.3 / 0.7, abs=0.08)
    _, unknown_cycles, unknown_stats, _ = clean_belt(x, fs, compute_shape=True)
    assert unknown_cycles.rise_fraction.isna().all()
    assert unknown_stats["polarity_known"] == "unknown"


def test_physio_bids_inheritance_and_plain_text(tmp_path):
    (tmp_path / "dataset_description.json").write_text("{}")
    (tmp_path / "task-rest_physio.json").write_text(json.dumps(
        dict(SamplingFrequency=20, StartTime=-2, Columns=["cardiac", "respiratory"])))
    func = tmp_path / "sub-01" / "func"
    func.mkdir(parents=True)
    path = func / "sub-01_task-rest_physio.tsv.gz"
    pd.DataFrame([[1, 10], [2, 20]]).to_csv(path, sep="\t", header=False, index=False)
    path.with_name("sub-01_task-rest_physio.json").write_text('{"StartTime": -1}')
    x, fs, start, _ = load_bids_physio(path)
    np.testing.assert_array_equal(x, [10, 20])
    assert (fs, start) == (20, -1)
    text = tmp_path / "trace.txt"
    np.savetxt(text, x)
    np.testing.assert_array_equal(load_bids_physio(text, fs=50)[0], x)


def test_belt_to_denoise_cli_roundtrip(tmp_path):
    fs = 20
    t = np.arange(100 * fs) / fs
    path = tmp_path / "sub-01_task-rest_physio.tsv.gz"
    pd.DataFrame({"respiratory": np.sin(2 * np.pi * 0.24 * t)}).to_csv(
        path, sep="\t", header=False, index=False)
    path.with_name("sub-01_task-rest_physio.json").write_text(json.dumps(dict(
        SamplingFrequency=fs, StartTime=-1, Columns=["respiratory"], respiratory={"Units": "V"})))
    out = tmp_path / "belt"
    assert main(["belt", str(path), "--out", str(out), "--no-plot"]) == 0
    resp = load_resp_csv(out / "respiration.csv")
    assert resp.time_s[0] == -1 and len(resp.peaks_idx) >= 22
    bids = out / "sub-01_task-rest_desc-belt_physio.tsv.gz"
    x, rate, start, meta = load_bids_physio(bids)
    np.testing.assert_allclose(x, resp.respiration)
    assert (rate, start, meta["respiratory"]["Units"]) == (fs, -1, "V")
    from neuroresp import __version__
    summary = json.loads((out / "summary.json").read_text())
    assert summary["n_breaths"] >= 21
    assert summary["units"] == "V"
    assert summary["polarity_known"] == "unknown"
    assert summary["neuroresp_version"] == __version__
    assert (out / "breaths.tsv").is_file()
    confounds = tmp_path / "confounds.tsv"
    assert main(["denoise", str(out / "respiration.csv"), "--out-confounds", str(confounds),
                 "--tr", "2", "--n-volumes", "40", "--slow", "rv,rvt"]) == 0
    data = pd.read_csv(confounds, sep="\t")
    assert len(data) == 40 and np.isfinite(data.to_numpy()).all()


@pytest.mark.parametrize("level", [0., -2., 2.])
@pytest.mark.parametrize("seconds", [4, 20])
def test_sustained_belt_loss_is_unobserved(level, seconds):
    fs = 50
    t = np.arange(100 * fs) / fs
    x = np.sin(2 * np.pi * 0.25 * t)
    gap = (t >= 40) & (t < 40 + seconds)
    brief = (t >= 20) & (t < 20.5)
    x[gap] = level
    x[brief] = 2
    resp, breaths, stats, masks = clean_belt(x, fs, lower_rail=-2, upper_rail=2)
    assert not masks["observed"][gap].any()
    assert masks["observed"][brief].all() and masks["rail_clipped"][brief].all()
    assert np.isfinite(resp.phase_rad[brief]).all()
    for series in (resp.raw_pe_mm, resp.respiration, resp.respiration_z,
                   resp.phase_rad, resp.rv_amp, resp.rvt):
        assert np.isnan(series[gap]).all()
    assert not (gap[np.r_[resp.peaks_idx, resp.troughs_idx]]).any()
    assert not ((breaths.start_s < 40 + seconds) & (breaths.end_s >= 40)).any()
    assert np.isfinite(resp.rvt[(t > 70) & (t < 95)]).all()
    assert stats["clip_fraction"] == pytest.approx(
        masks["rail_clipped"][masks["observed"]].mean())


def test_explicit_rails_replace_empirical_rails_per_side():
    fs = 50
    t = np.arange(60 * fs) / fs
    x = np.rint(20 * np.sin(2 * np.pi * 0.25 * t))
    empirical = detect_belt_clipping(x, fs)
    assert empirical[x == -20].any() and empirical[x == 20].any()
    assert not detect_belt_clipping(x, fs, lower_rail=-128, upper_rail=127).any()
    np.testing.assert_array_equal(detect_belt_clipping(x, fs, lower_rail=-128), empirical & (x > 0))
    np.testing.assert_array_equal(detect_belt_clipping(x, fs, upper_rail=127), empirical & (x < 0))


def test_belt_exports_only_bandpass_timing_events(tmp_path):
    fs = 50
    t = np.arange(120 * fs) / fs
    x = np.sin(2 * np.pi * 0.20 * t) + 0.8 * np.sin(2 * np.pi * 1.25 * t)
    path = tmp_path / "two-tones.csv"
    pd.DataFrame({"respiratory": x}).to_csv(path, index=False)
    out = tmp_path / "clean"
    assert main(["belt", str(path), "--out", str(out), "--fs", str(fs), "--no-plot"]) == 0
    resp = load_resp_csv(out / "respiration.csv")
    cycles = pd.read_csv(out / "breaths.tsv", sep="\t")
    peaks, troughs = detect_turning_points(resp.respiration, resp.time_s, fs)
    np.testing.assert_array_equal(resp.peaks_idx, peaks)
    np.testing.assert_array_equal(resp.troughs_idx, troughs)
    np.testing.assert_allclose(cycles.start_s, resp.time_s[troughs[:-1]])
    np.testing.assert_allclose(cycles.end_s, resp.time_s[troughs[1:]])
    interior_peaks = peaks[(peaks > troughs[0]) & (peaks < troughs[-1])]
    np.testing.assert_allclose(cycles.mid_turning_s, resp.time_s[interior_peaks])
    assert 60 / cycles.duration_s.mean() == pytest.approx(12, abs=0.3)


def test_clean_belt_default_band_limits_ar1_ringing():
    from phrenic import simulate_respiration

    s = simulate_respiration(
        duration_s=300.0, fs=50.0, model="mechanics", preset="quiet_rest",
        rate_bpm=18.0, rate_sd_bpm=2.2, vt_l=0.48, vt_cv=0.10,
        ar1_phi=0.10, ar1_phi_depth=0.45, drift_amp_frac=0.04,
        noise_level=0.01, seed=11,
    )
    td = s["truth"]["duration_s"].to_numpy()
    true_ar1 = float(np.corrcoef(td[:-1], td[1:])[0, 1])
    _, b_new, _, _ = clean_belt(s["rip_volume"], s["fs"], dc_coupled=True)
    _, b_old, _, _ = clean_belt(s["rip_volume"], s["fs"], band_hz=(0.05, 0.50), dc_coupled=True)
    d_new = b_new["duration_s"].to_numpy()
    d_old = b_old["duration_s"].to_numpy()
    ar1_new = float(np.corrcoef(d_new[:-1], d_new[1:])[0, 1])
    ar1_old = float(np.corrcoef(d_old[:-1], d_old[1:])[0, 1])
    assert abs(ar1_new - true_ar1) < abs(ar1_old - true_ar1)
    assert abs(ar1_new - true_ar1) < 0.08


def test_amp_lsd_uses_contiguous_within_segment_log_ratios_and_exposes_amp_log_sd():
    # Segment 0: [1, 2, 1] -> log ratios |log 2|, |log 0.5| = log(2).
    # Segment 1: [10, 20] -> log ratio |log 2| = log(2); cross-segment jump 1->10 must be excluded.
    breaths = pd.DataFrame({
        "start_s": [0.0, 4.0, 8.0, 20.0, 24.0],
        "mid_turning_s": [2.0, 6.0, 10.0, 22.0, 26.0],
        "end_s": [4.0, 8.0, 12.0, 24.0, 28.0],
        "duration_s": [4.0, 4.0, 4.0, 4.0, 4.0],
        "inst_rate_bpm": [15.0] * 5,
        "excursion": [1.0, 2.0, 1.0, 10.0, 20.0],
        "rise_fraction": [0.5] * 5,
        "source": ["belt"] * 5,
        "segment": [0, 0, 0, 1, 1],
        "polarity_known": ["true"] * 5,
    })
    summary = summarize_respiration(breaths, polarity_known="true")
    assert np.isclose(summary["amp_lsd"], np.log(2.0), atol=1e-12)
    expected_log_sd = float(np.std(np.log([1.0, 2.0, 1.0, 10.0, 20.0]), ddof=1))
    assert np.isclose(summary["amp_log_sd"], expected_log_sd, atol=1e-12)
    assert summary["amp_log_sd"] > summary["amp_lsd"]


def test_load_bids_physio_autodetects_respiration_belt_column(tmp_path):
    tsv = tmp_path / "sub-01_task-rest_physio.tsv.gz"
    js = tmp_path / "sub-01_task-rest_physio.json"
    pd.DataFrame({"c": [1, 2, 3, 4], "r": [0.1, 0.2, 0.1, 0.0]}).to_csv(
        tsv, sep="	", header=False, index=False
    )
    js.write_text(json.dumps({"SamplingFrequency": 50.0, "StartTime": 0.0, "Columns": ["cardiac", "respiration belt"]}))
    trace, fs, start, meta = load_bids_physio(tsv)
    assert fs == 50.0 and start == 0.0
    assert meta["SelectedColumn"] == "respiration belt"
    np.testing.assert_allclose(trace, [0.1, 0.2, 0.1, 0.0])


def test_bids_tsv_preserves_empty_channels_and_blank_clock_rows(tmp_path):
    import gzip
    from neuroresp.belt import load_bids_physio

    for suffix in (".tsv", ".tsv.gz"):
        path = tmp_path / ("sub-01_physio" + suffix)
        data = b"0\t1\n\t2\n\n3\t4\n"
        path.write_bytes(gzip.compress(data) if suffix.endswith(".gz") else data)
        side = tmp_path/"sub-01_physio.json"
        side.write_text('{"SamplingFrequency": 10, "Columns": ["cardiac", "respiratory"]}')
        raw, fs, start, _ = load_bids_physio(path)
        np.testing.assert_allclose(raw, [1, 2, np.nan, 4])
        assert fs == 10 and start == 0


def test_planted_sigh_censored_by_rare_belt_clipping(tmp_path):
    fs = 50
    t = np.arange(300 * fs) / fs
    x = (1 - np.cos(2 * np.pi * 0.25 * t)) / 2
    x[(t >= 120) & (t < 124)] *= 3
    _, full, clean, _ = clean_belt(x, fs, lower_rail=-10, upper_rail=10)
    assert clean["sigh_rate_per_min"] == 0.2
    assert not full.clipped.any()
    raw = np.minimum(x, 1.5)
    _, breaths, summary, _ = clean_belt(raw, fs, lower_rail=-10, upper_rail=1.5)
    assert summary["clip_fraction"] < 0.01
    assert summary["n_clipped_cycles"] == 1
    assert summary["clipped_cycle_fraction"] == pytest.approx(1 / len(breaths))
    assert breaths.loc[breaths.clipped, "start_s"].iloc[0] < 122
    assert breaths.loc[breaths.clipped, "end_s"].iloc[0] > 122
    assert summary["depth_valid"] is True  # Valid for the remaining clean depths.
    assert summary["amp_log_sd"] == pytest.approx(np.log(breaths.loc[~breaths.clipped, "excursion"]).std(ddof=1))
    assert summary["sigh_rate_censored"] is True
    assert summary["sigh_rate_per_min"] is None
    path = tmp_path / "belt.csv"
    pd.DataFrame({"respiratory": raw}).to_csv(path, index=False)
    out = tmp_path / "out"
    assert main(["belt", str(path), "--fs", "50", "--lower-rail", "-10", "--upper-rail", "1.5",
                 "--out", str(out), "--no-plot"]) == 0
    assert pd.read_csv(out / "breaths.tsv", sep="\t").clipped.sum() == 1
    assert json.loads((out / "summary.json").read_text())["sigh_rate_per_min"] is None


@pytest.mark.parametrize("collision", ["raw", "sidecar", "symlink", "states", "qc"])
def test_belt_does_not_overwrite_inputs(tmp_path, capsys, collision):
    raw = tmp_path / ("respiration.csv" if collision == "raw" else "raw.csv")
    pd.DataFrame({"respiratory": np.sin(2*np.pi*.25*np.arange(120*25)/25)}).to_csv(raw, index=False)
    args = ["--fs", "25", "--no-plot"]
    if collision == "sidecar":
        side = tmp_path / "metadata.json"
        side.write_text('{"SamplingFrequency": 25}')
        args += ["--sidecar", str(side)]
    elif collision == "symlink":
        (tmp_path / "respiration.csv").symlink_to(raw)
    elif collision in ("states", "qc"):
        (tmp_path / ("belt_states.tsv" if collision == "states" else "qc.png")).symlink_to(raw)
        if collision == "states":
            args += ["--states"]
        else:
            args.remove("--no-plot")
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    with pytest.raises(SystemExit) as exc:
        main(["belt", str(raw), "--out", str(tmp_path), *args])
    assert exc.value.code != 0 and "would overwrite an input file" in capsys.readouterr().err
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


def test_belt_cli_uses_sidecar_rails_with_independent_override(tmp_path):
    from neuroresp.belt import cli_run

    raw = np.sin(np.arange(1200) * 2 * np.pi / 80)
    path = tmp_path / "run_physio.tsv"
    np.savetxt(path, raw)
    path.with_suffix(".json").write_text(json.dumps({
        "Columns": ["belt"], "SamplingFrequency": 20, "UpperRail": 0.7, "LowerRail": -0.8,
    }))
    for extra, upper in (([], 0.7), (["--upper-rail", "2"], 2)):
        out = tmp_path / str(upper)
        cli_run([str(path), "--out", str(out), "--dc-coupled", "--no-plot", *extra])
        side = next(out.glob("*_physio.json"))
        flags = pd.read_csv(side.with_suffix(".tsv.gz"), sep="\t", header=None,
                            names=json.loads(side.read_text())["Columns"])
        np.testing.assert_array_equal(flags.rail_clipped, (raw >= upper) | (raw <= -0.8))
