"""Direct airway measurements with analytically known landmarks."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.io import loadmat
from scipy.signal import periodogram

from neuroresp import analyse_airflow
from neuroresp.cli import main


def triangles(fs=100, repeats=30):
    # Four-second cycle. Inspiration rises for 0.3 s and falls for 0.9 s.
    # Expiration rises in magnitude for 0.8 s and falls for 1.2 s.
    t = np.arange(4 * fs) / fs
    breath = np.interp(t, [0, .3, 1.2, 1.5, 2.3, 3.5, 4], [0, 1, 0, 0, -.6, 0, 0])
    return np.tile(breath, repeats)


@pytest.mark.parametrize("gain", [0.002, 1., 50.])
def test_asymmetric_active_landmarks_and_relative_pauses(gain):
    result = analyse_airflow(7 + gain * triangles(), 100, calibrated=True, baseline="median", start_time=-3)
    breaths = result["breaths"]
    assert len(breaths) >= 28
    # First/last 10% crossings of each triangular lobe, including active-onset
    # shifts on both sides of each pause. Each peak fraction stays asymmetric.
    for key, expected in dict(duration_s=4., ti_s=1.08, te_active_s=1.8, inh_pause_s=.47,
                              exp_pause_s=.65, duty_cycle=.27, ie_ratio=.6, tptif_ti=.25,
                              tptef_te=.4, peak_timing_asym=-.15, flatness_in=.55, flatness_ex=.55,
                              q_peak_in=gain, q_peak_ex=.6*gain, log_peak_flow_ratio=np.log(1/.6),
                              vt_l=.6*gain, vt_ti_l_s=.6*gain/1.08).items():
        np.testing.assert_allclose(breaths[key], expected, atol=1e-10)
    np.testing.assert_allclose(breaths.start_s, np.arange(len(breaths))*4 - 3 + .03)
    summary = result["summary"]
    assert summary["exp_pause_frac_median"] == pytest.approx(.65/4)
    assert summary["ve_l_min"] == pytest.approx(9*gain)
    assert summary["sigh_rate_per_min"] == 0
    assert summary["n_segments"] == 1
    masks = result["masks"]
    for name, left, right in [("exp_pause", "exp_end_s", "end_s"), ("inh_pause", "insp_end_s", "exp_start_s")]:
        times = result["time_s"]
        row = breaths.iloc[1]
        assert masks[name][(times > row[left] + .01) & (times < row[right] - .01)].all()
    assert not (masks["inh_pause"] & masks["exp_pause"]).any()


def test_volume_and_sighs_require_calibration_and_usable_rails():
    raw = triangles()
    raw[40*100:44*100] *= 2
    for cal in (False, True):
        result = analyse_airflow(raw, 100, calibrated=cal)
        frame, s = result["breaths"], result["summary"]
        assert s["calibrated"] is cal and s["depth_valid"] is cal
        if cal:
            assert s["sigh_rate_per_min"] == pytest.approx(60/frame.duration_s.sum())
            assert s["vt_median_l"] == pytest.approx(.6)
        else:
            assert frame[["vt_l", "vt_ti_l_s"]].isna().all().all()
            assert all(s[k] is None for k in ("vt_median_l", "ve_l_min", "vt_ti_median_l_s", "sigh_rate_per_min"))
            assert s["amp_log_sd"] > 0

    raw[4000:5000] = 4.0
    result = analyse_airflow(raw, 100, calibrated=True, upper_rail=4.)
    assert result["qc"]["clip_fraction"] == pytest.approx(10/120)
    assert result["summary"]["depth_valid"] is False
    assert result["breaths"].vt_l.isna().all()
    assert result["summary"]["ve_l_min"] is None
    assert not result["masks"]["observed"][4000:5000].any()


def test_nasal_pressure_drift_upsampling_polarity_and_gaps():
    fs = 6
    t = np.arange(720)/fs
    flow = np.sin(2*np.pi*t/4)
    pressure = 10 - flow * abs(flow)
    pressure[180:210] = np.nan
    pressure[360:384] = 20  # Exactly four seconds at native resolution.
    pressure[180*3:180*3+6] = 50
    out = analyse_airflow(pressure, fs, sensor="nasal_pressure", inspiration_positive=False,
                          start_time=-2., upper_rail=50, drift_window_s=16)
    resp = out["resp"]
    assert resp.sampling_rate_hz == 60
    np.testing.assert_allclose(resp.time_s[[0, -1]], [-2., t[-1]-2.])
    keep = (resp.time_s >= 4) & (resp.time_s <= 20)
    np.testing.assert_allclose(out["flow"][keep], np.sin(2*np.pi*(resp.time_s[keep]+2)/4), atol=.09)
    assert out["summary"]["cycle_rate_median_bpm"] == pytest.approx(15, abs=.25)
    assert out["summary"]["n_segments"] == 4
    b = out["breaths"]
    for start, stop in ((30, 35), (60, 64), (90, 91)):
        inside = (resp.time_s >= start-2) & (resp.time_s <= stop-2-1/fs)
        assert not out["masks"]["observed"][inside].any()
        assert np.isnan(resp.respiration[inside]).all()
        assert not ((b.start_s < stop-2) & (b.end_s > start-2)).any()
    assert out["masks"]["flatline"][int(60*60):int(64*60)-10].all()
    assert out["masks"]["rail_clipped"][int(90*60):int(91*60)-10].all()


def test_quantised_flow_sign_flicker():
    t = np.arange(12000) / 100
    noise = np.random.default_rng(2026).normal(scale=.08, size=len(t))
    q = np.round(20 * (np.sin(2*np.pi*t/4) + noise)) / 20
    summary = analyse_airflow(q, 100, calibrated=True)["summary"]
    assert 28 <= summary["n_breaths"] <= 30
    assert summary["cycle_rate_median_bpm"] == pytest.approx(15, abs=.35)


def test_changing_pause_threshold_preserves_full_lobe_volume():
    a = analyse_airflow(triangles(), 100, calibrated=True, pause_rel_thresh=0.2)
    b = a["breaths"]
    np.testing.assert_allclose(b.vt_l, .6)
    np.testing.assert_allclose(b.ti_s, .96)


def test_slow_breather_and_slow_baseline_drift():
    fs = 60
    t = np.arange(180*fs)/fs
    raw = np.sin(2*np.pi*.075*t) + 0.2*np.sin(2*np.pi*t/150)
    out = analyse_airflow(raw, fs)
    assert out["summary"]["n_breaths"] >= 10
    assert out["summary"]["cycle_rate_median_bpm"] == pytest.approx(4.5, abs=.1)


def test_summary_never_pairs_across_dropouts():
    raw = np.r_[triangles(repeats=15), np.full(600, np.nan), 4*triangles(repeats=15)]
    out = analyse_airflow(raw, 100)
    assert out["summary"]["n_segments"] == 2
    assert out["summary"]["amp_lsd"] == pytest.approx(0, abs=1e-10)
    assert out["summary"]["amp_log_sd"] > .6
    # With exactly one complete cycle on either side there are no adjacent pairs.
    short = np.r_[triangles(repeats=2), np.full(600, np.nan), 4*triangles(repeats=2)]
    pair = analyse_airflow(short, 100)["summary"]
    assert pair["n_breaths"] == 2
    assert pair["amp_lsd"] is None and pair["duration_rmssd_s"] is None
    assert out["summary"]["duration_rmssd_s"] == pytest.approx(0, abs=1e-10)


def test_no_breaths_and_invalid_settings():
    out = analyse_airflow(np.ones(90), 6)
    assert out["breaths"].empty and out["qc"]["status"] == "fail"
    assert out["summary"]["duration_sd_s"] is None and out["summary"]["ie_ratio_median"] is None
    assert np.isnan(out["flow"]).all()
    for kw in ({"sensor": "belt"}, {"pause_rel_thresh": 1}, {"drift_window_s": 0}, {"lower_rail": 2, "upper_rail": 1}):
        with pytest.raises(ValueError):
            analyse_airflow(np.ones(10), 6, **kw)


@pytest.mark.parametrize("bids", [False, True])
def test_cli_roundtrip(tmp_path, bids):
    fs = 20
    x = -triangles(fs, 20)
    x[600:700] = np.nan
    data = pd.DataFrame({"respiration_belt": np.zeros(len(x)), "flow": x})
    args = []
    if bids:
        path = tmp_path / "sub-01_task-rest_physio.tsv.gz"
        data.to_csv(path, sep="\t", index=False, header=False, na_rep="n/a")
        (tmp_path / "sub-01_task-rest_physio.json").write_text(json.dumps(
            dict(Columns=list(data), SamplingFrequency=fs, StartTime=-1, flow={"Units": "L/s"})))
        args += ["--no-plot"]
    else:
        path = tmp_path / "spirometer.csv"
        data.to_csv(path, index=False)
        args += ["--fs", str(fs), "--column", "flow"]
    out = tmp_path / "out"
    assert main(["airflow", str(path), "--out", str(out), "--inspiration-negative", "--calibrated", *args]) == 0
    assert (out / "qc.png").is_file() is (not bids)
    s = json.loads((out / "summary.json").read_text())
    from neuroresp import __version__
    assert s["neuroresp_version"] == __version__
    assert s["units"] == "L"
    assert s["n_segments"] == 2 and s["cycle_rate_median_bpm"] == pytest.approx(15, abs=.2)
    assert len(pd.read_csv(out / "breaths.tsv", sep="\t")) == s["n_breaths"]
    side = json.loads(next(out.glob("*_desc-airflow_physio.json")).read_text())
    assert side["SamplingFrequency"] == 60 and side["StartTime"] == (-1 if bids else 0)
    assert side["respiratory"]["Units"] == "L/s"
    stream = pd.read_csv(next(out.glob("*_desc-airflow_physio.tsv.gz")), header=None, sep="\t", names=side["Columns"])
    np.testing.assert_array_equal(stream.observed, stream.respiratory.notna())
    confounds = tmp_path / "confounds.tsv"
    assert main(["denoise", str(out / "respiration.csv"), "--tr", "1", "--n-volumes", "75",
                 "--slow", "rv,rvt", "--out-confounds", str(confounds)]) == 0
    design = pd.read_csv(confounds, sep="\t")
    assert design.shape == (75, 8) and np.isfinite(design).all().all()
    assert (design.iloc[31:33, :4] == 0).all().all()


def test_plain_tsv_preserves_empty_cells_and_named_header(tmp_path):
    fs = 20
    path = tmp_path / "pneumotach.tsv"
    x = triangles(fs, 12)
    x[400:460] = np.nan
    pd.DataFrame({"time": np.arange(len(x))/fs, "Flow [L/s]": x}).to_csv(path, sep="\t", index=False)
    out = tmp_path / "out"
    main(["airflow", str(path), "--out", str(out), "--fs", str(fs), "--column", "1", "--no-plot"])
    table = pd.read_csv(out / "respiration.csv")
    assert table.time_s.iloc[-1] == pytest.approx((len(x)-1)/fs)
    assert not table.loc[table.time_s.between(20, 22.9), "observed_mask"].any()
    meta = json.loads((out / "metadata.json").read_text())
    assert meta["selected_column"] == "Flow [L/s]"
    assert meta["units"] == "a.u."
    assert json.loads((out / "summary.json").read_text())["units"] == "a.u."


@pytest.mark.realdata
def test_staged_soroka_sleep_cannula():
    path = (Path.home() / "projects/brain-body-cognition-data/soroka2025/raw/identification_paper"
            / "subj_001/sleep.mat")
    if not path.is_file():
        pytest.skip("Soroka sleep cannula file is not staged")
    # Predefined five-minute window and a single pressure channel.
    p = loadmat(path, variable_names=["fieldValue"])["fieldValue"][1800:3600, 0]
    result = analyse_airflow(p, 6, sensor="nasal_pressure")
    f, power = periodogram(p, fs=6)
    band = (f >= .075) & (f <= .5)
    spectral_bpm = 60*f[band][power[band].argmax()]
    assert result["summary"]["cycle_rate_median_bpm"] == pytest.approx(spectral_bpm, abs=1)
    assert result["summary"]["n_breaths"] == pytest.approx(spectral_bpm*5, rel=.15)
    assert result["summary"]["vt_median_l"] is None


@pytest.mark.parametrize(("sensor", "calibrated"), [("flow", True), ("flow", False), ("nasal_pressure", False)])
def test_balanced_asymmetric_half_sines(sensor, calibrated):
    fs = 100
    phase = np.arange(120*fs)/fs % 4
    ti, te = 1.2, 2.8
    q = np.where(phase < ti, np.sin(np.pi*phase/ti), -ti/te*np.sin(np.pi*(phase-ti)/te))
    raw = q*np.abs(q) if sensor == "nasal_pressure" else q
    out = analyse_airflow(raw if calibrated else raw+7, fs, sensor=sensor, calibrated=calibrated)
    assert out["baseline"] == ("none" if calibrated else "balanced")
    assert out["summary"]["ie_ratio_median"] == pytest.approx(ti/te, abs=2e-5)
    # The same area is retained in relative units when calibration is unknown.
    full_cycle = (phase[:400] < ti)
    area = np.sum(out["flow"][:400][full_cycle])/fs
    assert area == pytest.approx(2*ti/np.pi, abs=1e-4)
    if calibrated:
        assert out["summary"]["vt_median_l"] == pytest.approx(2*ti/np.pi, abs=1e-4)
    else:
        assert out["breaths"].vt_l.isna().all()


def test_pchip_sharp_pressure_pauses():
    p = np.tile(np.r_[0, 1, np.zeros(7), -1, np.zeros(14)], 30)
    out = analyse_airflow(p, 6, sensor="nasal_pressure")
    # Endpoint PCHIP slopes use a one-sided estimate. Even the edge cycle
    # must land within one resampled interval of the planted four seconds.
    np.testing.assert_allclose(out["breaths"].duration_s, 4, atol=1/60)
    assert out["summary"]["cycle_rate_median_bpm"] == pytest.approx(15)
    assert len(out["breaths"]) == 29
    assert out["summary"]["n_segments"] == 1
    t = out["time_s"] % 4
    np.testing.assert_array_equal(out["flow"][(t > 2) & (t < 3.8)], 0)


@pytest.mark.parametrize(("fs", "step"), [(6, .05), (7, .05), (25, 2/4095), (100, .05)])
def test_quantised_crest_keeps_sigh(fs, step):
    t = np.arange(120*fs)/fs
    q = np.sin(2*np.pi*t/4)
    q[(t >= 40) & (t < 44)] *= 2.5
    result = analyse_airflow(step*np.round(q/step), fs, calibrated=True)
    assert result["qc"]["clip_fraction"] == 0 and not result["masks"]["rail_clipped"].any()
    assert len(result["breaths"]) == 29
    duration_min = result["breaths"].duration_s.sum()/60
    assert result["summary"]["sigh_rate_per_min"] * duration_min == pytest.approx(1)


def test_gain_step_to_eight_percent_and_no_sigh_control():
    t = np.arange(12000)/100
    q = np.round(20*np.sin(2*np.pi*t/4))/20
    q[t >= 60] *= .08
    out = analyse_airflow(q, 100, calibrated=True)
    assert out["qc"]["clip_fraction"] == 0
    assert len(out["breaths"]) == 29 and out["summary"]["n_segments"] == 1
    np.testing.assert_allclose(out["breaths"].inst_rate_bpm, 15, atol=.03)


@pytest.mark.parametrize("hold", [4, 8])
def test_zero_hold_observed_off_zero_flatline_missing(hold):
    q = triangles(repeats=40)
    q[4000:4000+hold*100] = 0
    q[8000:8000+hold*100] = .7
    out = analyse_airflow(q, 100, calibrated=True)
    assert out["masks"]["observed"][4000:4000+hold*100].all()
    assert out["masks"]["flatline"][8000:8000+hold*100].all()
    assert np.isnan(out["flow"][8000:8000+hold*100]).all()


@pytest.mark.parametrize("noise", [.01, .02, .03])
def test_noisy_pressure_retains_pauses(noise):
    q = triangles()
    p = q*abs(q) + np.random.default_rng(211).normal(0, noise, len(q))
    out = analyse_airflow(p, 100, sensor="nasal_pressure")
    assert len(out["breaths"]) >= 28
    assert out["summary"]["exp_pause_frac_median"] == pytest.approx(.65/4, abs=.035)
    assert out["summary"]["inh_pause_frac_median"] == pytest.approx(.47/4, abs=.035)


def test_integrated_volume_retains_pause_phase_in_denoise(tmp_path):
    q = triangles()
    path = tmp_path/"flow.csv"
    pd.DataFrame({"flow": q}).to_csv(path, index=False)
    out = tmp_path/"out"
    main(["airflow", str(path), "--calibrated", "--baseline", "none", "--fs", "100",
          "--out", str(out), "--no-plot"])
    track = pd.read_csv(out/"respiration.csv")
    full, empty = 535, 775
    assert track.respiration[full] - track.respiration[empty] == pytest.approx(.6)
    assert abs(track.phase_rad[full]) > .85*np.pi
    assert abs(track.phase_rad[empty]) < .15*np.pi
    np.testing.assert_allclose(track.rv_amp, track.respiration.rolling(600, center=True, min_periods=1).std(ddof=0))
    assert np.allclose(track.time_s[track.peak] % 4, 1.2)
    assert np.allclose(track.time_s[track.trough] % 4, 3.5)
    side = json.loads(next(out.glob("*physio.json")).read_text())
    stream = pd.read_csv(next(out.glob("*physio.tsv.gz")), sep="\t", header=None, names=side["Columns"])
    np.testing.assert_allclose(stream.respiratory, q, atol=1e-14)
    assert side["rv_amp"]["Units"] == "L"
    path = tmp_path/"design.tsv"
    main(["denoise", str(out/"respiration.csv"), "--tr", ".1", "--n-volumes", "1199",
          "--slow", "none", "--out-confounds", str(path)])
    design = pd.read_csv(path, sep="\t")
    cos = design.resp_cos1
    assert cos[53] < -.9 and cos[77] > .9


def test_short_resampled_span_and_breathless_island():
    from neuroresp.denoise import build_design

    raw = np.full(100, np.nan)
    raw[1:3] = [0, 1]  # On the 60 Hz clock, only one sample falls in this span.
    out = analyse_airflow(raw, 59)
    assert not out["masks"]["observed"].any()
    q = triangles(repeats=11)
    q[1000:1500] = q[1600:2000] = np.nan
    out = analyse_airflow(q, 100)
    assert np.isfinite(out["resp"].rvt[1500:1600]).all()
    assert np.isnan(out["resp"].rvt[1000:1500]).all()
    design = build_design(out["resp"], 1, 39, include_slow=("rv", "rvt"))
    assert np.isfinite(design.confounds).all().all()


@pytest.mark.parametrize("columns", [["blood_pressure"], ["cardiac", "blood_pressure"],
                                     ["arterial_flow", "pulse_flow", "bp", "ecg", "ppg"]])
def test_airway_selection_excludes_cardiovascular_channels(columns):
    from neuroresp.airflow import _airway_column

    with pytest.raises(ValueError, match="--column"):
        _airway_column(columns, None)
    assert _airway_column(columns+["airway_pressure"], None) == "airway_pressure"


@pytest.mark.parametrize(("unit", "scale"), [("mL/s", 1000), ("L/min", 60), ("L/s", 1)])
def test_calibrated_bids_converts_flow_and_rails(tmp_path, unit, scale):
    q = triangles()
    q[4000:4004] = 2.
    path = tmp_path/"sub-01_physio.tsv.gz"
    pd.DataFrame(q*scale).to_csv(path, sep="\t", header=False, index=False)
    path.with_name("sub-01_physio.json").write_text(json.dumps({
        "SamplingFrequency": 100, "Columns": ["flow"], "flow": {"Units": unit}}))
    out = tmp_path/"out"
    main(["airflow", str(path), "--out", str(out), "--calibrated", "--upper-rail", str(1.5*scale), "--no-plot"])
    side = json.loads(next(out.glob("*_physio.json")).read_text())
    stream = pd.read_csv(next(out.glob("*_physio.tsv.gz")), sep="\t", header=None, names=side["Columns"])
    assert side["raw_sensor"]["Units"] == unit
    keep = stream.observed.astype(bool)
    np.testing.assert_allclose(stream.raw_sensor[keep], q[keep]*scale, atol=1e-12)
    np.testing.assert_allclose(stream.respiratory[keep], q[keep], atol=1e-12)
    s = json.loads((out/"summary.json").read_text())
    assert s["vt_median_l"] == pytest.approx(.6)
    assert s["clip_fraction"] == pytest.approx(4/len(q))
    path.with_name("sub-01_physio.json").write_text(json.dumps({
        "SamplingFrequency": 100, "Columns": ["flow"], "flow": {"Units": "Pa"}}))
    from neuroresp.airflow import cli_run
    with pytest.raises(ValueError, match="convertible to L/s"):
        cli_run([str(path), "--out", str(out), "--calibrated", "--no-plot"])


@pytest.mark.realdata
def test_breathalyse_cpap_publisher_onsets():
    path = (Path.home()/"projects/breathalyse/data/raw/pressure-flow-circum-cpap-legacy"
            /"processed-data/0cmH2O_norm/Subject_10_0cmH20_norm_breaths.csv")
    if not path.exists():
        pytest.skip("Breathalyse CPAP flow not staged")
    table = pd.read_csv(path)
    q = table["Flow [L/s]"].to_numpy()
    t = table["Time [s]"].to_numpy()
    fs = round(1/np.median(np.diff(t)))
    onsets = table.InspInd.dropna().astype(int).to_numpy()-1
    onsets = onsets[onsets >= 0]
    complete = [(a, b) for a, b in zip(onsets, onsets[1:]) if np.any(q[a:b] < 0)]
    assert len(onsets) == 7 and len(complete) == 5
    out = analyse_airflow(q, fs, calibrated=True)
    assert out["qc"]["coverage_frac"] == 1
    np.testing.assert_allclose(out["breaths"][["start_s", "end_s"]], t[complete], atol=.1)


def test_prolonged_zero_flow_breath_hold_zeros_rvt():
    fs = 50
    t_pre = np.arange(40 * fs) / fs
    breath = np.sin(2 * np.pi * 0.25 * t_pre)
    q = np.r_[breath, np.zeros(40 * fs), breath]
    out = analyse_airflow(q, fs, calibrated=True)
    assert out["qc"]["coverage_frac"] == pytest.approx(1.0)
    t = out["resp"].time_s
    hold = (t >= 42.0) & (t <= 78.0)
    active = (t >= 8.0) & (t <= 32.0)
    assert np.all(out["resp"].rvt[hold] == 0.0)
    assert np.median(out["resp"].rvt[active]) > 0.25
    s = out["summary"]
    assert s["ve_l_min"] == s["ve_complete_cycles_l_min"] == pytest.approx(19.10, abs=.01)
    assert s["observed_exposure_s"] == pytest.approx(120, abs=1/fs)
    assert s["accepted_cycle_exposure_s"] == pytest.approx(out["breaths"].duration_s.sum())
    assert s["ve_observed_l_min"] == pytest.approx(out["breaths"].vt_l.sum() * 60 / s["observed_exposure_s"])
    assert s["ve_observed_l_min"] == pytest.approx(10.82, abs=.01)
    assert s["ve_observed_flow_l_min"] == pytest.approx(12.73, abs=.01)


def test_airflow_clipped_sigh_is_censored_even_if_cycle_removed():
    fs = 50
    t = np.arange(300 * fs) / fs
    flow = np.sin(2 * np.pi * .25 * t)
    flow[(t >= 120) & (t < 124)] *= 3
    full = analyse_airflow(flow, fs, calibrated=True)["summary"]
    assert full["sigh_rate_per_min"] > 0
    out = analyse_airflow(np.minimum(flow, 1.5), fs, calibrated=True, upper_rail=1.5)
    b, s = out["breaths"], out["summary"]
    assert s["clip_fraction"] < .01
    # Explicit rails split airflow spans, so incomplete clipped cycles do not enter the table.
    assert not b.clipped.any() and s["n_clipped_cycles"] == 0 and s["clipped_cycle_fraction"] == 0
    assert s["sigh_rate_censored"] is True and s["sigh_rate_per_min"] is None


@pytest.mark.parametrize("collision", ["raw", "sidecar", "symlink", "qc"])
def test_airflow_does_not_overwrite_inputs(tmp_path, capsys, collision):
    raw = tmp_path / ("respiration.csv" if collision == "raw" else "raw.csv")
    pd.DataFrame({"flow": np.sin(2*np.pi*.25*np.arange(120*25)/25)}).to_csv(raw, index=False)
    args = ["--fs", "25", "--no-plot"]
    if collision == "sidecar":
        side = tmp_path / "summary.json"
        side.write_text('{"SamplingFrequency": 25}')
        args += ["--sidecar", str(side)]
    elif collision == "symlink":
        (tmp_path / "breaths.tsv").symlink_to(raw)
    elif collision == "qc":
        (tmp_path / "qc.png").symlink_to(raw)
        args.remove("--no-plot")
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    with pytest.raises(SystemExit) as exc:
        main(["airflow", str(raw), "--out", str(tmp_path), *args])
    assert exc.value.code != 0 and "would overwrite an input file" in capsys.readouterr().err
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


def test_observed_flow_ventilation_defined_with_zero_complete_cycles():
    zero_summary = analyse_airflow(np.zeros(600), 60, calibrated=True)["summary"]
    assert zero_summary["n_breaths"] == 0
    assert zero_summary["ve_observed_flow_l_min"] == 0.0
    one_wave = np.sin(np.linspace(0, 2 * np.pi, 600))
    partial_summary = analyse_airflow(one_wave, 60, calibrated=True)["summary"]
    assert partial_summary["n_breaths"] == 0
    assert partial_summary["ve_observed_flow_l_min"] > 18.0
