"""Integration tests verifying phrenic simulated outputs plug directly into neuroresp."""

import json

import numpy as np
import pandas as pd
import pytest
from phrenic import replay_sensor_array, simulate_respiration, simulate_sensors_from_flow
from phrenic.cli import main as phrenic_main

from neuroresp import (
    analyse_airflow,
    analyse_capnogram,
    build_etco2_confounds,
    clean_belt,
    estimate_capno_delay,
    respiration_from_ecg,
    respiration_from_ppg,
)
from neuroresp.cli import main


def _threshold_pauses(s):
    fs, q = s["fs"], s["flow_l_s"]
    marks = []
    for b in s["truth"].itertuples():
        a, i, e, z = np.rint(fs * np.array(
            [b.start_s, b.insp_end_s, b.exp_start_s, b.exp_end_s])).astype(int)
        inhale, exhale = q[a:i + 1], -q[e:z + 1]
        p = np.flatnonzero(inhale > .1 * inhale.max()) + a
        n = np.flatnonzero(exhale > .1 * exhale.max()) + e
        marks.append((p[0], p[-1], n[0], n[-1]))
    marks = np.asarray(marks) / fs
    return np.median(marks[:, 2] - marks[:, 1]), np.median(marks[1:, 0] - marks[:-1, 3])


@pytest.mark.parametrize("channel,kwargs,noise,tolerance", [
    ("flow_l_s", {"calibrated": True}, .01, .06),
    ("nasal_pressure", {"sensor": "nasal_pressure"}, 0., .06),
    ("nasal_pressure", {"sensor": "nasal_pressure"}, .01, .12),
])
def test_airflow_roundtrip_from_phrenic(channel, kwargs, noise, tolerance):
    s = simulate_respiration(noise_level=noise)
    truth = s["truth"]
    result = analyse_airflow(s[channel], s["fs"], **kwargs)
    breaths, summary = result["breaths"], result["summary"]
    assert len(breaths) >= len(truth) - 2
    assert summary["cycle_rate_median_bpm"] == pytest.approx(np.median(60 / truth.duration_s), abs=.3)
    inh, exp = _threshold_pauses(s)
    assert breaths.inh_pause_s.median() == pytest.approx(inh, abs=tolerance)
    assert breaths.exp_pause_s.median() == pytest.approx(exp, abs=tolerance)
    if kwargs.get("calibrated"):
        assert summary["vt_median_l"] == pytest.approx(truth.vt_l.median(), abs=.01)


def test_belt_states_clipping_and_ac_decay_from_phrenic():
    s = simulate_respiration(hold_intervals_s=((60, 8),), hold_phase="peak", noise_level=0)
    dc_resp, _, _, dc_masks = clean_belt(s["rip_volume"], s["fs"], dc_coupled=True, states=True,
                                         loose_min_s=0, polarity_known="true")
    assert dc_masks["observed"].all()
    held = s["truth"].query("start_s < 60 < end_s").iloc[0]
    states = dc_resp.belt_states.cycles
    assert states.peak_dwell_s.max() == pytest.approx(held.inh_pause_s, abs=.5)

    sc = simulate_respiration(sigh_times_s=(20, 80), belt_clip_quantile=.92, loose_intervals_s=((110, 6),))
    rail, clip = sc["belt_upper_rail"], sc["belt_clip_mask"]
    _, _, summary, masks = clean_belt(sc["ac_belt"], sc["fs"], upper_rail=rail)
    np.testing.assert_array_equal(masks["rail_clipped"], clip)
    assert masks["loose_belt"][11100:11500].all()
    assert summary["depth_valid"] is False


@pytest.mark.parametrize("rsa", [6., .5])
def test_ecg_roundtrip_and_mayer_wave_from_phrenic(rsa):
    s = simulate_respiration(rsa_amp_bpm=rsa)
    result = respiration_from_ecg(s["ecg"], s["ecg_fs"])
    truth = np.median(60 / s["truth"].duration_s)
    assert result["f_resp"] * 60 == pytest.approx(truth, abs=1.0)

    mayer = simulate_respiration(
        duration_s=120, rate_bpm=15.0, rate_sd_bpm=0.3, vt_cv=0.04,
        rsa_amp_bpm=0.5, mayer_amp_bpm=3.5, preset="quiet_rest", seed=9,
    )
    ecg_m = respiration_from_ecg(mayer["ecg"], mayer["ecg_fs"])
    assert ecg_m["f_resp"] * 60 == pytest.approx(15.0, abs=1.2)

    rep = replay_sensor_array(
        mayer["ecg"], mayer["ecg_fs"], source="ecg", n_draws=10,
        ecg_extractor=respiration_from_ecg,
    )
    assert np.isfinite(rep["volume_l"]["median"]).all()


def test_phrenic_cli_outputs_plug_into_neuroresp_cli(tmp_path):
    demo = tmp_path / "mech"
    assert phrenic_main([
        "simulate", "--out", str(demo), "--preset", "mild_bronchoconstriction",
        "--duration-s", "90", "--rate-bpm", "14", "--rate-sd-bpm", "0.5",
        "--sigh-times", "25", "--hold", "55:5", "--hold-phase", "peak",
        "--swallow-times", "75", "--belt-clip-quantile", ".92", "--seed", "2", "--no-plot",
    ]) == 0
    truth = pd.read_csv(demo / "truth.tsv", sep="\t")

    af_out = tmp_path / "airflow"
    assert main(["airflow", str(demo / "flow.csv"), "--fs", "100", "--calibrated",
                 "--out", str(af_out), "--no-plot"]) == 0
    assert json.loads((af_out / "summary.json").read_text())["vt_median_l"] == pytest.approx(
        truth.vt_l.median(), abs=0.04
    )

    belt_out = tmp_path / "belt"
    assert main(["belt", str(demo / "sub-sim_task-rest_desc-ripdual_physio.tsv.gz"),
                 "--column", "chest", "--second-column", "abdomen",
                 "--dc-coupled", "--states", "--polarity-known", "true", "--loose-min-s", "0",
                 "--out", str(belt_out), "--no-plot"]) == 0
    states = pd.read_csv(belt_out / "belt_states.tsv", sep="\t")
    assert states.peak_dwell_s.max() == pytest.approx(5.0, abs=0.7)

    meg_out = tmp_path / "meg"
    assert main(["meg", str(demo / "ecg.npz"), "--source", "ecg",
                 "--out", str(meg_out), "--no-plot"]) == 0
    qc = json.loads(next(meg_out.glob("*_qc.json")).read_text())
    assert qc["dominant_rate_bpm"] == pytest.approx(14.0, abs=1.5)


def test_replayed_airflow_roundtrip_to_neuroresp_ecg():
    base = simulate_respiration(duration_s=60, rate_bpm=24, rate_sd_bpm=0, vt_cv=0,
                                noise_level=0, preset="quiet_rest")
    replayed = simulate_sensors_from_flow(base["flow_l_s"] + 0.02, base["fs"], seed=3)
    ecg_r = respiration_from_ecg(replayed["ecg"], replayed["ecg_fs"])
    assert ecg_r["f_resp"] * 60 == pytest.approx(24.0, abs=1.5)


def test_fnirs_roundtrip_and_denoise_from_phrenic():
    from phrenic import Hardware, Physiology, Protocol, simulate
    from neuroresp import denoise_fnirs, respiration_from_fnirs

    for rate in (12.0, 15.0, 18.0):
        sim = simulate(
            physiology=Physiology(rate_bpm=rate, rate_sd_bpm=0.6),
            protocol=Protocol(duration_s=120.0),
            hardware=Hardware(
                sensors=("fnirs",),
                fnirs_short_long_hbr_lag_deg=85.0,
                fnirs_mayer_scale=2.0,
            ),
            seed=42,
        )
        raw = np.column_stack([
            sim["fnirs_short_raw_760"],
            sim["fnirs_short_raw_850"],
            sim["fnirs_long_raw_760"],
            sim["fnirs_long_raw_850"],
        ])
        resp, breaths, summary = respiration_from_fnirs(
            raw,
            12.5,
            wavelengths_nm=[760, 850, 760, 850],
            distances_mm=[8, 8, 35, 35],
            is_short=[True, True, False, False],
        )
        truth_bpm = float(np.median(60.0 / sim["truth"]["duration_s"]))
        assert summary["head_ppg_used"] is True
        assert summary["polarity_known"] == "approximate"
        assert abs(summary["f_resp_hz"] * 60.0 - truth_bpm) < 0.8
        assert abs(summary["cycle_rate_median_bpm"] - truth_bpm) < 1.0
    dn = denoise_fnirs(
        sim["fnirs_long_hbo_um"][:, None],
        sim["fnirs_long_hbr_um"][:, None],
        resp,
        12.5,
        short_hbo=sim["fnirs_short_hbo_um"][:, None],
        short_hbr=sim["fnirs_short_hbr_um"][:, None],
    )
    assert dn["summary"]["hbo_variance_fraction_removed"] > 0.5
    assert dn["summary"]["hbr_variance_fraction_removed"] > 0.4

    # Noiseless forward-inverse Beer-Lambert concentration round-trip must match to machine precision.
    clean_sim = simulate(
        physiology=Physiology(rate_bpm=14.0, rate_sd_bpm=0.0),
        protocol=Protocol(duration_s=30.0),
        hardware=Hardware(sensors=("fnirs",), noise_level=0.0),
        seed=0,
    )
    from neuroresp._snirf import beer_lambert

    od_long = np.column_stack([clean_sim["fnirs_long_od_760"], clean_sim["fnirs_long_od_850"]])[:, None, :]
    hb = beer_lambert(od_long, np.array([760.0, 850.0]), np.array([35.0]), 6.0)[:, 0, :]
    np.testing.assert_allclose(hb[:, 0], clean_sim["fnirs_long_hbo_um"], atol=1e-10)
    np.testing.assert_allclose(hb[:, 1], clean_sim["fnirs_long_hbr_um"], atol=1e-10)


@pytest.mark.parametrize("rate", [12, 15, 18])
def test_phrenic_mayer_roundtrip(rate):
    from phrenic import Hardware, Physiology, Protocol, simulate

    sim = simulate(
        Physiology(rate_bpm=rate, rate_sd_bpm=0.4, mayer_amp_bpm=4.0),
        Protocol(duration_s=120, fs=100),
        Hardware(sensors=("ppg",)),
        seed=42,
    )
    # Add a fixed-frequency vascular baseline oscillation on top of phrenic's
    # stochastic Mayer component in both beat timing and peripheral perfusion.
    x = sim["ppg"] + 0.5 * np.cos(2 * np.pi * 0.10 * sim["time_s"])
    resp, breaths, summary = respiration_from_ppg(x, sim["fs"])
    truth = sim["truth"]
    actual = np.median(60 / truth.duration_s)
    assert abs(summary["f_resp_hz"] * 60 - actual) < 1
    assert abs(summary["cycle_rate_median_bpm"] - actual) < 1.1
    assert len(breaths) == pytest.approx(len(truth), abs=3)
    assert summary["polarity_known"] == "approximate"
    assert 0.2 <= summary["polarity_confidence"] <= 1
    assert set(summary["cues"]) == {"rsa", "amplitude"}
    # Positive respiratory peaks should fall near end inspiration.
    near = np.min(abs(resp.time_s[resp.peaks_idx, None] - truth.insp_end_s.to_numpy()), axis=1)
    assert np.median(near) < 0.8


def test_phrenic_phase_three_round_trip():
    slope = []
    for preset in ("quiet_rest", "mild_bronchoconstriction"):
        sim = simulate_respiration(duration_s=90, fs=50, preset=preset, noise_level=0, seed=5)
        result = analyse_capnogram(sim["capnogram_mmhg"], 50)
        s = result["summary"]
        assert 18 <= s["n_breaths"] <= 22
        # Compare against expiratory peaks on Phrenic's known breath and tubing clock.
        time = sim["time_s"] - sim["params"]["capno_delay_s"]
        peaks = [
            sim["capnogram_mmhg"][(time >= breath.exp_start_s) & (time < breath.end_s)].max()
            for breath in sim["truth"].itertuples() if breath.end_s <= time[-1]
        ]
        assert s["etco2_median_mmhg"] == pytest.approx(np.median(peaks), abs=0.5)
        assert 35 < s["etco2_median_mmhg"] < 44

        # Volume times fall inside the recording at both requested lags.
        target = np.arange(5., 85., 1.)
        design = build_etco2_confounds(result, target, lags_s=(0., 2.))
        assert list(design) == [
            "etco2_lag_0.0s", "etco2_lag_0.0s_derivative",
            "etco2_lag_2.0s", "etco2_lag_2.0s_derivative",
        ]
        np.testing.assert_allclose(design.iloc[2:, 2:], design.iloc[:-2, :2])
        assert np.isfinite(design).all().all()
        times = result["breaths"].etco2_time_s.to_numpy()
        peaks_mmhg = result["breaths"].etco2_mmhg.to_numpy()
        np.testing.assert_allclose(design.iloc[:, 0], np.interp(target, times, peaks_mmhg))
        # Between consecutive measured peaks the linear envelope has a known slope.
        midpoints = (times[:-1] + times[1:]) / 2
        mid_design = build_etco2_confounds(result, midpoints)
        np.testing.assert_allclose(mid_design.iloc[:, 1], np.diff(peaks_mmhg) / np.diff(times),
                                   atol=1e-10)
        assert abs(s["rate_median_bpm"] - 14) < 1
        slope.append(s["phase3_slope_median_mmhg_s"])
    assert abs(slope[0]) < 0.5
    assert slope[1] > slope[0] + 0.6


def test_phrenic_known_increment_in_transport_delay():
    estimates = []
    for delay in (0.0, 2.0):
        sim = simulate_respiration(
            duration_s=100, fs=40, preset="quiet_rest", noise_level=0, seed=4, capno_delay_s=delay
        )
        estimates.append(
            estimate_capno_delay(sim["capnogram_mmhg"], sim["flow_l_s"], 40, max_delay_s=4)
        )
    assert estimates[1] - estimates[0] == pytest.approx(2.0, abs=0.08)
