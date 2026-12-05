"""Integration tests verifying phrenic simulated outputs plug directly into neuroresp."""

import json

import numpy as np
import pandas as pd
import pytest
from phrenic import replay_sensor_array, simulate_respiration, simulate_sensors_from_flow
from phrenic.cli import main as phrenic_main

from neuroresp import analyse_airflow, clean_belt, respiration_from_ecg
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
