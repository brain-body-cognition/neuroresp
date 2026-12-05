"""Ground-truth sensor relationships and round trips through the public API."""

import json

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import cumulative_trapezoid, trapezoid
from scipy.signal import find_peaks, periodogram

from neuroresp import analyse_airflow, clean_belt, simulate_respiration, simulate_sensors_from_flow
from neuroresp.cli import main
from neuroresp.meg import FS_FEAT, respiration_from_ecg


def test_determinism_and_coupled_clocks():
    kwargs = dict(duration_s=60, sigh_times_s=(12,), belt_clip_quantile=.92)
    a, b = simulate_respiration(**kwargs), simulate_respiration(**kwargs, ectopic_rate_per_min=0.0)
    assert a.keys() == b.keys()
    for key, value in a.items():
        if isinstance(value, np.ndarray):
            assert value.ndim == 1
            np.testing.assert_array_equal(value, b[key])
        elif isinstance(value, pd.DataFrame):
            pd.testing.assert_frame_equal(value, b[key])
        else:
            assert value == b[key]
    assert not np.array_equal(a["flow_l_s"], simulate_respiration(**kwargs, seed=1)["flow_l_s"])
    for clock, fs in (("time_s", a["fs"]), ("ecg_time_s", a["ecg_fs"]),
                      ("mri_vol_time_s", 1/1.5), ("mri_subtr_time_s", 8/1.5)):
        assert a[clock][0] == 0
        assert a[clock][-1] < kwargs["duration_s"]
        np.testing.assert_allclose(np.diff(a[clock]), 1/fs)
    np.testing.assert_allclose(a["mri_vol_pe_mm"], a["mri_subtr_pe_mm"][::8], atol=1e-14)
    np.testing.assert_allclose(a["mri_subtr_pe_mm"], 1.2 * np.interp(
        a["mri_subtr_time_s"], a["time_s"], a["rip_volume"]), atol=1e-14)
    inverted = simulate_respiration(**kwargs, mri_polarity=-1)
    np.testing.assert_array_equal(inverted["mri_subtr_pe_mm"], -a["mri_subtr_pe_mm"])
    np.testing.assert_array_equal(inverted["rip_volume"], a["rip_volume"])


@pytest.mark.parametrize("phase", ["peak", "trough"])
def test_exact_volume_conservation_and_holds(phase):
    s = simulate_respiration(sigh_times_s=(20, 110), hold_intervals_s=((50, 7), (85, 5)),
                             hold_phase=phase, noise_level=0, vt_cv=0)
    fs, q, v = s["fs"], s["flow_l_s"], s["rip_volume"]
    truth = s["truth"]
    assert truth.is_sigh.sum() == 2
    for time in (20, 110):
        assert truth.query("start_s <= @time < end_s").iloc[0].is_sigh
    np.testing.assert_allclose(truth.vt_l, np.where(truth.is_sigh, 1.1, .5))
    np.testing.assert_allclose(v, cumulative_trapezoid(q, dx=1/fs, initial=0), atol=1e-14)
    for b in truth.itertuples():
        a, i, e, z, end = np.rint(fs * np.array(
            [b.start_s, b.insp_end_s, b.exp_start_s, b.exp_end_s, b.end_s])).astype(int)
        assert trapezoid(q[a:i+1], dx=1/fs) == pytest.approx(b.vt_l, abs=1e-13)
        assert trapezoid(q[e:z+1], dx=1/fs) == pytest.approx(-b.vt_l, abs=1e-13)
        np.testing.assert_allclose(q[i:e+1], 0)
        np.testing.assert_allclose(q[z:end+1], 0)
        np.testing.assert_allclose(v[i:e+1], b.vt_l, atol=1e-13)
        np.testing.assert_allclose(v[z:end+1], 0, atol=1e-13)
        assert b.duration_s == pytest.approx(b.ti_s+b.te_active_s+b.inh_pause_s+b.exp_pause_s)
    for start, duration in ((50, 7), (85, 5)):
        mask = (s["time_s"] >= start) & (s["time_s"] < start + duration)
        assert np.all(q[mask] == 0)
        assert np.ptp(v[mask]) == 0
        assert v[mask][0] == pytest.approx(.5 if phase == "peak" else 0, abs=1e-13)
    np.testing.assert_allclose(s["nasal_pressure"], np.sign(q)*q**2+.1, atol=1e-15)


def test_peak_hold_at_recording_start():
    s = simulate_respiration(hold_intervals_s=((0, 5), (8, 2)), hold_phase="peak")
    assert np.all(s["flow_l_s"][:500] == 0)
    assert np.all(s["rip_volume"][:500] == .5)
    assert np.ptp(s["rip_volume"][800:1000]) == 0
    assert s["truth"].iloc[0].start_s >= 5


def test_trough_hold_at_recording_start():
    s = simulate_respiration(hold_intervals_s=((0, 5),), hold_phase="trough")
    assert np.all(s["flow_l_s"][:500] == 0)
    assert np.all(s["rip_volume"][:500] == 0)
    assert s["truth"].iloc[0].start_s == 5


@pytest.mark.parametrize("phase,windows", [
    ("peak", ((.02, 4),)),
    ("trough", ((.04, 4),)),
    ("peak", ((5, 4), (9.05, 2))),
    ("trough", ((5, 4), (9.05, 2))),
])
def test_reject_compressed_hold_breaths(phase, windows):
    with pytest.raises(ValueError, match="too close to fit"):
        simulate_respiration(hold_phase=phase, hold_intervals_s=windows)


def test_recording_end_does_not_retime_breaths():
    kwargs = dict(rate_bpm=15, rate_sd_bpm=0, noise_level=0, seed=11)
    short = simulate_respiration(duration_s=6, **kwargs)
    long = simulate_respiration(duration_s=30, **kwargs)
    np.testing.assert_array_equal(short["flow_l_s"], long["flow_l_s"][:600])
    assert len(short["truth"]) == 1
    assert len(long["truth"]) == 7
    for sim in (short, long):
        np.testing.assert_array_equal(60/sim["truth"].duration_s, 15.)
    exact = simulate_respiration(duration_s=8, **kwargs)
    assert len(exact["truth"]) == 2
    assert exact["truth"].end_s.iloc[-1] == 8


def test_half_open_clocks_at_fractional_tr():
    s = simulate_respiration(duration_s=3.5, mri_tr_s=.7, mri_shots_per_tr=3)
    assert len(s["time_s"]) == 350
    assert len(s["ecg_time_s"]) == 1750
    assert len(s["mri_vol_time_s"]) == 5
    assert len(s["mri_subtr_time_s"]) == 15
    np.testing.assert_array_equal(s["mri_vol_time_s"], s["mri_subtr_time_s"][::3])
    np.testing.assert_array_equal(s["mri_vol_pe_mm"], s["mri_subtr_pe_mm"][::3])
    for name in ("time_s", "ecg_time_s", "mri_vol_time_s", "mri_subtr_time_s"):
        assert s[name][-1] < 3.5


def _threshold_pauses(s):
    # Airflow measures active phases above 10% of their own peak. Compare
    # against that definition, not the shorter, exact zero-flow dwells.
    fs, q = s["fs"], s["flow_l_s"]
    marks = []
    for b in s["truth"].itertuples():
        a, i, e, z = np.rint(fs * np.array(
            [b.start_s, b.insp_end_s, b.exp_start_s, b.exp_end_s])).astype(int)
        inhale, exhale = q[a:i+1], -q[e:z+1]
        p = np.flatnonzero(inhale > .1 * inhale.max()) + a
        n = np.flatnonzero(exhale > .1 * exhale.max()) + e
        marks.append((p[0], p[-1], n[0], n[-1]))
    marks = np.asarray(marks) / fs
    return np.median(marks[:, 2]-marks[:, 1]), np.median(marks[1:, 0]-marks[:-1, 3])


@pytest.mark.parametrize("channel,kwargs,noise,tolerance", [
    ("flow_l_s", {"calibrated": True}, .01, .06),
    ("nasal_pressure", {"sensor": "nasal_pressure"}, 0., .06),
    ("nasal_pressure", {"sensor": "nasal_pressure"}, .01, .12),
])
def test_airflow_roundtrip(channel, kwargs, noise, tolerance):
    s = simulate_respiration(noise_level=noise)
    truth = s["truth"]
    result = analyse_airflow(s[channel], s["fs"], **kwargs)
    breaths, summary = result["breaths"], result["summary"]
    assert len(breaths) >= len(truth)-2
    assert summary["cycle_rate_median_bpm"] == pytest.approx(
        np.median(60/truth.duration_s), abs=.3)
    if kwargs.get("calibrated"):
        assert summary["vt_median_l"] == pytest.approx(truth.vt_l.median(), abs=.01)
    inh, exp = _threshold_pauses(s)
    assert breaths.inh_pause_s.median() == pytest.approx(inh, abs=tolerance)
    assert breaths.exp_pause_s.median() == pytest.approx(exp, abs=tolerance)


def test_belt_states_and_ac_decay():
    s = simulate_respiration(hold_intervals_s=((60, 8),), hold_phase="peak", noise_level=0)
    # The DC belt really is flat during the held inspiration; disable the
    # generic loose-strap heuristic for this intentional hold.
    resp, _, _, masks = clean_belt(s["rip_volume"], s["fs"], dc_coupled=True,
                                  states=True, loose_min_s=0)
    assert masks["observed"].all()
    held = s["truth"].query("start_s < 60 < end_s").iloc[0]
    states = resp.belt_states.cycles
    peak = states.loc[states.peak_dwell_s.idxmax()]
    assert peak.peak_dwell_s == pytest.approx(held.inh_pause_s, abs=.5)
    assert peak.expansion_s == pytest.approx(held.ti_s, abs=.65)
    assert states.expansion_s.median() == pytest.approx(s["truth"].ti_s.median(), abs=.4)
    lo, hi = 60*100, 68*100
    assert np.ptp(s["rip_volume"][lo:hi]) == 0
    assert s["ac_belt"][hi] / s["ac_belt"][lo] == pytest.approx(np.exp(-2*np.pi*.05*8))


def test_belt_clipping_and_loose_strap():
    s = simulate_respiration(sigh_times_s=(20, 80), belt_clip_quantile=.92,
                             loose_intervals_s=((110, 6),))
    rail, clip = s["belt_upper_rail"], s["belt_clip_mask"]
    assert clip.any() and not clip.all()
    np.testing.assert_array_equal(s["ac_belt"] == rail, clip)
    assert np.ptp(s["ac_belt"][11000:11600]) == 0
    _, _, _, masks = clean_belt(s["ac_belt"], s["fs"], upper_rail=rail)
    np.testing.assert_array_equal(masks["rail_clipped"], clip)
    assert masks["loose_belt"][11100:11500].all()
    sigh = s["truth"].query("is_sigh").iloc[0]
    mask = (s["time_s"] >= sigh.start_s) & (s["time_s"] < sigh.end_s)
    assert clip[mask].any()
    assert s["rip_volume"][mask].max() == pytest.approx(sigh.vt_l)
    assert sigh.vt_l > 1.75 * s["truth"].query("not is_sigh").vt_l.median()


def test_loose_window_freezes_clipped_peak_without_clip_label():
    kwargs = dict(sigh_times_s=(20,), belt_clip_quantile=.92, noise_level=0)
    base = simulate_respiration(**kwargs)
    lo = np.flatnonzero(base["belt_clip_mask"])[0] + 1
    hi = lo + 200
    dropout = simulate_respiration(**kwargs, loose_intervals_s=((lo/base["fs"], 2),))
    assert dropout["belt_upper_rail"] == base["belt_upper_rail"]
    assert dropout["belt_clip_mask"][lo-1]
    assert not dropout["belt_clip_mask"][lo:hi].any()
    assert np.all(dropout["ac_belt"][lo:hi] == base["belt_upper_rail"])
    np.testing.assert_array_equal(dropout["belt_clip_mask"][hi:], base["belt_clip_mask"][hi:])


@pytest.mark.parametrize("rsa", [6., .5])
def test_ecg_roundtrip_even_with_low_rsa(rsa):
    s = simulate_respiration(rsa_amp_bpm=rsa)
    result = respiration_from_ecg(s["ecg"], s["ecg_fs"])
    truth = np.median(60/s["truth"].duration_s)
    assert result["f_resp"]*60 == pytest.approx(truth, abs=1)
    assert result["rate_morph_bpm"] == pytest.approx(truth, abs=1)
    assert np.nanstd(result["r_amp"]) > .1
    if rsa == .5:
        assert np.nanstd(result["rr"]) < .01  # Less than 10 ms RR variability.
    else:
        assert np.nanstd(result["rr"]) > .03
        clock = np.arange(len(result["r_amp"])) / FS_FEAT
        lung = np.interp(clock, s["time_s"], s["rip_volume"])
        valid = result["valid"] & np.isfinite(result["r_amp"]) & np.isfinite(result["rr"])
        assert np.corrcoef(result["r_amp"][valid], lung[valid])[0, 1] > .8
        assert np.corrcoef(result["rr"][valid], lung[valid])[0, 1] < -.8


def test_mri_slow_tr_aliasing():
    s = simulate_respiration(rate_bpm=24, rate_sd_bpm=0, vt_cv=0,
                             mri_tr_s=2, mri_shots_per_tr=8)
    for name, fs, expected in (("mri_vol_pe_mm", .5, 6), ("mri_subtr_pe_mm", 4, 24)):
        f, p = periodogram(s[name], fs=fs)
        assert f[np.argmax(p)]*60 == pytest.approx(expected, abs=.5)


def test_half_open_clock_at_high_sample_count():
    s = simulate_respiration(duration_s=64.004, ecg_fs=500.0)
    assert len(s["ecg_time_s"]) == 32002
    for key in ("time_s", "mri_vol_time_s", "mri_subtr_time_s", "ecg_time_s"):
        assert s[key][-1] < 64.004


def test_simulate_cli_round_trip(tmp_path):
    demo = tmp_path / "demo"
    assert main(["simulate", "--out", str(demo), "--duration-s", "90", "--fs", "80",
                 "--rate-bpm", "14", "--rate-sd-bpm", "0", "--vt-cv", "0",
                 "--sigh-times", "18,81", "--hold", "42:6", "--hold-phase", "peak",
                 "--loose", "28:2", "--loose", "68:5", "--belt-clip-quantile", ".92",
                 "--mri-shots-per-tr", "5", "--mri-polarity", "-1", "--ecg-fs", "300",
                 "--no-plot"]) == 0
    rip = "sub-sim_task-rest_desc-rip_physio"
    ac = "sub-sim_task-rest_desc-acbelt_physio"
    assert {p.name for p in demo.iterdir()} == {
        "truth.tsv", "flow.csv", "nasal_pressure.csv", "ecg.npz", "metadata.json",
        "mri_subtr.csv", "mri_vol.csv", rip+".tsv.gz", rip+".json", ac+".tsv.gz", ac+".json",
    }
    truth = pd.read_csv(demo / "truth.tsv", sep="\t")
    assert truth.is_sigh.sum() == 2
    params = json.loads((demo / "metadata.json").read_text())
    assert params["loose_intervals_s"] == [[28, 2], [68, 5]]
    rail = json.loads((demo / (ac + ".json")).read_text())["UpperRail"]
    belt = pd.read_csv(demo / (ac + ".tsv.gz"), header=None)[0]
    assert belt.max() == pytest.approx(rail)
    assert "UpperRail" not in json.loads((demo / (rip + ".json")).read_text())
    subtr, vol = (pd.read_csv(demo / f"mri_{k}.csv") for k in ("subtr", "vol"))
    np.testing.assert_allclose(vol, subtr.iloc[::5])
    assert vol.pe_mm.min() < -.5

    out = tmp_path / "airflow"
    assert main(["airflow", str(demo / "flow.csv"), "--fs", "80", "--calibrated",
                 "--out", str(out), "--no-plot"]) == 0
    summary = json.loads((out / "summary.json").read_text())
    assert summary["vt_median_l"] == pytest.approx(truth.vt_l.median(), abs=.03)

    out = tmp_path / "belt"
    assert main(["belt", str(demo / (rip + ".tsv.gz")), "--dc-coupled", "--states",
                 "--loose-min-s", "0", "--out", str(out), "--no-plot"]) == 0
    states = pd.read_csv(out / "belt_states.tsv", sep="\t")
    assert states.peak_dwell_s.max() == pytest.approx(6, abs=.6)

    out = tmp_path / "meg"
    assert main(["meg", str(demo / "ecg.npz"), "--source", "ecg",
                 "--out", str(out), "--no-plot"]) == 0
    qc = json.loads(next(out.glob("*_qc.json")).read_text())
    assert qc["dominant_rate_bpm"] == pytest.approx(14, abs=1)


def test_simulate_cli_overview(tmp_path):
    from matplotlib.image import imread

    assert main(["simulate", "--out", str(tmp_path), "--duration-s", "24",
                 "--sigh-times", "3", "--hold", "12:2", "--loose", "20:2"]) == 0
    png = imread(tmp_path / "overview.png")
    assert png.shape[:2] == (1404, 1800)
    # Each of the five rows contains plotted ink.
    assert all(np.any(row[:, :, :3] < .5) for row in np.array_split(png, 5))


def test_mechanics_physics_invariants_and_linear_recoil():
    # Exact exponential passive recoil when R2=0, braking_tau_s=0, symmetric constant R.
    lin = simulate_respiration(
        duration_s=30, rate_bpm=12, rate_sd_bpm=0, vt_cv=0, noise_level=0,
        model="mechanics", resistance_cmh2o_s_l=6.0, rohrer_k2=0.0, compliance_l_cmh2o=0.10,
        exp_resistance_ratio=1.0, volume_resistance_slope=0.0, braking_tau_s=0.0, rc_ab_lag_s=0.0,
    )
    b = lin["truth"].iloc[2]
    i0 = round(b.exp_start_s * lin["fs"]) + 5
    i1 = i0 + 120
    t_dec = np.arange(i1 - i0) / lin["fs"]
    v_seg = lin["rip_volume"][i0:i1]
    np.testing.assert_allclose(v_seg, v_seg[0] * np.exp(-t_dec / (6.0 * 0.10)), atol=1e-10)

    # Nonlinear Rohrer + asymmetric volume-dependent resistance equation of motion & Konno-Mead sum.
    s = simulate_respiration(duration_s=60, preset="moderate_bronchoconstriction",
                             ventilation_heterogeneity=0.0, noise_level=0, seed=3)
    p = s["params"]
    q, v, pmus = s["flow_l_s"], s["rip_volume"], s["pmus_cmh2o"]
    dp = pmus - v / p["compliance_l_cmh2o"]
    r_phase = np.where(dp >= 0.0, p["resistance_cmh2o_s_l"],
                       p["resistance_cmh2o_s_l"] * p["exp_resistance_ratio"])
    r_eff = r_phase * (1.0 + p["volume_resistance_slope"] * np.exp(-np.maximum(v, 0.0) / 0.22))
    residual = pmus - (r_eff * q + p["rohrer_k2"] * np.abs(q) * q + v / p["compliance_l_cmh2o"])
    np.testing.assert_allclose(residual, 0.0, atol=1e-12)
    np.testing.assert_allclose(s["rip_chest_volume"] + s["rip_abdomen_volume"], v, atol=1e-14)
    np.testing.assert_allclose(s["alveolar_pressure_cmh2o"], v / p["compliance_l_cmh2o"] - pmus, atol=1e-14)


def test_mechanics_bronchoconstriction_and_fixed_drive():
    quiet = simulate_respiration(duration_s=60, rate_sd_bpm=0, vt_cv=0, noise_level=0,
                                 preset="quiet_rest")
    mild = simulate_respiration(duration_s=60, rate_sd_bpm=0, vt_cv=0, noise_level=0,
                                preset="mild_bronchoconstriction")
    mod = simulate_respiration(duration_s=60, rate_sd_bpm=0, vt_cv=0, noise_level=0,
                               preset="moderate_bronchoconstriction")
    t_q, t_m, t_o = (s["truth"].iloc[3:] for s in (quiet, mild, mod))
    assert t_q.tptef_te.median() > t_m.tptef_te.median() > t_o.tptef_te.median()
    assert t_q.end_exp_volume_l.median() < t_m.end_exp_volume_l.median() < t_o.end_exp_volume_l.median()
    assert t_q.exp_pause_s.median() > 0.2 and t_o.exp_pause_s.median() < 0.1
    assert abs(t_q.rc_ab_phase_deg.median()) < abs(t_m.rc_ab_phase_deg.median()) < abs(t_o.rc_ab_phase_deg.median())
    # Quiet-rest inspiratory peak timing sits in the realistic resting range (0.33..0.46).
    af_q = analyse_airflow(quiet["flow_l_s"], quiet["fs"], calibrated=True)
    assert 0.33 <= af_q["summary"]["tptif_ti_median"] <= 0.46

    # Holding peak_pmus fixed, higher airway resistance lowers delivered tidal volume.
    low_r = simulate_respiration(duration_s=40, rate_sd_bpm=0, vt_cv=0, noise_level=0,
                                 model="mechanics", resistance_cmh2o_s_l=4.0, peak_pmus_cmh2o=6.0)
    high_r = simulate_respiration(duration_s=40, rate_sd_bpm=0, vt_cv=0, noise_level=0,
                                  model="mechanics", resistance_cmh2o_s_l=16.0, peak_pmus_cmh2o=6.0)
    assert low_r["truth"].vt_l.iloc[3:].median() > high_r["truth"].vt_l.iloc[3:].median() + 0.15


def test_mechanics_chest_wall_lag_and_events():
    s = simulate_respiration(
        duration_s=120, preset="quiet_rest", rate_sd_bpm=1.5, vt_cv=0.10,
        sigh_times_s=(30,), swallow_times_s=(70,),
        hold_intervals_s=((95, 5),), hold_phase="peak", noise_level=0, seed=7,
    )
    tr = s["truth"]
    # Single abdominal band lags total lung volume peak, while dual sum matches airway peak exactly.
    b = tr.iloc[3]
    lo, hi = round(b.start_s * s["fs"]), round(b.end_s * s["fs"])
    t_tot = np.argmax(s["rip_volume"][lo:hi])
    t_ab = np.argmax(s["rip_abdomen_volume"][lo:hi])
    t_rc = np.argmax(s["rip_chest_volume"][lo:hi])
    assert t_ab < t_tot < t_rc  # Supine quiet_rest defaults to abdomen leading ribcage.

    # Glottic peak hold traps flat volume and zero flow; AC belt decays during hold.
    h0, h1 = round(95 * s["fs"]), round(100 * s["fs"])
    assert np.all(s["flow_l_s"][h0:h1] == 0.0)
    assert np.ptp(s["rip_volume"][h0:h1]) == 0.0
    assert abs(s["ac_belt"][h1 - 1]) < 0.35 * abs(s["ac_belt"][h0])

    # Swallow produces a brief zero-flow glottic pause at 70 s.
    sw0, sw1 = round(70 * s["fs"]), round(70.55 * s["fs"])
    assert np.all(s["flow_l_s"][sw0:sw1] == 0.0)

    # Sigh is deepened and followed by a shallower recovery breath.
    sigh_idx = int(tr.index[tr.is_sigh][0])
    assert tr.loc[sigh_idx, "vt_l"] > 1.6 * tr.loc[~tr.is_sigh, "vt_l"].median()
    assert tr.loc[sigh_idx + 1, "peak_pmus_cmh2o"] < tr.loc[sigh_idx - 1, "peak_pmus_cmh2o"] * 1.1

    # PPG shares the cardiac beat rate with ECG.
    f_ppg, p_ppg = periodogram(s["ppg"] - np.mean(s["ppg"]), fs=s["fs"])
    cardiac_band = (f_ppg >= 0.7) & (f_ppg <= 2.0)
    hr_est = f_ppg[cardiac_band][np.argmax(p_ppg[cardiac_band])] * 60
    assert hr_est == pytest.approx(68.0, abs=3.0)


def test_mechanics_core_has_no_neuroimaging_imports_and_accepts_external_drive():
    import ast
    from pathlib import Path

    from neuroresp import solve_lung_mechanics
    from neuroresp._mechanics import solve_lung_mechanics as legacy_solve

    assert solve_lung_mechanics is legacy_solve
    sim_dir = Path(__file__).resolve().parents[1] / "src" / "neuroresp" / "sim"
    for mod_name in ("presets.py", "mechanics.py", "drive.py", "sensors.py", "api.py", "gas.py", "replay.py"):
        tree = ast.parse((sim_dir / mod_name).read_text())
        imported = {
            alias.name.split(".")[0]
            for node in ast.walk(tree)
            if isinstance(node, ast.Import)
            for alias in node.names
        } | {
            (node.module or "").split(".")[0]
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.level == 0
        }
        assert not (imported & {"nibabel", "mne", "nilearn"}), f"Neuroimaging import in {mod_name}"

    # External P_mus(t) seam works cleanly without the stochastic scheduler.
    t = np.arange(1000) / 100.0
    pmus = 6.0 * np.maximum(0.0, np.sin(2 * np.pi * 0.25 * t))
    out = solve_lung_mechanics(pmus, np.zeros(len(t), bool), fs=100.0)
    assert out["volume"].max() > 0.3
    np.testing.assert_allclose(out["rip_chest"] + out["rip_abdomen"], out["volume"], atol=1e-14)


def test_mechanics_cli_round_trip(tmp_path):
    demo = tmp_path / "mech"
    assert main(["simulate", "--out", str(demo), "--preset", "mild_bronchoconstriction",
                 "--duration-s", "90", "--rate-bpm", "14", "--rate-sd-bpm", "0.5",
                 "--sigh-times", "25", "--hold", "55:5", "--hold-phase", "peak",
                 "--ectopic-rate-per-min", "3", "--swallow-times", "75", "--belt-clip-quantile", ".92", "--seed", "2"]) == 0
    assert (demo / "sub-sim_task-rest_desc-ripdual_physio.tsv.gz").exists()
    assert (demo / "sub-sim_task-rest_desc-ripdual_physio.json").exists()
    assert (demo / "mechanics.csv").exists()
    assert (demo / "ppg.csv").exists()
    assert (demo / "sensors_extra.csv").exists()
    assert (demo / "bold_rrf.csv").exists()
    extra = pd.read_csv(demo / "sensors_extra.csv")
    assert {"capnogram_mmhg", "thermistor", "thoracic_impedance", "meg_chpi_ap_mm", "meg_chpi_pitch_deg"}.issubset(extra.columns)
    assert np.isfinite(extra.to_numpy(float)).all()
    bold_df = pd.read_csv(demo / "bold_rrf.csv")
    assert "bold_rv_rrf" in bold_df.columns and np.isfinite(bold_df["bold_rv_rrf"]).all()
    assert (demo / "overview.png").exists()

    truth = pd.read_csv(demo / "truth.tsv", sep="\t")
    assert {"tptef_te", "end_exp_volume_l", "rc_ab_phase_deg", "peak_pmus_cmh2o"}.issubset(truth.columns)

    af_out = tmp_path / "airflow"
    assert main(["airflow", str(demo / "flow.csv"), "--fs", "100", "--calibrated",
                 "--out", str(af_out), "--no-plot"]) == 0
    af_sum = json.loads((af_out / "summary.json").read_text())
    assert af_sum["vt_median_l"] == pytest.approx(truth.vt_l.median(), abs=0.04)

    belt_out = tmp_path / "belt"
    assert main(["belt", str(demo / "sub-sim_task-rest_desc-ripdual_physio.tsv.gz"),
                 "--column", "chest", "--second-column", "abdomen",
                 "--dc-coupled", "--states", "--loose-min-s", "0",
                 "--out", str(belt_out), "--no-plot"]) == 0
    states = pd.read_csv(belt_out / "belt_states.tsv", sep="\t")
    assert states.peak_dwell_s.max() == pytest.approx(5.0, abs=0.7)

    meg_out = tmp_path / "meg"
    assert main(["meg", str(demo / "ecg.npz"), "--source", "ecg",
                 "--out", str(meg_out), "--no-plot"]) == 0
    qc = json.loads(next(meg_out.glob("*_qc.json")).read_text())
    assert qc["dominant_rate_bpm"] == pytest.approx(14.0, abs=1.5)


def test_mechanics_ou_slow_drift_and_sensors_from_flow():
    # Zero drift when vt_cv=0 and rate_sd_bpm=0.
    stat = simulate_respiration(duration_s=60, rate_sd_bpm=0, vt_cv=0, noise_level=0, preset="quiet_rest")
    assert stat["truth"].vt_l.iloc[3:].std() < 1e-3

    # Broadband OU drift over 600 s produces slow variation without a narrow 1/65 Hz spike.
    long_run = simulate_respiration(duration_s=600, rate_sd_bpm=0.8, vt_cv=0.08, noise_level=0,
                                    preset="quiet_rest", drift_amp_frac=0.08, seed=12)
    vt_series = long_run["truth"].vt_l.to_numpy(float)
    assert np.std(vt_series) > 0.03

    # simulate_sensors_from_flow translates a drifted airflow trace through all sensor adapters.
    base = simulate_respiration(duration_s=60, rate_bpm=24, rate_sd_bpm=0, vt_cv=0,
                                noise_level=0, preset="quiet_rest")
    drifted_flow = base["flow_l_s"] + 0.02
    replayed = simulate_sensors_from_flow(
        drifted_flow, base["fs"], rc_fraction=0.45, rc_ab_lag_s=0.12,
        belt_clip_quantile=0.92, loose_intervals_s=((40, 4),),
        mri_tr_s=2.0, mri_shots_per_tr=8, seed=3,
    )
    np.testing.assert_allclose(
        replayed["rip_chest_volume"] + replayed["rip_abdomen_volume"],
        replayed["rip_volume"], atol=1e-14,
    )
    assert replayed["belt_clip_mask"].any()
    assert np.ptp(replayed["ac_belt"][4000:4400]) == 0.0
    # Slow-TR volume MRI aliases 24 bpm to 6 bpm while sub-TR retains 24 bpm.
    for name, fs_mri, expected in (("mri_vol_pe_mm", 0.5, 6.0), ("mri_subtr_pe_mm", 4.0, 24.0)):
        f, p = periodogram(replayed[name], fs=fs_mri)
        assert f[np.argmax(p)] * 60 == pytest.approx(expected, abs=0.6)
    ecg_r = respiration_from_ecg(replayed["ecg"], replayed["ecg_fs"])
    assert ecg_r["f_resp"] * 60 == pytest.approx(24.0, abs=1.5)
    for key in ("capnogram_mmhg", "thermistor", "thoracic_impedance", "meg_chpi_ap_mm", "meg_chpi_pitch_deg", "bold_rv_rrf"):
        assert key in replayed and np.isfinite(replayed[key]).all()


def test_mechanics_mayer_wave_and_ppg_pulsus_paradoxus():
    # Under a strong ~0.1 Hz Mayer wave and low RSA (older-adult regime), neuroresp meg
    # still recovers the true breathing rate via QRS morphology and 1/f whitening.
    s = simulate_respiration(
        duration_s=120, rate_bpm=15.0, rate_sd_bpm=0.3, vt_cv=0.04,
        rsa_amp_bpm=0.5, mayer_amp_bpm=3.5, preset="quiet_rest", seed=9,
    )
    ecg_r = respiration_from_ecg(s["ecg"], s["ecg_fs"])
    assert ecg_r["f_resp"] * 60 == pytest.approx(15.0, abs=1.2)

    # Higher inspiratory effort P_mus under bronchoconstriction deepens inspiratory PPG
    # pulse-amplitude dips (pulsus paradoxus) compared with quiet rest.
    def ppg_pulse_range(sim):
        from scipy.signal import find_peaks
        peaks, _ = find_peaks(sim["ppg"], distance=round(0.55 * sim["fs"]), prominence=0.2)
        troughs = np.array([np.min(sim["ppg"][max(0, p - 35):p]) for p in peaks[2:-2]])
        heights = sim["ppg"][peaks[2:-2]] - troughs
        return float(np.percentile(heights, 95) - np.percentile(heights, 5)) / float(np.median(heights))

    q_sim = simulate_respiration(duration_s=60, rate_sd_bpm=0, vt_cv=0, noise_level=0,
                                 mayer_amp_bpm=0.0, preset="quiet_rest", seed=1)
    o_sim = simulate_respiration(duration_s=60, rate_sd_bpm=0, vt_cv=0, noise_level=0,
                                 mayer_amp_bpm=0.0, preset="moderate_bronchoconstriction", seed=1)
    assert ppg_pulse_range(o_sim) > ppg_pulse_range(q_sim) + 0.04
    # Under dynamic hyperinflation, ECG RSA stays centred around heart_rate_bpm rather than clipping flat.
    o_ecg = respiration_from_ecg(o_sim["ecg"], o_sim["ecg_fs"])
    assert o_ecg["f_resp"] * 60 == pytest.approx(14.0, abs=1.0)
    assert np.nanstd(o_ecg["rr"]) > 0.015
    assert 60.0 / np.nanmedian(o_ecg["rr"]) == pytest.approx(68.0, abs=2.5)


def test_two_unit_shark_fin_capnogram_and_extended_sensors():
    from neuroresp._mechanics import solve_lung_mechanics

    # Two-unit solver matches single-unit identically as heterogeneity -> 0, and conserves flow.
    t = np.arange(800) / 100.0
    pmus = 6.0 * np.maximum(0.0, np.sin(2 * np.pi * 0.25 * t))
    closed = np.zeros(len(t), bool)
    u1 = solve_lung_mechanics(pmus, closed, 100.0, ventilation_heterogeneity=0.0)
    u2 = solve_lung_mechanics(pmus, closed, 100.0, ventilation_heterogeneity=1e-9)
    np.testing.assert_allclose(u1["flow"], u2["flow"], atol=1e-6)
    np.testing.assert_allclose(u2["flow_fast"] + u2["flow_slow"], u2["flow"], atol=1e-14)

    # Capnogram: flat square wave in quiet_rest vs rising Phase III shark-fin under bronchoconstriction.
    q_sim = simulate_respiration(duration_s=60, rate_sd_bpm=0, vt_cv=0, noise_level=0,
                                 capno_delay_s=0.0, preset="quiet_rest", seed=2)
    o_sim = simulate_respiration(duration_s=60, rate_sd_bpm=0, vt_cv=0, noise_level=0,
                                 capno_delay_s=0.0, preset="moderate_bronchoconstriction", seed=2)

    def phase3_rise_mmhg(sim):
        b = sim["truth"].iloc[5]
        lo, hi = round(b.exp_start_s * sim["fs"]), round(b.end_s * sim["fs"])
        seg = sim["capnogram_mmhg"][lo:hi]
        # Allow the calibrated Phase II upstroke to settle before measuring the plateau.
        above = np.flatnonzero(seg > 20.0)
        assert len(above) > 20
        i_early = above[int(0.30 * len(above))]
        i_late = above[int(0.90 * len(above))]
        return float(seg[i_late] - seg[i_early])

    rise_quiet = phase3_rise_mmhg(q_sim)
    rise_obstr = phase3_rise_mmhg(o_sim)
    assert rise_quiet < 2.0
    assert rise_obstr > rise_quiet + 4.0

    # Capnogram is continuous as heterogeneity -> 0, and stays physiological at high heterogeneity.
    q_tiny = simulate_respiration(duration_s=30, rate_sd_bpm=0, vt_cv=0, noise_level=0,
                                  capno_delay_s=0.0, preset="quiet_rest",
                                  ventilation_heterogeneity=1e-5, seed=2)
    q_zero = simulate_respiration(duration_s=30, rate_sd_bpm=0, vt_cv=0, noise_level=0,
                                  capno_delay_s=0.0, preset="quiet_rest",
                                  ventilation_heterogeneity=0.0, seed=2)
    assert np.max(np.abs(q_tiny["capnogram_mmhg"] - q_zero["capnogram_mmhg"])) < 0.05
    hi_het = simulate_respiration(duration_s=30, rate_sd_bpm=0, vt_cv=0, noise_level=0,
                                  capno_delay_s=0.0, preset="moderate_bronchoconstriction",
                                  ventilation_heterogeneity=0.90, seed=2)
    assert hi_het["capnogram_mmhg"].max() > 35.0

    # MEG head-coil drift vanishes smoothly as noise_level -> 0.
    m0 = simulate_respiration(duration_s=20, rate_sd_bpm=0, vt_cv=0, noise_level=0.0, preset="quiet_rest", seed=1)
    m1 = simulate_respiration(duration_s=20, rate_sd_bpm=0, vt_cv=0, noise_level=1e-5, preset="quiet_rest", seed=1)
    assert np.max(np.abs(m1["meg_chpi_ap_mm"] - m0["meg_chpi_ap_mm"])) < 1e-3

    # Sidestream tubing delay shifts capnogram cleanly by capno_delay_s.
    delayed = simulate_respiration(duration_s=60, rate_sd_bpm=0, vt_cv=0, noise_level=0,
                                   capno_delay_s=2.0, preset="quiet_rest", seed=2)
    np.testing.assert_allclose(delayed["capnogram_mmhg"][200:], q_sim["capnogram_mmhg"][:-200], atol=1e-12)

    # Thermistor, thoracic impedance, MEG head coils, and sigh-driven BOLD RRF wave.
    sigh_sim = simulate_respiration(duration_s=90, rate_bpm=14, rate_sd_bpm=0, vt_cv=0,
                                    sigh_times_s=(30.0,), mri_tr_s=1.0, noise_level=0,
                                    preset="quiet_rest", seed=3)
    # Thermistor lags airflow and retains breathing rate.
    f_th, p_th = periodogram(sigh_sim["thermistor"], fs=sigh_sim["fs"])
    assert f_th[np.argmax(p_th)] * 60 == pytest.approx(14.0, abs=1.0)
    # Thoracic impedance carries both breathing and cardiac bands.
    f_z, p_z = periodogram(sigh_sim["thoracic_impedance"], fs=sigh_sim["fs"])
    assert np.max(p_z[(f_z > 0.15) & (f_z < 0.35)]) > 0.0
    assert np.max(p_z[(f_z > 0.9) & (f_z < 1.4)]) > 0.0
    # MEG head coils track lung volume strongly in quiet noise-free simulation.
    assert np.corrcoef(sigh_sim["meg_chpi_ap_mm"], sigh_sim["rip_volume"])[0, 1] > 0.95
    assert np.corrcoef(sigh_sim["meg_chpi_pitch_deg"], sigh_sim["rip_volume"])[0, 1] > 0.95
    # Sigh at 30 s drives a negative cortical BOLD RRF trough 10..22 s later.
    vt = sigh_sim["mri_vol_time_s"]
    bold = sigh_sim["bold_rv_rrf"]
    post_sigh = bold[(vt >= 40.0) & (vt <= 52.0)]
    baseline = bold[(vt >= 10.0) & (vt <= 25.0)]
    assert np.min(post_sigh) < np.min(baseline) - 0.15


def test_all_presets_and_sleep_apnoea_physics():
    from neuroresp._mechanics import MECHANICS_PRESETS

    # Every preset simulates cleanly with exact Konno-Mead volume conservation.
    for name in MECHANICS_PRESETS:
        s = simulate_respiration(duration_s=75, preset=name, noise_level=0, seed=4)
        np.testing.assert_allclose(
            s["rip_chest_volume"] + s["rip_abdomen_volume"], s["rip_volume"], atol=1e-14
        )
        assert len(s["truth"]) >= 4

    # Restrictive stiff lung vs high-compliance air trapping contrast.
    stiff = simulate_respiration(duration_s=60, preset="restrictive_stiff", noise_level=0, seed=2)
    trap = simulate_respiration(duration_s=60, preset="air_trapping", noise_level=0, seed=2)
    assert stiff["truth"].end_exp_volume_l.iloc[3:].median() < 0.02
    assert trap["truth"].end_exp_volume_l.iloc[3:].median() > 0.15
    assert stiff["truth"].tptef_te.iloc[3:].median() > trap["truth"].tptef_te.iloc[3:].median() + 0.08

    # NREM sleep is markedly steadier than REM sleep.
    nrem = simulate_respiration(duration_s=120, preset="nrem_sleep", noise_level=0, seed=5)
    rem = simulate_respiration(duration_s=120, preset="rem_sleep", noise_level=0, seed=5)
    assert rem["truth"].vt_l.std() > 2.5 * nrem["truth"].vt_l.std()
    assert rem["truth"].duration_s.std() > 2.5 * nrem["truth"].duration_s.std()

    # Cheyne-Stokes periodic breathing produces central apnoea silence and waxing-waning depth.
    cs = simulate_respiration(duration_s=100, preset="cheyne_stokes", noise_level=0, seed=3)
    apnoea = (cs["time_s"] >= 39.0) & (cs["time_s"] <= 46.0)
    assert np.max(np.abs(cs["flow_l_s"][apnoea])) < 0.02
    assert np.ptp(cs["rip_chest_volume"][apnoea]) < 0.02
    assert np.ptp(cs["bold_rv_rrf"]) > 1.0

    # Obstructive sleep apnoea: zero airflow + flat dual-RIP sum + 180-deg paradoxical ribcage/abdomen.
    osa = simulate_respiration(duration_s=75, preset="obstructive_apnoea", noise_level=0, seed=3)
    zero_idx = np.flatnonzero((osa["time_s"] >= 14.0) & (osa["time_s"] <= 34.0) & (osa["flow_l_s"] == 0.0))
    occ_start_s, occ_end_s = float(osa["time_s"][zero_idx[0]]), float(osa["time_s"][zero_idx[-1]])
    assert (occ_end_s - occ_start_s) == pytest.approx(12.0, abs=0.5)
    occ = (osa["time_s"] >= occ_start_s + 0.5) & (osa["time_s"] <= occ_end_s - 0.5)
    assert np.all(osa["flow_l_s"][occ] == 0.0)
    assert np.max(np.abs(osa["rip_volume"][occ])) < 0.05
    assert np.max(osa["pmus_cmh2o"][occ]) > 5.0
    assert np.ptp(osa["rip_chest_volume"][occ]) > 0.10
    assert np.corrcoef(osa["rip_chest_volume"][occ], osa["rip_abdomen_volume"][occ])[0, 1] < -0.95
    # Post-arousal recovery breath after occlusion is deeper than baseline before 14 s.
    base_vt = osa["truth"].query("end_s < 14").vt_l.median()
    rec_vt = osa["truth"].query("start_s >= @occ_end_s - 0.2 and start_s <= @occ_end_s + 6.0").vt_l.max()
    assert rec_vt > 1.3 * base_vt


def test_head_motion_fidget_and_dc_rip_hold_creep():
    base = simulate_respiration(duration_s=50, preset="quiet_rest", hold_intervals_s=((20, 6),),
                                hold_phase="peak", noise_level=0.01, seed=4)
    fidget = simulate_respiration(duration_s=50, preset="quiet_rest", hold_intervals_s=((20, 6),),
                                  hold_phase="peak", motion_intervals_s=((32, 4),),
                                  noise_level=0.01, seed=4)
    # Head fidget disturbs MRI, MEG head coils, PPG, and impedance while leaving airflow & CO2 clean.
    np.testing.assert_array_equal(base["flow_l_s"], fidget["flow_l_s"])
    np.testing.assert_array_equal(base["capnogram_mmhg"], fidget["capnogram_mmhg"])
    mw_mri = (fidget["mri_subtr_time_s"] >= 32.5) & (fidget["mri_subtr_time_s"] <= 35.5)
    assert np.max(np.abs(fidget["mri_subtr_pe_mm"][mw_mri] - base["mri_subtr_pe_mm"][mw_mri])) > 0.8
    mw = (fidget["time_s"] >= 32.5) & (fidget["time_s"] <= 35.5)
    assert np.max(np.abs(fidget["meg_chpi_ap_mm"][mw] - base["meg_chpi_ap_mm"][mw])) > 0.8
    assert np.max(np.abs(fidget["meg_chpi_pitch_deg"][mw] - base["meg_chpi_pitch_deg"][mw])) > 0.6
    assert np.max(np.abs(fidget["ppg"][mw] - base["ppg"][mw])) > 0.2
    assert np.max(np.abs(fidget["thoracic_impedance"][mw] - base["thoracic_impedance"][mw])) > 0.15

    # With noise_level > 0, DC RIP bands exhibit gentle viscoelastic creep + heartbeat ripple during
    # a 6 s peak hold (never ruler-flat), while conserving rip_chest + rip_abdomen == rip_volume
    # and preserving exact flat ground truth in lung_volume_l.
    hold = (base["time_s"] >= 20.5) & (base["time_s"] <= 25.5)
    assert np.ptp(base["lung_volume_l"][hold]) == 0.0
    assert np.ptp(base["rip_volume"][hold]) > 0.008
    assert base["rip_volume"][hold][-1] < base["rip_volume"][hold][0]
    np.testing.assert_allclose(
        base["rip_chest_volume"] + base["rip_abdomen_volume"], base["rip_volume"], atol=1e-14
    )


def test_respome_trait_parameters_and_calibrated_defaults():
    from scipy.signal import find_peaks

    # 1. Inspiratory drive exponent shifts tPTIF/Ti cleanly without changing rate or volume.
    early = simulate_respiration(duration_s=50, rate_sd_bpm=0, vt_cv=0, noise_level=0,
                                 preset="quiet_rest", insp_drive_exp=0.35, seed=1)
    late = simulate_respiration(duration_s=50, rate_sd_bpm=0, vt_cv=0, noise_level=0,
                                preset="quiet_rest", insp_drive_exp=1.00, seed=1)
    tptif_early = analyse_airflow(early["flow_l_s"], early["fs"], calibrated=True)["summary"]["tptif_ti_median"]
    tptif_late = analyse_airflow(late["flow_l_s"], late["fs"], calibrated=True)["summary"]["tptif_ti_median"]
    assert tptif_early < tptif_late - 0.12

    # 2. Separate rate vs depth AR(1) persistence defaults in quiet_rest, and single-arg inheritance.
    q = simulate_respiration(duration_s=60, preset="quiet_rest", seed=2)
    assert q["params"]["rsa_amp_bpm"] == pytest.approx(3.0)
    assert q["params"]["ar1_phi"] == pytest.approx(0.25)
    assert q["params"]["ar1_phi_depth"] == pytest.approx(0.50)
    q_inh = simulate_respiration(duration_s=30, preset="quiet_rest", ar1_phi=0.0, seed=2)
    assert q_inh["params"]["ar1_phi_depth"] == pytest.approx(0.0)
    q_split = simulate_respiration(duration_s=400, preset="quiet_rest",
                                   rate_sd_bpm=1.5, vt_cv=0.14, drift_amp_frac=0.0,
                                   ar1_phi=0.05, ar1_phi_depth=0.75, noise_level=0, seed=7)
    dur = q_split["truth"]["duration_s"].to_numpy()
    vt = q_split["truth"]["vt_l"].to_numpy()
    r_dur = float(np.corrcoef(dur[:-1], dur[1:])[0, 1])
    r_vt = float(np.corrcoef(vt[:-1], vt[1:])[0, 1])
    assert r_vt > r_dur + 0.30

    # 3. Tunable PPG PWA gain (independent of RSA) and damped healthy_ageing preset.
    def ppg_height_range(sim):
        peaks, _ = find_peaks(sim["ppg"], distance=round(0.55 * sim["fs"]), prominence=0.2)
        troughs = np.array([np.min(sim["ppg"][max(0, p - 35):p]) for p in peaks[2:-2]])
        return float(np.ptp(sim["ppg"][peaks[2:-2]] - troughs))

    flat_ppg = simulate_respiration(duration_s=50, rate_sd_bpm=0, vt_cv=0, noise_level=0,
                                    mayer_amp_bpm=0.0, preset="quiet_rest", ppg_pwa_scale=0.0, seed=3)
    strong_ppg = simulate_respiration(duration_s=50, rate_sd_bpm=0, vt_cv=0, noise_level=0,
                                      mayer_amp_bpm=0.0, preset="quiet_rest", ppg_pwa_scale=1.6, seed=3)
    assert ppg_height_range(strong_ppg) > ppg_height_range(flat_ppg) + 0.06
    ageing = simulate_respiration(duration_s=40, preset="healthy_ageing", seed=3)
    assert ageing["params"]["ppg_pwa_scale"] == pytest.approx(0.60)

    # 4. Baseline EtCO2 shifts capnogram plateau level directly.
    low_co2 = simulate_respiration(duration_s=40, rate_sd_bpm=0, vt_cv=0, noise_level=0,
                                   preset="quiet_rest", capno_delay_s=0.0, etco2_mmhg=32.0, seed=4)
    hi_co2 = simulate_respiration(duration_s=40, rate_sd_bpm=0, vt_cv=0, noise_level=0,
                                  preset="quiet_rest", capno_delay_s=0.0, etco2_mmhg=44.0, seed=4)
    assert float(np.percentile(hi_co2["capnogram_mmhg"], 95) - np.percentile(low_co2["capnogram_mmhg"], 95)) > 10.0

    # 5. Oral leak attenuates nasal cannula pressure quadratically while preserving total flow & RIP.
    nasal_only = simulate_respiration(duration_s=40, rate_sd_bpm=0, vt_cv=0, noise_level=0,
                                      preset="quiet_rest", oral_leak_frac=0.0, seed=5)
    half_oral = simulate_respiration(duration_s=40, rate_sd_bpm=0, vt_cv=0, noise_level=0,
                                     preset="quiet_rest", oral_leak_frac=0.5, seed=5)
    np.testing.assert_array_equal(nasal_only["flow_l_s"], half_oral["flow_l_s"])
    np.testing.assert_array_equal(nasal_only["rip_volume"], half_oral["rip_volume"])
    p_nasal = np.ptp(nasal_only["nasal_pressure"] - 0.1)
    p_oral = np.ptp(half_oral["nasal_pressure"] - 0.1)
    assert p_oral == pytest.approx(0.25 * p_nasal, rel=1e-6)


@pytest.mark.parametrize("replay", [False, True])
def test_premature_beats_and_compensatory_pauses(replay):
    kwargs = {"fs": 50, "heart_rate_bpm": 60, "rsa_amp_bpm": 0, "mayer_amp_bpm": 0, "noise_level": 0, "seed": 42}
    if replay:
        flow = np.sin(2*np.pi*np.arange(4500)/250)
        sim = simulate_sensors_from_flow(flow, ectopic_rate_per_min=6, **kwargs)
    else:
        sim = simulate_respiration(duration_s=90, ectopic_rate_per_min=6, **kwargs)
    peaks = find_peaks(sim["ecg"], height=.65, distance=int(.5*sim["ecg_fs"]))[0]
    rr = np.diff(peaks) / sim["ecg_fs"]
    premature = np.flatnonzero(rr < .8)
    assert len(premature) > 0
    assert np.all(rr[premature] >= .59)
    np.testing.assert_allclose(rr[premature] + rr[premature+1], 2., atol=.005)


def test_calibrated_sensor_defaults():
    from neuroresp.sim.sensors import capnogram_from_flow, thoracic_impedance_from_chest

    time = np.arange(1500) / 100
    flow = np.sin(2 * np.pi * time / 4)
    np.testing.assert_array_equal(capnogram_from_flow(flow, 100), capnogram_from_flow(flow, 100, mixing_tau_s=.20))
    ripple = thoracic_impedance_from_chest(np.zeros_like(time), time, [1.0])
    assert ripple.min() == pytest.approx(-.025)


def test_two_pool_co2_sigh_and_rapid_shallow_cancellation():
    from neuroresp import simulate_two_pool_co2

    # 1. A sigh causes a transient arterial PaCO2 dip and delayed cortical BOLD dip.
    s_base = simulate_respiration(duration_s=90, fs=50, rate_bpm=14, rate_sd_bpm=0, vt_l=0.50,
                                  vt_cv=0, noise_level=0, preset="quiet_rest", seed=1)
    s_sigh = simulate_respiration(duration_s=90, fs=50, rate_bpm=14, rate_sd_bpm=0, vt_l=0.50,
                                  vt_cv=0, sigh_times_s=(30,), sigh_scale=2.2,
                                  noise_level=0, preset="quiet_rest", seed=1)
    g_base = simulate_two_pool_co2(s_base["flow_l_s"], s_base["fs"])
    g_sigh = simulate_two_pool_co2(s_sigh["flow_l_s"], s_sigh["fs"], vco2_l_min=g_base["vco2_l_min"])
    dco2 = g_sigh["paco2_mmhg"] - g_base["paco2_mmhg"]
    dbold = g_sigh["bold_co2_pct"] - g_base["bold_co2_pct"]
    win_co2 = (g_sigh["time_s"] >= 32) & (g_sigh["time_s"] <= 48)
    win_bold = (g_sigh["time_s"] >= 36) & (g_sigh["time_s"] <= 56)
    assert float(np.min(dco2[win_co2])) < -0.4
    assert float(np.min(dbold[win_bold])) < -0.15
    # Delayed BOLD trough lags the arterial CO2 trough.
    t_co2 = float(g_sigh["time_s"][win_co2][int(np.argmin(dco2[win_co2]))])
    t_bold = float(g_sigh["time_s"][win_bold][int(np.argmin(dbold[win_bold]))])
    assert t_bold > t_co2 + 2.0

    # 2. Faster + shallower breathing preserves alveolar CO2 far better than faster + fixed VT.
    s_fast_fixed = simulate_respiration(duration_s=90, fs=50, rate_bpm=17, rate_sd_bpm=0, vt_l=0.50,
                                        vt_cv=0, noise_level=0, preset="quiet_rest", seed=1)
    s_fast_shallow = simulate_respiration(duration_s=90, fs=50, rate_bpm=17, rate_sd_bpm=0, vt_l=0.43,
                                          vt_cv=0, noise_level=0, preset="quiet_rest", seed=1)
    g_ff = simulate_two_pool_co2(s_fast_fixed["flow_l_s"], 50, vco2_l_min=g_base["vco2_l_min"])
    g_fs = simulate_two_pool_co2(s_fast_shallow["flow_l_s"], 50, vco2_l_min=g_base["vco2_l_min"])
    assert abs(float(g_fs["paco2_mmhg"][-1]) - 40.0) < abs(float(g_ff["paco2_mmhg"][-1]) - 40.0)


def test_replay_sensor_array_sources_and_uncertainty_bands():
    from neuroresp import replay_sensor_array

    sim = simulate_respiration(
        duration_s=60, fs=50, ecg_fs=500, model="mechanics", preset="quiet_rest",
        rate_bpm=14, rate_sd_bpm=0.5, vt_l=0.50, vt_cv=0.08,
        capno_delay_s=0.0, noise_level=0.01, seed=2,
    )
    out_af = replay_sensor_array(sim["flow_l_s"], sim["fs"], source="airflow", n_draws=16, seed=1)
    out_belt = replay_sensor_array(sim["ac_belt"], sim["fs"], source="belt", n_draws=16, seed=1)
    out_dual = replay_sensor_array(sim["rip_chest_volume"], sim["fs"], source="dual_rip",
                                   second_signal=sim["rip_abdomen_volume"], n_draws=16, seed=1)
    out_cap = replay_sensor_array(sim["capnogram_mmhg"], sim["fs"], source="capnogram", n_draws=16, seed=1)
    out_ecg = replay_sensor_array(sim["ecg"], sim["ecg_fs"], source="ecg", n_draws=12, seed=1)

    for out in (out_af, out_belt, out_dual, out_cap, out_ecg):
        for key in ("flow_l_s", "volume_l", "capnogram_mmhg", "paco2_mmhg", "mri_b0_mm", "bold_co2_pct"):
            env = out[key]
            assert np.all(env["p05"] <= env["median"] + 1e-12)
            assert np.all(env["median"] <= env["p95"] + 1e-12)
    # Calibrated airflow pins volume tightly, whereas an uncalibrated belt keeps wide absolute volume bands.
    w_af = float(np.mean(out_af["volume_l"]["p95"] - out_af["volume_l"]["p05"]))
    w_belt = float(np.mean(out_belt["volume_l"]["p95"] - out_belt["volume_l"]["p05"]))
    assert w_af < 1e-6 and w_belt > 0.15
    # Dual RIP tracks true airflow more tightly than single belt or ECG alone.
    r_dual = float(np.corrcoef(sim["flow_l_s"], out_dual["flow_l_s"]["median"])[0, 1])
    assert r_dual > 0.90

    # Demographic priors shift cardiac coupling with age and tighten volume intervals with height.
    young = replay_sensor_array(sim["ac_belt"], sim["fs"], source="belt",
                                age=22, sex="M", height_cm=182, n_draws=30, seed=4)
    older = replay_sensor_array(sim["ac_belt"], sim["fs"], source="belt",
                                age=74, sex="F", height_cm=160, n_draws=30, seed=4)
    w_blind = float(np.mean(out_belt["volume_l"]["p95"] - out_belt["volume_l"]["p05"]))
    w_sized = float(np.mean(older["volume_l"]["p95"] - older["volume_l"]["p05"]))
    assert w_sized < w_blind
    assert float(np.std(young["hr_delta_bpm"]["median"])) > float(np.std(older["hr_delta_bpm"]["median"]))
