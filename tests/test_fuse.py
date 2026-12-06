"""Recovery of respiratory timing across sensors and public command integration."""

import json
import subprocess
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from neuroresp import fuse_cycles
from neuroresp.cli import main
from neuroresp.fuse import clipped_cycles, clipping_bias, summarize_fused


def cycles(starts, ends, depth=2.0):
    starts, ends = np.asarray(starts, float), np.asarray(ends, float)
    return pd.DataFrame(dict(start_s=starts, end_s=ends, mid_turning_s=(starts + ends) / 2,
                             duration_s=ends - starts, inst_rate_bpm=60 / (ends - starts),
                             excursion=depth, rise_fraction=0.5, source="belt", segment=0,
                             polarity_known="true"))


def cli(*args):
    tokens = [*map(str, args)]
    out, err = StringIO(), StringIO()
    code = 0
    with redirect_stdout(out), redirect_stderr(err):
        try:
            ret = main(tokens)
            if isinstance(ret, int):
                code = ret
        except SystemExit as exc:
            code = 0 if exc.code is None else (exc.code if isinstance(exc.code, int) else 1)
    if code != 0:
        raise subprocess.CalledProcessError(code, ["neuroresp", *tokens], output=out.getvalue(), stderr=err.getvalue())
    return SimpleNamespace(returncode=0, stdout=out.getvalue(), stderr=err.getvalue())


def test_clipped_cycles_and_nonoverlapping_bridge():
    belt = cycles([0, 4, 8, 12, 16], [4, 8, 12, 16, 20])
    fs, t0 = 10, -2.0
    mask = np.zeros(221, dtype=bool)
    mask[120] = True  # t = 10 s
    bad = clipped_cycles(belt, mask, fs, start_time=t0)
    np.testing.assert_array_equal(bad, [0, 0, 1, 0, 0])
    mri = cycles([3, 7, 11, 15], [7, 11, 15, 19], depth=0.02)
    result = fuse_cycles(belt, mri, belt_bad=bad)
    assert list(result.start_s) == [0, 7, 11, 16]
    assert list(result.source) == ["belt", "mri", "mri", "belt"]
    assert list(result.segment) == [0, 1, 1, 2]
    # Both cycles share the clipped turning point at 4 s.
    mask[60] = True
    assert clipped_cycles(belt, mask, fs, start_time=t0)[:2].all()
    outside = cycles([-2.01, 19], [-1, 20.01])
    assert clipped_cycles(outside, mask, fs, start_time=t0).all()
    only = fuse_cycles(belt, mri, belt_bad=bad, window=(4, 16), pad_bad=False)
    assert list(only.start_s) == [4, 12]


def test_mixed_units_and_segment_boundaries():
    belt = cycles([0, 2, 20, 23.5, 28], [2, 4, 23, 27, 32])
    belt.loc[4, "segment"] = 1
    mri = cycles([4, 12], [12, 20], depth=0.001)
    fused = fuse_cycles(belt, mri)
    assert list(fused.segment) == [0, 0, 1, 1, 2, 3, 4]
    summary = summarize_fused(fused)
    assert summary["n_sensor_switches"] == 2
    assert summary["belt_share"] == 5 / 7 and summary["mri_share"] == 2 / 7
    assert summary["duration_rmssd_s"] == 0  # Both within-bout differences are zero.
    assert not summary["depth_valid"]
    for k in ("excursion_median", "amp_lsd", "sigh_rate_per_min", "slow_depth_share",
              "ie_ratio_median", "rise_fraction_median"):
        assert summary[k] is None
    assert summarize_fused(fuse_cycles(belt, None))["excursion_median"] == 2.0
    assert not summarize_fused(fuse_cycles(belt, None), belt_clip_fraction=0.10)["depth_valid"]
    assert summarize_fused(fuse_cycles(None, None))["n_breaths"] == 0


def test_clipping_bias_uses_eligible_runs_per_feature():
    values = [[1, np.nan], [3, 5], [5, 9]]
    bias = clipping_bias(values, [True, False, False], recovered=[False, True, False])
    assert bias["clean_fraction"] == 1 / 3
    assert bias["hybrid_fraction"] == 2 / 3
    np.testing.assert_allclose(bias["clean_shift"], [-2, np.nan], equal_nan=True)
    np.testing.assert_allclose(bias["hybrid_shift"], [-1, -2])


def test_belt_to_denoise_and_fuse_cli(tmp_path):
    fs, t0 = 20, -2.0
    t = t0 + np.arange(180 * fs) / fs
    raw = np.sin(2 * np.pi * 0.25 * t)
    clip_interval = (t >= 58) & (t < 72)
    raw[clip_interval] = np.minimum(2 * raw[clip_interval], 1.25)
    path = tmp_path / "run_physio.tsv.gz"
    pd.DataFrame(raw).to_csv(path, header=False, index=False)
    (tmp_path / "run_physio.json").write_text(json.dumps({
        "SamplingFrequency": fs, "StartTime": t0, "Columns": ["respiratory"],
    }))
    belt_dir = tmp_path / "belt"
    cli("belt", path, "--upper-rail", 1.25, "--out", belt_dir, "--no-plot")
    conf = tmp_path / "model.tsv"
    cli("denoise", belt_dir / "respiration.csv", "--tr", 2, "--n-volumes", 88,
        "--out-confounds", conf)
    design = pd.read_csv(conf, sep="\t")
    assert design.shape == (88, 6) and np.isfinite(design.to_numpy()).all()
    belt = pd.read_csv(belt_dir / "breaths.tsv", sep="\t")
    mri = belt.assign(source="mri", polarity_known="false", excursion=0.05)
    mri_dir = tmp_path / "mri"
    mri_dir.mkdir()
    mri.to_csv(mri_dir / "breaths.tsv", sep="\t", index=False)
    out = tmp_path / "fused"
    cli("fuse", belt_dir, mri_dir, "--out", out, "--no-plot")
    combined = pd.read_csv(out / "fused_breaths.tsv", sep="\t")
    summary = json.loads((out / "summary.json").read_text())
    assert summary["n_sensor_switches"] == 2
    assert 0 < summary["mri_share"] < 1 and summary["sigh_rate_per_min"] is None
    clipped = (combined.start_s < 65) & (combined.end_s > 65)
    assert combined.loc[clipped, "source"].tolist() == ["mri"]
    cli("fuse", belt_dir / "breaths.tsv", mri_dir / "breaths.tsv", "--out", out, "--no-plot")
    pd.testing.assert_frame_equal(combined, pd.read_csv(out / "fused_breaths.tsv", sep="\t"))


@pytest.mark.parametrize("ambiguous", [True, False])
def test_meg_cycle_output_respects_polarity(tmp_path, monkeypatch, ambiguous):
    from neuroresp import meg
    from neuroresp.cli import main

    t = np.arange(480) / meg.FS_FEAT
    phase = t * 2 * np.pi * 0.25
    valid = (t < 42) | (t > 50)
    observed = np.ones(len(t), dtype=bool)
    resp = dict(wave=np.cos(phase), phase=phase, valid=valid, observed=observed, rate_bpm=t*0+15, hr_bpm=t*0+60,
                env=np.ones(len(t)), f_resp=0.25, rate_morph_bpm=15, rate_rsa_bpm=15,
                frac_good_beats=1.0, coverage_frac=valid.mean(), polarity_confidence=0.1 if ambiguous else 0.8,
                polarity_ambiguous=ambiguous)
    monkeypatch.setattr(meg, "extract_from_raw", lambda *a, **kw: resp)
    main(["meg", "recording.fif", "--out", str(tmp_path), "--no-plot"])
    breaths = pd.read_csv(tmp_path / "breaths.tsv", sep="\t")
    summary = json.loads((tmp_path / "summary.json").read_text())
    table = pd.read_csv(tmp_path / "respiration.csv")
    assert table["observed_mask"].all() and not table["valid"].all()
    from neuroresp import __version__
    assert summary["neuroresp_version"] == __version__
    assert summary["units"] == "a.u."
    assert summary["n_breaths"] == len(breaths) > 10 and summary["n_segments"] == 2
    assert not ((breaths.start_s < 42) & (breaths.end_s > 50)).any()
    assert set(breaths.source) == {"ecg"}
    assert set(breaths.polarity_known) == {("ambiguous" if ambiguous else "approximate")}
    assert summary["ie_ratio_median"] is None and summary["rise_fraction_median"] is None


def test_shared_trough_endpoint_tolerance():
    belt = cycles([4, 12], [7.9, 16])
    for start, end, keep in [
        (7.8999999999999995, 12.0, True),
        (7.9, 12.0 + 0.5e-6, True),
        (7.9 - 2e-6, 12.0, False),
        (7.9, 12.0 + 2e-6, False),
    ]:
        fused = fuse_cycles(belt, cycles([start], [end]))
        assert list(fused.source) == (["belt", "mri", "belt"] if keep else ["belt", "belt"])


def test_pad_bad_on_both_sides_before_window_crop():
    belt = cycles([8, 0, 16, 4, 12], [12, 4, 20, 8, 16])
    mri = cycles([4, 8, 12], [8, 12, 16])
    fused = fuse_cycles(belt, mri, belt_bad=[False, True, True, False, False], window=(4, 16))
    assert list(fused.start_s) == [4, 8, 12]
    assert list(fused.source) == ["mri", "belt", "mri"]


def test_mri_only_depth_with_rejected_belt():
    belt = cycles([0, 4], [4, 8])
    mri = cycles([0, 4], [4, 8], depth=0.05)
    fused = fuse_cycles(belt, mri, belt_bad=[True, True])
    summary = summarize_fused(fused, belt_clip_fraction=1.0)
    assert summary["belt_share"] == 0 and summary["mri_share"] == 1
    assert summary["depth_valid"]
    assert summary["excursion_median"] == 0.05


def test_window_crop_tolerates_floating_point_boundary_roundoff():
    belt = pd.DataFrame({
        "start_s": [0.0, 4.0],
        "mid_turning_s": [2.0, 6.0],
        "end_s": [4.0, 7.9],
        "duration_s": [4.0, 3.9],
        "inst_rate_bpm": [15.0, 60.0 / 3.9],
        "excursion": [1.0, 1.0],
        "rise_fraction": [0.5, 0.5],
        "source": ["belt", "belt"],
        "segment": [0, 0],
        "polarity_known": ["true", "true"],
    })
    mri = pd.DataFrame({
        "start_s": [7.8999999999999995, 11.9],
        "mid_turning_s": [9.9, 13.9],
        "end_s": [11.9, 15.900000000000002],
        "duration_s": [4.0, 4.0],
        "inst_rate_bpm": [15.0, 15.0],
        "excursion": [2.0, 2.0],
        "rise_fraction": [np.nan, np.nan],
        "source": ["mri", "mri"],
        "segment": [0, 0],
        "polarity_known": ["false", "false"],
    })
    fused = fuse_cycles(belt, mri, belt_bad=[False, False], window=(7.9, 15.9))
    assert len(fused) == 2
    assert list(fused["source"]) == ["mri", "mri"]


@pytest.mark.parametrize("complementary", [True, False])
def test_fused_coverage_is_temporal_union(tmp_path, complementary):
    # Same coverage of each sensor; complementary observed halves cover the
    # whole scan, whereas coincident halves only cover half.
    for name, starts in (("belt", [0, 2]), ("mri", [4, 6] if complementary else [0, 2])):
        folder = tmp_path / name
        folder.mkdir()
        cycles(starts, np.array(starts) + 2).to_csv(folder / "breaths.tsv", sep="\t", index=False)
        (folder / "metadata.json").write_text(json.dumps({"qc": {"coverage_frac": .5}}))
        observed = np.arange(80) >= 40 if name == "mri" and complementary else np.arange(80) < 40
        pd.DataFrame({"time_s": np.arange(80)/10, "observed_mask": observed}).to_csv(
            folder / "respiration.csv", index=False)
    out = tmp_path / "out"
    cli("fuse", tmp_path / "belt", tmp_path / "mri", "--out", out, "--no-plot")
    s = json.loads((out / "summary.json").read_text())
    assert s["belt_coverage_frac"] == s["mri_coverage_frac"] == .5
    assert s["fused_coverage_frac"] == pytest.approx(1.0 if complementary else .5)


@pytest.mark.parametrize("flag", ["clipped", "belt_bad", "clip_fraction"])
def test_fused_sigh_rate_censored_when_clipped_belt_sigh_is_lost(flag):
    starts = np.arange(40) * 4
    belt = cycles(starts, starts + 4, depth=1.)
    belt.loc[20, "excursion"] = 1.5  # A true deep sigh was capped below the threshold.
    bad = np.zeros(40, bool)
    bad[20] = True
    kwargs = {}
    if flag == "clipped":
        belt["clipped"] = bad
        fused = fuse_cycles(belt, None)
    else:
        fused = fuse_cycles(belt, None, belt_bad=bad)
        if flag == "clip_fraction":
            kwargs["belt_clip_fraction"] = .005
            # A reloaded table has lost its in-memory rejection provenance.
            fused.attrs.clear()
    assert len(fused) == 37  # Clipped cycle and its two padded neighbours.
    assert not fused.clipped.any()
    assert set(fused.source) == {"belt"}
    summary = summarize_fused(fused, **kwargs)
    assert summary["sigh_rate_censored"] is True
    assert summary["sigh_rate_per_min"] is None
    assert summary["depth_valid"] is True


def test_fuse_cli_clips_prescan_belt_and_preserves_prolonged_rail_censoring(tmp_path):
    from neuroresp.belt import cli_run as belt_cli
    from neuroresp.breaths import COLUMNS
    from neuroresp.fuse import cli_run

    fs = 25
    # Pre-scan fast breathing (-20..0 s) + slower scan breathing (0..60 s).
    t = np.arange(-20, 60, 1 / fs)
    rate_hz = np.where((t >= 0) & (t < 60), 0.15, 0.43)
    sig = np.sin(2 * np.pi * np.cumsum(rate_hz) / fs)
    src = tmp_path / "belt.csv"
    pd.DataFrame({"respiratory": sig}).to_csv(src, index=False)
    src.with_suffix(".json").write_text(json.dumps({"SamplingFrequency": fs, "StartTime": -20}))
    belt_dir = tmp_path / "belt_out"
    belt_cli([str(src), "--column", "respiratory", "--out", str(belt_dir), "--no-plot"])
    mri_dir = tmp_path / "mri_out"
    mri_dir.mkdir()
    pd.DataFrame(columns=COLUMNS).to_csv(mri_dir / "breaths.tsv", sep="\t", index=False)
    (mri_dir / "metadata.json").write_text(json.dumps({"acquisition": {"n_frames": 60, "tr_s": 1}}))
    fused_dir = tmp_path / "fused_out"
    cli_run([str(belt_dir), str(mri_dir), "--out", str(fused_dir), "--no-plot"])
    cycles = pd.read_csv(fused_dir / "fused_breaths.tsv", sep="\t")
    summary = json.loads((fused_dir / "summary.json").read_text())
    assert (cycles.start_s >= -1e-6).all() and (cycles.end_s <= 60 + 1e-6).all()
    assert summary["cycle_rate_mean_bpm"] == pytest.approx(9.0, abs=0.5)

    # Prolonged saturation (>= 4 s rail) becomes unobserved in belt, yet must stay censored in fuse.
    t2 = np.arange(0, 100, 1 / fs)
    sig2 = np.sin(2 * np.pi * t2 / 4)
    sig2[(t2 >= 40) & (t2 < 49)] = 2.0
    src2 = tmp_path / "rail.csv"
    pd.DataFrame({"respiratory": sig2}).to_csv(src2, index=False)
    src2.with_suffix(".json").write_text(json.dumps({"SamplingFrequency": fs, "StartTime": 0}))
    belt_dir2 = tmp_path / "rail_out"
    belt_cli([str(src2), "--column", "respiratory", "--upper-rail", "2", "--lower-rail", "-3",
              "--out", str(belt_dir2), "--no-plot"])
    mri_dir2 = tmp_path / "mri_out2"
    mri_dir2.mkdir()
    pd.DataFrame(columns=COLUMNS).to_csv(mri_dir2 / "breaths.tsv", sep="\t", index=False)
    (mri_dir2 / "metadata.json").write_text(json.dumps({"acquisition": {"n_frames": 100, "tr_s": 1}}))
    fused_dir2 = tmp_path / "fused_out2"
    cli_run([str(belt_dir2), str(mri_dir2), "--out", str(fused_dir2), "--no-plot"])
    summary2 = json.loads((fused_dir2 / "summary.json").read_text())
    assert summary2["sigh_rate_censored"] is True
    assert summary2["sigh_rate_per_min"] is None


def test_fuse_cli_blocks_output_into_input_directory(tmp_path):
    from neuroresp.breaths import COLUMNS
    from neuroresp.fuse import cli_run

    belt_dir, mri_dir = tmp_path / "belt", tmp_path / "mri"
    belt_dir.mkdir()
    mri_dir.mkdir()
    pd.DataFrame(columns=COLUMNS).to_csv(belt_dir / "breaths.tsv", sep="\t", index=False)
    pd.DataFrame(columns=COLUMNS).to_csv(mri_dir / "breaths.tsv", sep="\t", index=False)
    (belt_dir / "summary.json").write_text('{"original": true}')
    with pytest.raises(ValueError, match="overwrite an input file"):
        cli_run([str(belt_dir), str(mri_dir), "--out", str(belt_dir), "--no-plot"])
    assert json.loads((belt_dir / "summary.json").read_text()) == {"original": True}


def test_fuse_waveforms_belt_b0_and_ecg_precision_weighting():
    from phrenic import simulate_respiration

    from neuroresp import fuse_waveforms, respiration_from_ecg

    sim = simulate_respiration(
        duration_s=90.0, fs=50.0, ecg_fs=500.0, model="mechanics", preset="quiet_rest",
        rate_bpm=14.0, rate_sd_bpm=0.6, vt_l=0.50, vt_cv=0.10,
        sigh_times_s=(25.0, 62.0), belt_clip_quantile=0.86,
        mri_tr_s=1.5, mri_shots_per_tr=8, rsa_amp_bpm=4.0, noise_level=0.01, seed=3,
    )
    t = sim["time_s"]
    true_vol = sim["rip_volume"]
    clip_mask = sim["belt_clip_mask"]
    assert clip_mask.sum() > 50

    # 1. Clipped belt + MRI B0 rescues saturated peaks while keeping clean flanks intact.
    b0_res = fuse_waveforms(t, sim["ac_belt"], clip_mask, (sim["mri_subtr_time_s"], sim["mri_subtr_pe_mm"]))
    assert b0_res["rescued_fraction"] == pytest.approx(clip_mask.mean())
    assert b0_res["aux_corr"]["aux"] > 0.85
    far_clean = (~clip_mask) & (b0_res["fused_sd"] == 0.0)
    assert far_clean.sum() > 200
    np.testing.assert_array_equal(b0_res["fused"][far_clean], sim["ac_belt"][far_clean])
    assert np.mean(b0_res["fused_sd"][clip_mask]) > np.mean(b0_res["fused_sd"][~clip_mask])
    assert np.all(b0_res["fused_p05"] <= b0_res["fused"])
    assert np.all(b0_res["fused"] <= b0_res["fused_p95"])

    # 2. Joint Belt + MRI B0 + ECG combines by inverse variance and rejects a corrupted channel.
    ecg_r = respiration_from_ecg(sim["ecg"], sim["ecg_fs"])
    t_ecg = ecg_r["time_s"]
    rng = np.random.default_rng(9)
    noise_only = rng.standard_normal(len(t_ecg))
    joint = fuse_waveforms(
        t, sim["ac_belt"], clip_mask,
        {"mri": (sim["mri_subtr_time_s"], sim["mri_subtr_pe_mm"]),
         "ecg": (t_ecg, ecg_r["wave"]),
         "bad": (t_ecg, noise_only)},
        n_draws=10, seed=1,
    )
    assert joint["aux_weights"]["bad"] == 0.0
    assert joint["aux_weights"]["mri"] > 0.0 and joint["aux_weights"]["ecg"] > 0.0
    assert joint["aux_weights"]["mri"] + joint["aux_weights"]["ecg"] == pytest.approx(1.0)
    assert joint["draws"].shape == (10, len(t))
    # Combined precision gives strictly tighter uncertainty over clipped peaks than MRI alone.
    assert np.mean(joint["fused_sd"][clip_mask]) < np.mean(b0_res["fused_sd"][clip_mask])
    # Rescued waveform recovers correlation with unclipped lung volume inside clipped peaks.
    r_clipped = float(np.corrcoef(true_vol, sim["ac_belt"])[0, 1])
    r_joint = float(np.corrcoef(true_vol, joint["fused"])[0, 1])
    assert r_joint > r_clipped


def test_fuse_cli_writes_fused_respiration_with_optional_ecg(tmp_path):
    from neuroresp.breaths import COLUMNS
    from neuroresp.fuse import cli_run

    t = np.arange(0.0, 60.0, 0.1)
    true_wave = np.sin(2.0 * np.pi * 0.22 * t)
    rail = 0.70
    clipped = np.minimum(true_wave, rail)
    bad = true_wave >= rail

    belt_dir, mri_dir, ecg_dir, out_dir = (tmp_path / k for k in ("belt", "mri", "ecg", "fused"))
    for d in (belt_dir, mri_dir, ecg_dir):
        d.mkdir()
    pd.DataFrame(columns=COLUMNS).to_csv(belt_dir / "breaths.tsv", sep="\t", index=False)
    pd.DataFrame(columns=COLUMNS).to_csv(mri_dir / "breaths.tsv", sep="\t", index=False)
    pd.DataFrame({"time_s": t, "respiration": clipped, "rail_clipped": bad.astype(int)}).to_csv(
        belt_dir / "respiration.csv", index=False,
    )
    pd.DataFrame({"time_s": t[::2], "respiration": -1.5 * true_wave[::2]}).to_csv(
        mri_dir / "respiration.csv", index=False,
    )
    pd.DataFrame({"time_s": t[::2], "respiration": 0.8 * true_wave[::2]}).to_csv(
        ecg_dir / "respiration.csv", index=False,
    )

    assert cli_run([str(belt_dir), str(mri_dir), "--ecg", str(ecg_dir), "--out", str(out_dir), "--no-plot"]) == 0
    fused_csv = pd.read_csv(out_dir / "fused_respiration.csv")
    assert {"time_s", "respiration", "respiration_sd", "p05", "p95", "belt_bad"}.issubset(fused_csv)
    assert float(np.corrcoef(fused_csv["respiration"], true_wave)[0, 1]) > 0.99
    summary = json.loads((out_dir / "summary.json").read_text())
    from neuroresp import __version__
    assert summary["neuroresp_version"] == __version__
    assert summary["units"] == "a.u."
    assert summary["waveform_rescue"]["rescued_fraction"] > 0.15
    assert summary["waveform_rescue"]["aux_weights"]["mri"] > 0.0
    assert summary["waveform_rescue"]["aux_weights"]["ecg"] > 0.0


def test_fuse_cli_rescues_clipping_with_belt_and_meg_outputs(tmp_path):
    from phrenic import simulate_respiration
    from neuroresp.breaths import COLUMNS
    from neuroresp.io import load_resp_csv

    sim = simulate_respiration(duration_s=90, fs=50, ecg_fs=500, model="mechanics",
                               preset="quiet_rest", belt_clip_quantile=0.86, seed=3,
                               rsa_amp_bpm=4, noise_level=0.01)
    belt, mri, ecg, fused = (tmp_path / name for name in ("belt", "mri", "ecg", "fused"))
    belt_file = tmp_path / "belt.csv"
    pd.DataFrame({"belt": sim["ac_belt"]}).to_csv(belt_file, index=False)
    cli("belt", belt_file, "--fs", 50, "--upper-rail", sim["belt_upper_rail"],
        "--out", belt, "--no-plot")
    ecg_file = tmp_path / "ecg.npz"
    np.savez(ecg_file, ecg=sim["ecg"], fs_ecg=sim["ecg_fs"])
    cli("meg", ecg_file, "--source", "ecg", "--out", ecg, "--no-plot")
    mri.mkdir()
    pd.DataFrame(columns=COLUMNS).to_csv(mri / "breaths.tsv", sep="\t", index=False)
    pd.DataFrame({"time_s": sim["mri_subtr_time_s"], "respiration": sim["mri_subtr_pe_mm"]}).to_csv(
        mri / "respiration.csv", index=False)

    # Use a different waveform clock to exercise alignment to the native clipping mask.
    belt_csv = belt / "respiration.csv"
    samples = pd.read_csv(belt_csv).iloc[1::3]
    assert samples.observed_mask.all()
    samples.to_csv(belt_csv, index=False)
    cli("fuse", belt, mri, "--ecg", ecg, "--out", fused)
    result = pd.read_csv(fused / "fused_respiration.csv")
    mask_file = next(belt.glob("*_desc-belt_physio.json"))
    flags = pd.read_csv(mask_file.with_suffix(".tsv.gz"), sep="\t", header=None,
                        names=json.loads(mask_file.read_text())["Columns"])
    assert not flags.loose_belt.any()
    assert result.belt_bad.sum() > 0
    np.testing.assert_array_equal(result.belt_bad, flags.rail_clipped.iloc[1::3])
    rescue = json.loads((fused / "summary.json").read_text())["waveform_rescue"]
    assert rescue["rescued_fraction"] > 0
    assert rescue["aux_weights"]["ecg"] > 0
    assert (fused / "overlay_qc.png").is_file()
    for csv in (ecg / "respiration.csv", fused / "fused_respiration.csv"):
        with pytest.raises(ValueError, match="required tracker columns"):
            load_resp_csv(csv)
    for invalid_ecg in (tmp_path / "missing.csv", mri / "breaths.tsv"):
        with pytest.raises(subprocess.CalledProcessError) as err:
            cli("fuse", belt, mri, "--ecg", invalid_ecg, "--out", fused)
        assert "Cannot read --ecg waveform" in err.value.stderr
