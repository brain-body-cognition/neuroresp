"""Unit tests for neuroresp.meg (ECG-derived respiration, slow-breather floor, cardiac SSP)."""
import gzip
import json
import sys

import numpy as np
import pytest
from scipy import signal

from neuroresp import meg as M

FS_ECG, FS = 1000.0, 250.0
DUR = 300.0


def synthetic_ecg(rate_hz=0.25, hr=65.0, seed=0, rsa_time_offset=0.0):
    """Gaussian QRS train; R amplitude rises with inspiration volume and heart rate rises (RSA) near end-inspiration."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(DUR * FS_ECG)) / FS_ECG
    resp = np.sin(2 * np.pi * rate_hz * t)
    beats, tb = [], 0.5
    while tb < DUR - 1:
        beats.append(tb)
        hr_now = hr * (1 + 0.06 * np.sin(2 * np.pi * rate_hz * (tb + rsa_time_offset))) + rng.normal(0, 0.5)
        tb += 60 / hr_now
    ecg = 0.02 * rng.normal(size=len(t))
    for b in beats:
        amp = 1 + 0.15 * np.sin(2 * np.pi * rate_hz * b)
        ecg += amp * np.exp(-0.5 * ((t - b) / 0.012) ** 2)
    return ecg, resp, np.array(beats)


def test_ecg_feature_clock_matches_waveform():
    ecg, _, _ = synthetic_ecg()
    result = M.respiration_from_ecg(ecg, FS_ECG, n_out=997)
    assert result["fs_hz"] == 4.0
    assert result["wave"].shape == result["time_s"].shape
    np.testing.assert_array_equal(result["time_s"], np.arange(997) / 4.0)


def test_breath_phase_tracks_volume():
    ecg, resp, _ = synthetic_ecg()
    r = M.respiration_from_ecg(ecg, FS_ECG)
    assert abs(r["f_resp"] * 60 - 15.0) < 1.0
    true = np.angle(signal.hilbert(resp[:: int(FS_ECG / M.FS_FEAT)][: len(r["phase"])]))
    d = np.angle(np.exp(1j * (r["phase"] - true)))[40:-40]
    assert abs(np.angle(np.mean(np.exp(1j * d)))) < np.radians(25)


def test_slow_breather_below_6bpm_no_harmonic_jump():
    """Regression test for the Schumann slow-breather bug (4.5-6 bpm jumping to ~24 bpm)."""
    ecg, resp, _ = synthetic_ecg(rate_hz=0.085, hr=62.0, seed=7)  # 5.1 breaths/min
    r = M.respiration_from_ecg(ecg, FS_ECG)
    assert abs(r["f_resp"] * 60 - 5.1) < 0.8
    assert abs(r["rate_morph_bpm"] - 5.1) < 0.8
    assert abs(r["rate_rsa_bpm"] - 5.1) < 0.8
    true = np.angle(signal.hilbert(resp[:: int(FS_ECG / M.FS_FEAT)][: len(r["phase"])]))
    d = np.angle(np.exp(1j * (r["phase"] - true)))[40:-40]
    assert np.abs(np.mean(np.exp(1j * d))) > 0.85


def test_planted_modulation_and_cardiac_ssp():
    rng = np.random.default_rng(1)
    ecg, _, beats = synthetic_ecg(seed=1)
    n = int(DUR * FS)
    t = np.arange(n) / FS
    n_ch = 40
    pos = rng.normal(size=(n_ch, 3))
    regions = M.sensor_regions(pos, 4)
    alpha = np.sin(2 * np.pi * 10 * t) * (1 + 0.2 * np.sin(2 * np.pi * 0.25 * t))
    meg = rng.normal(size=(n_ch, n))
    meg[:10] += 3 * alpha
    topo = rng.normal(size=n_ch)
    qrs = np.zeros(n)
    for b in beats:
        qrs += np.exp(-0.5 * ((t - b) / 0.02) ** 2)
    meg += 20 * topo[:, None] * qrs[None]
    d = M.extract_run(meg, FS, regions, ecg, FS_ECG)
    ph = d["resp"]["phase"]
    a = d["bandpow"][2]
    valid = d["resp"]["valid"]
    a = a[:, valid]
    m = 2 * np.mean((a - a.mean(1, keepdims=True)) * np.exp(-1j * ph[valid])[None], 1)
    assert np.abs(m[:10]).mean() > 5 * np.abs(m[10:]).mean()
    assert np.abs(np.angle(m[:10].mean())) < np.radians(40)
    cos = abs(d["ssp_ecg_topo"][:, 0] @ topo) / np.linalg.norm(topo)
    assert cos > 0.95


def test_no_cardiac_field_means_no_projection():
    rng = np.random.default_rng(2)
    ecg, _, _ = synthetic_ecg(seed=2)
    n = int(DUR * FS)
    t = np.arange(n) / FS
    meg = rng.normal(size=(40, n))
    meg[:10] += 3 * np.sin(2 * np.pi * 10 * t) * (1 + 0.2 * np.sin(2 * np.pi * 0.25 * t))
    d = M.extract_run(meg, FS, M.sensor_regions(rng.normal(size=(40, 3)), 4), ecg, FS_ECG)
    assert d["ssp_ecg_topo"].shape[1] == 0
    assert np.allclose(d["bandpow"], d["bandpow_nossp"])


def test_qc_gate_boundaries_and_unusable_phase():
    resp = dict(f_resp=0.25, rate_morph_bpm=15, rate_rsa_bpm=16.5, frac_good_beats=0.9,
                phase=np.zeros(4), valid=np.ones(4, bool), coverage_frac=0.90,
                polarity_confidence=0.8, polarity_ambiguous=False)
    assert M.meg_resp_qc(resp) == {
        "status": "pass", "dominant_rate_bpm": 15.0, "morph_rsa_diff_bpm": 1.5,
        "frac_good_beats": 0.9, "flags": [], "coverage_frac": 0.90,
        "polarity_confidence": 0.8, "polarity_ambiguous": False,
    }
    qc = M.meg_resp_qc(dict(resp, frac_good_beats=0.89, rate_rsa_bpm=16.51))
    assert qc["status"] == "warn"
    assert set(qc["flags"]) == {"few_good_beats", "morph_rsa_disagreement"}
    for coverage, status in [(0.89, "warn"), (0.75, "warn"), (0.749, "fail")]:
        qc = M.meg_resp_qc(dict(resp, coverage_frac=coverage))
        assert qc["status"] == status and "low_coverage" in qc["flags"]
    qc = M.meg_resp_qc(dict(resp, polarity_confidence=0.1, polarity_ambiguous=True))
    assert qc["status"] == "warn" and "polarity_ambiguous" in qc["flags"]
    for change, flag in [
        ({"valid": np.zeros(4, bool)}, "no_valid_phase"),
        ({"rate_rsa_bpm": np.nan}, "invalid_rate"),
        ({"frac_good_beats": 0}, "invalid_good_beat_fraction"),
    ]:
        qc = M.meg_resp_qc(dict(resp, **change))
        assert qc["status"] == "fail" and flag in qc["flags"]


def test_bids_physio_and_npz_cli(tmp_path):
    ecg, _, _ = synthetic_ecg()
    recording = tmp_path / "run.npz"
    np.savez(recording, ecg=ecg, fs_ecg=FS_ECG)
    out = tmp_path / "physio"
    assert M.cli_run([str(recording), "--out", str(out), "--prefix", "sub-01_task-rest"]) == 0
    stem = "sub-01_task-rest_desc-ecg_physio"
    meta = json.loads((out / f"{stem}.json").read_text())
    assert meta["SamplingFrequency"] == 4 and meta["StartTime"] == 0
    assert all(term in meta["phase"]["Description"] for term in ("Phase 0", "RSA", "end-inspiration"))
    expected = M.respiration_from_ecg(ecg, FS_ECG)
    assert M.meg_resp_qc(expected)["status"] == "pass"
    with gzip.open(out / f"{stem}.tsv.gz", "rt") as f:
        data = np.loadtxt(f, delimiter="\t", converters=lambda token: np.nan if token == "n/a" else float(token),
                          encoding="utf-8")
    assert data.shape == (int(DUR * M.FS_FEAT), len(meta["Columns"]))
    for idx, name in enumerate(meta["Columns"]):
        np.testing.assert_allclose(data[:, idx], expected[name], equal_nan=True)


def test_raw_loader_optional_dependency(monkeypatch):
    monkeypatch.setitem(sys.modules, "mne", None)
    with pytest.raises(ImportError, match=r"pip install neuroresp\[meg\]"):
        M.extract_from_raw("rest_raw.fif")


def test_mne_raw_loader(tmp_path):
    mne = pytest.importorskip("mne")
    ecg, _, _ = synthetic_ecg()
    ecg = ecg[:80000:4]
    raw = mne.io.RawArray(np.stack((np.zeros_like(ecg), ecg)),
                          mne.create_info(["aux", "cardiac"], FS_ECG / 4, ["misc", "ecg"]), verbose=False)
    path = tmp_path / "rest_raw.fif"
    raw.save(path, fmt="double", verbose=False)
    expected = M.respiration_from_ecg(ecg, FS_ECG / 4)
    for name in (None, "cardiac"):
        np.testing.assert_allclose(M.extract_from_raw(path, ecg_ch=name)["wave"], expected["wave"])


def test_ecg_without_beats():
    with pytest.raises(ValueError, match="20 usable beats"):
        M.respiration_from_ecg(np.zeros(6000), 100)


def test_fast_breather_polarity_and_rr_timestamps():
    ecg, truth, _ = synthetic_ecg(rate_hz=0.35, rsa_time_offset=0.56)
    resp = M.respiration_from_ecg(ecg, FS_ECG)
    qc = M.meg_resp_qc(resp)
    assert abs(qc["dominant_rate_bpm"] - 21) < 1
    valid = resp["valid"].copy()
    valid[:40] = valid[-40:] = False
    assert np.corrcoef(resp["wave"][valid], truth[::250][valid])[0, 1] > 0.95
    assert qc["status"] == "pass"
    assert qc["polarity_confidence"] > 0.5
    assert not qc["polarity_ambiguous"]

    peaks, good, _, _ = M.r_peaks(ecg, FS_ECG)
    t = peaks / FS_ECG
    expected = M._grid((t[1:] + t[:-1]) / 2, np.diff(t), good[1:], len(valid))
    np.testing.assert_allclose(resp["rr"][valid], expected[valid], rtol=1e-6)


def test_fast_breather_can_have_clear_rate_but_ambiguous_polarity(tmp_path):
    # Offset RSA so the near-zero lag window supports the two signs about equally.
    ecg, _, _ = synthetic_ecg(rate_hz=0.35, rsa_time_offset=1.05)
    resp = M.respiration_from_ecg(ecg, FS_ECG)
    qc = M.meg_resp_qc(resp)
    assert abs(qc["dominant_rate_bpm"] - 21) < 1
    assert qc["polarity_confidence"] < 0.2 and qc["polarity_ambiguous"]
    assert qc["status"] == "warn" and qc["flags"] == ["polarity_ambiguous"]
    _, sidecar = M.write_meg_physio_bids(tmp_path, resp)
    meta = json.loads(sidecar.read_text())
    assert meta["polarity_ambiguous"] is True
    assert meta["polarity_confidence"] == qc["polarity_confidence"]
    assert "alignment with end-inspiration is uncertain" in meta["phase"]["Description"]


def test_dropout_masks_exported_physiology_and_fails_coverage(tmp_path):
    ecg, _, _ = synthetic_ecg()
    ecg = ecg[:180000]
    ecg[50000:130000] = 0
    resp = M.respiration_from_ecg(ecg, FS_ECG)
    qc = M.meg_resp_qc(resp)
    gap = slice(50 * 4, 130 * 4)
    assert qc["frac_good_beats"] > 0.95
    assert 0.52 < qc["coverage_frac"] < 0.56
    assert qc["status"] == "fail" and "low_coverage" in qc["flags"]
    assert not resp["valid"][gap].any()
    for key in ("wave", "phase", "env", "rr", "rate_bpm", "hr_bpm"):
        assert np.isnan(resp[key][gap]).all()
        assert np.isfinite(resp[key][[25 * 4, 155 * 4]]).all()
    assert np.isnan(resp["slow"]["rv_1hz"][50:130]).all()
    tsv, sidecar = M.write_meg_physio_bids(tmp_path, resp)
    columns = json.loads(sidecar.read_text())["Columns"]
    with gzip.open(tsv, "rt") as f:
        rows = [line.split() for line in f][gap]
    for row in rows:
        assert row[columns.index("valid")] == "0"
        assert all(row[columns.index(k)] == "n/a" for k in ("wave", "phase", "hr_bpm"))


@pytest.mark.parametrize("fs", [1000, 250])
def test_stft_resamples_actual_frame_centres(fs):
    rng = np.random.default_rng(123)
    x = rng.normal(size=(1, 60 * fs))
    n_out = 60 * 4
    freqs, regional = M.region_spectrogram(x, fs, np.array([0]), n_out)
    freq, centres, z = signal.stft(x[0], fs, nperseg=fs, noverlap=fs - round(fs / 4),
                                    boundary=None, padded=False)
    logpower = np.log10(abs(z[freq == 10][0]) ** 2 + 1e-40)
    expected = np.interp(np.arange(n_out) / 4, centres, logpower)
    np.testing.assert_allclose(regional[0, freqs == 10][0], expected, atol=1e-6)


def test_phase_masked_field_recovers_planted_amplitude():
    phase = np.linspace(-np.pi, np.pi, 240, endpoint=False)
    valid = abs(phase) < np.pi / 3
    x = np.stack([2 + np.cos(phase), -3 + 0.4 * np.cos(phase) - 0.8 * np.sin(phase)])
    x = np.repeat(x, 50, axis=1)
    fit = M.resp_locked_field(x, 200, phase, valid)
    np.testing.assert_allclose(fit, [[1, 0], [0.4, -0.8]], atol=1e-6)
    assert np.isnan(M.resp_locked_field(x, 200, phase, np.zeros_like(valid))).all()


def test_bad_channels_can_empty_interior_and_final_regions():
    ecg, _, _ = synthetic_ecg()
    ecg = ecg[:70000]
    x = np.random.default_rng(0).normal(size=(5, 70 * int(FS)))
    regions = np.array([0, 0, 1, 2, 3])
    missing = [1, 3]
    d = M.extract_run(x, FS, regions, ecg, FS_ECG, bad_channels=np.isin(regions, missing))
    assert d["region_spec"].shape[0] == 4
    assert np.isnan(d["region_spec"][missing]).all()
    assert np.isfinite(d["region_spec"][[0, 2]]).all()
    i, j = np.triu_indices(4, 1)
    missing_edges = np.isin(i, missing) | np.isin(j, missing)
    for band in d["conn"].values():
        assert np.isnan(band["env"][missing]).all()
        for key in ("plain", "orth", "win_plain", "win_orth"):
            assert np.isnan(band[key][..., missing_edges]).all()
            assert np.isfinite(band[key][..., ~missing_edges]).all()


def test_both_archives_share_recording_clock_and_ecg_sign(tmp_path):
    from neuroresp.cli import main

    ecg, _, _ = synthetic_ecg()
    recording = tmp_path / "ecg.npz"
    poses = tmp_path / "poses.npz"
    np.savez(recording, ecg=ecg, fs_ecg=FS_ECG)
    t = np.arange(int(DUR * 10)) / 10
    motion = np.zeros((len(t), 6))
    motion[:, 1] = motion[:, 3] = -0.1 * np.sin(2 * np.pi * 0.25 * t)
    np.savez(poses, t_pos=t, motion_6=motion)
    assert main(["meg", str(recording), "--chpi-pos", str(poses), "--source", "both",
                 "--skip-start", "10", "--out", str(tmp_path), "--no-plot"]) == 0
    qc = json.loads((tmp_path / "chpi_chpi_qc.json").read_text())
    assert qc["ecg_polarity_sign"] == -1 and qc["ecg_agreement_r"] > .95
    assert qc["polarity_known"] == "approximate"
    assert (tmp_path / "ecg" / "ecg_desc-ecg_physio.tsv.gz").is_file()
    assert not list(tmp_path.rglob("*.png"))


@pytest.mark.parametrize("fs,hr,noise", [
    (1000, 68, 0), (1000, 68, 0.001), (1000, 68, 0.01),
    (500, 72, 0), (250, 70, 0), (125, 70, 0),
])
def test_fixed_ecg_has_no_respiratory_modulation(fs, hr, noise):
    """Analytic fixed-QRS train from the independent review, with optional sensor noise."""
    t = np.arange(round(120 * fs)) / fs
    lead = np.random.default_rng(1).normal(0, noise, len(t))
    for beat in np.arange(0.5, 120, 60 / hr):
        idx = np.flatnonzero(abs(t - beat) < 0.1)
        lead[idx] += np.exp(-0.5 * ((t[idx] - beat) / 0.012) ** 2)
    r = M.respiration_from_ecg(lead, fs)
    qc = M.meg_resp_qc(r)
    assert qc["status"] == "fail"
    assert "weak_respiratory_modulation" in qc["flags"]
    assert not r["valid"].any()
    assert not any(v["supported"] for v in qc["modulation_quality"].values())


@pytest.mark.parametrize("noise", [0, 0.001, 0.01])
def test_simulator_uncoupled_ecg_fails_qc(noise):
    from phrenic import simulate_respiration

    sim = simulate_respiration(duration_s=120, heart_rate_bpm=68,
                               rsa_amp_bpm=0, qrs_mod_depth=0, noise_level=noise)
    r = M.respiration_from_ecg(sim["ecg"], sim["ecg_fs"])
    qc = M.meg_resp_qc(r)
    assert qc["status"] == "fail"
    assert "weak_respiratory_modulation" in qc["flags"]
    assert not r["valid"].any()


def test_ecg_rate_transition_preserves_local_fundamentals():
    from phrenic import simulate_respiration

    slow = simulate_respiration(duration_s=120, rate_bpm=10, rate_sd_bpm=0, vt_cv=0, seed=1)
    fast = simulate_respiration(duration_s=120, rate_bpm=22, rate_sd_bpm=0, vt_cv=0, seed=2)
    r = M.respiration_from_ecg(np.r_[slow["ecg"], fast["ecg"]], slow["ecg_fs"])
    qc = M.meg_resp_qc(r)
    assert qc["status"] == "warn"
    assert qc["rate_nonstationary"] and "rate_nonstationary" in qc["flags"]
    assert 10 < qc["rate_shift_bpm"] < 14
    assert qc["rate_shift_ratio"] >= 1.5
    for expected, idx in [(10, slice(40, 440)), (22, slice(520, 920))]:
        valid = r["valid"][idx]
        rates = r["rate_bpm"][idx][valid]
        assert valid.mean() > 0.9
        assert abs(np.nanmedian(rates) - expected) < 1.5
        assert np.mean(abs(rates - expected) < 1.5) > 0.9


def test_modulation_quality_independent_of_ecg_voltage_scale():
    ecg, _, _ = synthetic_ecg()
    for factor in (1e-3, 1, 1e3):
        r = M.respiration_from_ecg(factor * ecg, FS_ECG)
        qc = M.meg_resp_qc(r)
        assert qc["status"] == "pass"
        assert qc["modulation_quality"]["r_amp"]["supported"]


@pytest.mark.parametrize("slow_rate,fast_rate", [(5, 10), (20, 27)])
def test_moderate_rate_shift_stays_quiet_without_suppressing_fundamental(slow_rate, fast_rate):
    from phrenic import simulate_respiration

    slow = simulate_respiration(duration_s=120, rate_bpm=slow_rate, rate_sd_bpm=0, vt_cv=0, seed=1)
    fast = simulate_respiration(duration_s=120, rate_bpm=fast_rate, rate_sd_bpm=0, vt_cv=0, seed=2)
    r = M.respiration_from_ecg(np.r_[slow["ecg"], fast["ecg"]], slow["ecg_fs"])
    qc = M.meg_resp_qc(r)
    assert not qc["rate_nonstationary"]
    assert "rate_nonstationary" not in qc["flags"]
    # The 5 -> 10 case still needs the original passband protection even
    # though its absolute shift is below the QC warning threshold.
    assert (qc["rate_shift_bpm"] < 6 and qc["rate_shift_ratio"] >= 1.5
            if slow_rate == 5 else
            qc["rate_shift_bpm"] >= 6 and qc["rate_shift_ratio"] < 1.5)
    for expected, idx in [(slow_rate, slice(40, 440)), (fast_rate, slice(520, 920))]:
        valid = r["valid"][idx]
        assert valid.mean() > 0.9
        assert abs(np.nanmedian(r["rate_bpm"][idx][valid]) - expected) < 1.5


def test_top_level_exports_and_meg_overwrite_guard(tmp_path):
    import neuroresp

    for name in ("respiration_from_ecg", "extract_from_raw", "run_extraction",
                 "process_extraction", "build_design", "orthogonalise_against_tedana", "denoise_nifti"):
        assert callable(getattr(neuroresp, name))
        assert name in neuroresp.__all__
    fake_in = tmp_path / "summary.json"
    fake_in.write_text("{}")
    with pytest.raises(SystemExit) as exc:
        M.cli_run([str(fake_in), "--out", str(tmp_path), "--no-plot"])
    assert exc.value.code != 0
    assert fake_in.read_text() == "{}"
