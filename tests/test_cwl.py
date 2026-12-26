"""Unit tests for EEG-fMRI carbon-wire loop (CWL) respiratory extraction."""

import gzip
import json

import numpy as np
import pandas as pd
import pytest

from neuroresp import cwl, meg


def _synthetic_cwl_raw(
    fs=250.0,
    duration=180.0,
    rate_hz=0.25,
    noise_sd=0.05,
    scan_window=(20.0, 160.0),
    edge_spike=False,
    seed=0,
):
    rng = np.random.default_rng(seed)
    t = np.arange(int(duration * fs)) / fs
    x = np.sin(2.0 * np.pi * rate_hz * t)
    # Induced EMF velocity ~ dPhi/dt is 90 degrees ahead of displacement x(t).
    v = 2.0 * np.pi * rate_hz * np.cos(2.0 * np.pi * rate_hz * t)
    cwl1 = +v + rng.normal(0, noise_sd * np.std(v), t.size)
    cwl2 = -1.7 * v + rng.normal(0, noise_sd * np.std(v), t.size)
    cwl3 = rng.normal(0, np.std(v), t.size)
    if edge_spike and scan_window is not None:
        outside = (t < scan_window[0]) | (t > scan_window[1])
        cwl1[outside] += 15.0 * np.std(v) * np.sin(2.0 * np.pi * 0.15 * t[outside])
        cwl2[outside] -= 15.0 * np.std(v) * np.sin(2.0 * np.pi * 0.15 * t[outside])
    return t, x, v, np.vstack([cwl1, cwl2, cwl3])


def test_find_cwl_channels_ignores_scalp_eeg():
    ch_names = ["Fp1", "Fp2", "C3", "C4", "Cz", "CP5", "FC5", "ECG", "CWL1", "CWL2", "cw3", "CWL_ref"]
    assert cwl.find_cwl_channels(ch_names) == ["CWL1", "CWL2", "cw3", "CWL_ref"]
    assert cwl.find_cwl_channels(["Fp1", "Cz", "O1", "O2", "ECG"]) == []


def test_faraday_quadrature_recovery_and_loop_sign_fusion():
    fs, dur, hz = 250.0, 200.0, 0.25
    t, x, _v, loops = _synthetic_cwl_raw(fs=fs, duration=dur, rate_hz=hz, noise_sd=0.05, scan_window=None)
    resp = cwl.respiration_from_cwl(loops, fs=fs, ch_names=["CWL1", "CWL2", "CWL3"])
    assert resp["source"] == "cwl"
    assert resp["qc"]["status"] == "pass"
    assert resp["polarity_known"] == "false"
    assert resp["polarity_ambiguous"] is True
    assert resp["qc"]["dominant_rate_bpm"] == pytest.approx(hz * 60.0, abs=0.2)

    # CWL1 and CWL2 have opposite polarities and must both be fused without cancellation; CWL3 noise is excluded.
    assert set(resp["qc"]["selected_channels"]) == {"CWL1", "CWL2"}
    assert "CWL3" not in resp["qc"]["selected_channels"]
    assert resp["qc"]["channel_signs"]["CWL1"] * resp["qc"]["channel_signs"]["CWL2"] == -1

    # Integrated displacement must be aligned ~0/180 deg with x(t), not 90 deg quadrature.
    x4 = np.interp(resp["time_s"], t, x)
    keep = resp["valid"] & (resp["time_s"] > 10.0) & (resp["time_s"] < dur - 10.0)
    r_disp = abs(np.corrcoef(x4[keep], resp["wave"][keep])[0, 1])
    assert r_disp > 0.95


def test_orient_cwl_to_reference_positive_negative_and_noise():
    fs, dur, hz = 250.0, 180.0, 0.22
    t, x, _v, loops = _synthetic_cwl_raw(fs=fs, duration=dur, rate_hz=hz, noise_sd=0.04, scan_window=None)
    t4 = np.arange(int(dur * 4.0)) / 4.0
    x4 = np.interp(t4, t, x)

    for sign in (+1.0, -1.0):
        resp = cwl.respiration_from_cwl(loops, fs=fs, ch_names=["CWL1", "CWL2", "CWL3"])
        cwl.orient_cwl_to_reference(resp, sign * x4, ref_fs=4.0, ref_kind="fmri")
        assert resp["polarity_known"] == "approximate"
        assert resp["polarity_ambiguous"] is False
        assert resp["qc"]["ref_kind"] == "fmri"
        assert resp["qc"]["ref_agreement_r"] > 0.95
        assert resp["qc"]["ref_plv"] > 0.95
        keep = resp["valid"] & (resp["time_s"] > 10.0) & (resp["time_s"] < dur - 10.0)
        assert np.corrcoef(sign * x4[keep], resp["wave"][keep])[0, 1] > 0.95

    # Unrelated frequency reference must leave polarity uncalibrated.
    resp = cwl.respiration_from_cwl(loops, fs=fs, ch_names=["CWL1", "CWL2", "CWL3"])
    noise_ref = np.sin(2.0 * np.pi * 0.43 * t4)
    cwl.orient_cwl_to_reference(resp, noise_ref, ref_fs=4.0, ref_kind="fmri")
    assert resp["polarity_known"] == "false"
    assert resp["polarity_ambiguous"] is True
    assert resp["qc"]["ref_polarity_sign"] is None
    assert "weak" in resp["qc"]["orientation_reason"]


def test_orient_cwl_to_ecg_clean_and_ambiguous():
    fs, dur, hz = 250.0, 180.0, 0.25
    _t, _x, _v, loops = _synthetic_cwl_raw(fs=fs, duration=dur, rate_hz=hz, noise_sd=0.04, scan_window=None)
    resp = cwl.respiration_from_cwl(loops, fs=fs, ch_names=["CWL1", "CWL2", "CWL3"])
    before = resp["wave"].copy()
    ecg = {
        "wave": -np.where(np.isfinite(before), before, 0.0),
        "valid": resp["valid"].copy(),
        "observed": resp["observed"].copy(),
        "phase": np.angle(-np.exp(1j * resp["phase"])),
        "f_resp": hz,
        "rate_morph_bpm": hz * 60.0,
        "rate_rsa_bpm": hz * 60.0,
        "frac_good_beats": 0.98,
        "coverage_frac": 0.96,
        "polarity_confidence": 0.75,
        "polarity_ambiguous": False,
    }
    cwl.orient_cwl_to_ecg(resp, ecg)
    assert resp["polarity_known"] == "approximate"
    assert resp["polarity_ambiguous"] is False
    assert resp["ecg_polarity_sign"] == -1
    np.testing.assert_allclose(resp["wave"], -before, equal_nan=True)

    # Ambiguous ECG must be refused.
    resp2 = cwl.respiration_from_cwl(loops, fs=fs, ch_names=["CWL1", "CWL2", "CWL3"])
    ecg_bad = dict(ecg, polarity_ambiguous=True)
    cwl.orient_cwl_to_ecg(resp2, ecg_bad)
    assert resp2["polarity_ambiguous"] is True
    assert resp2["qc"]["orientation_reason"]


def test_scan_window_crops_unscanned_edge_artefacts():
    mne = pytest.importorskip("mne")
    fs, dur, hz = 250.0, 180.0, 0.25
    t, x, _v, loops = _synthetic_cwl_raw(fs=fs, duration=dur, rate_hz=hz, scan_window=(20.0, 160.0), edge_spike=True)
    scalp = np.random.default_rng(7).normal(0, 1, (2, t.size))
    data = np.vstack([scalp, loops])
    info = mne.create_info(["C3", "C4", "CWL1", "CWL2", "CWL3"], fs, ["eeg", "eeg", "eeg", "eeg", "eeg"])
    raw = mne.io.RawArray(data, info, verbose=False)
    tr_times = np.arange(20.0, 160.1, 2.0)
    raw.set_annotations(mne.Annotations(onset=tr_times, duration=np.zeros_like(tr_times), description=["T  1"] * tr_times.size))

    win = cwl.detect_scan_window(raw, trim_edge_s=4.0)
    assert win == pytest.approx((24.0, 156.0), abs=1e-6)

    resp = cwl.respiration_from_cwl(raw)
    assert not resp["observed"][resp["time_s"] < 24.0].any()
    assert not resp["observed"][resp["time_s"] > 156.0].any()
    assert resp["qc"]["dominant_rate_bpm"] == pytest.approx(15.0, abs=0.2)
    x4 = np.interp(resp["time_s"], t, x)
    keep = resp["valid"] & (resp["time_s"] > 30.0) & (resp["time_s"] < 150.0)
    assert abs(np.corrcoef(x4[keep], resp["wave"][keep])[0, 1]) > 0.95

    # trim_edge_s=0 disables automatic T  1 cropping.
    uncropped = cwl.respiration_from_cwl(raw, trim_edge_s=0.0)
    assert uncropped["observed"].all()
    assert uncropped["qc"]["scan_window_s"] is None


def test_extract_from_raw_and_cli_end_to_end(monkeypatch, tmp_path):
    mne = pytest.importorskip("mne")
    from neuroresp.cli import main

    fs, dur, hz = 250.0, 160.0, 0.25
    t, _x, _v, loops = _synthetic_cwl_raw(fs=fs, duration=dur, rate_hz=hz, scan_window=(10.0, 150.0))
    info = mne.create_info(["C3", "CWL1", "CWL2", "CWL3"], fs, ["eeg", "eeg", "eeg", "eeg"])
    raw = mne.io.RawArray(np.vstack([np.zeros(t.size), loops]), info, verbose=False)
    tr_times = np.arange(10.0, 150.1, 2.0)
    raw.set_annotations(mne.Annotations(onset=tr_times, duration=np.zeros_like(tr_times), description=["T  1"] * tr_times.size))
    monkeypatch.setattr(mne.io, "read_raw", lambda *a, **k: raw)

    extracted = meg.extract_from_raw("sub-01_eeg.set", source="cwl")
    assert extracted["source"] == "cwl"
    assert extracted["qc"]["dominant_rate_bpm"] == pytest.approx(15.0, abs=0.2)

    # auto mode falls back to CWL cleanly without reporting missing MEG cHPI on an EEG file.
    auto = meg.extract_from_raw("sub-01_eeg.set", source="auto")
    assert auto["source"] == "cwl" and "ecg" in auto["source_diagnostics"] and "chpi" not in auto["source_diagnostics"]

    # CLI with --source cwl and --ref-resp orientation on an fMRI volume-0 clock (shifted by first T1 = 10 s).
    # Use a non-stationary frequency-modulated breath wave so clock alignment is genuinely tested.
    t_fm = t
    phi_fm = 2.0 * np.pi * (0.20 * t_fm + 0.0005 * t_fm**2)
    x_fm = np.sin(phi_fm)
    v_fm = np.gradient(x_fm, 1.0 / fs)
    loops_fm = np.vstack([v_fm, -v_fm, np.random.default_rng(7).normal(0, 0.01, t_fm.size)])
    raw_fm = mne.io.RawArray(np.vstack([np.zeros(t_fm.size), loops_fm]), info, verbose=False)
    raw_fm.set_annotations(mne.Annotations(onset=tr_times, duration=np.zeros_like(tr_times), description=["T  1"] * tr_times.size))
    monkeypatch.setattr(mne.io, "read_raw", lambda *a, **k: raw_fm)

    ref_csv = tmp_path / "fmri_resp.csv"
    t_scan = np.arange(0.0, 140.0, 0.25)  # starts at 0 = first MRI trigger (10.0 s on EEG clock)
    pd.DataFrame({
        "time_s": t_scan,
        "respiration_z": -np.interp(10.0 + t_scan, t_fm, x_fm),
        "valid": True,
    }).to_csv(ref_csv, index=False)

    out = tmp_path / "out_cwl"
    assert main([
        "meg", "sub-01_eeg.set", "--source", "cwl",
        "--ref-resp", str(ref_csv), "--prefix", "sub-01",
        "--out", str(out),
    ]) == 0
    assert (out / "qc.png").is_file()
    summary = json.loads((out / "summary.json").read_text())
    assert summary["source"] == "cwl" and summary["polarity_known"] == "approximate"
    sidecar = json.loads((out / "sub-01_desc-cwl_physio.json").read_text())
    assert sidecar["polarity_ambiguous"] is False and sidecar["ref_kind"] == "fmri"
    with gzip.open(out / "sub-01_desc-cwl_physio.tsv.gz", "rt") as fh:
        tsv = pd.read_csv(fh, sep="\t", header=None, names=sidecar["Columns"])
    assert "cwl_velocity" in tsv.columns and len(tsv) == len(pd.read_csv(out / "respiration.csv"))
    qc = json.loads((out / "sub-01_cwl_qc.json").read_text())
    assert qc["status"] == "pass" and qc["ref_agreement_r"] > 0.95 and qc["ref_offset_s"] == pytest.approx(10.0)

    # NPZ archive support without --prefix writes cwl_qc.json (not cwl_cwl_qc.json).
    npz_path = tmp_path / "cwl_only.npz"
    np.savez(npz_path, cwl=loops, fs_cwl=fs, ch_names=np.array(["CWL1", "CWL2", "CWL3"]))
    out_npz = tmp_path / "out_npz"
    assert main(["meg", str(npz_path), "--source", "cwl", "--out", str(out_npz), "--no-plot"]) == 0
    assert json.loads((out_npz / "summary.json").read_text())["source"] == "cwl"
    assert (out_npz / "cwl_qc.json").is_file() and not (out_npz / "cwl_cwl_qc.json").exists()


def test_exact_ecg_name_fallback_when_typed_eeg(monkeypatch):
    mne = pytest.importorskip("mne")
    fs, dur = 250.0, 60.0
    info = mne.create_info(["C3", "ECG"], fs, ["eeg", "eeg"])
    raw = mne.io.RawArray(np.zeros((2, int(fs * dur))), info, verbose=False)
    called = []
    monkeypatch.setattr(mne.io, "read_raw", lambda *a, **k: raw)

    def fake_ecg(arr, sfreq):
        called.append((arr.shape, sfreq))
        raise ValueError("synthetic stop")

    monkeypatch.setattr(meg, "respiration_from_ecg", fake_ecg)
    with pytest.raises(ValueError, match="synthetic stop"):
        meg.extract_from_raw("ds_typed_eeg.set", source="ecg")
    assert called == [((int(fs * dur),), fs)]
