"""Active-coil preflight, anatomical respiratory timing and MEG source selection."""

import gzip
import json

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.transform import Rotation

from neuroresp import chpi, ctf, meg

DURATION = 120


def head_poses(t, pitch=True, ap=True, step=False):
    """Encode known head-to-device motion into MNE's device-to-head pose rows."""
    cycle = np.sin(2 * np.pi * 0.23 * t)
    pitch_deg = 0.12 * cycle * pitch
    rot = Rotation.from_euler("x", -pitch_deg[:, None], degrees=True)
    # An unrelated, larger oscillation along LR can dominate a 6-DOF spectral peak.
    loc = np.column_stack((0.5 * np.sin(2 * np.pi * 0.47 * t), -0.25 * cycle * ap, np.zeros(len(t))))
    if step:
        loc[t >= 58, 2] += 5
    pos = np.zeros((len(t), 10))
    pos[:, 0] = t
    pos[:, 1:4] = rot.as_quat()[:, :3]
    pos[:, 4:7] = -rot.apply(loc / 1000)
    return pos


def estimate(pitch=True, ap=True, step=False, gap=False):
    t = np.arange(10 * DURATION) / 10
    if gap:
        t = t[(t < 85) | (t > 88)]
    return chpi._respiration_from_poses(head_poses(t, pitch, ap, step), np.zeros(len(t)), DURATION)


def raw_recording(*, flags=7, fields=True, with_ecg=False):
    mne = pytest.importorskip("mne")
    fs = 400
    t = np.arange(DURATION * fs) / fs
    names, types = ["MEG0112", "STI201"], ["grad", "stim"]
    field = np.random.default_rng(2).normal(0, 0.001, len(t))
    field += sum(np.sin(2 * np.pi * h * t) for h in (83, 113, 147))
    data = [field * fields, np.broadcast_to(flags, t.shape)]
    if with_ecg:
        names.append("cardiac")
        types.append("ecg")
        data.append(np.sin(t))
    info = mne.create_info(names, fs, types)
    coils = [{"number": i, "coil_freq": h} for i, h in enumerate((83, 113, 147), 1)]
    with info._unlock():
        info["hpi_meas"] = [{"hpi_coils": coils}]
        info["hpi_subsystem"] = {
            "event_channel": "STI201",
            "hpi_coils": [{"event_bits": [b]} for b in (1, 2, 4)],
        }
    return mne.io.RawArray(data, info, first_samp=3200, verbose=False)


def fitted_poses(monkeypatch, t):
    """Replace the physical solver only. Check its quality criteria and absolute clock."""

    mne = pytest.importorskip("mne")
    def amps(raw, *, tmin, tmax, t_step_min, t_window, verbose):
        assert t_step_min == 0.1
        assert t_window == .2
        return raw.first_time, tmin, tmax

    def locs(info, offset, *, t_step_max, verbose):
        assert t_step_max == 0.1
        return offset

    def pos(info, offset, *, gof_limit, verbose):
        assert gof_limit == 0.98
        first, start, stop = offset
        poses = head_poses(t[(t >= start) & (t <= (np.inf if stop is None else stop))])
        poses[:, 0] += first
        return poses

    monkeypatch.setattr(mne.chpi, "compute_chpi_amplitudes", amps)
    monkeypatch.setattr(mne.chpi, "compute_chpi_locs", locs)
    monkeypatch.setattr(mne.chpi, "compute_head_pos", pos)


@pytest.mark.parametrize("pitch,ap", [(True, True), (True, False), (False, True)])
def test_anatomical_rhythm(pitch, ap):
    r = estimate(pitch, ap)
    t = np.arange(len(r["wave"])) / 4
    keep = r["valid"]
    truth = np.sin(2 * np.pi * 0.23 * t)
    assert abs(np.corrcoef(r["wave"][keep], truth[keep])[0, 1]) > 0.99
    np.testing.assert_allclose(r["pitch_deg"][keep], 0.12 * truth[keep] * pitch, atol=0.002)
    np.testing.assert_allclose(r["ap_mm"][keep], -0.25 * truth[keep] * ap, atol=0.002)
    assert abs(r["qc"]["dominant_rate_bpm"] - 13.8) < 0.6
    assert r["polarity_ambiguous"]
    assert ("single_motion_axis" in r["qc"]["flags"]) == (pitch != ap)


def test_gross_off_axis_step_and_missing_poses():
    r = estimate(step=True, gap=True)
    assert r["motion_spike_mask"][57 * 4 : 59 * 4].all()
    assert not r["observed"][85 * 4 : 88 * 4].any()
    for key in ("wave", "phase", "rate_bpm"):
        assert np.isnan(r[key][56 * 4 : 60 * 4]).all()
        assert np.isnan(r[key][85 * 4 : 88 * 4]).all()
    assert r["valid"][40 * 4]
    with pytest.raises(chpi.ChpiError, match="No measurable"):
        estimate(pitch=False, ap=False)


@pytest.mark.parametrize(
    "problem,message",
    [
        ("sss", "MaxFilter"),
        ("header", "configured"),
        ("missing_status", "status channel"),
        ("inactive", "active coils"),
        ("weak", "3 dB"),
    ],
)
def test_preflight_stops_before_pose_fit(problem, message):
    raw = raw_recording(flags=3 if problem == "inactive" else 7, fields=problem != "weak")
    with raw.info._unlock():
        if problem == "sss":
            raw.info["proc_history"] = [{"max_info": {"sss_info": {"order": 8}}}]
        if problem == "header":
            raw.info["hpi_meas"] = []
        if problem == "missing_status":
            raw.info["hpi_subsystem"]["event_channel"] = "absent"
    gate = chpi.preflight_chpi(raw)
    assert not gate["eligible"] and message in gate["reason"]
    if problem == "inactive":
        assert gate["active_pct"] == 0
    with pytest.raises(chpi.ChpiError, match=message):
        chpi.respiration_from_chpi(raw)


def test_startup_and_switch_off_never_backfilled(monkeypatch):
    t = np.arange(400 * DURATION) / 400
    flags = np.where((t >= 22) & ((t < 77) | (t > 78)), 7, 0)
    raw = raw_recording(flags=np.where(flags == 7, 6.9999995, 0.0))
    fitted_poses(monkeypatch, np.arange(1200) / 10)
    accepted = chpi.preflight_chpi(raw, skip_start_s=22)
    assert accepted["active_pct"] > 98
    assert accepted["eligible"] and min(accepted["window_pose_hz"]) >= 5
    assert accepted["p95_gap_s"] <= .201 and len(accepted["carrier_db"]) >= 3
    pos = chpi.extract_head_pos(raw, skip_start_s=22)
    assert pos.shape[1] == 10 and pos[0, 0] == pytest.approx(22.1)
    r = chpi.respiration_from_chpi(raw)
    gate = r["qc"]["preflight"]
    assert 21 <= gate["startup_s"] <= 22
    assert min(gate["carrier_snr_db"]) > 30
    assert not r["observed"][: 22 * 4].any()
    assert not r["observed"][77 * 4 : 78 * 4].any()
    assert r["valid"][40 * 4]
    assert all(p["poses_per_s"] >= 5 for p in gate["cadence_probes"])


@pytest.mark.parametrize(
    "times",
    [
        np.arange(0, 120, 0.5),
        np.arange(32, 120, 0.1),
        np.r_[np.arange(0, 90, 0.1), np.arange(90, 120, 0.6)],
        np.r_[np.arange(0, 47, 0.1), np.arange(75, 120, 0.1)],
    ],
)
def test_sparse_pose_archives_fail(monkeypatch, times):
    fitted_poses(monkeypatch, times)
    with pytest.raises(chpi.ChpiError, match="pose"):
        chpi.respiration_from_chpi(raw_recording())


def ecg_reference(r, offset):
    return {
        "phase": r["phase"] + offset,
        "valid": r["valid"].copy(),
        "observed": r["observed"].copy(),
        "wave": r["env"] * np.cos(r["phase"] + offset),
        "env": r["env"],
        "rate_bpm": r["rate_bpm"],
        "hr_bpm": np.full(len(r["wave"]), 65.0),
        "f_resp": 0.23,
        "rate_morph_bpm": 13.8,
        "rate_rsa_bpm": 13.8,
        "frac_good_beats": 0.97,
        "hr_mean": 65.0,
        "coverage_frac": 0.95,
        "polarity_ambiguous": False,
        "polarity_confidence": 0.8,
    }


@pytest.mark.parametrize("offset,sign", [(0, 1), (np.pi, -1)])
def test_ecg_sign_only(offset, sign):
    r = estimate()
    before = r["wave"].copy()
    ecg = ecg_reference(r, offset)
    chpi.orient_to_ecg(r, ecg)
    assert r["polarity_ambiguous"] == (sign is None)
    np.testing.assert_allclose(r["wave"], before * (sign or 1), equal_nan=True)
    if sign:
        assert np.nanmean(np.cos(r["phase"] - ecg["phase"])) > 0.99


@pytest.mark.parametrize("problem", ["inconsistent", "ambiguous", "dropout", "weak"])
def test_unsuitable_ecg_leaves_sign_uncalibrated(problem):
    r = estimate()
    ecg = ecg_reference(r, np.pi)
    if problem == "inconsistent":
        ecg["wave"][len(r["wave"]) // 2 :] *= -1
    elif problem == "ambiguous":
        ecg["polarity_ambiguous"] = True
    elif problem == "weak":
        ecg["wave"] = np.sin(2 * np.pi * .41 * r["time_s"])
    else:
        ecg["valid"][16:] = False
    chpi.orient_to_ecg(r, ecg)
    assert r["polarity_ambiguous"] and r["qc"]["orientation_reason"]


@pytest.mark.parametrize(
    "mode,ecg,fields,primary,paired",
    [
        ("ecg", True, False, "ecg", False),
        ("chpi", False, True, "chpi", False),
        ("auto", True, False, "ecg", False),
        ("auto", False, True, "chpi", False),
        ("both", True, True, "chpi", True),
        ("auto", True, True, "ecg", False),
    ],
)
def test_cli_modes_and_outputs(monkeypatch, tmp_path, mode, ecg, fields, primary, paired):
    from neuroresp.cli import main

    raw = raw_recording(with_ecg=ecg, fields=fields)
    mne = pytest.importorskip("mne")
    monkeypatch.setattr(mne.io, "read_raw", lambda *a, **k: raw)
    fitted_poses(monkeypatch, np.arange(DURATION * 10) / 10)
    reference = ecg_reference(estimate(), np.pi)
    monkeypatch.setattr(meg, "respiration_from_ecg", lambda *a: reference)
    args = ["meg", "sample.fif", "--source", mode, "--out", str(tmp_path)]
    if mode not in {"chpi", "both"}:
        args.append("--no-plot")
    main(args)
    assert (tmp_path / "ecg" / "breaths.tsv").exists() == paired
    assert (tmp_path / "qc.png").exists() == (mode == "chpi")
    assert (tmp_path / "chpi_qc.png").exists() == paired
    assert (tmp_path / "overlay_qc.png").exists() == paired
    run = json.loads((tmp_path / "summary.json").read_text())
    assert run["source"] == primary
    sidecar = json.loads((tmp_path / f"{primary}_desc-{primary}_physio.json").read_text())
    with gzip.open(tmp_path / f"{primary}_desc-{primary}_physio.tsv.gz", "rt") as f:
        data = pd.read_csv(f, sep="\t", header=None, names=sidecar["Columns"])
    csv = pd.read_csv(tmp_path / "respiration.csv")
    np.testing.assert_allclose(data.wave, csv.respiration_z, equal_nan=True)
    breaths = pd.read_csv(tmp_path / "breaths.tsv", sep="\t")
    assert len(breaths) > 20 and breaths["rise_fraction"].isna().all()
    if primary == "chpi":
        assert sidecar["polarity_ambiguous"] == (not ecg)
        assert {"pitch_deg", "ap_mm", "motion_spike_mask"} <= set(csv)


def test_required_sources_fail_without_writing(monkeypatch, tmp_path):
    fitted_poses(monkeypatch, np.arange(DURATION * 10) / 10)
    mne = pytest.importorskip("mne")
    monkeypatch.setattr(mne.io, "read_raw", lambda *a, **k: raw_recording())
    with pytest.raises(ValueError, match="0 usable ECG"):
        meg.extract_from_raw("sample.fif", source="both")
    with pytest.raises(ValueError, match="No channel named"):
        meg.extract_from_raw("sample.fif", ecg_ch="typo", source="auto")
    for source in ("chpi", "both"):
        with pytest.raises(SystemExit):
            meg.cli_run(["sample.npz", "--source", source, "--out", str(tmp_path)])
    assert not list(tmp_path.iterdir())


def test_local_low_yield_outside_preflight_probes(monkeypatch):
    t = np.arange(1200) / 10
    t = np.sort(np.r_[t[(t < 25) | (t > 45)], np.arange(25, 45, 0.35)])
    fitted_poses(monkeypatch, t)
    r = chpi.respiration_from_chpi(raw_recording())
    assert not r["observed"][28 * 4 : 42 * 4].any()
    assert r["valid"][80 * 4]


def test_long_recording_rejected_before_full_fit(monkeypatch):
    raw = raw_recording()
    raw.append(raw.copy())
    calls = []

    def sparse(raw, start, stop, active):
        calls.append((start, stop))
        assert (start, stop) != (0, None)
        t = np.arange(start, stop or 240, 0.7)
        return head_poses(t), np.rint(t * 400).astype(int)

    monkeypatch.setattr(chpi, "_fit_active_poses", sparse)
    with pytest.raises(chpi.ChpiError, match="sustained"):
        chpi.respiration_from_chpi(raw)
    assert len(calls) == 3


def test_internal_shielding_fif_reaches_active_coil_gate(monkeypatch):
    def reader(path, **kwargs):
        assert kwargs["allow_maxshield"] is True
        return raw_recording(flags=0)

    mne = pytest.importorskip("mne")
    monkeypatch.setattr(mne.io, "read_raw", reader)
    with pytest.raises(chpi.ChpiError, match="active coils"):
        meg.extract_from_raw("shielded_raw.fif", source="chpi")


def test_auto_with_no_source_reports_both_reasons(monkeypatch):
    mne = pytest.importorskip("mne")
    monkeypatch.setattr(mne.io, "read_raw", lambda *a, **k: raw_recording(flags=0))
    with pytest.raises(ValueError, match="active coils.*0 usable ECG"):
        meg.extract_from_raw("empty_raw.fif", source="auto")
    with pytest.raises(ValueError, match="Unknown MEG source"):
        meg.extract_from_raw("sample.fif", source="unknown")


@pytest.mark.parametrize("excursion_mm, flagged", [(1, False), (6, True)])
def test_native_motion_excursion_between_output_samples(excursion_mm, flagged):
    t = np.arange(1200) / 10
    pos = head_poses(t)
    pos[t == 60.1, 4] += excursion_mm / 1000
    r = chpi._respiration_from_poses(pos, np.zeros(len(t)), DURATION)
    # Only a pulse that exceeds the threshold after native anti-alias filtering is gross motion.
    assert (r["motion_spike_mask"][59 * 4 : 61 * 4] == flagged).all()
    assert (r["valid"][59 * 4 : 61 * 4] == (not flagged)).all()
    assert r["valid"][40 * 4]


def test_import_and_pose_only_extraction_without_mne():
    import subprocess
    import sys
    code = """
import sys
import numpy as np
from neuroresp import respiration_from_chpi, chpi_resp_qc, preflight_chpi
assert 'mne' not in sys.modules
sys.modules['mne'] = None
t = np.arange(1600) / 10
x = np.zeros((len(t), 6))
x[:, 2] = .1*np.sin(2*np.pi*.25*t)
result = respiration_from_chpi(x, t, method='z_trans')
assert abs(chpi_resp_qc(result)['dominant_rate_bpm'] - 15) < .2
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_initial_head_frame_nonidentity():
    # Invert known head motion against a non-identity initial rotation and translation.
    initial = Rotation.from_euler("xyz", [20, 30, -10], degrees=True)
    delta = Rotation.from_rotvec([[0, 0, 0], [2, -1, 3]], degrees=True)
    rot = delta.inv() * initial
    translation = np.array([[0., 0., 0.], [1., -3., 2.]])
    loc = initial.inv().apply(translation / 1000) + [0.01, 0.02, -0.07]
    pos = np.zeros((2, 10))
    pos[:, 0] = [0.1, 0.2]
    pos[:, 1:4] = rot.as_quat(canonical=True)[:, :3]
    pos[:, 4:7] = -rot.apply(loc)
    t, motion = chpi.head_pos_to_motion(pos)
    np.testing.assert_array_equal(t, pos[:, 0])
    np.testing.assert_allclose(motion[:, :3], translation, atol=1e-12)
    np.testing.assert_allclose(motion[:, 3:], delta.as_rotvec(degrees=True), atol=1e-12)


@pytest.mark.parametrize("method", ["pitch_ap", "z_trans", "pc1"])
def test_stage3_rates_quiet_mask_and_spectral_guard(method):
    t = np.arange(3000) / 10
    breath = np.sin(2*np.pi*.23*t)
    motion = breath[:, None] * np.array([.08, -.2, .09, .12, .04, .03])
    motion[801, 4] += 15  # brief rotation between successive output samples
    motion[1850:, 0] += 7
    keep = (t < 125) | (t > 133)
    resp = chpi.respiration_from_chpi(motion[keep], t[keep], method=method)
    qc = chpi.chpi_resp_qc(resp)
    assert qc["dominant_rate_bpm"] == pytest.approx(13.8, abs=.4)
    assert qc["spectral_guard_bpm"] == pytest.approx(13.8, abs=.4)
    assert qc["spectral_prominence"] > 3 and not qc["low_confidence"]
    assert qc["polarity_known"] == "false"
    assert 0 < qc["fidget_frac"] < .1
    for sec in (80, 185):
        assert resp["motion_spike_mask"][sec*4]
        assert np.isnan(resp["wave"][sec*4])
    assert not resp["observed"][125*4:133*4].any()
    assert not resp["valid"][125*4:133*4].any()


def test_pc1_flags_conflict_with_anatomical_spectrum():
    t = np.arange(2300) / 10
    rival = .08*np.sin(2*np.pi*.44*t)
    motion = np.repeat(rival[:, None], 6, axis=1)
    motion[:, 1] = motion[:, 3] = .1*np.sin(2*np.pi*.23*t)
    qc = chpi.chpi_resp_qc(chpi.respiration_from_chpi(motion, t, method="pc1"))
    assert qc["dominant_rate_bpm"] == pytest.approx(26.4, abs=.4)
    assert qc["spectral_guard_bpm"] == pytest.approx(13.8, abs=.4)
    assert qc["low_confidence"] and qc["status"] == "warn"


def test_ecg_orientation_and_bids_clock(tmp_path):
    t = np.arange(2100) / 10
    motion = np.zeros((len(t), 6))
    motion[:, 2] = np.sin(2*np.pi*.17*t)
    fs = 8
    kwargs = dict(method="z_trans", fs_out=fs)
    base = chpi.respiration_from_chpi(motion, t, **kwargs)
    reference = -np.roll(base["wave"], 3)
    ok = np.isfinite(reference) & (base["time_s"] > 70)
    oriented = chpi.respiration_from_chpi(motion, t, ecg_wave=reference, ecg_valid=ok, **kwargs)
    assert oriented["polarity_known"] == "approximate" and oriented["ecg_polarity_sign"] == -1
    assert oriented["ecg_agreement_r"] > .99
    np.testing.assert_allclose(oriented["wave"], -base["wave"], equal_nan=True)
    for resp in (base, oriented):
        outputs = chpi.write_chpi_physio_bids(tmp_path, resp, prefix="sub-01")
        assert all(p.is_file() for p in outputs.values())
        meta = json.loads(outputs["sidecar"].read_text())
        assert meta["SamplingFrequency"] == fs
        assert meta["polarity_known"] == resp["polarity_known"]
        assert ("uncalibrated" in meta["phase"]["Description"]) == (resp is base)
        assert outputs["qc"].name == "sub-01_chpi_qc.json"
        assert json.loads(outputs["qc"].read_text())["ecg_polarity_sign"] == resp["ecg_polarity_sign"]


def test_precomputed_cli_and_fallback(tmp_path):
    from neuroresp.cli import main
    t = np.arange(1200) / 10
    pos = head_poses(t)
    times, motion = chpi.head_pos_to_motion(pos)
    bundle = tmp_path / "motion.npz"
    np.savez(bundle, motion_6=motion, t_pos=times)
    out = tmp_path / "precomputed"
    assert main(["meg", "--chpi-pos", str(bundle), "--chpi-method", "pc1",
                 "--skip-start", "5", "--out", str(out), "--no-plot"]) == 0
    assert json.loads((out/"chpi_desc-chpi_physio.json").read_text())["Method"] == "pc1"
    table = pd.read_csv(out/"respiration.csv")
    assert not table.loc[table.time_s < 5, "observed_mask"].any()

    # ECG channel exists but has no detectable beats: auto must fall back to poses.
    bad = tmp_path / "bad.npz"
    np.savez(bad, ecg=np.zeros(12000), fs_ecg=100, pos=pos)
    assert main(["meg", str(bad), "--out", str(out), "--no-plot"]) == 0
    assert json.loads((out/"summary.json").read_text())["source"] == "chpi"


@pytest.mark.parametrize("issue", ["ambiguous", "fail"])
def test_auto_rejects_measured_but_unusable_ecg(monkeypatch, tmp_path, issue):
    from neuroresp.cli import main
    path = tmp_path / "pair.npz"
    ref = ecg_reference(estimate(), 0)
    if issue == "fail":
        ref["coverage_frac"] = .5
    else:
        ref["polarity_ambiguous"] = True
    monkeypatch.setattr(meg, "respiration_from_ecg", lambda *args: ref)
    np.savez(path, ecg=[1], fs_ecg=1000, pos=head_poses(np.arange(1200)/10))
    assert main(["meg", str(path), "--out", str(tmp_path), "--no-plot"]) == 0
    qc = json.loads((tmp_path/"chpi_chpi_qc.json").read_text())
    assert qc["polarity_known"] == "false" and "ecg" in qc["source_diagnostics"]


def test_out_of_band_motion_does_not_become_a_breath():
    t = np.arange(2400) / 10
    motion = np.zeros((len(t), 6))
    interference = 0.04 * np.sin(2 * np.pi * 3.75 * t)
    motion[:, 1] = motion[:, 3] = interference
    # Inspect the pre-bandpass displacement too: standardisation can amplify leakage.
    try:
        resp = chpi.respiration_from_chpi(motion, t)
    except chpi.ChpiError as exc:
        assert "No measurable" in str(exc)
    else:
        assert np.std(resp["ap_mm"][40:-40]) < 1e-6
        assert resp["qc"]["status"] != "pass"
        assert resp["dominant_rate_bpm"] is None or abs(resp["dominant_rate_bpm"] - 15) > 1

    motion[:, [1, 3]] += .01 * np.sin(2 * np.pi * .32 * t)[:, None]
    resp = chpi.respiration_from_chpi(motion, t)
    assert resp["dominant_rate_bpm"] == pytest.approx(19.2, abs=.25)
    assert resp["spectral_guard_bpm"] == pytest.approx(19.2, abs=.25)


def test_fractional_downsampling_does_not_create_a_respiratory_peak():
    t = np.arange(900) / 5
    motion = np.zeros((len(t), 6))
    motion[:, 1] = motion[:, 3] = .04 * np.cos(2 * np.pi * 1.25 * t)
    # Linear interpolation can image this native signal at 3.75 Hz, aliasing to .25 Hz.
    resp = chpi.respiration_from_chpi(motion, t)
    assert resp["qc"]["status"] != "pass"


def test_position_step_isolates_quiet_stretches():
    t = np.arange(2400) / 10
    motion = np.zeros((len(t), 6))
    motion[:, 2] = .12 * np.cos(2 * np.pi * .23 * t)
    baseline = chpi.respiration_from_chpi(motion, t, method="z_trans")
    motion[t >= 120, 2] += 5
    result = chpi.respiration_from_chpi(motion, t, method="z_trans", fidget_trans_mm_s=1.5)
    assert result["fidget_trans_mm_s"] == 1.5
    last = np.flatnonzero(result["motion_spike_mask"])[-1]
    assert last > 120 * 4
    assert not result["valid"][last + 1:last + 21].any()  # five-second filter margin
    compare = result["valid"] & (result["time_s"] > 120) & (result["time_s"] < 143)
    assert compare.sum() > 30
    errors = np.angle(np.exp(1j * (result["phase"][compare] - baseline["phase"][compare])))
    assert np.max(np.abs(np.degrees(errors))) < 15


@pytest.mark.parametrize("offset_deg", [89.9, 90.1])
def test_ecg_quadrature_is_ambiguous(offset_deg, tmp_path):
    t = np.arange(2400) / 10
    motion = np.zeros((len(t), 6))
    motion[:, 2] = .12 * np.cos(2 * np.pi * .25 * t)
    ref = np.cos(2 * np.pi * .25 * np.arange(960) / 4 + np.deg2rad(offset_deg))
    resp = chpi.respiration_from_chpi(motion, t, method="z_trans", ecg_wave=ref)
    assert resp["ecg_agreement_r"] > .65
    assert resp["ecg_polarity_margin"] < .20
    assert resp["ecg_polarity_sign"] is None and resp["polarity_ambiguous"]
    paths = chpi.write_chpi_physio_bids(tmp_path, resp)
    assert json.loads(paths["sidecar"].read_text())["polarity_known"] == "false"


def test_disagreeing_axis_rates_have_no_midpoint_estimate():
    t = np.arange(2400) / 10
    motion = np.zeros((len(t), 6))
    motion[:, 3] = .12 * np.sin(2 * np.pi * .15 * t)
    motion[:, 1] = .12 * np.sin(2 * np.pi * .45 * t)
    r = chpi.respiration_from_chpi(motion, t)
    assert r["low_confidence"] and "weak_axis_rate" in r["flags"]
    assert r["dominant_rate_bpm"] is None and np.isnan(r["f_resp"])


def test_both_with_disjoint_coverage_preserves_trackers(monkeypatch, tmp_path, capsys):
    from neuroresp.cli import main

    ecg = ecg_reference(estimate(), 0)
    ecg["valid"][60 * 4:] = False
    monkeypatch.setattr(meg, "respiration_from_ecg", lambda *args: ecg)
    path = tmp_path / "pair.npz"
    np.savez(path, ecg=[1], fs_ecg=1000, pos=head_poses(np.arange(650, 1200)/10))
    assert main(["meg", str(path), "--source", "both", "--out", str(tmp_path)]) == 0
    assert not (tmp_path / "overlay_qc.png").exists()
    for sub, prefix in [(tmp_path, "chpi"), (tmp_path / "ecg", "ecg")]:
        assert (sub / f"{prefix}_desc-{prefix}_physio.tsv.gz").is_file()
        assert (sub / "breaths.tsv").is_file()
    reason = json.loads((tmp_path / "chpi_chpi_qc.json").read_text())["overlay_skipped_reason"]
    assert "overlap" in reason.lower() and reason in capsys.readouterr().out


# ------------------------------------------------------------------ CTF HLC fiducials

HEAD_MM = np.array([[0, 100, 0], [-75, 0, 0], [75, 0, 0]], float)  # nasion, LPA, RPA


def ctf_coils(fs=200, duration=DURATION, hz=0.23, pitch=0.1, ap_mm=0.05, device=(90, 8), noise_m=3e-6, seed=0):
    """Breathing head nodding about a neck pivot, an off-axis LR sway, and an arbitrary device frame."""
    t = np.arange(round(duration * fs)) / fs
    cycle = np.sin(2 * np.pi * hz * t)
    pivot = np.array([0, -80, -100]) / 1000
    rot = Rotation.from_euler("x", pitch * cycle[:, None], degrees=True)
    coils = np.stack([rot.apply(c / 1000 - pivot) + pivot for c in HEAD_MM], axis=1)
    coils[:, :, 1] += ap_mm / 1000 * cycle[:, None]
    coils[:, :, 0] += 0.0003 * np.sin(2 * np.pi * 0.47 * t)[:, None]
    frame = Rotation.from_euler("zx", device, degrees=True)
    coils = frame.apply(coils.reshape(-1, 3)).reshape(-1, 3, 3) + np.array([0.01, 0, -0.05])
    return coils + np.random.default_rng(seed).normal(0, noise_m, coils.shape), cycle


def test_hlc_pose_math_is_anatomical_and_device_invariant():
    n = 50
    angle = np.linspace(-0.3, 0.3, n)
    shift = np.linspace(-1, 1, n)
    motions = []
    for device in [(0, 0), (90, 8), (-35, 20)]:
        frame = Rotation.from_euler("zx", device, degrees=True)
        rot = Rotation.from_euler("x", angle[:, None], degrees=True)
        head = np.stack([rot.apply(np.broadcast_to(c / 1000, (n, 3)).copy()) for c in HEAD_MM], axis=1)
        head[:, :, 1] += shift[:, None] / 1000
        coils = frame.apply(head.reshape(-1, 3)).reshape(-1, 3, 3) + 0.02
        motions.append(ctf.hlc_to_motion(coils))
    for motion in motions:
        # Pure pitch about the ear midpoint plus AP translation, in the median head frame.
        np.testing.assert_allclose(motion[:, 3], angle - np.median(angle), atol=1e-9)
        np.testing.assert_allclose(motion[:, 1], shift - np.median(shift), atol=1e-6)
        # The projected median frame leaves cross-talk below 1e-4 deg, far beneath breathing motion.
        np.testing.assert_allclose(motion[:, [0, 2, 4, 5]], 0, atol=1e-4)
    np.testing.assert_allclose(motions[0], motions[2], atol=1e-4)


def test_hlc_synthetic_breath_recovery_with_step_glitches():
    coils, _ = ctf_coils(fs=600, duration=180, hz=0.25)
    clean = ctf.respiration_from_hlc(coils, 600)
    assert clean["qc"]["status"] == "pass" and clean["qc"]["hardware"] == "ctf_hlc"
    assert abs(clean["qc"]["dominant_rate_bpm"] - 15) < 0.5
    truth = np.sin(2 * np.pi * 0.25 * clean["time_s"])
    keep = clean["valid"]
    assert abs(np.corrcoef(clean["wave"][keep], truth[keep])[0, 1]) > 0.95
    assert clean["polarity_ambiguous"]

    glitched = coils.copy()
    glitched[600 * 60, 1] += 0.02  # a single-sample 20 mm coil spike
    glitched[600 * 100: 600 * 101, 2] = 0  # one coil drops to zero for a second
    r = ctf.respiration_from_hlc(glitched, 600)
    pre = r["qc"]["preflight"]
    assert pre["step_glitches"] >= 2 and pre["rigid_frac"] < 1
    assert not r["observed"][100 * 4 + 1: 101 * 4].any()
    assert abs(r["qc"]["dominant_rate_bpm"] - 15) < 0.5 and r["qc"]["status"] != "fail"


@pytest.mark.parametrize("problem,message", [
    ("static", "constant"),
    ("zero_coil", "nonzero"),
    ("millimetres", "metres"),
    ("collinear", "ear axis"),
    ("glitchy", "step-glitch"),
    ("short", "At least 60 s"),
    ("nonfinite", "no finite"),
])
def test_hlc_preflight_rejects_broken_records(problem, message):
    coils, _ = ctf_coils()
    if problem == "static":
        coils = np.broadcast_to(coils[0], coils.shape).copy()
    elif problem == "zero_coil":
        coils[:, 1] = 0
    elif problem == "millimetres":
        coils *= 1000
    elif problem == "collinear":
        coils[:, 0] = (coils[:, 1] + coils[:, 2]) / 2 + 0.01 * ctf._unit(coils[:, 2] - coils[:, 1])
    elif problem == "glitchy":
        for start in range(0, len(coils), 200):
            coils[start: start + 100, 2] = 0  # half-second dropouts every second leave no 30 s stretch
    elif problem == "short":
        coils = coils[: 200 * 50]
    else:
        coils[:] = np.nan
    report = ctf.preflight_ctf_hlc(coils.reshape(-1, 9), 200)
    assert not report["eligible"] and message in report["reason"]
    with pytest.raises(chpi.ChpiError, match=message):
        ctf.respiration_from_hlc(coils, 200)


def ctf_raw(coils=None, *, fs=200, with_ecg=False, drop=None):
    mne = pytest.importorskip("mne")
    coils = ctf_coils(fs=fs)[0] if coils is None else coils
    names = [f"{name}-2805" for name in ctf.HLC_NAMES]  # CTF readers append a sensor suffix
    data = list(coils.reshape(len(coils), 9).T)
    types = ["misc"] * 9
    if with_ecg:
        names.append("EEG057")
        types.append("ecg")
        data.append(np.sin(np.arange(len(coils)) / fs))
    if drop is not None:
        del names[drop], data[drop], types[drop]
    return mne.io.RawArray(np.array(data), mne.create_info(names, fs, types), verbose=False)


def test_hlc_reader_requires_all_nine_channels():
    report = ctf.preflight_ctf_hlc(ctf_raw(drop=4))
    assert not report["eligible"] and "found 8" in report["reason"] and "HLC0022" in report["reason"]
    ok = ctf.preflight_ctf_hlc(ctf_raw())
    assert ok["eligible"] and ok["hlc_channels"][0] == "HLC0011-2805"


@pytest.mark.parametrize("mode,ecg,primary,paired", [
    ("chpi", False, "chpi", False),
    ("auto", False, "chpi", False),
    ("auto", True, "ecg", False),
    ("both", True, "chpi", True),
])
def test_ctf_ds_source_modes(monkeypatch, tmp_path, mode, ecg, primary, paired):
    from neuroresp.cli import main

    mne = pytest.importorskip("mne")
    monkeypatch.setattr(mne.io, "read_raw", lambda *a, **k: ctf_raw(with_ecg=ecg))
    monkeypatch.setattr(meg, "respiration_from_ecg", lambda *a: ecg_reference(estimate(), np.pi))
    assert main(["meg", "sub-01_task-rest_meg.ds", "--source", mode, "--out", str(tmp_path), "--no-plot"]) == 0
    assert json.loads((tmp_path / "summary.json").read_text())["source"] == primary
    assert (tmp_path / "ecg" / "breaths.tsv").exists() == paired
    if primary == "chpi":
        qc = json.loads((tmp_path / "chpi_chpi_qc.json").read_text())
        assert qc["hardware"] == "ctf_hlc" and qc["preflight"]["eligible"]
        assert abs(qc["dominant_rate_bpm"] - 13.8) < 0.6
        sidecar = json.loads((tmp_path / "chpi_desc-chpi_physio.json").read_text())
        assert sidecar["HeadTracking"] == "ctf_hlc" and "HLC" in sidecar["pitch_deg"]["Description"]


def test_static_ctf_hlc_fails_cleanly_or_falls_back(monkeypatch, tmp_path):
    mne = pytest.importorskip("mne")
    coils = np.broadcast_to(ctf_coils()[0][0], (DURATION * 200, 3, 3)).copy()
    monkeypatch.setattr(mne.io, "read_raw", lambda *a, **k: ctf_raw(coils, with_ecg=True))
    with pytest.raises(SystemExit):
        meg.cli_run(["static.ds", "--source", "chpi", "--out", str(tmp_path / "chpi")])
    assert not (tmp_path / "chpi").exists()
    reference = ecg_reference(estimate(), np.pi)
    reference["polarity_ambiguous"] = True  # auto then tries the head coils before falling back
    monkeypatch.setattr(meg, "respiration_from_ecg", lambda *a: reference)
    resp = meg.extract_from_raw("static.ds", source="auto")
    assert resp["source"] == "ecg" and "constant" in resp["source_diagnostics"]["chpi"]


def test_hlc_npz_archive(tmp_path):
    from neuroresp.cli import main

    coils, _ = ctf_coils()
    bundle = tmp_path / "hlc.npz"
    np.savez(bundle, hlc=coils.reshape(-1, 9), fs_hlc=200)
    out = tmp_path / "out"
    assert main(["meg", "--chpi-pos", str(bundle), "--skip-start", "5", "--out", str(out), "--no-plot"]) == 0
    qc = json.loads((out / "chpi_chpi_qc.json").read_text())
    assert qc["hardware"] == "ctf_hlc" and abs(qc["dominant_rate_bpm"] - 13.8) < 0.6
    table = pd.read_csv(out / "respiration.csv")
    assert not table.loc[table.time_s < 5, "observed_mask"].any()

