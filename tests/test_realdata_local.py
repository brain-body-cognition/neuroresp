"""Local integration checks on paired human recordings. DATA_ROOT may override ~/projects/brain-body-cognition-data."""

import os
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from scipy import signal

from neuroresp.backends import run_extraction
from neuroresp.belt import clean_belt
from neuroresp.bids import resolve_bids_input
from neuroresp.denoise import build_design
from neuroresp.fuse import clipped_cycles, fuse_cycles, summarize_fused
from neuroresp.meg import FS_FEAT, respiration_from_ecg
from neuroresp.motion import decensor, load_motion, track_breaths_from_motion
from neuroresp.signal import process_extraction


pytestmark = pytest.mark.realdata


def staged_file(relative):
    root = Path(os.environ.get("DATA_ROOT", Path.home() / "projects/brain-body-cognition-data")).expanduser()
    path = root / relative
    if not path.is_file():
        pytest.skip(f"Local recording not staged: {path}")
    return path


@pytest.mark.parametrize("run", ["01_1", "02_1", "12_1"])
def test_schumann_belt_polarity(run):
    # First six minutes of the simultaneous 1 kHz ECG and chest belt.
    path = staged_file(f"schumann/raw/{run}.txt")
    ecg, chest = np.loadtxt(path, usecols=(1, 2), max_rows=360_000, unpack=True)
    resp = respiration_from_ecg(ecg, 1000)
    belt = signal.resample_poly(chest, 1, int(1000 / FS_FEAT))[:len(resp["wave"])]
    band = signal.butter(3, (0.07, 0.60), fs=FS_FEAT, btype="bandpass", output="sos")
    belt = signal.sosfiltfilt(band, belt)
    valid = resp["valid"].copy()
    trim = int(10 * FS_FEAT)
    valid[:trim] = valid[-trim:] = False
    assert valid.sum() >= len(valid) / 2
    # Fixed clocks and recorded belt sign: taking |r| would miss the 12_1 reversal.
    signed_r = np.corrcoef(resp["wave"][valid], belt[valid])[0, 1]
    assert signed_r > 0.10, f"{run}: signed ECG–belt correlation {signed_r:.3f}"


@pytest.fixture(scope="module")
def reading_bold():
    return staged_file("reading_brain_l1/raw/sub-01/func/sub-01_task-rest_acq-singleband_bold.nii.gz")


def test_reading_brain_inherits_rest_sidecar(reading_bold):
    root_json = staged_file("reading_brain_l1/raw/task-rest_bold.json")
    image, sources = resolve_bids_input(reading_bold)
    assert image == reading_bold
    assert root_json in (sources if isinstance(sources, tuple) else (sources,))


@pytest.fixture(scope="module")
def reading_resp(reading_bold, tmp_path_factory):
    # Retain all slices and TRs, thinning only the two in-plane axes for speed.
    small = tmp_path_factory.mktemp("reading-rest") / "bold.nii"
    nib.save(nib.load(reading_bold).slicer[::2, ::2, :, :], small)
    # Use the source metadata so resolver failures cannot mask the RVT regression.
    sidecar = staged_file("reading_brain_l1/raw/task-rest_bold.json")
    result = run_extraction(small, sidecar, mode="auto")
    return result.acquisition, process_extraction(result)


def test_reading_brain_recovers_above_volume_nyquist(reading_resp):
    acq, resp = reading_resp
    assert acq.mode == "interleaved_2pass"
    assert acq.n_shots == 2
    path = staged_file("reading_brain_l1/raw/sub-01/func/sub-01_task-rest_acq-singleband_physio.tsv")
    triggers, chest = np.loadtxt(path, usecols=(0, 2), unpack=True)
    starts = np.flatnonzero(triggers == 1)
    assert len(starts) == acq.n_frames
    np.testing.assert_allclose(np.diff(starts) / 50, acq.tr_s, atol=0.02)
    belt_time = (np.arange(len(chest)) - starts[0]) / 50
    band = signal.butter(4, (0.10, 0.475), fs=50, btype="bandpass", output="sos")
    belt = signal.sosfiltfilt(band, chest)
    # Compare coincident samples without fitting a time lag to the belt.
    time = resp.time_s
    interior = (time >= 10) & (time < acq.n_frames * acq.tr_s - 10)
    belt_at_shots = np.interp(time[interior], belt_time, belt)
    wave = resp.respiration_mm[interior]
    assert np.corrcoef(wave, belt_at_shots)[0, 1] > 0.4

    def peak_bpm(x, fs):
        f, p = signal.welch(x, fs=fs, nperseg=round(100 * fs))
        within = (f >= 0.10) & (f <= 0.475)
        return 60 * f[within][np.argmax(p[within])]

    belt_bpm = peak_bpm(belt[(belt_time >= 10) & (belt_time <= time[interior][-1])], 50)
    image_bpm = peak_bpm(wave, resp.sampling_rate_hz)
    nyquist_bpm = 30 / acq.tr_s
    assert nyquist_bpm == pytest.approx(15)
    assert min(belt_bpm, image_bpm) > nyquist_bpm
    assert image_bpm == pytest.approx(belt_bpm, abs=1.2)


@pytest.mark.parametrize("with_rvt", [False, True], ids=["default-rv", "rv-and-rvt"])
def test_reading_brain_slow_design(reading_resp, with_rvt):
    acq, resp = reading_resp
    options = {"include_slow": ("rv", "rvt")} if with_rvt else {}
    design = build_design(resp, acq.tr_s, acq.n_frames, **options)
    confounds = design.confounds
    assert confounds.shape == (acq.n_frames, 8 if with_rvt else 6)
    assert np.isfinite(confounds.to_numpy()).all()
    slow = ["resp_rv_rrf", "resp_rv_rrf_derivative"]
    if with_rvt:
        slow.extend(["resp_rvt_rrf", "resp_rvt_rrf_derivative"])
    assert (confounds[slow].std() > 0).all()


@pytest.fixture(scope="module")
def hcp_lr_motion():
    path = staged_file("hcp/raw/motion_issue43/100206/rfMRI_REST1_LR/Movement_Regressors.txt")
    return load_motion(path)


def test_hcp_rest_decensor(hcp_lr_motion):
    # HCP 3T REST1 LR encodes phase along the x translation. Power FD is in mm.
    means = []
    for method in ("lowpass", "bandstop", "pe_bandstop"):
        result = decensor(hcp_lr_motion, 0.72, method=method, pe_axis=0)
        np.testing.assert_array_equal(result["frame"], np.arange(1200))
        raw, adjusted = result["raw_fd_mm"], result["adjusted_fd_mm"]
        assert np.isfinite(adjusted).all() and adjusted.min() >= 0
        assert result["adjusted_censored"].sum() < result["raw_censored"].sum()
        means.append(adjusted.mean())
    # In this run, restoring the non-PE axes retains more displacement.
    assert 0 < means[0] < means[1] < means[2] < raw.mean()


def test_hcp_rest_belt_motion_fusion(hcp_lr_motion):
    path = staged_file("hcp/raw/samples/physio/100206_3T_rfMRI_REST1_LR_Physio_log.txt")
    trigger, chest = np.loadtxt(path, usecols=(0, 1), unpack=True)
    fs, tr = 400, 0.72
    onsets = np.flatnonzero(np.diff(trigger, prepend=0) > 0)
    np.testing.assert_allclose((onsets - onsets[0]) / fs, np.arange(len(hcp_lr_motion)) * tr, atol=0.02)
    start = -onsets[0] / fs

    belt, belt_cycles, belt_stats, masks = clean_belt(chest, fs, start_time=start, lower_rail=0, upper_rail=4095)
    motion, motion_cycles, motion_stats = track_breaths_from_motion(hcp_lr_motion, tr, pe_axis=0)
    belt_at_motion = np.interp(motion.time_s, belt.time_s, belt.respiration_z)
    # Motion polarity is uncalibrated. Check waveform agreement on the scanner clock.
    assert abs(np.corrcoef(motion.respiration_z, belt_at_motion)[0, 1]) > 0.7
    assert motion_stats["cycle_rate_median_bpm"] == pytest.approx(belt_stats["cycle_rate_median_bpm"], abs=1)

    bad = clipped_cycles(belt_cycles, masks["rail_clipped"], fs, start_time=start)
    assert 0 < bad.sum() < len(bad)
    fused = fuse_cycles(belt_cycles, motion_cycles, belt_bad=bad)
    summary = summarize_fused(fused, belt_clip_fraction=belt_stats["clip_fraction"])
    sources = fused.source.to_numpy()
    switch = sources[1:] != sources[:-1]
    assert summary["n_sensor_switches"] == switch.sum() > 0
    assert (np.diff(fused.segment)[switch] > 0).all()
    # Independently enumerate adjacent same-sensor cycles on the acquisition clock.
    adjacent = ~switch & np.isclose(fused.start_s.to_numpy()[1:], fused.end_s.to_numpy()[:-1],
                                    atol=1e-7, rtol=0)
    changes = np.diff(fused.duration_s)[adjacent]
    assert summary["duration_rmssd_s"] == pytest.approx(np.sqrt(np.mean(changes**2)))
    assert belt_stats["depth_valid"] and belt_stats["excursion_median"] > 0
    assert not summary["depth_valid"]
    for field in ("excursion_median", "amp_lsd", "sigh_rate_per_min", "slow_depth_share"):
        assert summary[field] is None
