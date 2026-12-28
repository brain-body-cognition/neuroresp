"""Numerical, event and derivative contracts for MRI-derived respiration."""

import gzip
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from matplotlib.image import imread

from neuroresp.denoise import build_design
from neuroresp.io import load_resp_csv, write_extraction_outputs
from neuroresp.qc import compute_qc
from neuroresp.report import save_qc_figure
from neuroresp.signal import process_extraction
from neuroresp.types import Acquisition, ExtractionResult


def _recording(frequency=0.287, hold=False, spikes=False, nuisance=False, frames=150):
    tr, nshots = 1.6, 8
    stack = np.tile(np.arange(nshots), frames)
    offsets = 0.03 + np.arange(nshots) * tr / nshots
    # Uneven within-volume sampling exercises spline resampling.
    offsets[1::2] += 0.018
    time = np.repeat(np.arange(frames), nshots) * tr + offsets[stack]
    breath = 0.7 * np.sin(2 * np.pi * frequency * time)
    if hold:
        breath[(time >= 80) & (time < 100)] = 0
    x = breath + np.linspace(-1.7, 1.3, nshots)[stack]
    ro = np.sin(2 * np.pi * 0.157 * time)
    if nuisance:
        x += 1.25 * ro
    if spikes:
        x[[204, 576, 881]] += [8, -11, 10]
    acq = Acquisition(
        tr_s=tr, slice_direction="k", phase_direction="j-", offsets_s=tuple(offsets),
        slice_groups=tuple((i, i + 8) for i in range(8)), slice_axis=2, pe_axis=1,
        ro_axis=0, pe_sign=-1, n_frames=frames, n_slices=16, multiband_factor=2,
        mode="multiband_stack",
    )
    shots = pd.DataFrame({"time_s": time, "stack": stack, "pe_mm": x, "ro_mm": ro,
                          "inplane_rot_deg": 0.0})
    return ExtractionResult(acq, "synthetic", "median", shots.sample(frac=1, random_state=7))


def _single_band_with_air(hz=0.287):
    tr, slices, frames = 2.5, 38, 72
    stack = np.tile(np.arange(slices), frames)
    offsets = np.arange(slices) * tr / slices
    t = np.repeat(np.arange(frames), slices) * tr + offsets[stack]
    pe = np.sin(2 * np.pi * hz * t) + np.linspace(-1, 1, slices)[stack]
    pe[(stack < 2) | (stack >= 36)] = np.nan
    acq = Acquisition(tr, "k", "j", tuple(offsets), tuple((i,) for i in range(slices)),
                      2, 1, 0, 1, frames, slices, 1, "single_band_2d")
    return ExtractionResult(acq, "synthetic", "median",
                            pd.DataFrame(dict(time_s=t, stack=stack, pe_mm=pe)))


def test_air_slices_preserve_breaths_across_volumes(tmp_path):
    result = _single_band_with_air()
    resp = process_extraction(result)
    assert resp.qc["dominant_rate_bpm"] == pytest.approx(60 * 0.287, abs=0.6)
    assert not resp.qc["near_tr_harmonic_lock"]
    assert not resp.motion_spike_mask.any()
    for events in (resp.peaks_idx, resp.troughs_idx):
        assert abs(len(events) - 180 * 0.287) < 2
    observed = np.ones(len(resp.time_s), dtype=bool)
    observed[:2] = observed[-2:] = False
    np.testing.assert_array_equal(np.isfinite(resp.raw_pe_mm), observed)
    paths = write_extraction_outputs(tmp_path, result, resp)
    summary = json.loads(paths["summary_json"].read_text())
    assert summary["cycle_rate_median_bpm"] == pytest.approx(60 * 0.287, abs=0.4)
    loaded = load_resp_csv(paths["respiration_csv"])
    assert loaded.qc == resp.qc
    assert loaded.qc["coverage_frac"] == pytest.approx(observed.mean())


def test_air_slices_preserve_near_tr_warning():
    # Exact locking would leave a constant value per stack after centring.
    resp = process_extraction(_single_band_with_air(23.94 / 60))
    assert resp.qc["near_tr_harmonic_lock"]
    assert resp.qc["status"] == "warn"


def test_air_slices_preserve_transient_and_extended_dropouts():
    result = _single_band_with_air()
    shot = 10 * 38 + 15
    result.shots.loc[shot, "pe_mm"] = np.nan
    result.shots.loc[result.shots.time_s.between(60, 80, inclusive="left"), "pe_mm"] = np.nan
    resp = process_extraction(result)
    missing = np.zeros(len(resp.time_s), dtype=bool)
    missing[:2] = missing[-2:] = missing[shot] = True
    # The long gap extends to the nearest supported slice on each side.
    missing[24 * 38 - 2:32 * 38 + 2] = True
    for series in (resp.raw_pe_mm, resp.respiration, resp.rv_amp, resp.phase_rad):
        np.testing.assert_array_equal(np.isnan(series), missing)
    assert resp.qc["gap_frac"] == pytest.approx(missing.mean())
    assert resp.qc["coverage_frac"] == pytest.approx((~missing).mean())
    assert resp.qc["status"] == "warn"
    assert any("coverage" in flag for flag in resp.qc["flags"])


@pytest.mark.parametrize("hz,above", [(0.237, False), (0.371, True)])
def test_clean_sinusoid(hz, above):
    result = _recording(hz)
    resp = process_extraction(result)
    core = slice(50, -50)
    expected = 0.7 * np.sin(2 * np.pi * hz * resp.time_s)
    assert np.corrcoef(expected[core], resp.respiration[core])[0, 1] > 0.995
    assert resp.stillness_mask.sum() == resp.motion_spike_mask.sum() == 0
    assert abs(len(resp.peaks_idx) - 240 * hz) < 2
    assert abs(len(resp.troughs_idx) - 240 * hz) < 2
    assert np.nanmax(np.abs(resp.phase_rad)) <= np.pi
    slope = np.cos(2 * np.pi * hz * resp.time_s[core])
    assert np.mean(np.sign(resp.phase_rad[core]) == np.sign(slope)) > 0.98
    assert np.median(resp.rv_amp[core]) == pytest.approx(0.7 / np.sqrt(2), rel=0.08)
    assert np.median(resp.rvt[core]) == pytest.approx(1.4 * hz, rel=0.06)
    qc = compute_qc(resp, result)
    assert qc["status"] == "pass"
    assert qc["dominant_rate_bpm"] == pytest.approx(60 * hz, abs=0.7)
    assert qc["spectral_snr_db"] > 12
    assert qc["fraction_power_above_volume_nyquist"] == pytest.approx(float(above), abs=0.03)


@pytest.mark.parametrize("hz", [0.25, 0.287])
def test_hold_masks_phase_and_excludes_phantom_breaths(hz):
    result = _recording(hz, hold=True)
    resp = process_extraction(result)
    inside = (resp.time_s >= 81) & (resp.time_s <= 99)
    assert resp.stillness_mask[inside].all()
    for indices in (resp.peaks_idx, resp.troughs_idx):
        assert not np.any((resp.time_s[indices] >= 80) & (resp.time_s[indices] < 100))
    assert np.isnan(resp.phase_rad[inside]).all()
    assert np.all(resp.rvt[inside] == 0)
    assert np.max(resp.rv_amp[(resp.time_s >= 84) & (resp.time_s <= 96)]) < 1e-6
    assert resp.qc["stillness_fraction"] == pytest.approx(20 / 240, abs=0.02)


def test_multiband_hold_tolerates_isolated_stack_jitter():
    result = _recording(0.25, hold=True)
    shots = result.shots.sort_values("time_s").copy()
    # Add sub-spike jitter to one single stack every ~1.6 s during the hold.
    jitter = shots["time_s"].between(80, 100) & (shots["stack"] == 3)
    shots.loc[jitter, "pe_mm"] += np.where(np.arange(jitter.sum()) % 2 == 0, 0.25, -0.25)
    result.shots = shots
    resp = process_extraction(result)
    inside = (resp.time_s >= 82) & (resp.time_s <= 98)
    assert resp.stillness_mask[inside].all()
    for indices in (resp.peaks_idx, resp.troughs_idx):
        assert not np.any((resp.time_s[indices] >= 81) & (resp.time_s[indices] < 99))


@pytest.mark.parametrize("missing_rows", [True, False], ids=["omitted-shots", "nan-pe"])
@pytest.mark.parametrize("frames,status", [(100, "warn"), (40, "fail")])
def test_twenty_second_gap_has_no_phase_or_breaths(missing_rows, frames, status):
    result = _recording(frames=frames)
    dropout = result.shots.time_s.between(20, 40, inclusive="left")
    if missing_rows:
        result.shots = result.shots.loc[~dropout]
    else:
        result.shots.loc[dropout, "pe_mm"] = np.nan
    resp = process_extraction(result)
    gap = (resp.time_s >= 20) & (resp.time_s < 40)
    for series in (resp.raw_pe_mm, resp.respiration, resp.phase_rad, resp.rv_amp, resp.rvt):
        assert np.isnan(series[gap]).all()
    assert not np.any(gap[np.r_[resp.peaks_idx, resp.troughs_idx]])
    assert not np.any(resp.stillness_mask[gap] | resp.motion_spike_mask[gap])
    assert np.isfinite(resp.phase_rad[~gap]).mean() > 0.98
    assert resp.qc["status"] == status
    assert any("coverage" in flag for flag in resp.qc["flags"])
    assert resp.qc["gap_frac"] == pytest.approx(20 / (frames * 1.6), abs=0.004)
    assert resp.qc["coverage_frac"] == pytest.approx(1 - resp.qc["gap_frac"])
    assert resp.qc["dominant_rate_bpm"] == pytest.approx(60 * 0.287, abs=1.7)


def test_coverage_includes_missing_ends_and_single_nonfinite_shot():
    result = _recording()
    result.shots = result.shots[result.shots.time_s.between(20, 220)].copy()
    result.shots.loc[result.shots.time_s.between(60, 60.1), "pe_mm"] = np.nan
    resp = process_extraction(result)
    missing = (resp.time_s < 20) | (resp.time_s >= 220) | (np.abs(resp.time_s - 60.03) < 1e-6)
    assert len(resp.time_s) == 1200
    np.testing.assert_array_equal(~np.isfinite(resp.raw_pe_mm), missing)
    assert not np.isfinite(resp.phase_rad[missing]).any()
    assert resp.qc["status"] == "warn"


@pytest.mark.parametrize("dropout", [False, True])
def test_fragmented_rvt_interpolates_short_active_island(dropout):
    result = _recording(hold=True)
    shots = result.shots
    # The original hold ends at 100 s. Allow only 2.5 s of breathing before
    # the second hold, and leave a similarly short active island at scan onset.
    holds = shots.time_s.between(102.5, 120) | shots.time_s.between(2, 15)
    shots.loc[holds, "pe_mm"] = np.linspace(-1.7, 1.3, 8)[shots.loc[holds, "stack"]]
    if dropout:
        result.shots = shots.loc[~shots.time_s.between(150, 170)].copy()
    resp = process_extraction(result)
    t = resp.time_s
    observed = np.isfinite(resp.raw_pe_mm)
    active = observed & ~resp.stillness_mask
    island = active & (t >= 95) & (t <= 108)
    edge = active & (t < 10)
    assert island.any() and edge.any()
    assert island[resp.peaks_idx].sum() < 2
    assert np.isfinite(resp.rvt[observed]).all()
    assert np.all(resp.rvt[resp.stillness_mask] == 0)
    anchors = active & ~edge & ~island
    expected = np.interp(t[island], t[anchors], resp.rvt[anchors])
    np.testing.assert_allclose(resp.rvt[island], expected)
    assert (expected > 0).all()
    np.testing.assert_allclose(resp.rvt[edge], np.median(resp.rvt[anchors]))
    if dropout:
        assert (~observed).any()
        assert np.isnan(resp.rvt[~observed]).all()
    else:
        design = build_design(resp, result.acquisition.tr_s, result.acquisition.n_frames,
                              include_slow=("rvt",))
        assert np.isfinite(design.confounds["resp_rvt_rrf"]).all()


def test_interleaved_two_pass_qc_and_report(tmp_path):
    result = _recording()
    result.shots = result.shots.loc[result.shots["stack"].isin([0, 4])].copy()
    acq = result.acquisition
    result.acquisition = replace(
        acq, offsets_s=(acq.offsets_s[0], acq.offsets_s[4]),
        slice_groups=(tuple(range(0, 16, 2)), tuple(range(1, 16, 2))),
        multiband_factor=1, mode="interleaved_2pass",
    )
    baseline = process_extraction(result)
    notes = ("Experimental two-pass extraction.", "Input may be preprocessed.")
    result.acquisition = replace(result.acquisition, warnings=(*notes, notes[0]))
    resp = process_extraction(result)
    assert resp.qc["flags"] == list(notes)
    assert resp.qc["status"] == "warn"
    assert resp.qc["dominant_rate_bpm"] == baseline.qc["dominant_rate_bpm"]
    np.testing.assert_allclose(resp.rvt, baseline.rvt)
    assert save_qc_figure(resp, result, tmp_path / "two-pass.png").is_file()


def test_motion_spikes_leave_breathing_intact():
    baseline = process_extraction(_recording())
    resp = process_extraction(_recording(spikes=True))
    affected = [204, 576, 881]
    assert resp.motion_spike_mask[affected].all()
    assert resp.motion_spike_mask.sum() < 10
    assert np.isnan(resp.phase_rad[affected]).all()
    assert not resp.motion_spike_mask[np.r_[resp.peaks_idx, resp.troughs_idx]].any()
    assert np.max(np.abs(resp.rv_amp - baseline.rv_amp)) < 0.05
    assert np.corrcoef(resp.respiration, baseline.respiration)[0, 1] > 0.995


def test_optional_nuisance_regression():
    result = _recording(nuisance=True)
    resp = process_extraction(result, regress_nuisance=True)
    expected = 0.7 * np.sin(2 * np.pi * 0.287 * resp.time_s)
    assert np.corrcoef(resp.raw_pe_mm, expected)[0, 1] < 0.65
    assert np.corrcoef(resp.respiration[50:-50], expected[50:-50])[0, 1] > 0.99


def test_bids_and_csv_roundtrip(tmp_path):
    result = _recording(hold=True, spikes=True)
    result.shots = result.shots.loc[~result.shots.time_s.between(30, 50)].copy()
    result.whole_volume = result.shots.sort_values("time_s").iloc[::8]
    resp = process_extraction(result)
    paths = write_extraction_outputs(tmp_path, result, resp, "sub-01_task-rest")
    assert paths["physio_tsv"].name == "sub-01_task-rest_desc-mri_physio.tsv.gz"
    sidecar = json.loads(paths["physio_json"].read_text())
    with gzip.open(paths["physio_tsv"], "rt") as stream:
        bids = pd.read_csv(stream, sep="\t", header=None, names=sidecar["Columns"])
    t = sidecar["StartTime"] + np.arange(len(bids)) / sidecar["SamplingFrequency"]
    np.testing.assert_allclose(t, resp.time_s)
    np.testing.assert_allclose(bids["respiratory"], resp.respiration)
    np.testing.assert_allclose(bids["phase_rad"], resp.phase_rad, equal_nan=True)
    np.testing.assert_array_equal(bids["observed_mask"], np.isfinite(resp.raw_pe_mm))
    assert not bids.loc[bids["observed_mask"] == 0, "phase_rad"].notna().any()
    assert sidecar["PhaseEncodingDirection"] == "j-"
    assert "independent polarity reference" in sidecar["PolarityConvention"]
    from neuroresp import __version__
    summary = json.loads(paths["summary_json"].read_text())
    meta = json.loads(paths["metadata_json"].read_text())
    assert summary["neuroresp_version"] == __version__
    assert summary["units"] == meta["units"] == "mm"
    for key in ("whole_volume_csv", "slice_stacks_csv", "metadata_json"):
        assert paths[key].is_file()
    loaded = load_resp_csv(paths["respiration_csv"])
    for name, value in vars(resp).items():
        if name == "qc":
            assert loaded.qc == value
        elif name == "belt_states":
            assert loaded.belt_states is None
        else:
            np.testing.assert_allclose(getattr(loaded, name), value, equal_nan=True)


def test_qc_png(tmp_path):
    result = _recording(hold=True, spikes=True)
    result.shots = result.shots.loc[~result.shots.time_s.between(30, 60)].copy()
    path = save_qc_figure(process_extraction(result), result, tmp_path / "qc.png")
    assert path == Path(tmp_path / "qc.png")
    pixels = imread(path)
    assert pixels.shape[0] >= 1000 and pixels.shape[1] > pixels.shape[0]
    assert pixels.std() > 0.07


def test_constant_pe_fails_qc_without_phantom_events():
    result = _recording()
    result.shots["pe_mm"] = result.shots["stack"]
    resp = process_extraction(result)
    assert resp.stillness_mask.all()
    assert resp.peaks_idx.size == resp.troughs_idx.size == 0
    assert resp.qc["status"] == "fail"
    assert resp.qc["flags"]


@pytest.mark.parametrize("bpm, expected", [(18, False), (19.5, False), (19.94, True),
                                            (19.99, True), (20.06, True), (22, False),
                                            ("irregular", False)])
def test_near_volume_rate_harmonic_lock(bpm, expected):
    tr, shots, frames = 3., 12, 120
    stacks = np.tile(np.arange(shots), frames)
    offsets = np.arange(shots) * tr / shots
    t = np.repeat(np.arange(frames), shots) * tr + offsets[stacks]
    acq = Acquisition(tr, "k", "j", tuple(offsets),
                      tuple((i, i + shots) for i in range(shots)), 2, 1, 0, 1,
                      frames, 24, 2, "multiband_stack")
    if bpm == "irregular":
        # Mean rate exactly 1/TR, with ordinary variation across the run.
        frequency = 1 / tr + .035 * np.sin(2 * np.pi * t / 37)
        x = np.sin(2 * np.pi * np.cumsum(frequency) * tr / shots)
    else:
        x = np.sin(2 * np.pi * bpm / 60 * t)
    table = pd.DataFrame(dict(time_s=t, stack=stacks,
                              pe_mm=x + np.linspace(-2, 2, shots)[stacks]))
    resp = process_extraction(ExtractionResult(acq, "synthetic", "median", table))
    assert resp.qc["near_tr_harmonic_lock"] is expected
    assert any("near_tr_harmonic_lock" in f for f in resp.qc["flags"]) is expected
    if expected:
        assert resp.qc["status"] == "warn"


def test_dominant_volume_harmonic_warning():
    result = _recording()
    result.acquisition = replace(result.acquisition, tr_s=2.0)
    result.shots["time_s"] *= 2 / 1.6
    resp = process_extraction(result)
    assert resp.qc["status"] == "pass"
    # Add a residual volume-rate component after stack centring. The second
    # component keeps the harmonic below the narrow-lock power threshold.
    t = resp.time_s
    resp.raw_pe_mm = np.sin(np.pi * t) + 0.8 * np.sin(2 * np.pi * 0.25 * t)
    qc = compute_qc(resp, result)
    assert qc["dominant_rate_bpm"] == pytest.approx(30)
    assert not qc["near_tr_harmonic_lock"]
    assert qc["status"] == "warn"
    assert any("k/TR" in flag for flag in qc["flags"])

    # Hold the spectrum fixed to isolate the one-shot exemption.
    result.acquisition = replace(result.acquisition, offsets_s=(0.,),
                                 slice_groups=(tuple(range(16)),), mode="whole_volume")
    assert compute_qc(resp, result)["status"] == "pass"
