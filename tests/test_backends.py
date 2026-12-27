"""Exercise extraction from disk, including known physical motion and BIDS clocks."""

import json
from unittest.mock import patch

import nibabel as nib
import numpy as np
import pytest
from scipy.ndimage import affine_transform, shift

from neuroresp.backends import run_extraction
from neuroresp.backends.python2d import prepare_python_registration
from neuroresp.bids import parse_acquisition, resolve_bids_input


def save_run(directory, img, metadata, name="sub-01_task-rest_bold"):
    path = directory / (name + ".nii")
    nib.save(img, path)
    path.with_suffix(".json").write_text(json.dumps(metadata))
    return path


def assert_recovery(measured, expected, tolerance=0.06):
    assert np.isfinite(measured).all()
    assert np.corrcoef(measured, expected)[0, 1] > 0.99
    slope = np.polyfit(expected, measured, 1)[0]
    assert slope == pytest.approx(1, abs=tolerance)


@pytest.mark.parametrize("reverse", [False, True])
def test_multiband_motion(tmp_path, synthetic_multiband_scan, reverse):
    img, meta, planted = synthetic_multiband_scan
    if reverse:
        # Native (k, i, j) with effective PE along negative k and slice axis i.
        data = np.asarray(img.dataobj).transpose(2, 0, 1, 3)
        affine = img.affine[:, [2, 0, 1, 3]]
        img = nib.Nifti1Image(data, affine, img.header)
        meta.update(SliceEncodingDirection="i-", PhaseEncodingDirection="k-",
                    SliceTiming=meta["SliceTiming"][::-1])
    path = save_run(tmp_path, img, meta)
    result = run_extraction(path, whole_volume=True)
    shots = result.shots
    acq = result.acquisition
    assert result.reference_strategy == "median"
    assert acq.mode == "multiband_stack" and acq.n_shots == 4 and acq.multiband_factor == 3
    assert acq.slice_groups[0] == (0, 4, 8)
    assert len(result.whole_volume) == img.shape[3]
    assert len(shots) == img.shape[3] * 4
    expected = planted["amp_mm"] * np.sin(2 * np.pi * planted["resp_hz"] * shots.time_s)
    assert_recovery(shots.pe_mm, -expected if reverse else expected)


def test_multiband_rigid_motion(tmp_path):
    nx, ny, nz, nt = 20, 24, 4, 22
    sx, sy, tr = 1.4, 2.2, 1.2
    x, y = np.mgrid[:nx, :ny]
    ref = 1000 * np.exp(-((x - 10) / 4) ** 2 - ((y - 13) / 5) ** 2)
    ref += 650 * np.exp(-((x - 5) / 2) ** 2 - ((y - 7) / 3) ** 2)
    data = np.empty((nx, ny, nz, nt), dtype=np.float32)
    timing = [0.0, 0.6, 0.3, 0.9]
    center = (np.array([nx, ny]) - 1) / 2
    spacing = np.diag([sx, sy])
    for z, offset in enumerate(timing):
        for t in range(nt):
            wave = np.sin(2 * np.pi * 0.28 * (t * tr + offset)) if t else 0.
            angle = np.deg2rad(1.7 * wave)
            c, s = np.cos(angle), np.sin(angle)
            inverse = np.linalg.inv(spacing) @ [[c, s], [-s, c]] @ spacing
            shift = np.array([0.4, -0.23]) * wave / [sx, sy]
            data[:, :, z, t] = affine_transform(ref, inverse, center - inverse @ (center + shift),
                                                mode="nearest", order=3)
    img = nib.Nifti1Image(np.tile(data, (1, 1, 2, 1)), np.diag([sx, sy, 3, 1]))
    meta = dict(RepetitionTime=tr, PhaseEncodingDirection="i-", SliceTiming=2 * timing)
    result = run_extraction(save_run(tmp_path, img, meta), reference="frame0", polarity=-1)
    assert result.acquisition.mode == "multiband_stack"
    assert result.acquisition.slice_groups == ((0, 4), (2, 6), (1, 5), (3, 7))
    shot = result.shots
    wave = np.sin(2 * np.pi * 0.28 * shot.time_s) * (shot.frame > 0)
    assert_recovery(shot.pe_mm, 0.4 * wave)
    assert_recovery(shot.ro_mm, -0.23 * wave)
    assert_recovery(shot.rz_deg, 1.7 * wave)


def test_resolve_echo_and_warnings(tmp_path):
    paths = []
    for echo in (2, 1):
        name = f"sub-01_task-rest_echo-{echo}_bold"
        path = tmp_path / (name + ".nii.gz")
        path.touch()
        (tmp_path / (name + ".json")).touch()
        paths.append(path)
    for query in (tmp_path, tmp_path / "sub-01_task-rest", tmp_path / "sub-01_task-rest_bold"):
        assert resolve_bids_input(query)[0] == paths[1]
    with pytest.warns(UserWarning, match="echo-2"):
        assert resolve_bids_input(paths[0])[0] == paths[0]
    preproc = tmp_path / "sub-01_task-rest_space-MNI_desc-preproc_bold.nii"
    preproc.touch()
    preproc.with_suffix(".json").touch()
    with pytest.warns(UserWarning, match="preprocessed"):
        resolve_bids_input(preproc)
    with pytest.raises(ValueError, match="Multiple BOLD runs"):
        resolve_bids_input(tmp_path)


def test_acquisition_modes_and_validation(synthetic_multiband_scan):
    img, meta, _ = synthetic_multiband_scan
    no_timing = {k: v for k, v in meta.items() if k != "SliceTiming"}
    acq = parse_acquisition(img, no_timing)
    assert acq.mode == "whole_volume" and acq.n_shots == 1
    assert acq.slice_groups == (tuple(range(img.shape[2])),)
    with pytest.raises(ValueError, match="SliceTiming"):
        parse_acquisition(img, no_timing, mode="multiband_stack")
    for key, value in (("RepetitionTime", 0), ("RepetitionTime", 1.5),
                       ("PhaseEncodingDirection", None), ("SliceEncodingDirection", "x"),
                       ("PhaseEncodingDirection", "k"), ("SliceTiming", [0] * 11),
                       ("SliceTiming", [1.6] * 12), ("SliceTiming", [np.nan] * 12),
                       ("MultibandAccelerationFactor", 2)):
        with pytest.raises(ValueError):
            parse_acquisition(img, {**meta, key: value}, mode="multiband_stack")
    img.header.set_zooms((*img.header.get_zooms()[:3], 0.8))
    fast = {**meta, "RepetitionTime": 0.8, "SliceTiming": [t / 2 for t in meta["SliceTiming"]]}
    assert parse_acquisition(img, fast).mode == "multiband_stack"
    assert parse_acquisition(img, fast, mode="multiband_stack").n_shots == 4


def test_afni_contract(tmp_path, synthetic_multiband_scan):
    img, meta, _ = synthetic_multiband_scan
    path = save_run(tmp_path, img, meta)
    with pytest.raises(FileNotFoundError, match="3dvolreg"):
        run_extraction(path, backend="afni", afni_exe=str(tmp_path / "absent"))

    # Exercise geometry, clock and AFNI's base-to-input matrix convention.
    def fake_register(command, cwd, **kwargs):
        series = nib.load(cwd / "series.nii")
        base = nib.load(cwd / "base.nii")
        assert series.shape == (24, 28, 3, 80)
        assert np.allclose(series.header.get_zooms()[:3], (2, 2, 10))
        assert np.allclose(base.get_fdata(), np.median(series.get_fdata()[..., 5:], axis=-1))
        assert np.allclose(nib.affines.apply_affine(series.affine, [11.5, 13.5, 1]), 0.)
        matrix = np.eye(4)[:3]
        matrix[:2, 3] = (0.2, -0.35)
        np.savetxt(cwd / "motion.1D", np.tile(matrix.ravel(), (80, 1)))
        return type("Run", (), {"returncode": 0})

    with patch("neuroresp.backends.afni.subprocess.run", side_effect=fake_register):
        result = run_extraction(path, backend="afni", afni_exe="/usr/bin/true")
    np.testing.assert_allclose(result.shots.pe_mm, -0.35)
    np.testing.assert_allclose(result.shots.ro_mm, 0.2)


def test_whole_volume_post_dummy_reference(tmp_path, synthetic_multiband_scan):
    img, meta, _ = synthetic_multiband_scan
    # Five displaced dummy volumes, followed by three stationary volumes.
    base = np.asarray(img.dataobj)[..., 0]
    frames = [np.roll(base, 1, axis=1)] * 5 + [base] * 3
    img = nib.Nifti1Image(np.stack(frames, axis=-1), img.affine, img.header)
    del meta["SliceTiming"]
    path = save_run(tmp_path, img, meta)
    default = run_extraction(path)
    all_frames = run_extraction(path, skip_initial=0)
    assert default.acquisition.mode == "whole_volume"
    assert default.shots.equals(default.whole_volume)
    expected_offset = meta["RepetitionTime"] / 2
    assert default.metadata["whole_volume_offset_s"] == expected_offset
    np.testing.assert_allclose(default.shots.time_s, (np.arange(8) + 0.5) * meta["RepetitionTime"])
    np.testing.assert_allclose(default.shots.pe_mm[:5], 2.0, atol=0.01)
    np.testing.assert_allclose(default.shots.pe_mm[5:], 0., atol=0.001)
    np.testing.assert_allclose(all_frames.shots.pe_mm[:5], 0., atol=0.001)
    np.testing.assert_allclose(all_frames.shots.pe_mm[5:], -2., atol=0.01)


@pytest.mark.parametrize("timing", [[], [0., None], [np.nan] * 12, [1.6] * 12])
def test_unusable_clock_falls_back_to_mid_tr(synthetic_multiband_scan, timing):
    img, meta, _ = synthetic_multiband_scan
    acq = parse_acquisition(img, {**meta, "SliceTiming": timing})
    assert acq.mode == "whole_volume"
    assert acq.offsets_s == (meta["RepetitionTime"] / 2,)
    assert "mid-TR" in acq.warnings[0]


def test_fast_tr_echo1_timing(tmp_path, synthetic_multiband_scan):
    img, meta, _ = synthetic_multiband_scan
    tr, freq, amplitude = 0.8, 0.25, 0.35
    timing = np.asarray(meta["SliceTiming"]) / 2
    meta.update(RepetitionTime=tr, SliceTiming=timing.tolist())
    base = np.asarray(img.dataobj)[..., 0]
    data = np.empty((*base.shape, 50), dtype=np.float32)
    for frame in range(data.shape[-1]):
        for z, offset in enumerate(timing):
            signal = amplitude * np.sin(2 * np.pi * freq * (frame * tr + offset))
            data[:, :, z, frame] = shift(base[:, :, z], (0, signal / 2), mode="nearest")
    img = nib.Nifti1Image(data, img.affine, img.header)
    img.header.set_zooms((*img.header.get_zooms()[:3], tr))
    path = save_run(tmp_path, img, meta, "sub-01_task-rest_echo-1_bold")
    result = run_extraction(path, whole_volume=True)
    shots = result.shots
    assert result.acquisition.mode == "multiband_stack"
    expected_times = (tr * np.arange(50)[:, None] + [0., 0.2, 0.4, 0.6]).ravel()
    np.testing.assert_allclose(shots.time_s, expected_times)
    # Estimate lag independently of each shot's median-reference intercept.
    phase = 2 * np.pi * freq * shots.time_s
    indicators = np.eye(4)[shots.shot]
    design = np.column_stack((np.sin(phase), np.cos(phase), indicators))
    sine, cosine = np.linalg.lstsq(design, shots.pe_mm, rcond=None)[0][:2]
    assert np.hypot(sine, cosine) == pytest.approx(amplitude, rel=0.02)
    assert abs(np.arctan2(cosine, sine) / (2 * np.pi * freq)) < 0.001

    pooled = run_extraction(path, mode="whole_volume")
    for table in (result.whole_volume, pooled.shots, pooled.whole_volume):
        np.testing.assert_allclose(table.time_s, tr * np.arange(50) + 0.3)
        np.testing.assert_allclose(table.offset_s, 0.3)
    assert pooled.metadata["whole_volume_offset_s"] == pytest.approx(0.3)


def test_blank_frame_and_near_zero_shot_keep_clock(tmp_path, synthetic_multiband_scan):
    img, meta, _ = synthetic_multiband_scan
    data = np.asarray(img.dataobj).copy()
    data[..., 10] = 0
    data[:, :, 1::4, 12] *= 0.001
    data[:, :, 2::4, 12] *= 0.6
    path = save_run(tmp_path, nib.Nifti1Image(data, img.affine, img.header), meta)
    with pytest.warns(UserWarning, match="5 unmeasurable shots"):
        result = run_extraction(path, whole_volume=True)
    shots = result.shots
    assert len(shots) == 4 * img.shape[-1]
    np.testing.assert_allclose(shots.time_s, np.arange(len(shots)) * 0.4)
    missing = (shots.frame == 10) | ((shots.frame == 12) & (shots.shot == 1))
    motion = ["pe_mm", "ro_mm", "tx_mm", "ty_mm", "rz_deg", "inplane_rot_deg"]
    assert shots.loc[missing, motion].isna().all().all()
    assert np.isfinite(shots.loc[~missing, motion]).all().all()
    assert result.metadata["unmeasurable_shots"] == 5
    assert result.whole_volume.loc[10, motion].isna().all()
    assert np.isfinite(result.whole_volume.loc[12, motion]).all()


@pytest.mark.parametrize("dataset_marker", [True, False], ids=["full-dataset", "staged-subset"])
def test_bids_sidecar_inheritance(tmp_path, synthetic_multiband_scan, dataset_marker):
    img, meta, _ = synthetic_multiband_scan
    root = tmp_path / "dataset"
    func = root / "sub-01" / "ses-01" / "func"
    func.mkdir(parents=True)
    if dataset_marker:
        (root / "dataset_description.json").write_text('{"Name":"Example","BIDSVersion":"1.10.0"}')
    path = func / "sub-01_ses-01_task-rest_run-01_bold.nii.gz"
    nib.save(img, path)
    parent = root / "task-rest_bold.json"
    parent.write_text(json.dumps(meta))
    # Same suffix with another entity value, another suffix, and above-root metadata.
    (root / "task-memory_bold.json").write_text("null")
    (root / "task-rest_sbref.json").write_text("null")
    (tmp_path / "task-rest_bold.json").write_text("null")
    assert resolve_bids_input(func) == (path, parent)
    assert parse_acquisition(img, parent).n_shots == 4

    subject = root / "sub-01" / "sub-01_task-rest_bold.json"
    subject.write_text(json.dumps({"PhaseEncodingDirection": "j-", "EchoTime": 0.02}))
    inherited = run_extraction(func)
    assert inherited.acquisition.phase_direction == "j-"
    assert inherited.acquisition.echo_time_s == 0.02
    assert inherited.acquisition.n_shots == 4
    assert inherited.metadata["source_sidecars"] == [str(parent), str(subject)]

    adjacent = func / "sub-01_ses-01_task-rest_run-01_bold.json"
    adjacent.write_text(json.dumps({"EchoTime": 0.03}))
    image, sources = resolve_bids_input(path)
    assert image == path and sources == (parent, subject, adjacent)
    acq = parse_acquisition(img, sources)
    assert acq.echo_time_s == 0.03 and acq.phase_direction == "j-" and acq.n_shots == 4

    (root / "bold.json").write_text("{}")
    with pytest.raises(ValueError, match="Ambiguous BIDS sidecars"):
        resolve_bids_input(path)
    assert resolve_bids_input(path, sidecar=parent) == (path, parent)


def test_two_pass_single_band_recovers_above_volume_nyquist(tmp_path):
    tr, rate_bpm, amplitude = 2.0, 20.5, 0.4
    nz, nt = 8, 60
    timing = np.empty(nz)
    timing[1::2] = np.arange(4) * 0.25
    timing[::2] = timing[1::2] + 1.0
    # Plant the wave at each slice's actual time, including within-pass phase changes.
    i, j = np.mgrid[:24, :24]
    base = 800 * np.exp(-((i - 13) / 4) ** 2 - ((j - 11) / 4) ** 2)
    base += 400 * np.exp(-((i - 6) / 2) ** 2 - ((j - 8) / 3) ** 2)
    data = np.empty((24, 24, nz, nt), dtype=np.float32)
    times = np.arange(nt)[:, None] * tr + timing
    displacement = amplitude * np.sin(2 * np.pi * rate_bpm / 60 * times)
    for t in range(nt):
        for z in range(nz):
            data[:, :, z, t] = shift(base, (0, displacement[t, z] / 2), mode="nearest")
    img = nib.Nifti1Image(data, np.diag([2., 2., 2.5, 1.]))
    meta = dict(RepetitionTime=tr, PhaseEncodingDirection="j", SliceEncodingDirection="k-",
                SliceTiming=timing[::-1].tolist(), MultibandAccelerationFactor=1)
    result = run_extraction(save_run(tmp_path, img, meta))
    acq = result.acquisition
    assert acq.mode == "interleaved_2pass"
    assert parse_acquisition(img, meta, mode="interleaved_2pass") == acq
    assert acq.slice_groups == ((1, 3, 5, 7), (0, 2, 4, 6))
    assert acq.offsets_s == (0.375, 1.375)
    assert acq.nominal_shot_rate_hz == 1.0
    shots = result.shots
    np.testing.assert_allclose(shots.time_s, 0.375 + np.arange(2 * nt))
    expected = np.column_stack([displacement[:, group].mean(axis=1) for group in acq.slice_groups])
    measured = shots.pe_mm - shots.groupby("shot").pe_mm.transform("mean")
    assert_recovery(measured, expected.ravel())
    frequencies = np.fft.rfftfreq(len(measured), d=1 / acq.nominal_shot_rate_hz)
    peak = frequencies[np.argmax(abs(np.fft.rfft(measured)))]
    assert peak * 60 == pytest.approx(rate_bpm)

    # Interwoven parity ranges have distinct medians but cannot form separate passes.
    sequential = {**meta, "SliceTiming": sorted(timing)}
    fallback = parse_acquisition(img, sequential)
    assert fallback.mode == "single_band_2d" and not fallback.warnings
    with pytest.raises(ValueError, match="even/odd"):
        parse_acquisition(img, sequential, mode="interleaved_2pass")


def test_odd_slice_interleaving_before_mid_tr():
    img = nib.Nifti1Image(np.zeros((4, 4, 33, 2), dtype=np.float32), np.eye(4))
    timing = np.empty(33)
    timing[::2] = np.linspace(0.0, 0.9325, 17)
    timing[1::2] = np.linspace(0.990, 1.9225, 16)
    meta = dict(RepetitionTime=2.0, PhaseEncodingDirection="j", SliceTiming=timing)
    acq = parse_acquisition(img, meta)
    assert acq.mode == "interleaved_2pass"
    assert acq.slice_groups == (tuple(range(0, 33, 2)), tuple(range(1, 33, 2)))
    np.testing.assert_allclose(acq.offsets_s, [0.46625, 1.45625])
    assert acq.nominal_shot_rate_hz == 1.0

    # With seven slices the smaller pass contains only three slices.
    small = img.slicer[:, :, :7, :]
    meta["SliceTiming"] = timing[:7]
    assert parse_acquisition(small, meta).mode == "single_band_2d"
    with pytest.raises(ValueError, match="at least four slices"):
        parse_acquisition(small, meta, mode="interleaved_2pass")


def test_unmarked_subset_without_subject_directory(tmp_path):
    func = tmp_path / "raw" / "session" / "visit" / "func"
    func.mkdir(parents=True)
    path = func / "task-rest_bold.nii"
    path.touch()
    within_limit = tmp_path / "raw" / "task-rest_bold.json"
    within_limit.write_text("{}")
    (tmp_path / "task-rest_bold.json").write_text("{}")
    assert resolve_bids_input(path) == (path, within_limit)


def _sequential_pe_scan(pe, sd, brain_slices):
    """Create independent shifts on the actual single-slice acquisition clock."""
    n_ro, n_pe, ns, nt = 28, 32, 10, 55
    tr = 2.5
    y, x = np.mgrid[:n_ro, :n_pe]
    ref = 750 * np.exp(-((x - 16) / 7) ** 2 - ((y - 13) / 6) ** 2)
    ref += 250 * np.exp(-((x - 10) / 2) ** 2 - ((y - 16) / 3) ** 2)
    data = np.zeros((n_ro, n_pe, ns, nt), dtype=np.float32)
    timing = np.arange(ns) * tr / ns
    native_offsets = timing[::-1] if sd.endswith("-") else timing
    times = np.arange(nt)[:, None] * tr + native_offsets
    truth = .38 * np.sin(2 * np.pi * .29 * times)
    for z in brain_slices:
        for t in range(nt):
            gain = 1 + .20 * np.sin(.52 * t + .2 * z)
            offset = 60 * np.cos(.31 * t - .1 * z)
            dy = truth[t, z] if t >= 5 else truth[t, z] + 2.5
            data[:, :, z, t] = gain * shift(ref, (0, dy / 1.8), mode="nearest") + offset
    data[:, :, 4, 19] *= .0001
    pa, sa = "ijk".index(pe[0]), "ijk".index(sd[0])
    order = np.argsort([3 - pa - sa, pa, sa])
    img = nib.Nifti1Image(data.transpose(*order, 3), np.diag([*np.array([2.4, 1.8, 3])[order], 1]))
    meta = dict(RepetitionTime=tr, PhaseEncodingDirection=pe, SliceEncodingDirection=sd,
                SliceTiming=timing.tolist(), MultibandAccelerationFactor=1)
    return img, meta, truth


@pytest.mark.parametrize("pe,sd", [("i-", "k-"), ("j", "i-"), ("k", "j-")])
def test_single_band_pe_with_brightness_drift(pe, sd):
    img, meta, truth = _sequential_pe_scan(pe, sd, range(1, 9))
    acq = parse_acquisition(img, meta)
    plane = sorted([acq.ro_axis, acq.pe_axis])
    data = np.asarray(img.dataobj).transpose(*plane, acq.slice_axis, 3)
    reference = np.median(data[..., 5:], axis=-1)
    register, acq = prepare_python_registration(data, reference, nib.affines.voxel_sizes(img.affine)[plane], acq)
    assert acq.mode == "single_band_2d" and not acq.warnings
    assert acq.slice_groups == tuple((z,) for z in reversed(range(10)))
    for group in acq.slice_groups:
        z, = group
        fit = register(group)
        if z in (0, 9):
            assert np.isnan(fit).all()
            continue
        # The 3-D erosion also removes the outermost occupied planes.
        if z in (1, 8):
            continue
        valid = np.arange(len(fit)) >= 5
        if z == 4:
            assert np.isnan(fit[19]).all()
            valid[19] = False
        signed = fit[valid, plane.index(acq.pe_axis)] * acq.pe_sign
        assert_recovery(signed, truth[valid, z] * (-1 if pe.endswith("-") else 1))
        np.testing.assert_array_equal(fit[valid, plane.index(acq.ro_axis)], 0)
        np.testing.assert_array_equal(fit[valid, 2], 0)


def test_single_band_foreground_warning_and_public_dispatch(tmp_path):
    img, meta, _ = _sequential_pe_scan("i-", "k-", range(3, 7))
    with pytest.warns(UserWarning, match="unmeasurable shots"):
        result = run_extraction(save_run(tmp_path, img, meta), whole_volume=True)
    assert len(result.acquisition.warnings) == 1
    assert "of 10 slices have sufficient brain foreground" in result.acquisition.warnings[0]
    assert len(result.whole_volume) == img.shape[-1]
    supported = result.shots.dropna(subset=["pe_mm"])
    assert 0 < supported.shot.nunique() < 5
    np.testing.assert_array_equal(supported.ro_mm, 0.)


def test_afni_warns_on_mb2_thin_stacks():
    import warnings
    import nibabel as nib
    from neuroresp.backends.afni import register_afni
    from neuroresp.bids import parse_acquisition

    data = np.ones((8, 8, 4, 6), dtype=np.float32)
    img = nib.Nifti1Image(data, np.diag([2.0, 2.0, 4.0, 1.0]))
    img.header.set_xyzt_units("mm", "sec")
    img.header.set_zooms((2.0, 2.0, 4.0, 2.0))
    sidecar = {"RepetitionTime": 2.0, "SliceTiming": [0.0, 1.0, 0.0, 1.0], "PhaseEncodingDirection": "j"}
    acq = parse_acquisition(img, sidecar, mode="multiband_stack")
    assert acq.multiband_factor == 2
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        register_afni("3dvolreg", img, data, data[..., 0], acq)
    assert any("MB = 2" in str(w.message) for w in caught)


def test_archival_phase_direction(synthetic_multiband_scan):
    img, meta, _ = synthetic_multiband_scan
    assert not parse_acquisition(img, meta).warnings
    for invalid in ("", "x", "j+", 1):
        with pytest.raises(ValueError, match="pe_direction"):
            parse_acquisition(img, meta, pe_direction=invalid)
    with pytest.raises(ValueError, match="slice plane"):
        parse_acquisition(img, meta, pe_direction="k-")

    del meta["PhaseEncodingDirection"]
    for axis in (None, 2):
        img.header.set_dim_info(phase=axis)
        with pytest.raises(ValueError, match="Missing or invalid PhaseEncodingDirection"):
            parse_acquisition(img, meta)
    img.header.set_dim_info(phase=0)
    acq = parse_acquisition(img, meta)
    assert acq.phase_direction == "i" and acq.pe_sign == 1
    assert "dim_info" in acq.warnings[0] and "unverified" in acq.warnings[0]
    explicit = parse_acquisition(img, meta, pe_direction="i-")
    assert explicit.pe_sign == -1 and "override" in explicit.warnings[0]
    meta["PhaseEncodingDirection"] = "j"
    with pytest.raises(ValueError, match="NIfTI phase axis"):
        parse_acquisition(img, meta)
    with pytest.raises(ValueError, match="NIfTI phase axis"):
        parse_acquisition(img, meta, pe_direction="j-")
    corrected = parse_acquisition(img, meta, pe_direction="i-")
    assert corrected.phase_direction == "i-" and "sidecar" in corrected.warnings[0]


def test_slice_direction_override(synthetic_multiband_scan):
    img, meta, _ = synthetic_multiband_scan
    original = parse_acquisition(img, meta)
    flipped = parse_acquisition(img, meta, slice_direction="k-")
    assert flipped.slice_timing_s == tuple(reversed(meta["SliceTiming"]))
    assert flipped.pe_sign == original.pe_sign
    assert "sidecar SliceEncodingDirection" in flipped.warnings[0]
    del meta["SliceEncodingDirection"]
    assert parse_acquisition(img, meta) == original
    assert "Missing SliceEncodingDirection" in parse_acquisition(img, meta, slice_direction="k").warnings[0]
    for invalid in ("", "x", "k+", 1):
        with pytest.raises(ValueError, match="slice_direction"):
            parse_acquisition(img, meta, slice_direction=invalid)
    with pytest.raises(ValueError, match="slice plane"):
        parse_acquisition(img, meta, slice_direction="j-")
    img.header.set_dim_info(slice=2)
    with pytest.raises(ValueError, match="NIfTI slice axis"):
        parse_acquisition(img, meta, slice_direction="i")


def test_extract_header_overrides_and_qc(tmp_path, synthetic_multiband_scan):
    from neuroresp.cli import main

    img, meta, _ = synthetic_multiband_scan
    img.header.set_xyzt_units("mm", "msec")
    img.header.set_zooms((*img.header.get_zooms()[:3], 2000))
    with pytest.raises(ValueError, match="RepetitionTime disagrees with the NIfTI header"):
        parse_acquisition(img, meta)
    path = save_run(tmp_path, img, meta)
    out = tmp_path / "out"
    assert main(["extract", str(path), "--out", str(out), "--no-plot",
                 "--pe-direction", "j-", "--slice-direction", "k-", "--trust-sidecar-tr"]) == 0
    saved = json.loads((out / "metadata.json").read_text())
    acq = saved["acquisition"]
    assert acq["tr_s"] == meta["RepetitionTime"] and acq["pe_sign"] == -1
    assert nib.load(path).header.get_zooms()[3] == 2000
    assert saved["extraction_metadata"]["slice_direction_override"] == acq["slice_direction"] == "k-"
    assert any("SliceEncodingDirection" in note for note in acq["warnings"])
    assert saved["extraction_metadata"]["pe_direction_override"] == "j-"
    assert saved["extraction_metadata"]["trust_sidecar_tr"] is True
    assert any("NIfTI header TR" in note for note in acq["warnings"])
    assert any("PhaseEncodingDirection" in note for note in acq["warnings"])
    assert set(acq["warnings"]) <= set(saved["qc"]["flags"])
    assert saved["qc"]["status"] == "warn"
