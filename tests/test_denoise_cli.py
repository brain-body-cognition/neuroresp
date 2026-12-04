"""Design timing, tedana projection, image regression and command-line integration."""

import json
import subprocess
import sys

import nibabel as nib
import numpy as np
import pandas as pd
import pytest
from scipy.signal import convolve
from scipy.stats import rankdata

from neuroresp.denoise import (
    _centred_basis, build_design, denoise_nifti, expand_motion_24, load_motion_table,
    orthogonalise_against_tedana, orthogonalise_matrix, resolve_target_sidecar,
    write_confounds_tsv,
)
from neuroresp.types import RespSeries


@pytest.fixture
def resp():
    fs = 8
    t = np.arange(0, 96, 1 / fs)
    amp = 1.5 + 0.3 * np.sin(2 * np.pi * t / 30)
    x = amp * np.sin(2 * np.pi * 0.23 * t)
    quiet = (t >= 15) & (t < 21)
    x[quiet] = 0
    spikes = np.zeros(len(t), dtype=bool)
    spikes[48] = True
    rv = 0.5 * amp
    rvt = amp * (0.25 + 0.04 * np.cos(2 * np.pi * t / 37))
    phase = np.full(len(t), np.nan)
    active = ~(quiet | spikes)
    phase[active] = np.pi * rankdata(x[active]) / active.sum() * np.sign(np.gradient(x)[active])
    return RespSeries(t, fs, x, x, x / x.std(), phase, quiet, spikes,
                      np.array([], int), np.array([], int), rv, rvt)


def test_design_timing_and_rrf(resp, tmp_path):
    opts = dict(tr_s=2, n_volumes=40, discarded=3, include_slow=("rv", "rvt"))
    midpoint = build_design(resp, **opts)
    exact = build_design(resp, **opts, timing_mode="slice-exact", slice_timing_s=[1, 0, 1])
    np.testing.assert_array_equal(midpoint.times_s, np.arange(7, 87, 2))
    assert midpoint.confounds.shape == (40, 8)
    np.testing.assert_array_equal(exact.slice_designs[0], midpoint.confounds)
    np.testing.assert_array_equal(exact.slice_designs[2], midpoint.confounds)

    for offset, matrix in ((1, midpoint.confounds.to_numpy()), (0, exact.slice_designs[1])):
        ix = ((midpoint.times_s - 1 + offset) * resp.sampling_rate_hz).astype(int)
        phase = resp.phase_rad[ix]
        expected = np.column_stack([fn(h * phase) for h in (1, 2) for fn in (np.sin, np.cos)])
        np.testing.assert_allclose(matrix[:, :4], np.nan_to_num(expected), atol=1e-13)
        sec = np.arange(0, 40, 1 / resp.sampling_rate_hz)
        rrf = 0.6 * sec**2.1 * np.exp(-sec / 1.6) - 0.0023 * sec**3.54 * np.exp(-sec / 4.25)
        for start, u in ((4, resp.rv_amp), (6, resp.rvt)):
            y = convolve((u - u.mean()) / u.std(), rrf, method="direct")[:len(u)] / resp.sampling_rate_hz
            np.testing.assert_allclose(matrix[:, start], y[ix], atol=1e-12)
            np.testing.assert_allclose(matrix[:, start + 1], (np.gradient(y) * resp.sampling_rate_hz)[ix], atol=1e-12)

    path = tmp_path / "exact.tsv"
    write_confounds_tsv(exact, path)
    sidecar = json.loads(path.with_suffix(".json").read_text())
    assert sidecar["resp_sin1_group01"]["SliceIndices"] == [0, 2]
    assert pd.read_csv(path, sep="\t").shape == (40, 16)
    default = build_design(resp, 2, 40, discarded=3)
    pd.testing.assert_frame_equal(default.confounds, midpoint.confounds.iloc[:, :6])
    rvt = build_design(resp, 2, 40, discarded=3, include_slow=("rvt",))
    np.testing.assert_array_equal(rvt.confounds.iloc[:, 4:], midpoint.confounds.iloc[:, 6:])
    with pytest.raises(ValueError, match="cover"):
        build_design(resp, 2, 200)


def test_slice_exact_ends_at_final_shot(tmp_path):
    tr = 2.0
    starts = np.arange(24) * tr
    offsets = np.array([0.0, 0.1, 0.2, 0.3])
    t = (starts[:, None] + offsets).ravel()
    x = np.sin(2 * np.pi * 0.23 * t)
    phase = np.pi * rankdata(x) / len(t) * np.sign(np.gradient(x, t))
    mask = np.zeros(len(t), dtype=bool)
    events = np.array([], dtype=int)
    tracker = RespSeries(t, len(offsets) / tr, x, x, x / x.std(), phase, mask, mask,
                         events, events, np.abs(x), np.abs(x))
    with pytest.raises(ValueError, match="cover"):
        build_design(tracker, tr, len(starts), timing_mode="midpoint")

    exact = build_design(tracker, tr, len(starts), timing_mode="slice-exact",
                         slice_timing_s=offsets, include_slow=())
    np.testing.assert_array_equal(exact.times_s, starts)
    assert exact.confounds.shape == (len(starts), 4 * len(offsets))
    path = tmp_path / "confounds.tsv"
    write_confounds_tsv(exact, path)
    saved = pd.read_csv(path, sep="\t")
    pd.testing.assert_frame_equal(saved, exact.confounds)
    sidecar = json.loads(path.with_suffix(".json").read_text())
    for i, offset in enumerate(offsets):
        name = f"resp_sin1_group{i:02d}"
        expected = np.sin(phase[i::len(offsets)])
        np.testing.assert_allclose(exact.confounds[name], expected, atol=1e-13)
        np.testing.assert_array_equal(exact.confounds[name], exact.slice_designs[i][:, 0])
        assert sidecar[name] == {"SamplingOffsetSeconds": offset, "SliceIndices": [i]}


def test_tedana_does_not_reintroduce_rejected_components(resp, tmp_path):
    design = build_design(resp, 2, 48, timing_mode="slice-exact", slice_timing_s=[0, 1],
                          include_slow=())
    rng = np.random.default_rng(1227)
    n = len(design.confounds)
    orig = design.confounds.to_numpy()
    r = orig[:, 0] + 0.4 * rng.normal(size=n)
    rejected = np.column_stack([r, 2 * r])
    accepted = rng.normal(size=n)
    mix, metrics = tmp_path / "mix.tsv", tmp_path / "metrics.tsv"
    pd.DataFrame({"ICA_00": accepted, "ICA_01": r, "ICA_02": 2 * r}).to_csv(mix, sep="\t", index=False)
    pd.DataFrame({"Component": ["ICA_02", "ICA_00", "ICA_01"],
                  "classification": ["rejected", "accepted", "rejected"]}).to_csv(metrics, sep="\t", index=False)
    filtered = orthogonalise_against_tedana(design, mix, metrics)
    assert filtered.orthogonalised_against_tedana
    assert not design.orthogonalised_against_tedana
    np.testing.assert_allclose(filtered.confounds, orthogonalise_matrix(orig, rejected), atol=1e-13)
    np.testing.assert_array_equal(orthogonalise_matrix(rejected, rejected), np.zeros_like(rejected))

    rc = r - r.mean()
    clean = orig[:, 0] - orig[:, 0].mean()
    clean -= rc * (rc @ clean) / (rc @ rc)
    for matrix in [filtered.confounds.to_numpy(), *filtered.slice_designs.values()]:
        np.testing.assert_allclose(rejected.T @ matrix, 0, atol=1e-12)
        residual = clean - matrix @ np.linalg.lstsq(matrix, clean, rcond=None)[0]
        assert abs(rc @ residual) < 1e-12
    original = orig - orig.mean(axis=0)
    naive = clean - original @ np.linalg.lstsq(original, clean, rcond=None)[0]
    assert abs(rc @ naive) > 0.1


@pytest.mark.parametrize(("mode", "axis"), [("midpoint", 2), ("slice-exact", 0)])
def test_image_regression(resp, tmp_path, mode, axis):
    n = 48
    design = build_design(resp, 2, n, slice_timing_s=[0, 1, 0.5], timing_mode=mode)
    shape = (3, 4, 5, n)
    data, target = np.empty(shape), np.empty(shape)
    rng = np.random.default_rng(17)
    for i in range(shape[axis]):
        matrix = design.confounds.to_numpy() if mode == "midpoint" else design.slice_designs[i]
        matrix = matrix - matrix.mean(axis=0)
        noise = rng.normal(size=n)
        protected = noise - matrix @ np.linalg.lstsq(matrix, noise, rcond=None)[0]
        where = [slice(None)] * 4
        where[axis] = i
        target[tuple(where)] = 150 + i + protected
        data[tuple(where)] = target[tuple(where)] + matrix @ rng.normal(0, 5, matrix.shape[1])
    affine = np.diag([1.5, 1.5, 2.5, 1.0])
    img = nib.Nifti1Image(data.astype(np.float32), affine)
    img.header.set_xyzt_units("mm", "sec")
    img.header.set_zooms((1.5, 1.5, 2.5, 2))
    src, dst = tmp_path / "in.nii.gz", tmp_path / "clean.nii.gz"
    nib.save(img, src)
    denoise_nifti(src, design, dst, slice_axis=axis)
    result = nib.load(dst)
    assert result.get_data_dtype() == np.float32
    assert result.header.get_xyzt_units() == ("mm", "sec")
    np.testing.assert_equal(result.affine, affine)
    np.testing.assert_allclose(result.get_fdata(), target, rtol=0, atol=7e-5)


def cli(*args):
    from contextlib import redirect_stderr, redirect_stdout
    from io import StringIO
    from types import SimpleNamespace

    from neuroresp.cli import main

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


def test_extract_then_slice_exact_with_early_final_shots(synthetic_multiband_scan, tmp_path):
    image, meta, _ = synthetic_multiband_scan
    image.header.set_zooms((*image.header.get_zooms()[:3], 2.0))
    meta.update(RepetitionTime=2.0, SliceTiming=[0.0, 0.1, 0.2, 0.3] * 3)
    src = tmp_path / "test_bold.nii"
    sidecar = tmp_path / "test_bold.json"
    nib.save(image, src)
    sidecar.write_text(json.dumps(meta))
    cli("extract", src, "--out", tmp_path, "--no-plot")
    tsv = tmp_path / "exact.tsv"
    out = tmp_path / "clean.nii"
    cli("denoise", tmp_path / "respiration.csv", "--sidecar", sidecar, "--timing", "slice-exact",
        "--slow", "rv", "--out-confounds", tsv, "--nifti-in", src, "--nifti-out", out)
    confounds = pd.read_csv(tsv, sep="\t")
    assert confounds.shape == (image.shape[-1], 4 * 6)
    assert np.isfinite(confounds.to_numpy()).all()
    assert nib.load(out).shape == image.shape


def test_cli_help_and_denoise(resp, tmp_path):
    for args in [(), ("extract",), ("denoise",), ("meg",)]:
        assert "usage: neuroresp" in cli(*args, "--help").stdout
    tracker = tmp_path / "respiration.csv"
    fields = ("time_s", "respiration_mm", "respiration_z", "phase_rad", "raw_pe_mm",
              "stillness_mask", "motion_spike_mask", "rv_amp", "rvt")
    pd.DataFrame({field: getattr(resp, field) for field in fields}).assign(
        peak=False, trough=False
    ).to_csv(tracker, index=False)
    tsv = tmp_path / "resp.tsv"
    cli("denoise", tracker, "--tr", 2, "--n-volumes", 47, "--discarded", 1,
        "--out-confounds", tsv)
    expected = build_design(resp, 2, 47, discarded=1, include_slow=("rv",))
    np.testing.assert_allclose(pd.read_csv(tsv, sep="\t"), expected.confounds, atol=1e-11)
    assert json.loads(tsv.with_suffix(".json").read_text())["TimingMode"] == "midpoint"

    # The CLI projects the expanded motion and default respiratory columns together.
    rng = np.random.default_rng(34)
    rigid = rng.normal(size=(47, 6))
    rejected = rigid[:, 0] + expected.confounds["resp_sin1"].to_numpy()
    motion = tmp_path / "motion.1D"
    mixing, metrics = tmp_path / "mix.tsv", tmp_path / "metrics.tsv"
    np.savetxt(motion, rigid)
    pd.DataFrame({"ICA_01": rejected}).to_csv(mixing, sep="\t", index=False)
    pd.DataFrame({"Component": ["ICA_01"], "classification": ["rejected"]}).to_csv(metrics, sep="\t", index=False)
    cli("denoise", tracker, "--tr", 2, "--n-volumes", 47, "--discarded", 1,
        "--motion", motion, "--tedana-mixing", mixing, "--tedana-metrics", metrics, "--out-confounds", tsv)
    saved = pd.read_csv(tsv, sep="\t")
    joint = np.column_stack((expand_motion_24(rigid), expected.confounds))
    np.testing.assert_allclose(saved, orthogonalise_matrix(joint, rejected), atol=1e-11)

    sidecar = tmp_path / "bold.json"
    sidecar.write_text(json.dumps({"RepetitionTime": 2, "SliceEncodingDirection": "i-",
                                   "SliceTiming": [1.5, 0]}))
    src, out = tmp_path / "input.nii", tmp_path / "resid.nii"
    native = build_design(resp, 2, 48, timing_mode="slice-exact",
                          slice_timing_s=[0, 1.5], include_slow=())
    slabs = [m[:, 0] - m[:, 0].mean() for m in native.slice_designs.values()]
    nib.save(nib.Nifti1Image(np.array(slabs)[:, None, None, :], np.eye(4)), src)
    cli("denoise", tracker, "--sidecar", sidecar, "--slow", "none", "--timing", "slice-exact",
        "--nifti-in", src, "--nifti-out", out, "--out-confounds", tsv)
    np.testing.assert_allclose(nib.load(out).get_fdata(), 0, atol=1e-6)


def test_motion_expansion_and_loading(tmp_path):
    rng = np.random.default_rng(24)
    m = rng.normal(size=(48, 6))
    dm = np.vstack((np.zeros(6), m[1:] - m[:-1]))
    expanded = np.column_stack((m, dm, m**2, dm**2))
    np.testing.assert_array_equal(expand_motion_24(m), expanded)
    path = tmp_path / "motion.1D"
    for values in (m, expanded):
        np.savetxt(path, values)
        for mode in ("auto", "24"):
            np.testing.assert_allclose(load_motion_table(path, mode), expanded, atol=1e-13)
        np.testing.assert_allclose(load_motion_table(path, "6"), m, atol=1e-13)
        np.testing.assert_allclose(load_motion_table(path, "none"), values, atol=1e-13)

    names = ["trans_x", "trans_y", "trans_z", "rot_x", "rot_y", "rot_z"]
    frame = pd.DataFrame(m, columns=names)
    frame["white_matter"] = 100
    path = tmp_path / "confounds.tsv"
    frame.to_csv(path, sep="\t", index=False)
    model = load_motion_table(path)
    assert list(model.columns[:6]) == names
    np.testing.assert_allclose(model, expanded, atol=1e-13)
    # Pre-expanded fMRIPrep exports may interleave columns and mark the first
    # derivative as n/a. Unrelated confounds can contain empty cells.
    model.loc[0, model.columns.str.contains("derivative1")] = np.nan
    model["csf"] = np.nan
    model.iloc[:, ::-1].to_csv(path, sep="\t", index=False)
    np.testing.assert_allclose(load_motion_table(path, "24"), expanded, atol=1e-13)


@pytest.mark.parametrize("mode", ["midpoint", "slice-exact"])
def test_joint_motion_projection(resp, tmp_path, mode):
    kwargs = dict(timing_mode=mode, slice_timing_s=[0, 1, 0])
    design = build_design(resp, 2, 48, **kwargs)
    rng = np.random.default_rng(7)
    motion = expand_motion_24(rng.normal(size=(48, 6)))
    rejected = motion[:, 0] + design.confounds.iloc[:, 0].to_numpy()
    mix, metrics = tmp_path / "mix.tsv", tmp_path / "metrics.tsv"
    pd.DataFrame({"ICA_0": rejected}).to_csv(mix, sep="\t", index=False)
    pd.DataFrame({"Component": ["ICA_0"], "classification": ["rejected"]}).to_csv(metrics, sep="\t", index=False)
    joint = build_design(resp, 2, 48, motion=motion, **kwargs)
    projected = orthogonalise_against_tedana(design, mix, metrics, motion=motion)
    pd.testing.assert_frame_equal(projected.confounds,
                                  orthogonalise_against_tedana(joint, mix, metrics).confounds)
    if mode == "midpoint":
        models = [(design.confounds, projected.confounds)]
    else:
        assert projected.confounds.shape == (48, 24 + 2 * 6)
        models = [(design.slice_designs[i], projected.slice_designs[i]) for i in range(3)]
    r = rejected - rejected.mean()
    y = motion[:, 0] - motion[:, 0].mean()
    y = y - r * (r @ y) / (r @ r)  # Already orthogonal after ICA.
    for respiratory, result in models:
        matrix = np.column_stack((motion, respiratory))
        matrix -= matrix.mean(axis=0)
        expected = matrix - np.outer(r, r @ matrix) / (r @ r)
        np.testing.assert_allclose(result, expected, atol=1e-12)
        cleaned = y - result @ np.linalg.lstsq(result, y, rcond=None)[0]
        assert abs(r @ cleaned) < 1e-12


def test_basis_uses_unit_norm_columns():
    t = np.arange(96)
    x = np.sin(t)
    # The weak independent direction is lost on an unscaled matrix in disparate units.
    y = x + 1e-5 * np.cos(t)
    matrix = np.column_stack((x, y, np.ones_like(x)))
    q = _centred_basis(matrix)
    scaled = _centred_basis(matrix * [1e6, 1e-6, 1])
    assert q.shape == scaled.shape == (96, 2)
    np.testing.assert_allclose(scaled @ scaled.T, q @ q.T, atol=1e-10)


def test_midpoint_cli_discards_blank_initial_volume(resp, tmp_path):
    fields = ("time_s", "raw_pe_mm", "respiration_mm", "respiration_z", "phase_rad",
              "rv_amp", "rvt", "stillness_mask", "motion_spike_mask")
    table = pd.DataFrame({k: getattr(resp, k) for k in fields}).assign(peak=False, trough=False)
    # TR = 2 s. Retain 47 volumes with midpoints at 3, 5, ..., 95 s.
    covered = table.time_s.between(2, 95)
    tracker = tmp_path / "respiration.csv"
    table.loc[~covered, ["raw_pe_mm", "respiration_mm", "respiration_z", "phase_rad", "rv_amp", "rvt"]] = np.nan
    table.to_csv(tracker, index=False)
    args = ["denoise", tracker, "--tr", 2, "--n-volumes", 47, "--slow", "none"]
    output = tmp_path / "padded.tsv"
    cli(*args, "--discarded", 1, "--out-confounds", output)
    actual = pd.read_csv(output, sep="\t")
    assert actual.shape == (47, 4)
    assert np.isfinite(actual.to_numpy()).all()
    with pytest.raises(subprocess.CalledProcessError) as error:
        cli(*args, "--discarded", 0, "--out-confounds", output)
    assert "Tracker must cover" in error.value.stderr

    table.loc[covered].to_csv(tracker, index=False)
    reference = tmp_path / "trimmed.tsv"
    cli(*args, "--discarded", 1, "--out-confounds", reference)
    pd.testing.assert_frame_equal(actual, pd.read_csv(reference, sep="\t"))


def test_basis_drops_floating_point_constant_jitter_but_keeps_tiny_squared_motion():
    t = np.arange(96, dtype=float)
    signal = np.sin(0.2 * t)
    # Constant column with ~1e-16 IEEE-754 offset jitter must not become a phantom regressor.
    jittered_const = (signal + 0.3) - signal
    q = _centred_basis(np.column_stack((signal, jittered_const)))
    assert q.shape == (96, 1)

    # Genuine tiny squared rotational derivative (~1e-10 norm, high relative variance) must survive.
    tiny_rot_sq = (1e-5 * np.cos(0.3 * t)) ** 2
    q2 = _centred_basis(np.column_stack((signal, tiny_rot_sq)))
    assert q2.shape == (96, 2)


def test_orthogonalise_drops_tsv_quantised_rejected_ica_residual():
    rng = np.random.default_rng(7)
    rej = rng.normal(size=(96, 2))
    # Simulate a nuisance column lying in the rejected span up to ASCII TSV rounding (~1e-11).
    in_span = 0.7 * rej[:, 0] - 0.3 * rej[:, 1]
    quantised = np.round(in_span, 10)
    independent = rng.normal(size=96)
    res = orthogonalise_matrix(np.column_stack((quantised, independent)), rej)
    assert np.all(res[:, 0] == 0.0)
    q = _centred_basis(res)
    assert q.shape == (96, 1)


def test_build_design_handles_interior_dropout_from_belt_or_extract():
    fs = 10.0
    t = np.arange(0.0, 120.0, 1.0 / fs)
    x = np.sin(2 * np.pi * 0.25 * t)
    # 6-second interior loose-strap / missing-shot blackout.
    gap = (t >= 50.0) & (t <= 56.0)
    raw = np.where(gap, np.nan, x)
    rv = np.where(gap, np.nan, 0.5 + 0.1 * np.sin(2 * np.pi * 0.03 * t))
    rvt = np.where(gap, np.nan, 0.25 + 0.05 * np.cos(2 * np.pi * 0.03 * t))
    series = RespSeries(
        time_s=t,
        sampling_rate_hz=fs,
        raw_pe_mm=raw,
        respiration_mm=raw.copy(),
        respiration_z=raw.copy(),
        phase_rad=np.where(gap, np.nan, 0.0),
        stillness_mask=np.zeros_like(t, dtype=bool),
        motion_spike_mask=np.zeros_like(t, dtype=bool),
        peaks_idx=np.array([], dtype=int),
        troughs_idx=np.array([], dtype=int),
        rv_amp=rv,
        rvt=rvt,
    )
    design = build_design(series, tr_s=2.0, n_volumes=58, discarded=1, include_slow=("rv", "rvt"))
    assert design.confounds.shape == (58, 8)
    assert np.isfinite(design.confounds.to_numpy()).all()
    assert design.metadata["UnobservedFraction"] > 0.04
    # Midpoint volumes inside the 50..56 s gap must have zeroed fast RETROICOR harmonics.
    in_gap = (design.times_s >= 50.5) & (design.times_s <= 55.5)
    assert in_gap.any()
    assert np.all(design.confounds.loc[in_gap, ["resp_sin1", "resp_cos1", "resp_sin2", "resp_cos2"]].to_numpy() == 0.0)


@pytest.mark.parametrize("offset", [0., 0.75, 1.])
@pytest.mark.parametrize("inherited", [False, True])
def test_denoise_target_starttime_varying_rate(tmp_path, offset, inherited):
    # A variable rate/depth waveform exposes clock errors that a stationary
    # sinusoid would hide inside the joint sine/cosine span.
    from neuroresp.io import respiration_table

    fs, tr, n = 20., 2., 120
    t = np.arange(0, n * tr, 1 / fs)
    frequency = .24 + .11 * np.sin(2 * np.pi * t / 37)
    phase = 2 * np.pi * np.cumsum(frequency) / fs
    x = (1 + .4 * np.sin(2 * np.pi * t / 29)) * np.sin(phase)
    mask = np.zeros(len(t), dtype=bool)
    events = np.array([], dtype=int)
    series = RespSeries(t, fs, x, x, x / x.std(), phase, mask, mask,
                        events, events, np.ones_like(x), np.ones_like(x))
    tracker = tmp_path / "respiration.csv"
    respiration_table(series).to_csv(tracker, index=False)
    folder = tmp_path / "sub-01" / "func"
    folder.mkdir(parents=True)
    source = folder / "sub-01_task-rest_desc-preproc_bold.nii"
    sidecar = tmp_path / "task-rest_bold.json"
    (tmp_path / "dataset_description.json").write_text('{"Name": "test"}')
    sidecar.write_text(json.dumps({"RepetitionTime": tr, "SliceTimingCorrected": True,
                                  "StartTime": offset}))
    correct = build_design(series, tr, n, timing_mode="slice-exact",
                           slice_timing_s=[offset], include_slow=())
    y = 150 + 4 * correct.confounds.iloc[:, 0].to_numpy()
    image = nib.Nifti1Image(y[None, None, None, :].astype(np.float32), np.eye(4))
    image.header.set_zooms((1, 1, 1, tr))
    image.header.set_xyzt_units("mm", "sec")
    nib.save(image, source)
    actual, confounds = tmp_path / "clean.nii", tmp_path / "resp_confounds.tsv"
    sidecar_args = [] if inherited else ["--sidecar", sidecar]
    cli("denoise", tracker, *sidecar_args, "--nifti-in", source, "--nifti-out", actual,
        "--out-confounds", confounds, "--slow", "none")
    cleaned = nib.load(actual).get_fdata().ravel()
    assert cleaned.var() / y.var() < 1e-9
    metadata = json.loads(confounds.with_suffix(".json").read_text())
    assert metadata["VolumeOffsetSec"] == offset
    assert metadata["TimingSource"] == "sidecar_starttime"
    if offset == 0 and inherited:
        cli("denoise", tracker, "--nifti-in", source, "--out-confounds", confounds,
            "--slow", "none", "--volume-offset", .75)
        metadata = json.loads(confounds.with_suffix(".json").read_text())
        assert metadata["VolumeOffsetSec"] == .75
        assert metadata["TimingSource"] == "explicit"


def test_volume_offset_validation_and_precedence(resp):
    default = build_design(resp, 2, 40)
    assert default.metadata["VolumeOffsetSec"] == 1
    assert default.metadata["TimingSource"] == "midpoint_default"
    with pytest.warns(UserWarning, match="overrides"):
        explicit = build_design(resp, 2, 40, volume_offset_s=.75, sidecar_start_time_s=0)
    np.testing.assert_array_equal(explicit.times_s, np.arange(40) * 2 + .75)
    assert explicit.metadata["VolumeOffsetSec"] == .75
    assert explicit.metadata["TimingSource"] == "explicit"
    for bad in (np.nan, np.inf, -1, 2, "0.75"):
        with pytest.raises(ValueError, match="Volume offset"):
            build_design(resp, 2, 40, volume_offset_s=bad)
    with pytest.raises(ValueError, match="cover"):
        build_design(resp, 2, 49, volume_offset_s=0)
    with pytest.raises(ValueError, match="midpoint"):
        build_design(resp, 2, 40, timing_mode="slice-exact",
                     slice_timing_s=[0], volume_offset_s=0)


def test_slow_imputation_records_gap_and_rrf_influence(resp, tmp_path):
    gap = (resp.time_s >= 24) & (resp.time_s < 40)
    resp.respiration_mm = np.where(gap, np.nan, resp.respiration_mm)
    resp.rv_amp = np.where(gap, np.nan, resp.rv_amp)
    resp.rvt = np.where(gap, np.nan, resp.rvt)
    with pytest.warns(UserWarning, match="longer than 10 seconds"):
        model = build_design(resp, 2, 48, include_slow=("rv", "rvt"))
    path = tmp_path / "confounds.tsv"
    write_confounds_tsv(model, path)
    meta = json.loads(path.with_suffix(".json").read_text())
    assert meta["MaxImputedSlowGapSec"] == 16
    # Gap at 24–40 s affects midpoint volumes 25..79 s (40-s RRF).
    assert meta["ImputedSlowVolumeIndices"] == list(range(12, 40))
    assert meta["ImputedSlowFraction"] == pytest.approx(28 / 48)
    assert np.isfinite(model.confounds).all().all()
    fast_only = build_design(resp, 2, 48, include_slow=())
    assert fast_only.metadata["ImputedSlowFraction"] == 0
    assert fast_only.metadata["MaxImputedSlowGapSec"] == 0
    assert "SlowImputationWarning" not in fast_only.metadata



def test_resolve_target_sidecar_inherits_and_prefers_explicit(tmp_path):
    folder = tmp_path / "sub-01" / "func"
    folder.mkdir(parents=True)
    image = folder / "sub-01_task-rest_desc-preproc_bold.nii"
    image.touch()
    assert resolve_target_sidecar(nifti_path=image) == {}
    (tmp_path / "dataset_description.json").write_text("{}")
    (tmp_path / "task-rest_bold.json").write_text('{"RepetitionTime": 2, "StartTime": 0.5}')
    image.with_suffix(".json").write_text('{"StartTime": 0.75}')
    assert resolve_target_sidecar(nifti_path=image) == {"RepetitionTime": 2, "StartTime": .75}
    other = tmp_path / "explicit.json"
    other.write_text('{"StartTime": 0}')
    assert resolve_target_sidecar(other, image) == {"StartTime": 0}


def test_non_bold_target_only_uses_exact_adjacent_sidecar(tmp_path):
    folder = tmp_path / "analysis" / "feat"
    folder.mkdir(parents=True)
    image = folder / "filtered_func_data.nii.gz"
    image.touch()
    (tmp_path / "data.json").write_text('{"StartTime": 0, "RepetitionTime": 3}')
    assert resolve_target_sidecar(nifti_path=image) == {}
    adjacent = folder / "filtered_func_data.json"
    adjacent.write_text('{"StartTime": 0.75}')
    assert resolve_target_sidecar(nifti_path=image) == {"StartTime": .75}


def test_denoise_blocks_implicit_sidecar_overwrite_and_zero_dof_and_omitted_gaps(tmp_path):
    from neuroresp.io import respiration_table

    t = np.arange(0, 100, 0.25)
    w = np.sin(2 * np.pi * 0.21 * t)
    clear = np.zeros(len(t), dtype=bool)
    ev = np.array([], dtype=int)
    # Omitted timestamp rows must be rejected rather than bridged across a 20 s jump.
    keep = (t < 40) | (t >= 60)
    omitted = RespSeries(t[keep], 4.0, w[keep], w[keep], w[keep], w[keep],
                         clear[keep], clear[keep], ev, ev, np.abs(w[keep]), np.abs(w[keep]))
    with pytest.raises(ValueError, match="omitted timestamp gaps"):
        build_design(omitted, 1.0, 98, include_slow=())

    # Zero residual temporal DOF must be rejected before writing a denoised NIfTI.
    t20 = np.arange(0, 20, 0.25)
    w20 = np.sin(2 * np.pi * 0.21 * t20)
    c20 = np.zeros(len(t20), dtype=bool)
    resp20 = RespSeries(t20, 4.0, w20, w20, w20, w20, c20, c20, ev, ev, np.abs(w20), np.abs(w20))
    mot20 = expand_motion_24(np.random.default_rng(1).normal(size=(20, 6)))
    design20 = build_design(resp20, 1.0, 20, motion=mot20)
    src = tmp_path / "short.nii"
    out = tmp_path / "short_clean.nii"
    nib.save(nib.Nifti1Image(np.random.default_rng(2).normal(size=(2, 2, 2, 20)).astype(np.float32), np.eye(4)), src)
    with pytest.raises(ValueError, match="residual temporal degrees of freedom"):
        denoise_nifti(src, design20, out)
    assert not out.exists()

    # Auto-discovered target BOLD sidecar must not be overwritten by --out-confounds JSON.
    (tmp_path / "dataset_description.json").write_text('{"Name": "test", "BIDSVersion": "1.11.2"}')
    base = tmp_path / "sub-01_task-rest_bold"
    img_path = base.with_suffix(".nii.gz")
    sidecar = base.with_suffix(".json")
    img = nib.Nifti1Image(np.zeros((2, 2, 2, 40), np.float32), np.eye(4))
    img.header.set_zooms((1, 1, 1, 2))
    img.header.set_xyzt_units("mm", "sec")
    nib.save(img, img_path)
    sidecar.write_text('{"RepetitionTime": 2.0, "StartTime": 0.0}')
    orig = sidecar.read_bytes()
    csv = tmp_path / "respiration.csv"
    full_resp = RespSeries(t, 4.0, w, w, w, w, clear, clear, ev, ev, np.abs(w), np.abs(w))
    respiration_table(full_resp).to_csv(csv, index=False)
    with pytest.raises(subprocess.CalledProcessError) as exc:
        cli("denoise", csv, "--nifti-in", img_path, "--out-confounds", base.with_suffix(".tsv"))
    assert exc.value.returncode != 0
    assert sidecar.read_bytes() == orig
