"""End-to-end native phase experiments with known fields, offsets and slice clocks."""

import json

import nibabel as nib
import numpy as np
import pytest

from neuroresp.cli import main
from neuroresp.phase import _band, extract_phase


def image(
    tmp_path,
    *,
    echo=1,
    te=0.025,
    encoding="rad",
    axis=2,
    sms=2,
    n=100,
    phase_offset=False,
    timing_error=0.0,
    tr=2.0,
    oscillation=0.235,
):
    rng = np.random.default_rng(echo)
    groups = 8
    k = groups * sms
    clock = np.tile(np.r_[2, 5, 0, 6, 4, 7, 1, 3] * tr / groups, sms)
    times = clock[:, None] + tr * np.arange(n)
    wave = np.sin(2 * np.pi * oscillation * times)
    x, y = np.meshgrid((np.arange(11) - 5) * 2, (np.arange(9) - 4) * 2, indexing="ij")
    field = (1.7 + 0.03 * x - 0.025 * y)[:, :, None, None] * wave
    offset = 0.21 * np.cos(2 * np.pi * 0.145 * times) if phase_offset else 0.0
    static = rng.uniform(-np.pi, np.pi, (11, 9, k, 1))
    a = np.exp(1j * (static + field * te * 2 * np.pi + offset))
    values = np.angle(a).astype("f4")
    name = f"sub-test_task-rest_echo-{echo}_part-phase_bold"
    if encoding == "siemens":
        values = np.rint((values + np.pi) * 2048 / np.pi).astype("u2") % 4096
    if encoding == "complex":
        values = (a * 250).astype("c8")
        name = name.replace("_part-phase", "")
    values = np.moveaxis(values, 2, axis)
    img = nib.Nifti1Image(values, np.diag([2.0, 2.0, 2.0, 1.0]))
    if encoding == "siemens":
        img.header.set_slope_inter(2.0, -4096.0)
    p = tmp_path / (name + ".nii.gz")
    nib.save(img, p)
    meta = {
        "EchoTime": te,
        "RepetitionTime": tr,
        "Manufacturer": "Siemens",
        "Units": "rad",
        "MultibandAccelerationFactor": sms,
        "SliceEncodingDirection": "ijk"[axis] + "-",
        "SliceTiming": (clock[::-1] + timing_error).tolist(),
    }
    (tmp_path / (name + ".json")).write_text(json.dumps(meta))
    return p, wave.T, meta


@pytest.mark.parametrize("encoding,axis,sms", [("rad", 0, 1), ("siemens", 1, 2), ("complex", 2, 3)])
def test_native_clock_and_recovery(tmp_path, encoding, axis, sms):
    p, wave, _ = image(tmp_path, encoding=encoding, axis=axis, sms=sms, oscillation=0.315)
    result = extract_phase(p)
    # The 0.315 Hz field is above the 0.25 Hz volume Nyquist.
    np.testing.assert_allclose(result.time_s, np.arange(800) * 0.25 + 0.0125)
    expected = (wave - np.median(wave, axis=0))[..., None] * [1.7, 0.03, -0.025]
    np.testing.assert_allclose(result.coefficients_hz, expected, atol=0.002)
    truth = np.sin(2 * np.pi * 0.315 * (result.time_s - 0.0125))
    assert np.corrcoef(truth[80:-80], result.respiratory_band_hz[80:-80])[0, 1] > 0.999
    assert np.isnan(result.intercept_rad).all()


def test_separate_echo_slope_from_time_varying_offset(tmp_path):
    files = [
        image(tmp_path, echo=i, te=t, phase_offset=True) for i, t in enumerate([0.014, 0.03413, 0.05426], 1)
    ]
    p, wave, meta = files[0]
    ref = nib.load(p)
    mag = p.with_name(p.name.replace("part-phase", "part-mag"))
    volume = np.full(ref.shape, 100.0, dtype="f4")
    volume[0] = 0
    nib.save(nib.Nifti1Image(volume, ref.affine), mag)
    result = extract_phase([f[0] for f in reversed(files)], magnitude=mag)
    assert np.all(result.voxels == 90)
    assert result.metadata["echo_times_s"] == [0.014, 0.03413, 0.05426]
    assert result.time_s[0] == pytest.approx(0.03413)
    # Spatial origin moves +1 mm after excluding the first row.
    np.testing.assert_allclose(
        np.diff(result.coefficients_hz[:, :, 0], axis=0), 1.73 * np.diff(wave, axis=0), atol=1e-5
    )
    t = np.arange(100)[:, None] * 2 + np.asarray(meta["SliceTiming"])[::-1]
    np.testing.assert_allclose(
        np.diff(result.intercept_rad, axis=0),
        np.diff(0.21 * np.cos(2 * np.pi * 0.145 * t), axis=0),
        atol=1e-5,
    )


def test_temporal_crossing_and_explicit_clock(tmp_path):
    p, _, meta = image(tmp_path, encoding="complex", n=32)
    img = nib.load(p)
    # 0.61 rad per TR crosses multiple temporal branch cuts.
    data = np.broadcast_to(np.exp(0.61j * np.arange(32)), img.shape).astype("c8")
    nib.save(nib.Nifti1Image(data, img.affine), p)
    p.with_name(p.name.replace(".nii.gz", ".json")).write_text("{}")
    clock = tmp_path / "clock.json"
    clock.write_text(json.dumps(meta))
    r = extract_phase(p, sidecars=clock, time_offset_s=0.0215)
    np.testing.assert_allclose(np.diff(r.phase_rad, axis=0), 0.61, atol=1e-5)
    assert r.time_s[0] == pytest.approx(0.0215)


def test_strict_timing_and_echo_compatibility(tmp_path):
    p, _, m = image(tmp_path)
    q, _, _ = image(tmp_path, echo=2, te=0.04, timing_error=0.0025)
    with pytest.raises(ValueError, match="SliceTiming"):
        extract_phase([p, q])
    assert extract_phase([p, q], timing_tolerance_s=0.0025).metadata[
        "max_echo_clock_discrepancy_s"
    ] == pytest.approx(0.0025)
    with pytest.raises(ValueError, match="Duplicate EchoTime"):
        extract_phase([p, p])
    with pytest.raises(ValueError, match="one BIDS run"):
        extract_phase([p, p.with_name("sub-other_task-rest_part-phase_bold.nii.gz")])
    m["SliceTiming"][0] = 0.7
    p.with_name(p.name.replace(".nii.gz", ".json")).write_text(json.dumps(m))
    with pytest.raises(ValueError, match="simultaneous slice groups"):
        extract_phase([p, q], timing_tolerance_s=1)
    m.pop("SliceTiming")
    p.with_name(p.name.replace(".nii.gz", ".json")).write_text(json.dumps(m))
    with pytest.raises(ValueError, match="SliceTiming"):
        extract_phase(p)


def test_untrusted_scale_and_grid(tmp_path):
    p, _, _ = image(tmp_path, encoding="siemens")
    im = nib.load(p)
    raw = im.dataobj.get_unscaled()
    nib.save(nib.Nifti1Image(raw, im.affine), p)
    with pytest.raises(ValueError, match="Ambiguous phase scale"):
        extract_phase(p)
    with pytest.raises(ValueError, match="outside rad"):
        extract_phase(p, scale="rad")
    assert extract_phase(p, scale="unsigned12").metadata["scale"] == ["unsigned12"]
    mask = tmp_path / "mask.nii"
    nib.save(nib.Nifti1Image(np.ones(im.shape[:3], dtype="u1"), np.eye(4)), mask)
    with pytest.raises(ValueError, match="Mask differs"):
        extract_phase(p, scale="unsigned12", mask=mask)


def test_cli_and_missing_group(tmp_path):
    p, _, _ = image(tmp_path, sms=1)
    im = nib.load(p)
    mask = np.ones(im.shape[:3], dtype="u1")
    mask[:, :, 2] = 0
    roi = tmp_path / "mask.nii.gz"
    nib.save(nib.Nifti1Image(mask, im.affine), roi)
    out = tmp_path / "result"
    args = ["phase", str(p), "--mask", str(roi), "--out", str(out)]
    assert main(args) == 0
    table = np.loadtxt(out / "phase.tsv", skiprows=1)
    assert np.isnan(table[::8, 1:]).all()
    assert np.isfinite(table[1::8, 1:]).all()
    assert json.loads((out / "phase.json").read_text())["missing_shots"] == 100
    assert np.load(out / "phase_slices.npz")["phase_rad"].shape == (100, 8, 1)
    with pytest.raises(SystemExit):
        main(args)


def test_phase_only_air_and_transient_dropout(tmp_path):
    p, wave, _ = image(tmp_path, sms=1)
    im = nib.load(p)
    values = im.get_fdata(dtype=np.float32)
    # Air has independent random phases. A single incoherent middle frame
    # must be marked missing without altering all subsequent unwrap branches.
    rng = np.random.default_rng(1234)
    values[:2] = rng.uniform(-np.pi, np.pi, size=values[:2].shape)
    values[:, :, 2, 55] = rng.uniform(-np.pi, np.pi, size=values.shape[:2])
    nib.save(nib.Nifti1Image(values, im.affine), p)
    out = extract_phase(p)
    assert np.isnan(out.coefficients_hz[55, 2]).all()
    assert np.isfinite(out.coefficients_hz[56:, 2]).all()
    assert out.metadata["missing_shots"] == 1
    assert np.corrcoef(out.coefficients_hz[56:, 2, 0], wave[56:, 2])[0, 1] > 0.99


def test_no_shot_band_from_undersampled_series(tmp_path):
    p, _, meta = image(tmp_path, n=80, sms=1)
    meta["SliceTiming"] = [0.0] * 8
    meta["MultibandAccelerationFactor"] = 8
    p.with_name(p.name.replace(".nii.gz", ".json")).write_text(json.dumps(meta))
    result = extract_phase(p)
    assert not result.metadata["band_available"]
    assert np.isnan(result.respiratory_band_hz).all()
    assert np.isfinite(result.field_hz).all()


def test_band_keeps_long_stretches_separate_across_dropouts():
    t = np.arange(1000) / 10
    x = np.sin(2 * np.pi * 0.2 * t)
    x[400:430] = np.nan
    x[840:860] = np.nan
    x[430:840] += 100
    y = _band(t, x, 10)
    assert np.isnan(y[400:430]).all() and np.isnan(y[840:]).all()
    for part in [slice(0, 400), slice(430, 840)]:
        assert np.isfinite(y[part]).all()
        np.testing.assert_allclose(y[part], _band(t[part], x[part], 10))
