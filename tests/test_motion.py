"""Physics, units, sampling clocks and censor decisions for Paper 1 methods."""

import json

import numpy as np
import pandas as pd
import pytest

from neuroresp.motion import (censor_mask, cli_run, decensor, displacement_to_ppb,
                              field_energy_share, framewise_displacement, load_motion,
                              respiratory_gains, separate_polarities,
                              track_breaths_from_motion)
from neuroresp.types import RespSeries


def test_hcp_fmriprep_and_afni_units(tmp_path):
    p = np.array([[0., 0, 0, 0, 0, 0], [1., 2, 3, 1, 2, 3], [-2., 6, -3, -4, -2, 1]])
    radians = p.copy()
    radians[:, 3:] = np.deg2rad(radians[:, 3:])
    hcp = tmp_path / "Movement_Regressors.txt"
    np.savetxt(hcp, np.column_stack((p, np.zeros_like(p))))
    table = pd.DataFrame(radians, columns="trans_x trans_y trans_z rot_x rot_y rot_z".split())
    table["framewise_displacement"] = [np.nan, 1., 2.]
    fmriprep = tmp_path / "sub-01_desc-confounds_timeseries.tsv"
    table[table.columns[::-1]].to_csv(fmriprep, sep="\t", index=False, na_rep="n/a")
    afni = tmp_path / "motion.1D"
    afni_order = p[:, [5, 3, 4, 2, 0, 1]]
    np.savetxt(afni, afni_order)
    afni_dfile = tmp_path / "dfile.1D"
    np.savetxt(afni_dfile, np.column_stack((np.arange(3), afni_order, np.zeros((3, 2)))))
    expected_fd = [0., 6 + 50 * np.deg2rad(6), 13 + 50 * np.deg2rad(11)]
    for path in (hcp, fmriprep, afni, afni_dfile):
        np.testing.assert_allclose(load_motion(path), p)
        np.testing.assert_allclose(framewise_displacement(load_motion(path)), expected_fd)
    np.testing.assert_allclose(framewise_displacement(radians, rotation_units="rad"), expected_fd)
    np.testing.assert_allclose(load_motion(fmriprep, "deg"), radians)
    # Isolate the factor of 180/pi from translation.
    rotation = radians.copy()
    rotation[:, :3] = 0
    ratio = framewise_displacement(rotation, rotation_units="rad")[1:] / framewise_displacement(rotation)[1:]
    np.testing.assert_allclose(ratio, 180 / np.pi, rtol=1e-14)


def test_matched_polarities_and_gains():
    tr = 0.72
    t = (np.arange(950) + 0.5) * tr
    ref = np.sqrt(2) * np.sin(2 * np.pi * .28 * t)
    field = np.array([.15, -.02, 0., .07, 0., 0.])
    rigid = np.array([.01, .04, .22, .03, -.02, 0.])
    positive, negative = [ref[:, None] * gain for gain in (rigid + field, rigid - field)]
    gains = [respiratory_gains(p, ref, tr) for p in (positive, negative)]
    odd, even = separate_polarities(*gains)
    np.testing.assert_allclose(odd, field, atol=.001)
    np.testing.assert_allclose(even, rigid, atol=.001)
    with pytest.raises(ValueError, match="paired"):
        separate_polarities(gains[0][:2], gains[1])


def test_quadrature_gains_and_field_energy_share(tmp_path):
    tr = 0.72
    t = (np.arange(950) + 0.5) * tr
    ref = np.sqrt(2) * np.sin(2 * np.pi * 0.28 * t)
    f_lag = np.sqrt(2) * np.sin(2 * np.pi * 0.28 * t + np.pi / 3)
    m_lag = np.sqrt(2) * np.sin(2 * np.pi * 0.28 * t - np.pi / 4)
    pos = np.zeros((len(t), 6))
    neg = np.zeros((len(t), 6))
    pos[:, 0] = 0.12 * f_lag
    neg[:, 0] = -0.12 * f_lag
    pos[:, 2] = 0.08 * m_lag
    neg[:, 2] = 0.08 * m_lag
    g_pos = respiratory_gains(pos, ref, tr, quadrature=True)
    g_neg = respiratory_gains(neg, ref, tr, quadrature=True)
    assert g_pos.shape == (2, 6)
    odd, even = separate_polarities(g_pos, g_neg)
    shares = field_energy_share(odd, even, axis=0)
    assert shares[0] > 0.999
    assert shares[2] < 0.001
    assert np.isnan(shares[1])
    ref_csv = tmp_path / "ref.csv"
    pd.DataFrame({"time_s": t, "respiration": ref}).to_csv(ref_csv, index=False)
    p_file, n_file = tmp_path / "pos.txt", tmp_path / "neg.txt"
    np.savetxt(p_file, pos)
    np.savetxt(n_file, neg)
    out = tmp_path / "sep_quad"
    assert cli_run(["separate", str(p_file), str(n_file), "--references", str(ref_csv), str(ref_csv),
                    "--tr", str(tr), "--quadrature", "--out", str(out)]) == 0
    summary = json.loads((out / "summary.json").read_text())
    assert summary["quadrature"] is True
    assert summary["field_energy_share"]["trans_x"] > 0.999
    assert summary["field_energy_share"]["trans_z"] < 0.001


@pytest.mark.parametrize("voxel, steps, spacing, larmor, displacement", [
    (2.0, 90, .00058, 123.25, .1044), (1.6, 130, .00032, 297.2, .06656)])
def test_hcp_field_conversion(voxel, steps, spacing, larmor, displacement):
    # Each displacement corresponds to exactly +1 or -1 Hz off-resonance.
    ppb = displacement_to_ppb(np.array([-displacement, 0., displacement]), voxel_mm=voxel,
                              pe_steps=steps, effective_echo_spacing=spacing, larmor_mhz=larmor)
    np.testing.assert_allclose(ppb, np.array([-1000., 0., 1000.]) / larmor)


def test_censor_padding():
    fd = [1., 0., 0., 0., 0.2, 1.]
    np.testing.assert_array_equal(censor_mask(fd), [1, 1, 1, 0, 1, 1])
    np.testing.assert_array_equal(censor_mask(fd, pad_before=0, pad_after=0), [1, 0, 0, 0, 0, 1])
    np.testing.assert_array_equal(censor_mask(fd, pad_before=8, pad_after=0), np.ones(6))


@pytest.fixture
def run_motion():
    tr = 0.72
    t = (np.arange(600) + 0.5) * tr
    ref = np.sin(2 * np.pi * .28 * t)
    p = np.zeros((len(t), 6))
    p[:, 1] = .42 * ref
    # A real displacement to a new head position yields one isolated raw FD spike.
    p[300:, 2] = 3.
    return p, tr, ref


@pytest.mark.parametrize("method", ["lowpass", "bandstop", "pe_bandstop", "no_pe", "pe", "field"])
def test_remove_respiratory_fd_preserve_isolated_motion_spike(run_motion, method):
    p, tr, ref = run_motion
    result = decensor(p, tr, method=method, pe_axis=1, field_axes=[1, 3], reference=ref)
    rows = result["frame"]
    baseline = (rows > 40) & (rows < 260)
    assert result["raw_censored"][baseline].mean() > .9
    assert not result["adjusted_censored"][baseline].any()
    assert result["adjusted_fd_mm"][baseline].mean() < .01
    assert result["adjusted_censored"][rows == 300].item()
    assert result["adjusted_fd_mm"][rows == 300].item() > .2
    np.testing.assert_allclose(result["raw_fd_mm"], framewise_displacement(p)[rows])


@pytest.mark.parametrize("method", ["pe", "field"])
def test_reference_csv_midpoint_clock(tmp_path, run_motion, method):
    p, tr, _ = run_motion
    ref_time = np.arange(-5., len(p) * tr, .02)
    wave = np.sin(2 * np.pi * .28 * ref_time) + 0.35 * np.sin(2 * np.pi * .41 * ref_time + .8)
    path = tmp_path / "respiration.csv"
    pd.DataFrame({"time_s": ref_time, "respiration_z": wave}).to_csv(path, index=False)
    reference = np.interp((np.arange(len(p)) + .5) * tr, ref_time, wave)
    p[:, 1] = .4 * reference
    kwargs = dict(method=method, pe_axis=1, field_axes=[1, 3])
    actual = decensor(p, tr, reference=path, **kwargs)
    expected = decensor(p, tr, reference=reference, **kwargs)
    np.testing.assert_allclose(actual["adjusted_fd_mm"], expected["adjusted_fd_mm"], atol=1e-10)


def test_pe_methods_retain_other_axes_and_field_can_remove_rotation(run_motion):
    p, tr, ref = run_motion
    p[:, 4] = np.rad2deg(.02 * ref)
    only_pe = decensor(p, tr, method="pe", pe_axis=1, reference=ref)
    field = decensor(p, tr, method="field", field_axes=[1, 4], reference=ref)
    assert field["adjusted_fd_mm"][40:120].mean() < .01
    assert only_pe["adjusted_fd_mm"][40:120].mean() > .4
    p[:, 3:] = np.deg2rad(p[:, 3:])
    rad = decensor(p, tr, method="field", field_axes=[1, 4], reference=ref, rotation_units="rad")
    np.testing.assert_allclose(rad["adjusted_fd_mm"], field["adjusted_fd_mm"], atol=1e-10)


def test_track_midpoint_clock_and_breaths(run_motion):
    p, tr, _ = run_motion
    resp, breaths, summary = track_breaths_from_motion(p, tr, pe_axis=1, pe_sign=-1)
    assert isinstance(resp, RespSeries) and resp.sampling_rate_hz == 25
    assert resp.time_s[0] == pytest.approx(.5 * tr)
    assert resp.time_s[-1] <= (len(p) - .5) * tr + 1e-12
    truth = -.42 * np.sin(2 * np.pi * .28 * resp.time_s)
    assert np.corrcoef(resp.respiration[250:-250], truth[250:-250])[0, 1] > .999
    assert (breaths.source == "motion").all() and (breaths.polarity_known == "false").all()
    assert summary["cycle_rate_median_bpm"] == pytest.approx(.28 * 60, rel=.02)
    assert summary["units"] == "mm"
    assert summary["n_breaths"] == len(breaths) and len(breaths) > 110


def test_motion_cli_outputs(tmp_path, run_motion):
    p, tr, _ = run_motion
    path = tmp_path / "motion.txt"
    np.savetxt(path, p)
    out = tmp_path / "out"
    def run(command, *options):
        target = out / command
        assert cli_run([command, *map(str, options), "--out", str(target)]) == 0
        return json.loads((target / "summary.json").read_text())

    tracked = run("track", path, "--tr", tr, "--pe-axis", 1)
    from neuroresp import __version__
    assert tracked["source"] == "motion" and tracked["units"] == "mm"
    assert tracked["neuroresp_version"] == __version__
    assert json.loads((out / "track/metadata.json").read_text())["units"] == "mm"
    assert len(pd.read_csv(out / "track/breaths.tsv", sep="\t")) == tracked["n_breaths"]
    decoded = run("decensor", path, "--tr", tr, "--method", "pe", "--pe-axis", 1,
                  "--reference", out / "track/respiration.csv", "--plot")
    assert decoded["recovered"] > 0 and decoded["neuroresp_version"] == __version__
    assert (out / "decensor/fd.png").read_bytes().startswith(b"\x89PNG")
    assert len(pd.read_csv(out / "decensor/fd.tsv", sep="\t")) == len(p) - 20
    gainfile = tmp_path / "gain.txt"
    np.savetxt(gainfile, np.array([1., -2.]))
    sep_summary = run("separate", gainfile, gainfile)
    assert sep_summary["pairs"] == 2 and sep_summary["neuroresp_version"] == __version__
    components = pd.read_csv(out / "separate/components.tsv", sep="\t")
    np.testing.assert_allclose(components.rigid, [1, -2])
    np.testing.assert_allclose(components.field, 0)
    ppb_summary = run("ppb", .1044, "--voxel-mm", 2, "--pe-steps", 90, "--effective-echo-spacing",
                      .00058, "--larmor-mhz", 123.25)
    assert ppb_summary["output_units"] == "ppb" and ppb_summary["neuroresp_version"] == __version__
    assert pd.read_csv(out / "ppb/field.tsv", sep="\t").field_ppb[0] == pytest.approx(1000/123.25)


def test_track_exports_same_interior_turning_points(tmp_path):
    # Mildly attenuated fast cycles have peaks between 1.5 and 2 seconds apart.
    tr = .25
    time = (np.arange(480) + .5) * tr
    motion = np.zeros((len(time), 6))
    motion[:, 0] = np.sin(2 * np.pi * .54 * time)
    path, out = tmp_path / "motion.txt", tmp_path / "tracked"
    np.savetxt(path, motion)
    cli_run(["track", str(path), "--tr", str(tr), "--pe-axis", "0", "--out", str(out)])
    tracker = pd.read_csv(out / "respiration.csv")
    breaths = pd.read_csv(out / "breaths.tsv", sep="\t")
    # Exclude incomplete cycles at the two recording boundaries.
    peaks = tracker.loc[tracker.peak & tracker.time_s.between(10, 110), "time_s"]
    mid = breaths.mid_turning_s
    assert len(peaks) >= 50
    np.testing.assert_allclose(mid[mid.between(10, 110)], peaks)
    troughs = tracker.loc[tracker.trough & tracker.time_s.between(10, 110), "time_s"]
    boundaries = np.union1d(breaths.start_s, breaths.end_s)
    np.testing.assert_allclose(boundaries[(boundaries >= 10) & (boundaries <= 110)], troughs)


def test_separate_unequal_excursions_native_gain(tmp_path):
    tr = .5
    time = (np.arange(600) + .5) * tr
    ref = np.sin(2 * np.pi * .25 * time)
    files, refs = [], []
    for run, scale, sign in [("positive", 1., 1.), ("negative", 2., -1.)]:
        p = np.zeros((len(time), 6))
        p[:, 1] = sign * scale * ref
        files.append(tmp_path / f"{run}.txt")
        np.savetxt(files[-1], p)
        refs.append(tmp_path / f"{run}.csv")
        pd.DataFrame({"time_s": time, "respiration": scale * ref,
                      "respiration_z": ref / ref.std()}).to_csv(refs[-1], index=False)
    for standardize in (False, True):
        out = tmp_path / str(standardize)
        args = ["separate", *map(str, files), "--references", *map(str, refs),
                "--tr", str(tr), "--out", str(out)]
        if standardize:
            args.append("--standardize-reference")
        cli_run(args)
        gain = pd.read_csv(out / "components.tsv", sep="\t").iloc[1]
        assert gain.rigid == pytest.approx(-.354 if standardize else 0, abs=.004)
        assert gain.field == pytest.approx(1.061 if standardize else 1, abs=.006)
        summary = json.loads((out / "summary.json").read_text())
        assert summary["standardize_reference"] == standardize
        assert "matching reference units and polarity" in summary["reference_note"]


@pytest.mark.parametrize("gap", ["absent_rows", "nonfinite_samples"])
def test_reference_gap_excluded_from_gain_and_fd(tmp_path, gap):
    tr = .5
    time = (np.arange(600) + .5) * tr
    ref = np.sin(2 * np.pi * .25 * time)
    motion = np.zeros((len(time), 6))
    motion[:, 0] = ref
    missing = (time > 100) & (time < 150)
    # A large unrelated motion during the missing reference cannot enter the fit.
    motion[missing, 0] = 250
    clock = np.arange(0, 300, .05)
    table = pd.DataFrame({"time_s": clock, "respiration": np.sin(2 * np.pi * .25 * clock)})
    supported = (clock <= 100) | (clock >= 150)
    if gap == "absent_rows":
        table = table.loc[supported]
    else:
        table.loc[~supported, "respiration"] = np.nan
    path = tmp_path / "respiration.csv"
    table.to_csv(path, index=False)
    gain = respiratory_gains(motion, path, tr, standardize_reference=False)
    np.testing.assert_allclose(gain, [1, 0, 0, 0, 0, 0], atol=1e-10)
    assert respiratory_gains(motion, path, tr)[0] == pytest.approx(1 / np.sqrt(2), abs=.005)
    for method in ("pe", "field"):
        result = decensor(motion, tr, method=method, reference=path, pe_axis=0, field_axes=[0])
        # Filtering and edge trimming restart at each contiguous reference span.
        expected = np.r_[10:190, 310:590]
        np.testing.assert_array_equal(result["frame"], expected)
        assert result["adjusted_fd_mm"].mean() < .01


def test_insufficient_contiguous_reference_support(tmp_path, run_motion):
    motion, tr, wave = run_motion
    time = (np.arange(len(motion)) + .5) * tr
    wave[::15] = np.nan
    path = tmp_path / "reference.csv"
    pd.DataFrame({"time_s": time, "respiration": wave}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="Insufficient contiguous reference coverage"):
        respiratory_gains(motion, path, tr)


def test_short_two_second_omitted_reference_gap_excluded_at_fast_tr(tmp_path):
    tr = 0.5
    n = 360
    t = (np.arange(n) + 0.5) * tr
    breath = np.sin(2 * np.pi * 0.25 * t)
    motion = np.zeros((n, 6))
    motion[:, 0] = 1.0 * breath
    keep = ~((t >= 89.0) & (t <= 91.0))
    ref_path = tmp_path / "respiration.csv"
    pd.DataFrame({"time_s": t[keep], "respiration": breath[keep]}).to_csv(ref_path, index=False)
    gains = respiratory_gains(motion, ref_path, tr, standardize_reference=False)
    assert np.isclose(gains[0], 1.0, atol=0.02)


@pytest.mark.parametrize("first_index", [0, 1])
def test_afni_indexed_motion_dfile_extension_parity(tmp_path, first_index):
    stationary = np.zeros((2, 9))
    stationary[:, 0] = np.arange(2) + first_index
    for suffix in (".1D", ".txt"):
        path = tmp_path / ("motion" + suffix)
        np.savetxt(path, stationary)
        np.testing.assert_array_equal(load_motion(path), np.zeros((2, 6)))
        np.testing.assert_array_equal(framewise_displacement(load_motion(path)), [0, 0])
        np.testing.assert_array_equal(load_motion(path, fmt="afni_1d"), load_motion(path))
    # Nonstationary axes must be re-ordered identically as well.
    moving = stationary.copy()
    moving[1, 1:7] = [6, 4, 5, 3, 1, 2]
    expected = np.array([[0] * 6, [1, 2, 3, 4, 5, 6]])
    for suffix in (".1D", ".txt"):
        path = tmp_path / ("motion" + suffix)
        np.savetxt(path, moving)
        np.testing.assert_array_equal(load_motion(path), expected)


@pytest.mark.parametrize("columns", [5, 7, 8, 9, 10, 12])
def test_auto_rejects_ambiguous_numeric_formats(tmp_path, columns):
    path = tmp_path / "unknown.txt"
    np.savetxt(path, np.zeros((3, columns)))
    with pytest.raises(ValueError, match="Ambiguous or unsupported"):
        load_motion(path)


def test_explicit_format_and_metadata(tmp_path, run_motion):
    p, tr, _ = run_motion
    path = tmp_path / "motion.1D"
    np.savetxt(path, p)
    np.testing.assert_array_equal(load_motion(path, fmt="plain_6"), p)
    target = tmp_path / "out"
    cli_run(["decensor", str(path), "--tr", str(tr), "--format", "plain_6",
             "--no-plot", "--out", str(target)])
    meta = json.loads((target / "metadata.json").read_text())
    assert meta["format"] == "plain_6"
    assert meta["input_columns"] == ["trans_x", "trans_y", "trans_z", "rot_x", "rot_y", "rot_z"]
    assert meta["input_rotation_units"] == meta["output_rotation_units"] == "deg"
    assert meta["input_translation_units"] == meta["output_translation_units"] == "mm"
    fsl = tmp_path / "unknown.par"
    np.savetxt(fsl, p)
    with pytest.raises(ValueError, match="FSL"):
        load_motion(fsl)
    renamed_hcp = tmp_path / "hcp.txt"
    np.savetxt(renamed_hcp, np.column_stack((p, np.zeros_like(p))))
    np.testing.assert_array_equal(load_motion(renamed_hcp, fmt="hcp"), p)


def test_spm_motion_radians_auto_and_explicit(tmp_path):
    p = np.zeros((2, 6))
    p[1] = [1, 2, 3, .01, -.02, .03]
    expected = p.copy()
    expected[:, 3:] = np.rad2deg(expected[:, 3:])
    for filename, fmt in (("rp_rest.txt", "auto"), ("renamed.txt", "spm")):
        path = tmp_path / filename
        np.savetxt(path, p)
        motion = load_motion(path, fmt=fmt)
        np.testing.assert_allclose(motion, expected)
        np.testing.assert_allclose(framewise_displacement(motion), [0, 9])
    out = tmp_path / "out"
    cli_run(["decensor", str(path), "--format", "spm", "--tr", "2",
             "--method", "no_pe", "--pe-axis", "0", "--no-plot", "--out", str(out)])
    meta = json.loads((out / "metadata.json").read_text())
    assert meta["format"] == "spm"
    assert meta["input_rotation_units"] == "rad"
    assert meta["output_rotation_units"] == "deg"


def test_motion_cli_blocks_input_overwrite(tmp_path):
    raw = tmp_path / "fd.tsv"
    np.savetxt(raw, np.zeros((20, 6)))
    before = raw.read_bytes()
    with pytest.raises(ValueError, match="overwrite an input file"):
        cli_run(["decensor", str(raw), "--tr", "1.0", "--no-plot", "--out", str(tmp_path)])
    assert raw.read_bytes() == before


@pytest.mark.parametrize("method", ["lowpass", "bandstop", "pe_bandstop", "no_pe"])
def test_decensor_edge_trimming_on_non_reference_methods(tmp_path, run_motion, method):
    p, tr, _ = run_motion
    default = decensor(p, tr, method=method, pe_axis=1)
    np.testing.assert_array_equal(default["frame"], np.arange(len(p)))
    trimmed = decensor(p, tr, method=method, pe_axis=1, edge=12)
    np.testing.assert_array_equal(trimmed["frame"], np.arange(12, len(p) - 12))
    np.testing.assert_allclose(trimmed["adjusted_fd_mm"], default["adjusted_fd_mm"][12:-12])
    with pytest.raises(ValueError, match="edge must be"):
        decensor(p, tr, method=method, pe_axis=1, edge=-1)
    with pytest.raises(ValueError, match="edge must be"):
        decensor(p[:20], tr, method=method, pe_axis=1, edge=10)


def test_decensor_separate_raw_threshold_for_lowpass(tmp_path, run_motion):
    p, tr, _ = run_motion
    # Low-pass filtering compresses FD strongly; allow rescaled adjusted threshold with 0.20 mm raw reference.
    res = decensor(p, tr, method="lowpass", threshold_mm=0.025, raw_threshold_mm=0.20)
    same_raw = decensor(p, tr, method="lowpass", threshold_mm=0.20)
    np.testing.assert_array_equal(res["raw_censored"], same_raw["raw_censored"])
    assert res["adjusted_censored"][300]
    path = tmp_path / "motion.txt"
    np.savetxt(path, p)
    out = tmp_path / "lp_out"
    assert cli_run([
        "decensor", str(path), "--tr", str(tr), "--method", "lowpass",
        "--threshold-mm", "0.025", "--raw-threshold-mm", "0.20", "--edge", "10",
        "--out", str(out),
    ]) == 0
    summary = json.loads((out / "summary.json").read_text())
    assert summary["threshold_mm"] == pytest.approx(0.025)
    assert summary["raw_threshold_mm"] == pytest.approx(0.20)
    assert summary["edge"] == 10
    assert summary["n_evaluated"] == len(p) - 20
    assert (out / "qc.png").read_bytes().startswith(b"\x89PNG")
