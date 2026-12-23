import json
import subprocess
import sys
from dataclasses import replace

import h5py
import numpy as np
import pandas as pd
import pytest
from scipy.stats import gamma

from neuroresp import __version__, denoise_fnirs, load_snirf, respiration_from_fnirs
from neuroresp.cli import main
from neuroresp.io import load_resp_csv


def optical_run(fs=12.6, cardiac=True):
    t = np.arange(0, 160, 1 / fs)
    phase = 2 * np.pi * 0.25 * t
    resp = np.sin(phase)
    # Instantaneous HR rises with inspiration; pulse amplitude moves opposite to RSA.
    heart_phase = 2 * np.pi * 1.25 * t - 0.12 / 0.25 * np.cos(phase)
    beat = (1 - 0.30 * resp) * np.cos(heart_phase) if cardiac else 0.0
    mayer = np.sqrt(7) * np.sin(2 * np.pi * 0.10 * t)
    od = np.column_stack(
        [
            gain * (mayer + resp + c * beat)
            for gain, c in ((0.002, 1.0), (0.003, 1.6), (0.004, 0.9), (0.005, 1.4))
        ]
    )
    return np.exp(-od)


WL = np.array([760.0, 850.0, 760.0, 850.0])
DIST = np.array([8.0, 8.0, 35.0, 35.0])


@pytest.fixture
def snirf(tmp_path):
    path = tmp_path / "sub-01_task-motor_nirs.snirf"
    x = optical_run()
    with h5py.File(path, "w") as f:
        f["formatVersion"] = "1.1"
        n = f.create_group("nirs")
        n["metaDataTags/TimeUnit"] = "ms"
        n["metaDataTags/LengthUnit"] = "cm"
        n["probe/sourcePos3D"] = [[0.0, 0.0, 0.0]]
        n["probe/detectorPos3D"] = [[0.8, 0, 0], [0, 3.5, 0]]
        n["probe/wavelengths"] = [760.0, 850.0]
        d = n.create_group("data1")
        d["time"] = [1600.0, 1000 / 12.6]
        order = [3, 1, 0, 2]
        d["dataTimeSeries"] = x[:, order]
        for i, col in enumerate(order, 1):
            m = d.create_group(f"measurementList{i}")
            m["sourceIndex"] = 1
            m["detectorIndex"] = col // 2 + 1
            m["wavelengthIndex"] = col % 2 + 1
            m["dataType"] = 1
    return path


def test_snirf_measurement_order_units_and_mbll(snirf):
    data = load_snirf(snirf)
    np.testing.assert_allclose(data["intensity"], optical_run())
    np.testing.assert_allclose(data["channels"].distance_mm, DIST)
    assert data["pairs"].is_short.tolist() == [True, False]
    assert data["time_s"][-1] == pytest.approx(1.6 + (len(optical_run()) - 1) / 12.6)
    assert data["fs_hz"] == pytest.approx(12.6)
    ext = np.array([[586.0, 1548.52], [1058.0, 691.32]]) * (np.log(10) / 1000.0)
    hb = np.stack([data["hbo"], data["hbr"]], axis=-1)
    reconstructed = (hb @ ext.T) * (6 * DIST[::2] / 10000)[None, :, None]
    np.testing.assert_allclose(reconstructed.reshape(-1, 4), data["optical_density"], atol=1e-14)
    np.testing.assert_allclose(hb.sum(axis=2), data["hbt"])
    np.testing.assert_allclose(load_snirf(snirf, dpf=3)["hbo"], 2 * data["hbo"])


@pytest.mark.parametrize("fs", [12.6, 4.8])
def test_mayer_resistance_and_signed_onsets(fs):
    x = optical_run(fs)
    x[10, 0] = 0  # excludes the whole damaged optode pair
    r, breaths, qc = respiration_from_fnirs(x, fs, wavelengths_nm=WL, distances_mm=DIST)
    assert qc["n_good_channels"] == 1 and qc["cardiac_sci_median"] > 0.90
    assert qc["head_ppg_used"] and qc["polarity_known"] == "approximate"
    assert qc["polarity_confidence"] >= 0.2
    assert qc["low_sampling_rate_warning"] == (fs < 5)
    assert abs(qc["f_resp_hz"] - 0.25) < 0.01
    assert qc["units"] == "a.u." and qc["neuroresp_version"] == __version__
    interior = breaths.query("start_s > 8 and end_s < 152")
    onsets = np.arange(11.0, 151.0, 4.0)
    timing_errors = abs(onsets[:, None] - interior.start_s.to_numpy()).min(axis=1)
    assert len(interior) == pytest.approx(len(onsets), abs=2)
    assert np.quantile(timing_errors, 0.9) <= 0.5
    assert np.corrcoef(r.respiration, np.sin(2 * np.pi * 0.25 * r.time_s))[0, 1] > 0.9


def test_direct_only_and_disabled_orientation():
    x = optical_run(cardiac=False)
    r, _, qc = respiration_from_fnirs(x, 12.6, wavelengths_nm=WL)
    assert not qc["head_ppg_used"]
    assert qc["polarity_known"] == "approximate"
    assert qc["polarity_source"] == "optical_od"
    assert qc["polarity_confidence"] > 0.95
    # optical_run injects +sin into OD; physical -OD convention puts -sin positive.
    assert np.corrcoef(r.respiration, -np.sin(2 * np.pi * 0.25 * r.time_s))[0, 1] > 0.9
    _, _, qc_off = respiration_from_fnirs(x, 12.6, wavelengths_nm=WL, orient_polarity=False)
    assert qc_off["polarity_known"] == "false" and qc_off["polarity_confidence"] == 0
    assert qc_off["polarity_source"] == "none"
    _, _, qc = respiration_from_fnirs(optical_run(), 12.6, orient_polarity=False)
    assert qc["head_ppg_used"] and qc["polarity_known"] == "false"
    assert qc["polarity_source"] == "none"
    with pytest.raises(ValueError, match="CV"):
        respiration_from_fnirs(-x, 12.6)


def test_ssr_lag_injection_and_task_preservation():
    resp, _, _ = respiration_from_fnirs(optical_run(), 12.6)
    fs = resp.sampling_rate_hz
    t = resp.time_s
    phase = 2 * np.pi * 0.25 * t
    resp = replace(resp, phase_rad=phase)
    short_phase, long_phase = np.cos(phase), np.sin(phase)
    drift = 6 * np.sin(2 * np.pi * 0.0375 * t)
    short = (drift + 2 * short_phase)[:, None]
    # Block-design motor activity convolved with a double-gamma HRF.
    u = np.arange(0, 32, 1 / fs)
    kernel = gamma.pdf(u, 6) - gamma.pdf(u, 16) / 6
    task = np.convolve(((t % 40 < 10) & (t >= 40)).astype(float), kernel)[: len(t)] / fs
    oxy = (4 + drift + short_phase + 0.8 * task)[:, None]
    deoxy = (2 + drift + 0.6 * long_phase - 0.4 * task)[:, None]

    def fit(order):
        return denoise_fnirs(oxy, deoxy, resp, fs, short_hbo=short, short_hbr=0.4 * short, n_harmonics=order)

    ssr, full = fit(0), fit(2)
    harmonics = np.column_stack([short_phase, long_phase])

    def amplitude(x):
        return np.linalg.norm(np.linalg.lstsq(harmonics, x, rcond=None)[0])

    assert amplitude(ssr["hbr_clean"]) > 2 * amplitude(deoxy)
    for name, beta in (("hbo_clean", 0.8), ("hbr_clean", -0.4)):
        y = full[name][:, 0]
        assert amplitude(y) < 1e-8
        assert np.cov(y, task, ddof=0)[0, 1] / task.var() == pytest.approx(beta, abs=0.04)
    z = full["confounds"]
    np.testing.assert_allclose(z.short_pc1 @ z.filter(like="resp_"), 0.0, atol=1e-12)
    assert full["summary"]["n_short_pcs"] == 1
    assert full["summary"]["hbr_variance_fraction_removed"] > 0.9
    slow = denoise_fnirs(oxy, deoxy, resp, fs, include_slow_rv=True, edge_s=2.0)
    assert len(slow["hbo_clean"]) == len(t) - 16
    assert "resp_rv_rrf" in slow["confounds"]


@pytest.mark.parametrize("plot", [True, False])
def test_cli_roundtrip_and_overwrite(snirf, tmp_path, plot):
    out, clean = tmp_path / "extract", tmp_path / "clean"
    args = ["fnirs", "extract", str(snirf), "--out", str(out)]
    if not plot:
        args.append("--no-plot")
    assert main(args) == 0
    r = load_resp_csv(out / "respiration.csv")
    assert r.time_s[0] == pytest.approx(1.6)
    assert r.qc["head_ppg_used"]
    assert (out / "qc.png").exists() == plot
    assert len(pd.read_csv(out / "breaths.tsv", sep="\t")) > 30
    stem = "sub-01_task-motor_desc-fnirs_physio"
    side = json.loads((out / (stem + ".json")).read_text())
    phys = pd.read_csv(out / (stem + ".tsv.gz"), header=None, names=side["Columns"], sep="\t")
    np.testing.assert_allclose(r.respiration, phys.respiratory)
    assert side["SamplingFrequency"] == 4 and side["StartTime"] == pytest.approx(1.6)
    before = (out / "summary.json").read_bytes()
    with pytest.raises(SystemExit):
        main(args)
    run = [
        "fnirs",
        "denoise",
        str(snirf),
        "--resp",
        str(out if plot else out / "respiration.csv"),
        "--include-slow-rv",
        "--out",
    ]
    with pytest.raises(SystemExit):
        main(run + [str(out)])
    assert (out / "summary.json").read_bytes() == before
    assert main(run + [str(clean)]) == 0
    assert json.loads((clean / "summary.json").read_text())["neuroresp_version"] == __version__
    for name in ("hbo_clean.tsv.gz", "hbr_clean.tsv.gz", "confounds.tsv"):
        assert len(pd.read_csv(clean / name, sep="\t")) == len(optical_run())
    with pytest.raises(SystemExit):
        main(run + [str(clean)])


def test_optional_import():
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; sys.modules['h5py']=None; from neuroresp import load_snirf, "
                "respiration_from_fnirs, denoise_fnirs"
            ),
        ],
        check=True,
    )


def test_vectorised_measurements_and_irregular_clock(snirf):
    with h5py.File(snirf, "r+") as file:
        d = file["nirs/data1"]
        for key in ("sourceIndex", "detectorIndex", "wavelengthIndex", "dataType"):
            d["measurementLists/" + key] = [d[f"measurementList{i}/{key}"][()] for i in range(1, 5)]
        for i in range(1, 5):
            del d[f"measurementList{i}"]
        del d["time"]
        d["time"] = np.arange(len(optical_run())) * 1000 / 12.6
    np.testing.assert_allclose(load_snirf(snirf)["intensity"], optical_run())
    with h5py.File(snirf, "r+") as file:
        file["nirs/data1/time"][51] += 12
    with pytest.raises(ValueError, match="regular"):
        load_snirf(snirf)


def test_sci_rejects_opposed_wavelengths_and_cv_rejects_spikes():
    x = optical_run()
    x[:, 0] = 1 / x[:, 0]
    x[500, 2] = 100
    with pytest.raises(ValueError, match="SCI"):
        respiration_from_fnirs(x, 12.6, wavelengths_nm=WL)


def test_unmodulated_pulse_uses_direct_breathing():
    t = np.arange(0, 160, 1 / 12.6)
    od = 0.003 * np.sin(2 * np.pi * 0.26 * t) + 0.01 * np.cos(2 * np.pi * 1.25 * t)
    _, _, summary = respiration_from_fnirs(np.exp(-od[:, None] * [0.8, 1.0]), 12.6, wavelengths_nm=[760, 850])
    assert summary["n_good_channels"] == 1
    assert not summary["head_ppg_used"]
    assert summary["f_resp_hz"] == pytest.approx(0.26, abs=0.015)


def test_td_moments_snirf_and_aux_ppg_denoise_roundtrip(tmp_path):
    """Kernel Flow2 TD-moments SNIRF (dataType 301, swapped dataTypeIndex) + 9.52 Hz aux PPG."""
    path = tmp_path / "sub-02_ses-1_task-restinscape_nirs.snirf"
    fs_nirs = 1 / 0.21  # ~4.7619 Hz
    x_sum = 8e6 * optical_run(fs=fs_nirs, cardiac=False)
    # Add an unmodulated sharp pulse at 1.31 Hz whose 4th harmonic beats with 4.76 Hz near 0.48 Hz.
    t_nirs = np.arange(len(x_sum)) / fs_nirs
    ph_c = 1.31 * t_nirs % 1
    sharp_beat = np.exp(-(((ph_c - 0.15) / 0.09) ** 2)) + 0.35 * np.exp(-(((ph_c - 0.45) / 0.05) ** 2))
    x_sum *= np.exp(-0.004 * sharp_beat[:, None])

    fs_aux = 2 * fs_nirs  # ~9.5238 Hz
    t_aux = -0.105 + np.arange(round(160.5 * fs_aux)) / fs_aux
    resp_aux = np.sin(2 * np.pi * 0.25 * t_aux)
    hr_aux = 1.08 + 0.08 * resp_aux
    ph_aux = np.cumsum(hr_aux) / fs_aux % 1
    shape_aux = np.exp(-(((ph_aux - 0.17) / 0.09) ** 2)) + 0.53 * np.exp(-(((ph_aux - 0.47) / 0.06) ** 2))
    aux_counts = 50000.0 * ((1 - 0.18 * resp_aux) * shape_aux - 0.5)

    with h5py.File(path, "w") as f:
        f["formatVersion"] = "1.1"
        n = f.create_group("nirs")
        n["metaDataTags/TimeUnit"] = "s"
        n["metaDataTags/LengthUnit"] = "mm"
        n["probe/sourcePos3D"] = [[0.0, 0.0, 0.0]]
        n["probe/detectorPos3D"] = [[10.0, 0.0, 0.0], [0.0, 32.0, 0.0]]
        n["probe/wavelengths"] = [690.0, 905.0]
        d = n.create_group("data1")
        d["time"] = t_nirs
        cols = []
        idx = 1
        # Kernel Portal order per (det, wl): sum (idx=2, unit=''), mean (idx=1, unit='ps'), var (idx=3, unit='ps^2')
        for det in (1, 2):
            for wl_i in (1, 2):
                c_sum = x_sum[:, (det - 1) * 2 + (wl_i - 1)]
                c_mean = np.full_like(c_sum, 2200.0)
                c_var = np.full_like(c_sum, 90000.0)
                for series, dt_idx, unit in ((c_sum, 2, ""), (c_mean, 1, "ps"), (c_var, 3, "ps^2")):
                    cols.append(series)
                    m = d.create_group(f"measurementList{idx}")
                    m["sourceIndex"] = 1
                    m["detectorIndex"] = det
                    m["wavelengthIndex"] = wl_i
                    m["dataType"] = 301
                    m["dataTypeIndex"] = dt_idx
                    m["dataUnit"] = unit
                    idx += 1
        d["dataTimeSeries"] = np.column_stack(cols)
        a1 = n.create_group("aux1")
        a1["name"] = "nirs-physio_counts"
        a1["dataTimeSeries"] = aux_counts[:, None]
        a1["time"] = t_aux
        a2 = n.create_group("aux2")
        a2["name"] = "temperature_m0_s0"
        a2["dataTimeSeries"] = np.full((len(t_nirs), 1), 42.5, dtype=np.float32)
        a2["time"] = t_nirs

    data = load_snirf(path)
    assert data["data_type"] == "td_moments"
    np.testing.assert_allclose(data["intensity"], x_sum)
    assert data["aux_pulse"]["name"] == "nirs-physio_counts"
    assert data["aux_pulse"]["start_time_s"] == pytest.approx(-0.105)

    out_fnirs = tmp_path / "fnirs_out"
    out_ppg = tmp_path / "ppg_out"
    out_clean = tmp_path / "clean_from_ppg"
    assert main(["fnirs", "extract", str(path), "--out", str(out_fnirs), "--no-plot"]) == 0
    sum_fnirs = json.loads((out_fnirs / "summary.json").read_text())
    meta_fnirs = json.loads((out_fnirs / "metadata.json").read_text())
    assert meta_fnirs["snirf_data_type"] == "td_moments"
    assert not sum_fnirs["head_ppg_used"]
    assert sum_fnirs["f_resp_hz"] == pytest.approx(0.25, abs=0.015)

    assert main(["ppg", str(path), "--out", str(out_ppg), "--no-plot"]) == 0
    sum_ppg = json.loads((out_ppg / "summary.json").read_text())
    assert sum_ppg["f_resp_hz"] == pytest.approx(0.25, abs=0.015)
    assert (out_ppg / "sub-02_ses-1_task-restinscape_desc-ppg_physio.tsv.gz").is_file()

    # Companion aux PPG tracker starting at -0.105 s denoises the 0.0 s optical run on their shared clock.
    assert (
        main(
            [
                "fnirs",
                "denoise",
                str(path),
                "--resp",
                str(out_ppg),
                "--include-slow-rv",
                "--out",
                str(out_clean),
            ]
        )
        == 0
    )
    assert len(pd.read_csv(out_clean / "hbo_clean.tsv.gz", sep="\t")) == len(x_sum)


def test_unitless_td_moments_vectorised_snirf(tmp_path):
    """Standard unitless SNIRF v1.1 TD-moments (dataTypeIndex 0, 1, 2) selects moment 0."""
    path = tmp_path / "sub-03_task-rest_nirs.snirf"
    x = optical_run()
    with h5py.File(path, "w") as f:
        n = f.create_group("nirs")
        n["probe/sourcePos2D"] = [[0.0, 0.0]]
        n["probe/detectorPos2D"] = [[8.0, 0.0], [35.0, 0.0]]
        n["probe/wavelengths"] = [760.0, 850.0]
        d = n.create_group("data1")
        d["time"] = np.arange(len(x)) / 12.6
        series, s_idx, d_idx, w_idx, dti = [], [], [], [], []
        for det in (1, 2):
            for wl_i in (1, 2):
                base = x[:, (det - 1) * 2 + (wl_i - 1)]
                for order, vals in (
                    (0, base),
                    (1, np.full_like(base, 2000.0)),
                    (2, np.full_like(base, 80000.0)),
                ):
                    series.append(vals)
                    s_idx.append(1)
                    d_idx.append(det)
                    w_idx.append(wl_i)
                    dti.append(order)
        d["dataTimeSeries"] = np.column_stack(series)
        d["measurementLists/sourceIndex"] = s_idx
        d["measurementLists/detectorIndex"] = d_idx
        d["measurementLists/wavelengthIndex"] = w_idx
        d["measurementLists/dataType"] = [301] * len(series)
        d["measurementLists/dataTypeIndex"] = dti
    loaded = load_snirf(path)
    assert loaded["data_type"] == "td_moments"
    np.testing.assert_allclose(loaded["intensity"], x)


def test_subharmonic_guard_and_noisy_optode_standardisation():
    """f/2 guard suppresses 2*f_resp jumps and channel standardisation resists outlier optodes."""
    t = np.arange(0, 160, 1 / 4.76)
    resp = 0.72 * np.sin(2 * np.pi * 0.18 * t) + 0.95 * np.sin(2 * np.pi * 0.36 * t)
    clean_pairs = [0.002 * (resp + 0.05 * i * np.cos(2 * np.pi * 0.18 * t)) for i in range(4)]
    noisy_pair = 0.040 * np.sin(2 * np.pi * 0.43 * t)
    pairs = clean_pairs + [noisy_pair]
    wl = np.array([690.0, 905.0] * 5)
    dist = np.full(10, 32.0)
    od = np.column_stack([p * scale for p in pairs for scale in (0.85, 1.0)])
    r, _, qc = respiration_from_fnirs(np.exp(-od), 4.76, wavelengths_nm=wl, distances_mm=dist)
    assert qc["f_resp_hz"] == pytest.approx(0.18, abs=0.015)
    assert abs(np.corrcoef(r.respiration, np.sin(2 * np.pi * 0.18 * r.time_s))[0, 1]) > 0.85


def test_direct_optical_polarity_and_mayer_band_guard():
    """Direct optical -OD locks inspiratory polarity above 0.16 Hz and flags <=0.16 Hz ambiguous."""
    fs = 4.76
    t = np.arange(0, 180, 1 / fs)
    wl = np.array([690.0, 905.0] * 4)
    dist = np.full(8, 32.0)

    # Normal rate (0.26 Hz): cranial venous drainage lowers OD on inspiration (-resp in OD).
    resp_norm = np.sin(2 * np.pi * 0.26 * t)
    od_norm = np.column_stack([-0.003 * resp_norm * s for _ in range(4) for s in (0.9, 1.0)])
    r_norm, _, qc_norm = respiration_from_fnirs(np.exp(-od_norm), fs, wavelengths_nm=wl, distances_mm=dist)
    assert not qc_norm["head_ppg_used"]
    assert qc_norm["polarity_known"] == "approximate"
    assert qc_norm["polarity_source"] == "optical_od"
    assert qc_norm["polarity_confidence"] > 0.95
    assert np.corrcoef(r_norm.respiration, np.sin(2 * np.pi * 0.26 * r_norm.time_s))[0, 1] > 0.95

    # Slow breathing (0.14 Hz <= 0.16 Hz Mayer/baroreflex rotation zone): mark ambiguous.
    resp_slow = np.sin(2 * np.pi * 0.14 * t)
    od_slow = np.column_stack([-0.003 * resp_slow * s for _ in range(4) for s in (0.9, 1.0)])
    _, _, qc_slow = respiration_from_fnirs(np.exp(-od_slow), fs, wavelengths_nm=wl, distances_mm=dist)
    assert qc_slow["f_resp_hz"] == pytest.approx(0.14, abs=0.015)
    assert qc_slow["polarity_known"] == "ambiguous"
    assert qc_slow["polarity_source"] == "optical_od"

    # Opposed split-cap optical artefact (low PC1-to-mean coherence): mark ambiguous.
    signs = [1.0, 1.0, -1.0, -1.0]
    od_split = np.column_stack(
        [0.003 * (sgn * resp_norm + 0.05 * np.cos(2 * np.pi * 0.26 * t)) * s for sgn in signs for s in (0.9, 1.0)]
    )
    _, _, qc_split = respiration_from_fnirs(np.exp(-od_split), fs, wavelengths_nm=wl, distances_mm=dist)
    assert qc_split["polarity_known"] == "ambiguous"
    assert qc_split["polarity_confidence"] < 0.50


def test_head_ppg_riav_only_polarity():
    """Head-PPG with RIAV but zero RSA (older-adult regime) recovers approximate inspiratory sign."""
    fs = 12.6
    t = np.arange(0, 160, 1 / fs)
    resp = np.sin(2 * np.pi * 0.25 * t)
    # Sharp constant-HR systolic pulse (no RSA), pulse height shrinks on inspiration.
    phase = (1.10 * t) % 1
    shape = np.exp(-(((phase - 0.17) / 0.09) ** 2)) + 0.53 * np.exp(-(((phase - 0.47) / 0.06) ** 2))
    beat = (1 - 0.25 * resp) * shape
    od = np.column_stack([gain * (-0.2 * resp + c * beat) for gain, c in ((0.002, 1.0), (0.003, 1.6), (0.004, 0.9), (0.005, 1.4))])
    r, _, qc = respiration_from_fnirs(np.exp(-od), fs, wavelengths_nm=WL, distances_mm=DIST)
    assert qc["head_ppg_used"]
    assert qc["polarity_known"] == "approximate"
    assert qc["polarity_source"] == "riav"
    assert qc["polarity_confidence"] >= 0.20
    assert np.corrcoef(r.respiration, np.sin(2 * np.pi * 0.25 * r.time_s))[0, 1] > 0.90

