import json

import numpy as np
import pandas as pd
import pytest

from neuroresp import __version__
from neuroresp.io import load_resp_csv
from neuroresp.ppg import _read_pulse, cli_run, respiration_from_ppg


def pulse(fs=50, seconds=120, modulated=True):
    t = np.arange(fs * seconds) / fs
    resp = np.sin(2 * np.pi * 0.25 * t)
    hr = 1.10 + 0.075 * resp if modulated else np.full(len(t), 1.10)
    phase = np.cumsum(hr) / fs % 1
    # A secondary pulse tests the adaptive refractory period.
    shape = np.exp(-(((phase - 0.17) / 0.09) ** 2)) + 0.53 * np.exp(-(((phase - 0.47) / 0.06) ** 2))
    return (1 - 0.15 * resp if modulated else 1) * shape


@pytest.mark.parametrize("invert", [1, -1])
def test_notches_clock_and_schema(invert):
    resp, breaths, summary = respiration_from_ppg(invert * pulse(), 50, output_fs=8, start_time_s=-2.5)
    assert summary["heart_rate_bpm"] == pytest.approx(66, abs=2)
    assert summary["pulse_quality_ok"] and summary["units"] == "a.u."
    assert summary["neuroresp_version"] == __version__
    assert summary["cycle_rate_median_bpm"] == pytest.approx(15, abs=0.8)
    np.testing.assert_allclose(np.diff(resp.time_s), 1 / 8)
    assert resp.time_s[0] == -2.5
    assert np.nanstd(resp.respiration_z) == pytest.approx(1)
    assert np.all(np.isfinite(resp.phase_rad[np.isfinite(resp.respiration)]))
    assert np.isfinite(resp.rvt).any() and np.isfinite(resp.rv_amp).any()
    assert set(breaths.source) == {"ppg"}


def test_gap_and_sign_optout():
    x = pulse()
    x[2200:2600] = np.nan
    x[3400:3600] = 0
    resp, breaths, summary = respiration_from_ppg(x, 50, orient_polarity=False)
    assert summary["polarity_known"] == "false" and summary["polarity_confidence"] == 0
    for t in (46, 70):
        assert np.isnan(resp.phase_rad[resp.time_s == t]).all()
        assert not ((breaths.start_s < t) & (breaths.end_s > t)).any()


@pytest.mark.parametrize(
    "x", [np.zeros(4000), pulse(modulated=False), np.sin(2 * np.pi * 1.13 * np.arange(6000) / 50)]
)
def test_unmodulated_rejection(x):
    with pytest.raises(ValueError, match="modulation"):
        respiration_from_ppg(x, 50)


@pytest.mark.parametrize(
    "fs, options", [(np.nan, {}), (2, {}), (50, {"output_fs": 0.9}), (50, {"band_hz": (0.4, 0.1)})]
)
def test_invalid_clock(fs, options):
    with pytest.raises(ValueError):
        respiration_from_ppg(pulse(), fs, **options)


@pytest.mark.parametrize("column", ["cardiac", "pulse", "PPG", "pleth", "photoplethysmograph"])
def test_bids_column_detection(tmp_path, column):
    x = pulse()
    p = tmp_path / "sub-test_task-rest_physio.tsv.gz"
    pd.DataFrame({"respiratory": np.ones(len(x)), column: x}).to_csv(
        p, sep="\t", header=False, index=False
    )
    p.with_name("task-rest_physio.json").write_text(
        json.dumps({"Columns": ["respiratory", column], "SamplingFrequency": 50, "StartTime": -3})
    )
    y, fs, start, meta = _read_pulse(p, None, None)
    np.testing.assert_allclose(y, x, atol=1e-15)
    assert (fs, start, meta["SelectedColumn"]) == (50, -3, column)


@pytest.mark.parametrize("ext, sep", [("csv", ","), ("tsv", "\t")])
def test_cli_and_collision(tmp_path, ext, sep):
    p = tmp_path / ("sub-test." + ext)
    pd.DataFrame({"pulse": pulse(), "ppg": pulse()}).to_csv(p, sep=sep, index=False)
    out = tmp_path / "output"
    args = [str(p), "--fs", "50", "--out", str(out)]
    with pytest.raises(ValueError, match="--column"):
        cli_run(args)
    args += ["--column", "pulse"]
    if ext == "tsv":
        args += ["--no-plot"]
    assert cli_run(args) == 0
    assert (out / "qc.png").exists() == (ext == "csv")
    assert json.loads((out / "summary.json").read_text())["neuroresp_version"] == __version__
    resp = load_resp_csv(out / "respiration.csv")
    assert resp.qc["pulse_quality_ok"]
    assert pd.read_csv(out / "breaths.tsv", sep="\t").shape[0] > 20
    stem = "sub-test_desc-ppg_physio"
    side = json.loads((out / (stem + ".json")).read_text())
    bids = pd.read_csv(out / (stem + ".tsv.gz"), sep="\t", header=None, names=side["Columns"])
    np.testing.assert_allclose(bids.respiratory, resp.respiration)
    assert side["SamplingFrequency"] == resp.sampling_rate_hz
    assert list(bids) == ["respiratory", "phase_rad", "rv_amp", "rvt", "observed"]
    with pytest.raises(FileExistsError):
        cli_run(args)
    with pytest.raises(ValueError, match="overwrite an input"):
        cli_run([str(out / (stem + ".tsv.gz")), "--out", str(out)])


@pytest.mark.parametrize("fs", [5, 10, 25])
def test_sampling_jitter_is_not_respiratory_modulation(fs):
    t = np.arange(fs * 120) / fs
    phase = 1.13 * t % 1
    unmodulated = np.exp(-(((phase - 0.15) / 0.09) ** 2)) + 0.35 * np.exp(
        -(((phase - 0.45) / 0.05) ** 2)
    )
    with pytest.raises(ValueError, match="modulation"):
        respiration_from_ppg(unmodulated, fs)


def test_bids_cli_preserves_clock(tmp_path):
    path = tmp_path / "sub-test_task-rest_physio.tsv.gz"
    pd.DataFrame({0: np.zeros(6000), 1: pulse()}).to_csv(path, sep="\t", header=False, index=False)
    path.with_name("task-rest_physio.json").write_text(
        json.dumps({"SamplingFrequency": 50, "StartTime": -8.5, "Columns": ["respiratory", "pleth"]})
    )
    out = tmp_path / "derived"
    assert cli_run([str(path), "--out", str(out), "--no-plot"]) == 0
    side = json.loads((out / "sub-test_task-rest_desc-ppg_physio.json").read_text())
    assert side["StartTime"] == load_resp_csv(out / "respiration.csv").time_s[0] == -8.5


def test_low_rate_optical_pulse_and_snirf_column_guards(tmp_path):
    h5py = pytest.importorskip("h5py")
    x = pulse(fs=9.5, seconds=140, modulated=True)
    resp, _, summary = respiration_from_ppg(x, 9.5, start_time_s=-0.105)
    assert summary["f_resp_hz"] == pytest.approx(0.25, abs=0.015)
    assert resp.time_s[0] == pytest.approx(-0.105)

    snirf = tmp_path / "sub-01_task-rest_nirs.snirf"
    with h5py.File(snirf, "w") as f:
        n = f.create_group("nirs")
        for idx, name in ((1, "nirs-physio_counts"), (2, "pleth")):
            a = n.create_group(f"aux{idx}")
            a["name"] = name
            a["dataTimeSeries"] = x[:, None]
            a["time"] = -0.105 + np.arange(len(x)) / 9.5
    with pytest.raises(ValueError, match="--fs"):
        _read_pulse(snirf, "aux1", 9.5)
    with pytest.raises(ValueError, match="--column"):
        _read_pulse(snirf, None, None)
    sig, fs, start, meta = _read_pulse(snirf, "nirs-physio_counts", None)
    np.testing.assert_allclose(sig, x)
    assert fs == pytest.approx(9.5) and start == pytest.approx(-0.105)
    assert meta["SelectedColumn"] == "nirs-physio_counts"


@pytest.mark.parametrize("invert", [1, -1])
def test_riav_only_polarity_without_rsa(invert):
    """Amplitude-only pulse modulation (zero RSA) locks approximate inspiratory sign via -RIAV."""
    fs, seconds = 50, 140
    t = np.arange(fs * seconds) / fs
    resp = np.sin(2 * np.pi * 0.25 * t)
    phase = (1.10 * t) % 1  # constant HR -> no RSA
    shape = np.exp(-(((phase - 0.17) / 0.09) ** 2)) + 0.53 * np.exp(-(((phase - 0.47) / 0.06) ** 2))
    x = invert * (1 - 0.18 * resp) * shape
    r, _, summary = respiration_from_ppg(x, fs)
    assert summary["cues"] == ["amplitude"]
    assert summary["polarity_known"] == "approximate"
    assert summary["polarity_source"] == "riav"
    assert summary["polarity_confidence"] >= 0.20
    assert np.corrcoef(r.respiration, np.sin(2 * np.pi * 0.25 * r.time_s))[0, 1] > 0.90
    _, _, off = respiration_from_ppg(x, fs, orient_polarity=False)
    assert off["polarity_known"] == "false" and off["polarity_source"] == "none"
