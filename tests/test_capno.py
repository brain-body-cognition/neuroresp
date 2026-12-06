import json

import numpy as np
import pandas as pd
import pytest

from neuroresp import __version__
from neuroresp.capno import (
    analyse_capnogram,
    build_etco2_confounds,
    cli_run,
    estimate_capno_delay,
)
from neuroresp.io import load_resp_csv


def fixture(fs=40):
    t = np.arange(0, 80, 1 / fs)
    cycle = t % 4
    height = 38 + 2 * np.sin(t / 12)
    return t, height * np.interp(cycle, [0, 0.12, 1.6, 1.8, 3.9, 4], [0.5, 0, 0, 1, 1, 0.5])


def test_units_clock_and_landmarks():
    _, gas = fixture()
    native = analyse_capnogram(gas, 40)
    pct = analyse_capnogram(gas / 7.4, 40, barometric_mmhg=740, delay_s=2, start_time_s=-1)
    assert pct["summary"]["units_in"] == "%"
    assert native["summary"]["units_in"] == "mmHg"
    b = pct["breaths"]
    np.testing.assert_allclose(b.etco2_mmhg, native["breaths"].etco2_mmhg)
    for key in ("start_s", "exp_start_s", "end_s", "etco2_time_s"):
        np.testing.assert_allclose(b[key], native["breaths"][key] - 3)
    np.testing.assert_allclose(b.insp_duration_s + b.exp_duration_s, b.duration_s)
    assert np.max(abs(b.duration_s - 4)) <= 0.03
    assert (b.etco2_time_s >= b.phase3_start_s).all()
    assert len(b) >= 18
    assert not b.elevated_inspired_co2.any()
    assert analyse_capnogram(gas + 12, 40)["breaths"].elevated_inspired_co2.all()
    assert (
        analyse_capnogram(gas + 12, 40, dead_space_check=False)["breaths"]
        .elevated_inspired_co2.isna()
        .all()
    )
    np.testing.assert_allclose(pct["etco2_trace"], native["etco2_trace"])
    assert np.corrcoef(gas, native["resp"].respiration)[0, 1] < -0.99


def test_uncalibrated_or_low_calibrated():
    _, gas = fixture()
    au = analyse_capnogram(gas / 20, 40, units="a.u.")
    assert au["summary"]["units"] == "a.u."
    assert au["summary"]["etco2_median_mmhg"] is None
    assert au["breaths"].etco2_mmhg.isna().all()
    assert np.nanmax(au["etco2_trace"]) < 2.1
    assert analyse_capnogram(gas / 5, 40, units="mmHg")["summary"]["etco2_median_mmhg"] < 9


def test_delay_aperiodic_belt_and_flow():
    fs = 40
    t = np.arange(0, 100, 1 / fs)
    phase = 2 * np.pi * (0.25 * t + 0.5 * np.sin(t / 7))
    belt = -np.cos(phase)
    flow = np.gradient(belt) * fs
    gas = np.interp(t - 2.15, t, -flow)
    for ref, kind in [(flow, "flow"), (belt, "belt")]:
        assert estimate_capno_delay(gas, ref, fs, reference_kind=kind) == pytest.approx(2.15, abs=0.075)
    assert np.isnan(estimate_capno_delay(gas, np.zeros(len(gas)), fs))


def test_gaps_holds_and_confounds():
    t, gas = fixture()
    gas[(t >= 20) & (t < 28)] = 0
    gas[(t >= 45) & (t < 48)] = np.nan
    r = analyse_capnogram(gas, 40)
    assert r["summary"]["candidate_hold_count"] == 1
    assert r["resp"].stillness_mask[(t >= 20) & (t < 28)].all()
    assert not r["resp"].stillness_mask[(t >= 45) & (t < 48)].any()
    assert np.isfinite(r["etco2_trace"][(t >= 20) & (t < 28)]).all()
    assert r["breaths"].contains_hold.sum() == 1
    assert r["breaths"].loc[r["breaths"].contains_hold, "insp_duration_s"].isna().all()
    assert not ((r["breaths"].start_s < 46) & (r["breaths"].end_s > 46)).any()
    target = np.arange(-1, 80)
    d = build_etco2_confounds(r, target, lags_s=(0, 2))
    assert d.shape == (81, 4)
    assert np.isnan(d.iloc[0]).all()
    np.testing.assert_allclose(d.iloc[:-2, 0], d.iloc[2:, 2], equal_nan=True)
    assert np.isfinite(d.iloc[12]).all()
    assert np.isnan(d.iloc[47, 0])


@pytest.mark.parametrize("bad", [[], [[2, 4]]])
def test_invalid_input(bad):
    with pytest.raises(ValueError):
        analyse_capnogram(bad, 50)


def test_absent_cycles():
    for x in (np.full(200, np.nan), np.zeros(200), np.full(200, 38.0)):
        result = analyse_capnogram(x, 40)
        assert result["breaths"].empty
        assert result["summary"]["n_breaths"] == 0
        assert np.isnan(result["etco2_trace"]).all()
    with pytest.raises(ValueError, match="positive"):
        analyse_capnogram([1, 2], 40, delay_s=-1)


@pytest.mark.parametrize("bids", [True, False])
def test_cli_round_trip(tmp_path, bids):
    _, gas = fixture()
    out = tmp_path / "out"
    if bids:
        p = tmp_path / "sub-01_task-rest_desc-gas_physio.tsv.gz"
        pd.DataFrame({"o2": 0.0, "co2": gas / 7.6}).to_csv(p, index=False, header=False, sep=" ")
        p.with_suffix("").with_suffix(".json").write_text(
            json.dumps(
                {
                    "Columns": ["o2", "co2"],
                    "SamplingFrequency": 40,
                    "StartTime": -3,
                    "co2": {"Units": "%CO2"},
                }
            )
        )
        argv = [str(p), "--out", str(out), "--delay-s", "1.5"]
    else:
        p = tmp_path / "wave.csv"
        pd.DataFrame({"unused": 0.0, "carbon_dioxide": gas}).to_csv(p, index=False)
        argv = [str(p), "--out", str(out), "--fs", "40", "--no-plot"]
    assert cli_run(argv) == 0
    tracker = load_resp_csv(out / "respiration.csv")
    assert tracker.time_s[0] == (-4.5 if bids else 0.0)
    if bids:
        assert (out / "sub-01_task-rest_desc-capno_physio.json").is_file()
    out_side = json.loads(next(out.glob("*physio.json")).read_text())
    assert out_side["StartTime"] == tracker.time_s[0]
    expected = pd.read_csv(out / "etco2.csv").etco2_interp_mmhg
    frame = pd.read_csv(next(out.glob("*.tsv.gz")), sep="\t", names=out_side["Columns"])
    np.testing.assert_allclose(frame.etco2_interp_mmhg, expected)
    assert (out / "qc.png").exists() == bids
    summary = json.loads((out / "summary.json").read_text())
    assert summary["neuroresp_version"] == __version__
    assert summary["n_breaths"] == len(
        pd.read_csv(out / "breaths.tsv", sep="\t")
    )
    with pytest.raises(FileExistsError):
        cli_run(argv)
    if not bids:
        source = tmp_path / "respiration.csv"
        p.rename(source)
        with pytest.raises(ValueError, match="overwrite"):
            cli_run([str(source), "--out", str(tmp_path), "--fs", "40"])


def test_confound_derivative_units():
    t = np.arange(20) / 4
    result = analyse_capnogram(np.zeros(len(t)), 4)
    result["etco2_trace"] = 38 + 2 * t
    regressors = build_etco2_confounds(result, [1.0, 2.0, 3.0], lags_s=(0.0, 0.5))
    np.testing.assert_allclose(regressors.iloc[:, 1], 2.0)
    np.testing.assert_allclose(regressors.iloc[:, 2], [39, 41, 43])
    direct = build_etco2_confounds(result, t, include_derivative=False)
    assert direct.shape == (len(t), 1)
