"""Exercise report rendering on the Agg canvas and opt-out at the public CLI."""

import numpy as np
import pandas as pd
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.image import imread

from neuroresp import meg
from neuroresp.belt import clean_belt
from neuroresp.cli import main
from neuroresp.fuse import summarize_fused
from neuroresp.report import (save_belt_qc_figure, save_fuse_qc_figure,
                              save_meg_qc_figure, save_motion_qc_figure)


pytestmark = pytest.mark.filterwarnings("error")


@pytest.fixture(autouse=True)
def no_matplotlib_warnings(caplog):
    yield
    assert not [r.getMessage() for r in caplog.records
                if r.name.startswith("matplotlib") and r.levelno >= 30]


@pytest.fixture
def recordings():
    t = np.arange(1600) / 20
    raw = np.clip(np.sin(2*np.pi*0.25*t), -1, 0.85)
    raw[(t > 30) & (t < 40)] = np.nan
    belt, cycles, summary, masks = clean_belt(raw, 20)
    fused = cycles.copy()
    second = fused.start_s > 40
    fused.loc[second, "source"] = "mri"
    fused.loc[second, "segment"] = 1

    t = np.arange(320) / meg.FS_FEAT
    phase = 2*np.pi*0.25*t
    wave = np.cos(phase)
    wave[(t > 24) & (t < 36)] = np.nan
    rr = 0.9 + 0.04*wave
    ecg = dict(wave=wave, phase=phase, env=np.abs(wave), valid=np.isfinite(wave), observed=np.isfinite(wave),
               hr_bpm=60/rr, rr=rr, rate_bpm=t*0+15, f_resp=.25, rate_morph_bpm=15,
               rate_rsa_bpm=14.5, frac_good_beats=.94, coverage_frac=.85,
               polarity_confidence=.68, polarity_ambiguous=False)
    return raw, belt, cycles, summary, masks, fused, ecg


def _check_png(path):
    # Decode the saved pixels as well as checking the physical page dimensions.
    image = imread(path)
    assert image.shape[:2] == (1512, 2160)
    assert image.std() > 0.04
    np.testing.assert_allclose(image[0, 0, :3], 1)


def test_four_panel_figures(tmp_path, recordings, monkeypatch):
    raw, belt, _, summary, masks, fused, ecg = recordings
    pages = []
    save = Figure.savefig

    def check_page(fig, *args, **kwargs):
        assert isinstance(fig.canvas, FigureCanvasAgg)
        assert kwargs["dpi"] == 180 and kwargs["facecolor"] == "white"
        pages.append([ax.get_title(loc="left") for ax in fig.axes[:4]])
        return save(fig, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", check_page)
    _check_png(save_belt_qc_figure(belt, summary, masks, tmp_path / "belt.png"))
    _check_png(save_fuse_qc_figure(fused, summarize_fused(fused), tmp_path / "fuse.png"))
    fd = abs(raw[:100]) * 0.3
    motion = dict(frame=np.r_[0:50, 72:122], raw_fd_mm=fd, adjusted_fd_mm=fd*0.6,
                  raw_censored=fd > 0.2, adjusted_censored=fd*0.6 > 0.2)
    _check_png(save_motion_qc_figure(motion, {"method": "lowpass"}, 0.8, 0.2, tmp_path / "motion.png"))
    _check_png(save_meg_qc_figure(ecg, meg.meg_resp_qc(ecg), {"n_breaths": 16}, tmp_path / "meg.png"))
    assert len(pages) == 4
    assert all([title[:1] for title in titles] == list("ABCD") for titles in pages)


@pytest.mark.parametrize("command", ["belt", "fuse", "motion", "meg"])
def test_cli_default_and_no_plot(command, tmp_path, recordings, monkeypatch):
    raw, _, cycles, _, _, _, ecg = recordings
    if command == "belt":
        path = tmp_path / "belt.csv"
        pd.DataFrame({"respiratory": raw}).to_csv(path, index=False)
        args = ["belt", str(path), "--fs", "20"]
    elif command == "fuse":
        path = tmp_path / "cycles.tsv"
        cycles.to_csv(path, sep="\t", index=False)
        args = ["fuse", str(path), str(path)]
    elif command == "motion":
        path = tmp_path / "motion.txt"
        t = np.arange(300)*0.8
        motion = np.zeros((300, 6))
        motion[:, 1] = 0.3*np.sin(2*np.pi*0.25*t)
        np.savetxt(path, motion)
        args = ["motion", "decensor", str(path), "--tr", "0.8"]
    else:
        monkeypatch.setattr(meg, "extract_from_raw", lambda *a, **kw: ecg)
        args = ["meg", "recording.fif"]
    for plot in (True, False):
        out = tmp_path / ("with-plot" if plot else "without-plot")
        options = [] if plot else ["--no-plot"]
        assert main([*args, "--out", str(out), *options]) == 0
        assert (out / "summary.json").is_file()
        if plot:
            _check_png(out / "qc.png")
        else:
            assert not (out / "qc.png").exists()


def test_comparison_overlay_figure(tmp_path):
    from neuroresp.report import save_comparison_figure

    t = np.arange(0.0, 150.0, 0.1)
    belt = np.sin(2 * np.pi * 0.25 * t)
    mri = -0.8 * np.sin(2 * np.pi * 0.25 * (t - 0.1))
    clip = (t >= 70.0) & (t <= 74.0)
    out = save_comparison_figure(
        t, mri, t, belt, tmp_path / "overlay_qc.png",
        primary_label="MRI", reference_label="Belt", tr_s=2.0,
        highlight_mask=clip,
    )
    assert out.is_file() and out.stat().st_size > 10_000


@pytest.mark.parametrize("provided", [True, False], ids=["pose-speed-and-spectrum", "quiet-wave-fallback"])
def test_chpi_report(tmp_path, monkeypatch, provided):
    from neuroresp.report import save_chpi_qc_figure

    fs = 4.
    t = np.arange(240 * fs) / fs
    gap = (t >= 170) & (t < 180)
    fidget = (t >= 163) & (t < 168)
    quiet = ~(gap | fidget)
    wave = np.sin(2*np.pi*0.25*t)
    # Keep finite values in the gap to check that masks determine what is plotted.
    data = dict(wave=wave, observed=~gap, quiet=quiet, fidget=fidget, method="pitch_ap",
                dominant_rate_bpm=15., spectral_guard_bpm=14.8, spectral_prominence=3.2,
                polarity_known="approximate")
    if provided:
        freqs = np.linspace(0.0, 1.0, 101)
        data.update(time_s=t, fs=fs, fidget_trans_mm_s=2.75, speed_mm_s=np.where(fidget, 3.1, 0.3),
                    spec_freqs=freqs, spec_power=np.exp(-((freqs - .25)/.035)**2))
    save = Figure.savefig

    def check_page(fig, *args, **kwargs):
        assert isinstance(fig.canvas, FigureCanvasAgg)
        assert kwargs["dpi"] == 180
        spectrum, trace, motion, card = fig.axes
        z0, z1 = trace.get_xlim()
        assert z1-z0 == pytest.approx(60) and z0 < 163 < 180 < z1
        np.testing.assert_allclose(motion.get_xlim(), t[[0, -1]])
        assert any(p.get_label() == "Zoom window" for p in motion.patches)
        assert {"Fidget", "Pose gap"} <= {c.get_label() for c in trace.collections}
        peaks = next(c for c in trace.collections if c.get_label() == "Peaks").get_offsets()
        assert quiet[np.rint(peaks[:, 0]*fs).astype(int)].all()
        assert np.isnan(trace.lines[0].get_ydata()[gap]).all()
        peak_freq = spectrum.lines[0].get_xdata()[np.argmax(spectrum.lines[0].get_ydata())]
        assert peak_freq == pytest.approx(.25, abs=.02)
        assert any(line.get_linestyle() == "--" for line in spectrum.lines)
        if provided:
            np.testing.assert_allclose(motion.lines[1].get_ydata(), [2.75, 2.75])
            assert "2.75 mm/s" in motion.lines[1].get_label()
        else:
            assert "a.u./sample" in motion.get_ylabel()
        text = [item.get_text() for item in card.texts]
        assert text[text.index("Valid coverage") + 1] == "68.5%"
        assert "WARN" in text and "Low valid coverage." in text and "pitch_ap" in text
        return save(fig, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", check_page)
    qc = {"status": "warn", "coverage_frac": 0.685, "flags": ["Low valid coverage."]}
    _check_png(save_chpi_qc_figure(data, qc, {"n_breaths": 46}, tmp_path / "chpi_qc.png"))


@pytest.mark.parametrize("empty", [False, True])
def test_airflow_report(tmp_path, monkeypatch, empty):
    from neuroresp import analyse_airflow
    from neuroresp.report import save_airflow_qc_figure

    t = np.arange(12000)/100
    q = np.interp(t % 4, [0, .3, 1.2, 1.5, 2.3, 3.5, 4], [0, 1, 0, 0, -.6, 0, 0])
    result = analyse_airflow(np.zeros_like(q) if empty else q, 100, units="mL/s")
    breaths = result["breaths"]
    save = Figure.savefig

    def check_page(fig, *args, **kwargs):
        assert isinstance(fig.canvas, FigureCanvasAgg) and kwargs["dpi"] == 180
        spectrum, trace, timing, card = fig.axes
        assert "mL/s" in spectrum.get_ylabel() and "mL/s" in trace.get_ylabel()
        assert np.diff(trace.get_xlim())[0] == pytest.approx(60)
        assert any(np.all(line.get_ydata() == np.array([0., 0.])) for line in trace.lines[1:])
        labels = {c.get_label() for c in trace.collections}
        assert ("Inspiratory pause" in labels) == ("Expiratory pause" in labels) == (not empty)
        assert any(p.get_label() == "Zoom window" for p in timing.patches)
        text = [item.get_text() for item in card.texts]
        for points, label, numbers, fmt in (
            (timing.collections[0], "Duty cycle (Ti/Ttot)", breaths.duty_cycle, ".2f"),
            (timing.collections[1], "Expiratory pause share", breaths.exp_pause_s/breaths.duration_s, ".1%")):
            np.testing.assert_allclose(points.get_offsets()[:, 1], numbers.to_numpy(float))
            displayed = text[text.index(label)+1]
            assert displayed == ("Unavailable" if empty else format(numbers.median(), fmt))
        return save(fig, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", check_page)
    _check_png(save_airflow_qc_figure(result, tmp_path/"airflow.png"))
