"""Render a single-page quality-control figure using the non-interactive Agg canvas."""

from __future__ import annotations

from pathlib import Path
from textwrap import fill

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from .qc import _spectrum, compute_qc
from .signal import _runs
from .types import ExtractionResult, RespSeries


teal, orange, slate = "#086d70", "#b45125", "#37475a"


def _page(heading, panels):
    fig = Figure(figsize=(12, 8.4), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2).ravel()
    fig.suptitle(heading, fontsize=18, fontweight="bold", ha="left", x=0.02)
    for letter, title, ax in zip("ABCD", panels, axes, strict=True):
        ax.set_title(f"{letter}   {title}", loc="left", fontweight="bold", fontsize=12, pad=16)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=9)
    return fig, axes



def _add_bpm_axis(ax):
    top = ax.secondary_xaxis("top", functions=(lambda hz: hz * 60.0, lambda bpm: bpm / 60.0))
    top.set_xlabel("Breaths/min", fontsize=8.5, color=slate, labelpad=4)
    top.tick_params(labelsize=8, colors=slate)
    top.spines["top"].set_color("#b8c2cc")
    return top


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="png", dpi=180, facecolor="white")
    return path


def _card(ax, rows, status=None, flags=None):
    ax.axis("off")
    if status:
        colour = {"pass": teal, "warn": "#885818", "fail": "#9c312b"}.get(status, slate)
        ax.text(0, 0.98, status.upper(), color=colour, weight="bold", size=15, va="top")
    top = 0.82 if status else 0.94
    bottom = 0.24 if flags else 0.12
    for y, (label, value, spec) in zip(np.linspace(top, bottom, len(rows)), rows):
        if value is None or isinstance(value, (float, np.floating)) and not np.isfinite(value):
            displayed = "Unavailable"
        elif isinstance(value, (bool, np.bool_)):
            displayed = "Yes" if value else "No"
        else:
            displayed = format(value, spec)
        ax.text(0, y, label, size=9.5, va="top")
        ax.text(1, y, displayed, ha="right", va="top", size=9.5, weight="bold")
    if flags:
        ax.text(0, 0.16, fill(" ".join(flags), 72), size=8, va="top", linespacing=1.35)


def _zoom_window(t, observed, priority_mask=None, window_s=60.0):
    # Select a representative 60 s zoom window for long recordings (>90 s).
    t = np.asarray(t, dtype=float)
    if len(t) < 2 or (t[-1] - t[0]) <= 90.0:
        return float(t[0]), float(t[-1]), False
    obs = np.asarray(observed, dtype=bool)
    if priority_mask is not None:
        prio = np.asarray(priority_mask, dtype=bool)
        if prio.any():
            marked = np.flatnonzero(prio)
            centre = float(t[marked[len(marked) // 2]])
        else:
            centre = float(np.median(t[obs])) if obs.any() else float(0.5 * (t[0] + t[-1]))
    else:
        centre = float(np.median(t[obs])) if obs.any() else float(0.5 * (t[0] + t[-1]))
    start = float(np.clip(centre - window_s / 2.0, t[0], t[-1] - window_s))
    return start, start + window_s, True


def _apply_zoom(trace_ax, overview_ax, t, series_list, z0, z1, zoomed, legend_headroom=0.22):
    # Focus Panel B on [z0, z1] and mark the same window on the full-scan Panel C.
    trace_ax.set_xlim(z0, z1)
    if zoomed:
        trace_ax.set_title(f"B   Breath timing ({z1 - z0:.0f} s zoom: {z0:.0f}–{z1:.0f} s)",
                           loc="left", fontweight="bold", fontsize=12, pad=10)
        overview_ax.axvspan(z0, z1, color=slate, alpha=0.09, zorder=0, label="Zoom window")
    in_win = (t >= z0) & (t <= z1)
    vals = []
    for arr in series_list:
        a = np.asarray(arr, dtype=float)
        sub = a[in_win]
        sub = sub[np.isfinite(sub)]
        if sub.size:
            vals.append(sub)
    if vals:
        joined = np.concatenate(vals)
        lo, hi = float(np.min(joined)), float(np.max(joined))
        span = max(hi - lo, 1e-6)
        trace_ax.set_ylim(lo - 0.08 * span, hi + legend_headroom * span)


def _shade(ax, t, fs, mask, label, clipped=False):
    spans = [(t[a] - 0.5/fs, (b-a)/fs) for a, b in _runs(mask)]
    if spans:
        ax.broken_barh(spans, (0, 1), transform=ax.get_xaxis_transform(), zorder=0,
                       facecolor=orange if clipped else "#dbd8e7",
                       edgecolor=orange if clipped else "#a59eb4", linewidth=0,
                       hatch=None if clipped else "//", alpha=0.30 if clipped else 0.45, label=label)


def save_qc_figure(resp: RespSeries, result: ExtractionResult, output_path: Path) -> Path:
    """Save a four-panel PNG showing timing, excursion and spectral quality."""
    qc = compute_qc(resp, result)
    fig, (spectrum, trace, slow, summary) = _page(
        "MRI-derived respiration", ("Displacement spectrum", "Breath timing", "Breath variation", "Recording quality"))
    f, psd = _spectrum(resp)
    if len(f):
        spectrum.plot(f, psd, color=slate, linewidth=1.4)
        spectrum.set_xlim(0, min(f[-1], max(1, 1.1 * qc["volume_nyquist_hz"])))
    low, high = resp.qc.get("band_hz", (0.10, 0.50))
    spectrum.axvspan(low, high, color=teal, alpha=0.12, label="Respiratory band")
    spectrum.axvline(qc["volume_nyquist_hz"], color=orange, ls="--", label="Volume Nyquist")
    spectrum.set(xlabel="Frequency (Hz)", ylabel="PE power density (mm²/Hz)")
    _add_bpm_axis(spectrum)
    spectrum.legend(frameon=False, fontsize=8)
    t = resp.time_s
    trace.plot(t, resp.raw_pe_mm, color="#a2acb6", lw=0.8, label="Centred PE")
    trace.plot(t, resp.respiration_mm, color=teal, lw=1.2, label="Filtered")
    p = resp.peaks_idx
    trace.scatter(t[p], resp.respiration_mm[p], s=10, c=teal, label="Peaks")
    half = 0.5 / resp.sampling_rate_hz
    for mask, label, color in ((resp.stillness_mask, "Stillness", "#7797ad"),
                               (resp.motion_spike_mask, "Spike", orange)):
        for i, (a, b) in enumerate(_runs(mask)):
            trace.axvspan(t[a] - half, t[b - 1] + half, color=color, alpha=0.26,
                          label=label if i == 0 else None)
    observed = np.isfinite(resp.raw_pe_mm)
    for i, (a, b) in enumerate(_runs(~observed)):
        for ax in (trace, slow):
            ax.axvspan(t[a] - half, t[b - 1] + half, facecolor="#dbd8e7",
                       edgecolor="#a59eb4", hatch="//", alpha=0.45, linewidth=0,
                       label="Unobserved" if i == 0 and ax is trace else None)
    z0, z1, zoomed = _zoom_window(t, observed, priority_mask=resp.stillness_mask | resp.motion_spike_mask)
    in_win = (t >= z0) & (t <= z1)
    amplitudes = np.abs(resp.respiration_mm[in_win & np.isfinite(resp.respiration_mm)])
    breath_scale = np.percentile(amplitudes, 99) if amplitudes.size else 0
    raw_in_win = resp.raw_pe_mm[in_win & observed]
    if breath_scale > 0 and raw_in_win.size and np.max(np.abs(raw_in_win)) > 5 * breath_scale:
        trace.set_yscale("symlog", linthresh=1.2 * breath_scale)
    trace.set(xlabel="Scan time (s)", ylabel="Displacement (mm)")
    _apply_zoom(trace, slow, t, (resp.raw_pe_mm, resp.respiration_mm), z0, z1, zoomed, legend_headroom=0.25)
    trace.legend(loc="upper left", frameon=False, ncol=3, fontsize=8)
    slow.plot(t, resp.rv_amp, color=teal, lw=1.3, label="RV")
    slow.set(xlim=(t[0], t[-1]), xlabel="Scan time (s)", ylabel="Rolling SD (mm)")
    slow.yaxis.label.set_color(teal)
    right = slow.twinx()
    right.plot(t, resp.rvt, color=orange, lw=1.1, label="RVT")
    right.set_ylabel("Excursion / breath duration (mm/s)", color=orange)
    right.spines["top"].set_visible(False)
    handles = slow.lines + right.lines
    labels = ["RV", "RVT"]
    if zoomed:
        zoom_patch = [pt for pt in slow.patches if pt.get_label() == "Zoom window"]
        if zoom_patch:
            handles = handles + zoom_patch[:1]
            labels = labels + ["60 s zoom"]
    slow.legend(handles, labels, frameon=False, fontsize=8)
    summary.axis("off")
    status = qc["status"]
    colour = {"pass": teal, "warn": "#885818", "fail": "#9c312b"}[status]
    summary.text(0, 0.96, status.upper(), color=colour, weight="bold", size=15, va="top")
    rows = [
        ("Dominant respiratory rate", "dominant_rate_bpm", ".1f", " bpm"),
        ("Respiratory spectral SNR", "spectral_snr_db", ".1f", " dB"),
        ("Band power above volume Nyquist", "fraction_power_above_volume_nyquist", ".1%", ""),
        ("Observed shot coverage", "coverage_frac", ".1%", ""),
        ("Stillness", "stillness_fraction", ".1%", ""),
        ("Motion spikes", "spike_fraction", ".1%", ""),
    ]
    for i, (label, key, spec, unit) in enumerate(rows):
        value = qc[key]
        formatted = "Unavailable" if value is None else format(value, spec) + unit
        y = 0.78 - 0.09 * i
        summary.text(0, y, label, size=9)
        summary.text(1, y, formatted, ha="right", size=10, weight="bold")
    if qc["flags"]:
        summary.text(0, 0.24, fill(" ".join(qc["flags"]), 75), size=8,
                     va="top", linespacing=1.4)
    return _save(fig, output_path)


def save_belt_qc_figure(resp, summary, masks, output_path, *, belt_states=None):
    """Show the measured belt signal, sensor loss and cycle descriptives."""
    fig, (spectrum, trace, slow, card) = _page(
        "Respiratory belt", ("Belt spectrum", "Breath timing", "Breath variation", "Recording quality"))
    f, psd = _spectrum(resp)
    low, high = resp.qc.get("band_hz", (0.05, 0.50))
    spectrum.plot(f, psd, color=slate, lw=1.4)
    spectrum.axvspan(low, high, color=teal, alpha=0.12, label="Respiratory band")
    spectrum.set(xlim=(0, min(resp.sampling_rate_hz/2, max(1., high*1.2))),
                 xlabel="Frequency (Hz)", ylabel="Belt power density (native units²/Hz)")
    _add_bpm_axis(spectrum)
    spectrum.legend(frameon=False, fontsize=8)
    t = resp.time_s
    raw = resp.raw_pe_mm
    baseline = np.median(raw[np.isfinite(raw)]) if np.isfinite(raw).any() else 0.0
    trace.plot(t, raw - baseline, color="#a2acb6", lw=0.8, label="Raw belt (centred)")
    if belt_states is None:
        trace.plot(t, resp.respiration_mm, color=teal, lw=1.2, label="Filtered")
        p = resp.peaks_idx
        trace.scatter(t[p], resp.respiration_mm[p], color=teal, s=10, label="Peaks")
        zoom_series = (raw - baseline, resp.respiration_mm)
    else:
        contour = belt_states.cleaned - baseline
        trace.plot(belt_states.time_s, contour, color=teal, lw=1.2, label="Chest-wall contour")
        on_clock = np.interp(t, belt_states.time_s, contour, left=np.nan, right=np.nan)
        for indices, colour, label in ((resp.peaks_idx, teal, "Timing peaks"),
                                       (resp.troughs_idx, orange, "Timing troughs")):
            trace.scatter(t[indices], on_clock[indices], color=colour, s=10, label=label, zorder=3)
        for context, colour, label in (("peak_dwell", teal, "Peak dwell"),
                                        ("trough_dwell", orange, "Trough dwell")):
            runs = belt_states.runs.loc[belt_states.runs.context == context]
            spans = list(zip(runs.start_s, runs.duration_s))
            if spans:
                trace.broken_barh(spans, (0, 1), transform=trace.get_xaxis_transform(),
                                  zorder=0, facecolor=colour, alpha=0.13, label=label)
        zoom_series = (raw - baseline, on_clock)
    _shade(trace, t, resp.sampling_rate_hz, masks["rail_clipped"], "Rail clipping", clipped=True)
    _shade(trace, t, resp.sampling_rate_hz, ~masks["observed"] | masks["loose_belt"], "Sensor loss")
    z0, z1, zoomed = _zoom_window(t, masks["observed"], priority_mask=masks["rail_clipped"])
    trace.set(xlabel="Recording time (s)", ylabel="Belt signal (native units)")
    _apply_zoom(trace, slow, t, zoom_series, z0, z1, zoomed,
                legend_headroom=0.38 if belt_states is not None else 0.28)
    trace.legend(loc="upper left", frameon=False, ncol=3, fontsize=8)
    slow.plot(t, resp.rv_amp, color=teal, lw=1.3, label="RV")
    right = slow.twinx()
    right.plot(t, resp.rvt, color=orange, lw=1.1, label="RVT")
    slow.set(xlim=(t[0], t[-1]), xlabel="Recording time (s)", ylabel="Rolling SD (native units)")
    slow.yaxis.label.set_color(teal)
    right.set_ylabel("Excursion / duration (native units/s)", color=orange)
    right.spines["top"].set_visible(False)
    handles = slow.lines + right.lines
    labels = ["RV", "RVT"]
    if zoomed:
        zoom_patch = [pt for pt in slow.patches if pt.get_label() == "Zoom window"]
        if zoom_patch:
            handles = handles + zoom_patch[:1]
            labels = labels + ["60 s zoom"]
    slow.legend(handles, labels, frameon=False, fontsize=8)
    rows = [
        ("Median cycle rate (breaths/min)", summary.get("cycle_rate_median_bpm"), ".1f"),
        ("Duration CV", summary.get("duration_cv"), ".2f"),
        ("Duration RMSSD (s)", summary.get("duration_rmssd_s"), ".2f"),
        ("Median absolute log depth ratio", summary.get("amp_lsd"), ".3f"),
        ("Clipped samples in observed time", summary.get("clip_fraction"), ".1%"),
        ("Depth valid", summary.get("depth_valid"), ""),
        ("Polarity known", summary.get("polarity_known"), ""),
    ]
    if belt_states is not None:
        rows.extend([(
            "Peak dwell share", belt_states.summary["peak_dwell_fraction"], ".1%"
        ), (
            "Trough dwell share", belt_states.summary["trough_dwell_fraction"], ".1%"
        )])
    _card(card, rows)
    return _save(fig, output_path)


def save_airflow_qc_figure(airflow_result, output_path):
    """Show the direct flow trace, cycle timing, pauses and recording quality."""
    from scipy.signal import welch

    t = np.asarray(airflow_result["time_s"], dtype=float)
    fs = airflow_result["fs"]
    masks = airflow_result["masks"]
    observed = np.asarray(masks["observed"], bool)
    clipped = np.asarray(masks["rail_clipped"], bool)
    flat = np.asarray(masks["flatline"], bool)
    flow = np.where(observed, airflow_result["flow"], np.nan)
    breaths = airflow_result["breaths"]
    summary, qc = airflow_result["summary"], airflow_result["qc"]
    unit = airflow_result["units"]
    fig, (spectrum, trace, timing, card) = _page(
        "Direct airway flow", ("Airflow spectrum", "Breath timing", "Breath-by-breath timing", "Recording quality"))

    # Pool spectra on the same frequency grid without joining stretches across sensor loss.
    nfft = min(len(t), max(4, round(64 * fs)))
    powers, lengths = [], []
    for a, b in _runs(np.isfinite(flow) & ~clipped & ~flat):
        if b - a >= 4:
            freq, psd = welch(flow[a:b], fs=fs, nperseg=min(nfft, b-a), nfft=nfft)
            powers.append(psd)
            lengths.append(b-a)
    if powers:
        spectrum.plot(freq, np.average(powers, axis=0, weights=lengths), color=slate, lw=1.4)
    spectrum.axvspan(0.05, 0.60, color=teal, alpha=0.12, label="Respiratory band")
    spectrum.set(xlim=(0, min(1, fs/2)), xlabel="Frequency (Hz)", ylabel=f"Flow power density [({unit})²/Hz]")
    _add_bpm_axis(spectrum)
    spectrum.legend(frameon=False, fontsize=8)

    trace.plot(t, flow, color=slate, lw=1, label="Airflow")
    trace.axhline(0, color=slate, lw=0.7, ls="--")
    for column, colour, label in (("insp_peak_s", teal, "Inspiratory peaks"), ("exp_peak_s", orange, "Expiratory peaks")):
        times = breaths[column].to_numpy(float)
        trace.scatter(times, np.interp(times, t, flow, left=np.nan, right=np.nan), color=colour, s=12, label=label)
    for key, colour, label in (("inh_pause", teal, "Inspiratory pause"), ("exp_pause", orange, "Expiratory pause")):
        spans = [(t[a] - 0.5/fs, (b-a)/fs) for a, b in _runs(observed & masks[key])]
        if spans:
            trace.broken_barh(spans, (0, 1), transform=trace.get_xaxis_transform(), zorder=0,
                              facecolor=colour, alpha=0.13, label=label)
    _shade(trace, t, fs, clipped, "Rail clipping", clipped=True)
    _shade(trace, t, fs, flat, "Flatline")
    z0, z1, zoomed = _zoom_window(t, observed, priority_mask=clipped | flat)
    _apply_zoom(trace, timing, t, (flow,), z0, z1, zoomed, legend_headroom=0.38)
    trace.set(xlabel="Recording time (s)", ylabel=f"Linearised flow ({unit})")
    trace.legend(loc="upper left", frameon=False, fontsize=8, ncol=3)

    centre = (breaths.start_s.to_numpy(float) + breaths.end_s.to_numpy(float)) / 2
    duration = breaths.duration_s.to_numpy(float)
    pause_share = np.divide(breaths.exp_pause_s.to_numpy(float), duration,
                            out=np.full(len(duration), np.nan), where=duration > 0)
    timing.scatter(centre, breaths.duty_cycle.to_numpy(float), s=12, color=teal, label="Duty cycle (Ti/Ttot)")
    timing.scatter(centre, pause_share, s=12, color=orange, label="Expiratory pause share")
    timing.set(xlim=(t[0], t[-1]), ylim=(0, 1), xlabel="Recording time (s)", ylabel="Fraction of cycle")
    timing.legend(loc="upper left", frameon=False, fontsize=8)

    rows = [
        ("Median rate (breaths/min)", summary.get("cycle_rate_median_bpm"), ".1f"),
        ("Duty cycle (Ti/Ttot)", summary.get("duty_cycle_median"), ".2f"),
        ("I:E", summary.get("ie_ratio_median"), ".2f"),
        ("tPTIF/Ti", summary.get("tptif_ti_median"), ".2f"),
        ("tPTEF/Te", summary.get("tptef_te_median"), ".2f"),
        ("Inspiratory flatness (Qmean/Qpeak)", summary.get("flatness_in_median"), ".2f"),
        ("Expiratory pause share", summary.get("exp_pause_frac_median"), ".1%"),
        ("Amplitude variability (amp_lsd)", summary.get("amp_lsd"), ".3f"),
    ]
    if summary.get("calibrated"):
        rows.extend([("VT (L)", summary.get("vt_median_l"), ".2f"),
                     ("VE (L/min)", summary.get("ve_l_min"), ".2f")])
    _card(card, rows, qc.get("status"), qc.get("flags"))
    return _save(fig, output_path)


def save_fuse_qc_figure(fused_df, summary, output_path):
    """Plot complete fused breaths on their acquisition clock, retaining gaps."""
    fig, (timeline, hist, coverage, card) = _page(
        "Fused respiratory cycles", ("Breathing rate", "Breath durations", "Sensor coverage", "Fused timing"))
    cycles = fused_df.sort_values("start_s")
    sources = (("belt", teal), ("mri", orange))
    labels = ["Belt", "MRI"]
    if len(cycles):
        n_bins = min(50, max(5, int(np.ceil(np.sqrt(len(cycles))))))
        edges = np.histogram_bin_edges(cycles.duration_s.to_numpy(float), bins=n_bins)
        changes = cycles.segment.ne(cycles.segment.shift())
        for t in cycles.loc[changes, "start_s"].iloc[1:]:
            timeline.axvline(t, color=slate, ls="--", lw=0.8, alpha=0.5)
        for level, (source, color) in enumerate(sources):
            selected = cycles[cycles.source == source]
            if selected.empty:
                continue
            centre = (selected.start_s + selected.end_s) / 2
            timeline.scatter(centre, selected.inst_rate_bpm, color=color, s=13, label=labels[level])
            hist.hist(selected.duration_s, bins=edges, color=color, histtype="step",
                      linewidth=1.6, label=labels[level])
            coverage.broken_barh(list(zip(selected.start_s, selected.duration_s)),
                                 (level-0.25, 0.5), facecolor=color, linewidth=0)
        timeline.legend(frameon=False, fontsize=8)
        hist.legend(frameon=False, fontsize=8)
        timeline.set_xlim(cycles.start_s.min(), cycles.end_s.max())
        coverage.set_xlim(timeline.get_xlim())
    else:
        timeline.text(0.5, 0.5, "No complete cycles", ha="center", transform=timeline.transAxes)
    timeline.set(xlabel="Scan time (s)", ylabel="Instantaneous rate (breaths/min)")
    hist.set(xlabel="Cycle duration (s)", ylabel="Breaths")
    coverage.set(xlabel="Scan time (s)", ylim=(1.55, -0.55), yticks=[0, 1], yticklabels=labels)
    _card(card, [
        ("Belt share of cycles", summary.get("belt_share"), ".1%"),
        ("MRI share of cycles", summary.get("mri_share"), ".1%"),
        ("Sensor switches", summary.get("n_sensor_switches"), ""),
        ("Median cycle rate (breaths/min)", summary.get("cycle_rate_median_bpm"), ".1f"),
        ("Duration CV", summary.get("duration_cv"), ".2f"),
        ("Duration RMSSD (s)", summary.get("duration_rmssd_s"), ".2f"),
        ("Depth metrics", "Available" if summary.get("depth_valid") else "Withheld", ""),
    ])
    return _save(fig, output_path)


def save_motion_qc_figure(decensor_result, summary, tr_s, threshold_mm, output_path, *, raw_threshold_mm=None):
    """Compare FD and padded censor decisions on the evaluated volume midpoints."""
    fig, (trace, hist, bar, card) = _page(
        "Motion decensoring", ("Power framewise displacement", "FD distribution",
                               "Censor decisions", "Motion summary"))
    frame = np.asarray(decensor_result["frame"])
    raw = np.asarray(decensor_result["raw_fd_mm"])
    adjusted = np.asarray(decensor_result["adjusted_fd_mm"])
    censored = np.asarray(decensor_result["raw_censored"], bool)
    after = np.asarray(decensor_result["adjusted_censored"], bool)
    rescued = censored & ~after
    raw_thresh = float(threshold_mm if raw_threshold_mm is None else raw_threshold_mm)
    adj_thresh = float(threshold_mm)
    t = (frame + 0.5) * tr_s
    # Regression methods can leave unevaluated frames between reference segments.
    breaks = np.flatnonzero(np.diff(frame) != 1) + 1
    tx = np.insert(t, breaks, np.nan)
    for y, colour, label in ((raw, slate, "Raw"), (adjusted, teal, "Adjusted")):
        trace.plot(tx, np.insert(y.astype(float), breaks, np.nan), color=colour, lw=1, label=label)
    if np.isclose(raw_thresh, adj_thresh):
        trace.axhline(adj_thresh, color=slate, ls="--", lw=0.9, label="Threshold")
    else:
        trace.axhline(raw_thresh, color=slate, ls="--", lw=0.9, label=f"Raw thr ({raw_thresh:g})")
        trace.axhline(adj_thresh, color=teal, ls=":", lw=1.0, label=f"Adj thr ({adj_thresh:g})")
    trace.scatter(t[rescued], adjusted[rescued], color=orange, s=9, label="Rescued")
    trace.set(xlabel="Volume midpoint (s)", ylabel="Power FD (mm)")
    trace.legend(frameon=False, fontsize=8, ncol=2)
    if len(raw):
        bins = np.histogram_bin_edges(np.r_[raw, adjusted], bins=35)
        for y, colour, label in ((raw, slate, "Raw"), (adjusted, teal, "Adjusted")):
            hist.hist(y, bins=bins, histtype="step", lw=1.6, color=colour, label=label)
        hist.set_yscale("log")
        hist.legend(frameon=False, fontsize=8)
    hist.set(xlabel="Power FD (mm)", ylabel="Volumes (log scale)")
    bar.bar(["Raw censored", "Adjusted censored", "Rescued"], [censored.sum(), after.sum(), rescued.sum()],
            color=[slate, teal, orange], width=0.6)
    bar.set_ylabel("Evaluated volumes")
    thresh_row = (
        ("Censor threshold (mm)", adj_thresh, ".3f" if adj_thresh < 0.1 else ".2f")
        if np.isclose(raw_thresh, adj_thresh)
        else ("Raw / adjusted threshold (mm)", f"{raw_thresh:g} / {adj_thresh:g}", "")
    )
    _card(card, [
        ("Adjustment method", summary.get("method"), ""),
        ("Evaluated volumes", len(raw), ""),
        thresh_row,
        ("Mean FD reduction (mm)", raw.mean() - adjusted.mean() if len(raw) else None, ".3f"),
        ("Median FD reduction (mm)", np.median(raw) - np.median(adjusted) if len(raw) else None, ".3f"),
        ("Relative decrease in censored volumes", 1 - after.sum()/censored.sum() if censored.any() else None, ".1%"),
    ])
    return _save(fig, output_path)


def save_chpi_qc_figure(chpi_dict, qc_dict, summary, output_path):
    """Plot cHPI respiratory timing, pose support and the movement used for QC."""
    from scipy.signal import welch
    from .breaths import detect_turning_points

    wave = np.asarray(chpi_dict["wave"], dtype=float)
    fs = float(chpi_dict.get("fs", chpi_dict.get("sampling_rate_hz", 4.0)))
    t = np.asarray(chpi_dict.get("time_s", np.arange(len(wave)) / fs), dtype=float)
    observed = np.asarray(chpi_dict["observed"], dtype=bool)
    fidget = np.asarray(chpi_dict.get("fidget", chpi_dict.get("motion_spike_mask")), dtype=bool)
    quiet = np.asarray(chpi_dict.get("quiet", chpi_dict.get("valid")), dtype=bool)
    usable = quiet & observed & ~fidget & np.isfinite(wave)
    wave = np.where(observed, wave, np.nan)

    fig, (spectrum, trace, motion, card) = _page(
        "Active-coil respiratory motion", ("Whitened respiratory spectrum", "Breath timing",
                                           "Head motion", "Recording quality"))
    rate = qc_dict.get("dominant_rate_bpm", chpi_dict.get("dominant_rate_bpm"))
    freq, power = chpi_dict.get("spec_freqs"), chpi_dict.get("spec_power")
    if freq is None or power is None:
        # Pool contiguous quiet intervals on a common grid. Weight by interval
        # length and remove a 1/f power background before displaying the band.
        nfft = max(4, round(64 * fs))
        power = np.zeros(nfft // 2 + 1)
        freq = np.fft.rfftfreq(nfft, d=1/fs)
        for a, b in _runs(usable):
            if b - a >= 4:
                _, psd = welch(wave[a:b], fs=fs, nperseg=min(nfft, b-a), nfft=nfft)
                power += (b-a) * psd
        power *= freq
    freq, power = np.asarray(freq), np.asarray(power)
    band = (freq >= 0.07) & (freq <= 0.60) & np.isfinite(power)
    if band.any() and np.max(power[band]) > 0:
        spectrum.plot(freq[band], power[band] / np.max(power[band]), color=teal, lw=1.4)
    if rate is not None and np.isfinite(rate):
        spectrum.axvline(rate / 60, color=slate, ls="--", lw=1.1, label="Dominant cycle rate")
        spectrum.legend(frameon=False, fontsize=8)
    spectrum.set(xlim=(0.07, 0.60), xlabel="Frequency (Hz)", ylabel="Whitened power / in-band maximum")
    _add_bpm_axis(spectrum)

    trace.plot(t, wave, color=teal, lw=1.2)
    peaks, _ = detect_turning_points(wave, t, fs, observed=usable)
    trace.scatter(t[peaks], wave[peaks], s=10, color=slate, label="Peaks")
    trimmed = observed & ~fidget & ~np.isfinite(wave)
    if trimmed.any():
        spans = [(t[a] - 0.5/fs, (b-a)/fs) for a, b in _runs(trimmed)]
        trace.broken_barh(spans, (0, 1), transform=trace.get_xaxis_transform(), zorder=0,
                          facecolor="#d5dce2", edgecolor="none", alpha=0.45, label="Filter trim")
    _shade(trace, t, fs, fidget & observed, "Fidget", clipped=True)
    _shade(trace, t, fs, ~observed, "Pose gap")
    trace.set(xlabel="Recording time (s)", ylabel="Respiratory waveform (a.u.)")

    speed = chpi_dict.get("speed_mm_s")
    if speed is None:
        # A standardised waveform derivative is a proxy, with no mm/s calibration.
        change = np.full(wave.shape, np.nan)
        for a, b in _runs(np.isfinite(wave)):
            if b-a >= 2:
                change[a:b] = np.abs(np.gradient(wave[a:b]))
        motion.plot(t, change, color=slate, lw=1, label="Waveform change")
        motion.set_ylabel("Absolute change (a.u./sample)")
    else:
        motion.plot(t, np.where(observed, speed, np.nan), color=slate, lw=1, label="Translation speed")
        fidget_thresh = chpi_dict.get("fidget_trans_mm_s", 2.0)
        motion.axhline(fidget_thresh, color=orange, ls="--", lw=1,
                       label=f"Fidget threshold ({fidget_thresh:g} mm/s)")
        motion.set_ylabel("Translation speed (mm/s)")
    z0, z1, zoomed = _zoom_window(t, observed, priority_mask=fidget | ~observed)
    _apply_zoom(trace, motion, t, (wave,), z0, z1, zoomed)
    trace.legend(loc="upper left", frameon=False, fontsize=8, ncol=3)
    motion.set(xlim=(t[0], t[-1]), xlabel="Recording time (s)")
    bottom, top = motion.get_ylim()
    motion.set_ylim(bottom, top + 0.18 * (top - bottom))
    motion.legend(loc="upper left", frameon=False, fontsize=8, ncol=2)

    prom = qc_dict.get("spectral_prominence", chpi_dict.get("spectral_prominence"))
    if prom is None or not np.isfinite(prom):
        prom_disp = None
    elif prom > 999:
        prom_disp = ">999×"
    else:
        prom_disp = f"{prom:.1f}×"
    raw_pol = chpi_dict.get("polarity_known", qc_dict.get("polarity", summary.get("polarity_known")))
    pol_disp = {
        "false": "Uncalibrated",
        "approximate": "ECG-aligned (approx.)",
        "ambiguous": "Ambiguous",
        "true": "Known",
    }.get(str(raw_pol).lower(), str(raw_pol))
    _card(card, [
        ("Dominant cycle rate (breaths/min)", rate, ".1f"),
        ("1/f spectral guard (breaths/min)", qc_dict.get("spectral_guard_bpm", chpi_dict.get("spectral_guard_bpm")), ".1f"),
        ("Spectral prominence", prom_disp, ""),
        ("Valid coverage", qc_dict.get("coverage_frac"), ".1%"),
        ("Fidget time", fidget.mean(), ".1%"),
        ("Motion method", chpi_dict.get("method", qc_dict.get("method", "pitch_ap")), ""),
        ("Polarity", pol_disp, ""),
        ("Complete cycles", summary.get("n_breaths"), ""),
    ], qc_dict.get("status"), flags=qc_dict.get("flags"))
    return _save(fig, output_path)


def save_meg_qc_figure(resp_dict, qc_dict, summary, output_path):
    """Show ECG-derived breathing and RR spectra on the same 4-Hz feature clock."""
    from .breaths import detect_turning_points
    from .meg import FS_FEAT, _rate_spectra

    if resp_dict.get("source") == "chpi":
        return save_chpi_qc_figure(resp_dict, qc_dict, summary, output_path)

    fig, (spectrum, trace, heart, card) = _page(
        "ECG-derived respiration", ("Whitened respiratory spectra", "Breath timing",
                                    "Heart rate", "Recording quality"))
    wave = np.asarray(resp_dict["wave"])
    hr = np.asarray(resp_dict["hr_bpm"])
    valid = np.asarray(resp_dict["valid"], bool)
    t = np.arange(len(wave)) / FS_FEAT
    rr = resp_dict.get("rr")
    if rr is None:
        rr = np.divide(60., hr, out=np.full(len(hr), np.nan), where=hr > 0)
    for values, colour, label in ((wave, teal, "ECG respiration"), (rr, orange, "RSA (RR interval)")):
        values = np.asarray(values)
        if not any(b-a >= 4 for a, b in _runs(np.isfinite(values))):
            continue
        f, white, _ = _rate_spectra([values])
        band = (f >= 0.07) & (f <= 0.6)
        peak_power = np.max(white[band])
        if peak_power > 0:
            spectrum.plot(f[band], white[band]/peak_power, color=colour, lw=1.4, label=label)
    frequency = resp_dict.get("f_resp")
    if frequency is not None and np.isfinite(frequency):
        spectrum.axvline(frequency, color=slate, ls="--", lw=1, label="Dominant rate")
    spectrum.set(xlabel="Frequency (Hz)", ylabel="Whitened power / in-band maximum", xlim=(0.06, 0.61))
    _add_bpm_axis(spectrum)
    if spectrum.lines:
        spectrum.legend(frameon=False, fontsize=8)
    trace.plot(t, wave, color=teal, lw=1.2)
    peaks, _ = detect_turning_points(wave, t, FS_FEAT, observed=valid)
    trace.scatter(t[peaks], wave[peaks], s=10, color=slate, label="Peaks")
    trace.set(xlabel="Recording time (s)", ylabel="Respiratory waveform (a.u.)")
    heart.plot(t, hr, color=orange, lw=1.2)
    heart.set(xlabel="Recording time (s)", ylabel="Heart rate (beats/min)")
    blackout = ~np.isfinite(wave) | ~np.isfinite(hr)
    z0, z1, zoomed = _zoom_window(t, ~blackout)
    for ax in (trace, heart):
        _shade(ax, t, FS_FEAT, blackout, "Unobserved")
    _apply_zoom(trace, heart, t, (wave,), z0, z1, zoomed, legend_headroom=0.22)
    trace.legend(loc="upper left", frameon=False, fontsize=8, ncol=2)
    heart.set_xlim(t[0], t[-1])
    if blackout.any() or zoomed:
        bottom, top = heart.get_ylim()
        heart.set_ylim(bottom, top + 0.16 * (top - bottom))
        heart.legend(loc="upper left", frameon=False, fontsize=8, ncol=2)
    _card(card, [
        ("Dominant rate (breaths/min)", qc_dict.get("dominant_rate_bpm"), ".1f"),
        ("Morphology rate (breaths/min)", resp_dict.get("rate_morph_bpm"), ".1f"),
        ("RSA rate (breaths/min)", resp_dict.get("rate_rsa_bpm"), ".1f"),
        ("Polarity confidence", qc_dict.get("polarity_confidence"), ".2f"),
        ("Ambiguous polarity", qc_dict.get("polarity_ambiguous"), ""),
        ("Beat-time coverage", qc_dict.get("coverage_frac"), ".1%"),
        ("Good beats", qc_dict.get("frac_good_beats"), ".1%"),
        ("Complete cycles", summary.get("n_breaths"), ""),
    ], qc_dict.get("status"), flags=qc_dict.get("flags"))
    return _save(fig, output_path)


def save_comparison_figure(
    primary_time_s,
    primary_wave,
    reference_time_s,
    reference_wave,
    output_path,
    *,
    primary_label="Neuroimaging",
    reference_label="Belt",
    tr_s=None,
    highlight_mask=None,
    highlight_label="Clipped / flagged",
    max_lag_s=8.0,
    align_polarity=True,
    window_s=60.0,
    title="Respiratory waveform comparison",
):
    # Line up a neuroimaging-derived respiratory trace directly against a reference belt or capnogram.
    from scipy.signal import find_peaks, welch

    t1 = np.asarray(primary_time_s, dtype=float)
    y1 = np.asarray(primary_wave, dtype=float)
    t2 = np.asarray(reference_time_s, dtype=float)
    y2 = np.asarray(reference_wave, dtype=float)
    lo = max(float(t1[0]), float(t2[0]))
    hi = min(float(t1[-1]), float(t2[-1]))
    if not hi > lo:
        raise ValueError("Primary and reference clocks do not overlap")
    from scipy.interpolate import CubicSpline

    dt = min(max(min(float(np.median(np.diff(t1))), float(np.median(np.diff(t2)))), 0.05), 0.1)
    fs = 1.0 / dt
    grid = np.arange(lo, hi, dt)
    obs1 = np.isfinite(y1)
    obs2 = np.isfinite(y2)
    g1 = CubicSpline(t1[obs1], y1[obs1])(grid) if obs1.sum() >= 4 else (
        np.interp(grid, t1[obs1], y1[obs1]) if obs1.sum() >= 2 else np.full_like(grid, np.nan)
    )
    g2 = CubicSpline(t2[obs2], y2[obs2])(grid) if obs2.sum() >= 4 else (
        np.interp(grid, t2[obs2], y2[obs2]) if obs2.sum() >= 2 else np.full_like(grid, np.nan)
    )
    # Preserve true interior NaN dropouts from either series on the common grid.
    m1 = np.interp(grid, t1, obs1.astype(float)) > 0.5
    m2 = np.interp(grid, t2, obs2.astype(float)) > 0.5
    valid = m1 & m2 & np.isfinite(g1) & np.isfinite(g2)
    if valid.sum() < 10:
        raise ValueError("Insufficient overlapping finite samples for waveform comparison")
    z1 = (g1 - np.mean(g1[valid])) / max(float(np.std(g1[valid])), 1e-12)
    z2 = (g2 - np.mean(g2[valid])) / max(float(np.std(g2[valid])), 1e-12)
    z1[~valid] = np.nan
    z2[~valid] = np.nan

    # Cross-correlation across [-max_lag_s, +max_lag_s] on valid overlapping samples.
    max_shift = min(int(round(max_lag_s * fs)), max(1, len(grid) // 4))
    shifts = np.arange(-max_shift, max_shift + 1)
    lags_s = shifts / fs
    xcorr = np.full(len(shifts), np.nan)
    for k, sh in enumerate(shifts):
        if sh == 0:
            a, b = z1, z2
        elif sh > 0:
            a, b = z1[sh:], z2[:-sh]
        else:
            a, b = z1[:sh], z2[-sh:]
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() >= 10:
            xcorr[k] = float(np.corrcoef(a[ok], b[ok])[0, 1])
    zero_idx = int(max_shift)
    r_zero = float(xcorr[zero_idx]) if np.isfinite(xcorr[zero_idx]) else np.nan
    best_idx = int(np.nanargmax(np.abs(xcorr))) if np.isfinite(xcorr).any() else zero_idx
    r_best = float(xcorr[best_idx]) if np.isfinite(xcorr[best_idx]) else np.nan
    best_lag_s = float(lags_s[best_idx])
    sign = -1 if (align_polarity and np.isfinite(r_zero) and r_zero < 0) else 1
    z1_plot = sign * z1
    r_zero_disp = sign * r_zero if np.isfinite(r_zero) else np.nan

    # Peak agreement within 0.6 s on valid samples.
    dist = max(1, int(round(1.5 * fs)))
    p1 = find_peaks(np.nan_to_num(z1_plot, nan=0.0), distance=dist, prominence=0.3)[0]
    p2 = find_peaks(np.nan_to_num(z2, nan=0.0), distance=dist, prominence=0.3)[0]
    p1 = p1[valid[p1]]
    p2 = p2[valid[p2]]
    matched_err = []
    used = set()
    for idx in p2:
        if not len(p1):
            break
        errs = np.abs(grid[p1] - grid[idx])
        best_j = int(np.argmin(errs))
        if errs[best_j] <= 0.6 and best_j not in used:
            used.add(best_j)
            matched_err.append(float(errs[best_j]))
    n_match = len(matched_err)
    f1 = (2 * n_match / (len(p1) + len(p2))) if (len(p1) + len(p2)) else np.nan
    mae_s = float(np.median(matched_err)) if matched_err else np.nan

    prio = None
    if highlight_mask is not None:
        hm = np.asarray(highlight_mask, dtype=bool)
        if hm.shape == t2.shape:
            prio = np.interp(grid, t2, hm.astype(float)) > 0.5
        elif hm.shape == t1.shape:
            prio = np.interp(grid, t1, hm.astype(float)) > 0.5
    z0, z1_end, zoomed = _zoom_window(grid, valid, priority_mask=prio, window_s=window_s)

    fig, (overlay, spectrum, lag_ax, card) = _page(
        title,
        ("Aligned waveforms", "Overlaid spectra", "Cross-correlation by lag", "Agreement summary"),
    )
    if zoomed:
        overlay.set_title(f"A   Aligned waveforms ({z1_end - z0:.0f} s zoom: {z0:.0f}–{z1_end:.0f} s)",
                          loc="left", fontweight="bold", fontsize=12, pad=10)
    overlay.plot(grid, z2, color=teal, lw=1.4, label=reference_label)
    p_lbl = f"{primary_label} (sign-flipped)" if sign < 0 else primary_label
    overlay.plot(grid, z1_plot, color=orange, lw=1.3, alpha=0.9, label=p_lbl)
    if len(p2):
        overlay.scatter(grid[p2], z2[p2], color=teal, s=12, zorder=4)
    if len(p1):
        overlay.scatter(grid[p1], z1_plot[p1], color=orange, s=12, zorder=4)
    if prio is not None and prio.any():
        _shade(overlay, grid, fs, prio, highlight_label, clipped=True)
    overlay.set_xlim(z0, z1_end)
    in_w = (grid >= z0) & (grid <= z1_end) & valid
    if in_w.any():
        vals = np.concatenate((z1_plot[in_w], z2[in_w]))
        lo_y, hi_y = float(np.min(vals)), float(np.max(vals))
        sp = max(hi_y - lo_y, 1e-6)
        overlay.set_ylim(lo_y - 0.1 * sp, hi_y + 0.25 * sp)
    overlay.set(xlabel="Scan time (s)", ylabel="Standardised waveform (z)")
    overlay.legend(loc="upper left", frameon=False, fontsize=8, ncol=3)

    # Panel B: normalized Welch spectra in [0, 0.8 Hz]
    nperseg = min(int(valid.sum()), max(16, int(round(64 * fs))))
    f_w, psd2 = welch(np.nan_to_num(z2, nan=0.0), fs=fs, nperseg=nperseg)
    _, psd1 = welch(np.nan_to_num(z1_plot, nan=0.0), fs=fs, nperseg=nperseg)
    band = (f_w >= 0.07) & (f_w <= 0.60)
    rate1 = rate2 = None
    if band.any():
        if psd2[band].max() > 0:
            spectrum.plot(f_w[band], psd2[band] / psd2[band].max(), color=teal, lw=1.5, label=reference_label)
            rate2 = float(60 * f_w[band][np.argmax(psd2[band])])
        if psd1[band].max() > 0:
            spectrum.plot(f_w[band], psd1[band] / psd1[band].max(), color=orange, lw=1.4, ls="-", label=primary_label)
            rate1 = float(60 * f_w[band][np.argmax(psd1[band])])
    if tr_s is not None and np.isfinite(tr_s) and tr_s > 0:
        nyq = 0.5 / tr_s
        if 0.07 <= nyq <= 0.60:
            spectrum.axvline(nyq, color=slate, ls="--", lw=1.1, label="Volume Nyquist")
    spectrum.set(xlim=(0.06, 0.60), xlabel="Frequency (Hz)", ylabel="Normalised power")
    _add_bpm_axis(spectrum)
    spectrum.legend(frameon=False, fontsize=8)

    # Panel C: cross-correlation vs lag
    lag_ax.plot(lags_s, sign * xcorr, color=slate, lw=1.4)
    lag_ax.axvline(0.0, color=teal, ls="--", lw=1.0, label="Zero lag")
    lag_ax.axvline(best_lag_s, color=orange, ls=":", lw=1.2, label=f"Peak lag ({best_lag_s:+.2f} s)")
    lag_ax.axhline(0.0, color="#c8cfd6", lw=0.8)
    lag_ax.set(xlim=(-max_lag_s, max_lag_s), ylim=(-1.05, 1.05),
               xlabel=f"Lag ({primary_label} relative to {reference_label}, s)", ylabel="Correlation (r)")
    lag_ax.legend(frameon=False, fontsize=8)

    _card(card, [
        ("Zero-lag correlation (aligned)", r_zero_disp, ".3f"),
        ("Peak lag-aligned correlation", abs(r_best) if np.isfinite(r_best) else None, ".3f"),
        ("Peak cross-correlation lag (s)", best_lag_s, "+.2f"),
        ("Polarity sign applied", "Inverted (-1)" if sign < 0 else "Unchanged (+1)", ""),
        ("Breath-peak F1 (within 0.6 s)", f1, ".3f"),
        ("Median peak timing error (s)", mae_s, ".2f"),
        (f"{reference_label} / {primary_label} rate (bpm)",
         f"{rate2:.1f} / {rate1:.1f}" if (rate1 is not None and rate2 is not None) else None, ""),
    ])
    return _save(fig, output_path)


def save_simulation_figure(sim, output_path):
    """Plot the coupled sensor recordings on their native clocks."""
    ink = "#334155"
    fig = Figure(figsize=(10, 7.8), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(5, 1, sharex=True)
    time, params = sim["time_s"], sim["params"]
    flow, belts, pressure, mri, ecg = axes
    flow.axhline(0, color=ink, alpha=.5, ls="--", lw=.65)
    flow.plot(time, sim["flow_l_s"], color=teal, lw=1)
    offset = np.median(sim["rip_volume"]) - np.median(sim["ac_belt"])
    belts.plot(time, sim["rip_volume"], color=teal, lw=1.25, label="DC RIP")
    if "rip_chest_volume" in sim and "rip_abdomen_volume" in sim:
        belts.plot(time, sim["rip_chest_volume"], color="#64748b", lw=.75, ls="--",
                   alpha=.8, label="Ribcage")
        belts.plot(time, sim["rip_abdomen_volume"], color="#0284c7", lw=.75, ls=":",
                   alpha=.85, label="Abdomen")
    belts.plot(time, sim["ac_belt"] + offset, color=orange, lw=.85, label="AC belt (median aligned)")
    pressure.plot(time, sim["nasal_pressure"], color=teal, lw=.95)
    mri.plot(sim["mri_subtr_time_s"], sim["mri_subtr_pe_mm"], color=teal, lw=1.2, label="Sub-TR shots")
    mri.plot(sim["mri_vol_time_s"], sim["mri_vol_pe_mm"], "o--", color=orange, lw=.85,
             ms=3, label="Once per volume")
    ecg.plot(sim["ecg_time_s"], sim["ecg"], color=ink, lw=.65)

    for ax, heading, units in zip(
        axes, ("Airway flow", "Chest expansion", "Nasal cannula pressure",
               "MRI phase-encoding displacement", "Chest ECG"),
        ("L/s", "L or a.u.", "a.u.", "mm", "a.u."), strict=True,
    ):
        ax.set_title(heading, loc="left", color=ink, weight="bold", fontsize=11)
        ax.set_ylabel(units, color=ink, fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#aab3bf")
        ax.tick_params(labelsize=8, colors=ink)
    for ax in (belts, mri):
        ncols = 4 if (ax is belts and "rip_chest_volume" in sim) else 2
        ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncol=ncols, frameon=False, fontsize=8)

    # Label each event type once. Stagger nearby labels on the first panel.
    events = [(a, b, "Sigh", orange) for a, b in sim["sigh_windows_s"]]
    for key, label, colour in (("hold_intervals_s", "Hold", teal), ("loose_intervals_s", "Loose strap", ink)):
        events.extend((a, a+d, label, colour) for a, d in params[key])
    duration = params["duration_s"]
    labels = set()
    positions = []
    for start, end, label, colour in sorted(events):
        for ax in axes:
            ax.axvspan(start, end, color=colour, alpha=.09, lw=0, zorder=0)
        if label in labels:
            continue
        labels.add(label)
        x = np.clip((start + end) / (2 * duration), .045, .955)
        occupied = {lane for previous, lane in positions if abs(x - previous) < .11}
        level = next(lane for lane in range(3) if lane not in occupied)
        positions.append((x, level))
        flow.text(x, .98 - .19 * level, label, transform=flow.transAxes, ha="center",
                  va="top", color=colour, fontsize=8, weight="bold")
    if labels:
        ymin, ymax = flow.get_ylim()
        flow.set_ylim(ymin, ymax + (ymax - ymin) * .28)
    ecg.set(xlabel="Time (s)", xlim=(0, duration))
    return _save(fig, output_path)
