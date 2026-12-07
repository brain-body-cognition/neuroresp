"""Regression tests for evidence tiers, matched clocks, and waveform artefacts."""

import json

import numpy as np
import pandas as pd
import pytest
from scipy.signal import butter, sosfilt

from neuroresp import (
    EventResult,
    __version__,
    annotate_breaths,
    detect_events,
    to_harp_event_tables,
)
from neuroresp.events import EVENT_COLUMNS


def cycles(n=55):
    start = np.arange(n, dtype=float) * 4
    return pd.DataFrame({"start_s": start, "end_s": start + 4, "duration_s": 4.0, "excursion": 1.0})


def test_local_depth_isolation_and_taper():
    table = cycles()
    table["excursion"] = np.linspace(0.5, 2.5, len(table))
    table.loc[12, "excursion"] *= 2.1
    table.loc[32:36, "excursion"] *= [2.1, 1.75, 1.5, 1.27, 1.12]
    a = annotate_breaths(table)
    assert list(a.index[a.is_sigh]) == [12]
    assert a.in_burst.iloc[32:35].all()
    assert not a.in_burst.iloc[12]
    assert "is_sigh" not in table


def test_cycle_threshold_and_symmetric_slow_wave():
    table = cycles(90)
    table["excursion"] = 1 + 0.55 * np.cos(2 * np.pi * 0.03 * table.start_s)
    assert not annotate_breaths(table).in_burst.any()
    table["excursion"] = 1.0
    table.loc[9, "excursion"] = 1.8
    assert not annotate_breaths(table).is_sigh.any()
    assert annotate_breaths(table.rename(columns={"excursion": "vt_l"}), sensor="airflow").is_sigh.iloc[9]


def test_per_cycle_and_global_rail_censoring_preserve_timing():
    table = cycles(25)
    table.loc[10, "duration_s"] = 7
    table.loc[10, "end_s"] += 3
    table.loc[11:, ["start_s", "end_s"]] += 3
    fs = 20
    t = np.arange(110 * fs) / fs
    x = np.sin(2 * np.pi * 0.25 * t)
    for fraction in (0.0, 0.07):
        result = detect_events(
            x,
            fs,
            time_s=t,
            breaths=table,
            summary={"clip_fraction": fraction},
            clip_mask=(t >= 41) & (t < 42),
        )
        candidates = result.events.query("event_type=='sigh'")
        assert tuple(candidates.columns) == EVENT_COLUMNS
        assert list(candidates.censored_reason) == ["rail_clipping"]
        assert list(candidates.evidence_tier) == ["clipped_timing_only"]
        assert result.scores["depth_censored"] and result.scores["sigh_rate_per_min"] is None
        assert result.scores["burst_rate_per_min"] is None
        assert result.breaths.event_censored.sum() == (25 if fraction else 1)


def test_belt_flat_candidate_known_failure_and_ac_decay():
    fs = 30
    t = np.arange(100 * fs) / fs
    x = np.sin(2 * np.pi * t / 4)
    region = (t >= 40) & (t < 56)
    noise = np.random.default_rng(7).normal(0, 0.002, len(t))
    x += noise
    x[region] = noise[region]
    inputs = {"sensor": "ac_belt", "breaths": cycles(25), "summary": {}}
    candidate = detect_events(x, fs, **inputs)
    pauses = candidate.events.query("event_type=='pause_or_hold'")
    assert list(pauses.subtype) == ["flat_belt_candidate"]
    assert list(pauses.evidence_tier) == ["belt_only_unconfirmed"]
    assert candidate.scores["apnoea_index_per_hr"] is None
    loose = detect_events(x, fs, loose_mask=region, **inputs)
    assert not set(loose.events.event_type) & {"pause_or_hold", "apnoea_hypopnoea"}
    x[region] = 0
    freeze = detect_events(x, fs, **inputs)
    assert not set(freeze.events.event_type) & {"pause_or_hold", "apnoea_hypopnoea"}
    for hz in (0.05, 0.12):
        x[region] = 0.65 * np.exp(-2 * np.pi * hz * (t[region] - 40))
        decay = detect_events(x, fs, use_phrenic_model=True, **inputs)
        assert not set(decay.events.event_type) & {"pause_or_hold", "apnoea_hypopnoea"}


@pytest.mark.parametrize("corner_hz", [0.05, 0.12])
@pytest.mark.parametrize("sensor,fs", [("belt", 12.5), ("ac_belt", 50)])
def test_ac_hold_and_continuing_breaths_on_the_same_decay(corner_hz, sensor, fs):
    t = np.arange(int(108 * fs)) / fs
    noise = np.random.default_rng(81).normal(0, 0.002, len(t))
    window = (t >= 40) & (t < 55)
    # Arrest chest displacement at peak expansion for exactly 15 s.
    # Restart from the same phase, then pass the whole trace through a causal AC belt.
    phase_time = t - np.clip(t - 40, 0, 15)
    highpass = butter(1, corner_hz, fs=fs, btype="highpass", output="sos")
    hold = sosfilt(highpass, np.cos(2 * np.pi * phase_time / 4)) + noise
    result = detect_events(hold, fs, sensor=sensor)
    calls = result.events.query("event_type == 'pause_or_hold'")
    assert list(calls.subtype) == ["flat_belt_candidate"]
    assert list(calls.evidence_tier) == ["belt_only_unconfirmed"]
    assert abs(calls.onset_s.iloc[0] - 40) < 3 and abs(calls.end_s.iloc[0] - 55) < 3
    assert result.scores["apnoea_index_per_hr"] is None

    elapsed = np.maximum(t - 40, 0)
    decay = (1 - np.exp(-5 * elapsed)) * np.exp(-2 * np.pi * corner_hz * elapsed)
    overlay = sosfilt(highpass, np.cos(2 * np.pi * t / 4)) + decay + noise
    for signal, mask in [(overlay, None), (hold, window)]:
        calls = detect_events(signal, fs, sensor=sensor, loose_mask=mask).events
        assert not set(calls.event_type) & {"pause_or_hold", "apnoea_hypopnoea"}
    # A recording that ends during the hold supplies no resumption evidence.
    calls = detect_events(hold[t < 54], fs, sensor=sensor).events
    assert "pause_or_hold" not in set(calls.event_type)


@pytest.mark.parametrize("effort", ["central", "obstructive", "mixed"])
def test_effort_and_delayed_saturation_on_own_clock(effort):
    fs = 25
    t = np.arange(100 * fs) / fs
    flow = np.sin(2 * np.pi * t / 4)
    chest, ab = flow.copy(), flow.copy()
    region = (t >= 40) & (t < 56)
    flow[region] = 0
    ab[region] *= -1
    if effort != "obstructive":
        absent = region if effort == "central" else region & (t < 48)
        chest[absent] = ab[absent] = 0
    sat = np.full(100, 97.0)
    sat[60:68] = 93
    result = detect_events(
        flow, fs, sensor="airflow", rip_chest=chest, rip_abdomen=ab, spo2=sat, spo2_fs=1, time_s=t + 130
    )
    ap = result.events.query("event_type=='apnoea_hypopnoea'")
    assert list(ap.subtype) == [effort]
    assert list(ap.evidence_tier) == ["confirmed_spo2"]
    assert ap.onset_s.iloc[0] == pytest.approx(170, abs=0.5)
    assert result.scores["apnoea_index_per_hr"] == 36


def test_hypopnoea_and_periodic_breathing():
    fs = 20
    t = np.arange(355 * fs) / fs
    mod = np.ones(len(t))
    mod[(t >= 44) & (t < 60)] = 0.4
    period = (t >= 120) & (t < 300)
    mod[period] = 1 - 0.42 * (1 - np.cos(2 * np.pi * (t[period] - 120) / 60))
    x = mod * np.sin(2 * np.pi * t / 4)
    result = detect_events(x, fs, sensor="airflow")
    hyp = result.events.query("subtype=='hypopnoea'")
    assert ((hyp.onset_s < 46) & (hyp.end_s > 56)).any()
    pb = result.events.query("event_type=='periodic_breathing'")
    assert len(pb) == 1 and pb.duration_s.iloc[0] >= 118
    assert result.traces["periodic_prob"].max() > 0


def test_motion_masks_long_cycle_and_gap_splits_calls():
    fs = 20
    t = np.arange(100 * fs) / fs
    table = cycles(25)
    table.loc[8, "excursion"] = 3.0
    motion = np.where((t > 32) & (t < 33), 0.8, 0.0)
    x = np.sin(2 * np.pi * t / 4)
    x[(t >= 48) & (t < 54)] = np.nan
    r = detect_events(x, fs, breaths=table, summary={}, motion=motion)
    assert isinstance(r, EventResult)
    assert list(r.events.subtype) == ["motion"]
    assert not r.breaths.is_sigh.any()
    assert np.isnan(r.traces["burst_prob"][~np.isfinite(x)]).all()
    assert np.isfinite(r.scores["burst_score"])


@pytest.mark.parametrize(
    "sensor", ["belt", "ac_belt", "rip", "impedance", "thermistor", "mri_b0", "capnogram", "airflow"]
)
def test_public_entry_points_use_input_grid(sensor):
    fs = 25
    t = np.arange(60 * fs) / fs
    x = np.sin(2 * np.pi * t / 4)
    if sensor == "capnogram":
        x = 36 * np.maximum(0, x)
    result = detect_events(x, fs, sensor=sensor, time_s=t + 43)
    assert tuple(result.events.columns) == EVENT_COLUMNS
    assert set(result.traces) == {"time_s", "sigh_prob", "pause_prob", "burst_prob", "periodic_prob"}
    assert all(v.shape == t.shape for v in result.traces.values())
    assert (result.breaths.start_s >= 43).all()
    assert set(result.scores) == {
        "sigh_rate_per_min",
        "sigh_score",
        "burst_rate_per_min",
        "burst_occupancy",
        "burst_score",
        "pause_rate_per_min",
        "apnoea_index_per_hr",
        "hypopnoea_index_per_hr",
        "periodic_occupancy",
        "swallow_rate_per_min",
        "motion_fraction",
        "depth_censored",
    }


def test_missing_exposure_and_incompatible_auxiliary_grid():
    r = detect_events(np.full(150, np.nan), 25)
    assert r.events.empty and r.scores["pause_rate_per_min"] is None
    with pytest.raises(ValueError, match="grid"):
        detect_events(np.ones(250), 25, clip_mask=np.zeros(25, bool))


@pytest.mark.parametrize("gain,subtype", [(0.12, "apnoea"), (0.42, "hypopnoea")])
def test_attenuation_requires_ten_seconds(gain, subtype):
    fs = 25
    t = np.arange(fs * 100) / fs
    for seconds in (8, 10):
        q = np.sin(2 * np.pi * t / 4)
        q[(t >= 40) & (t < 40 + seconds)] *= gain
        result = detect_events(q, fs, sensor="airflow")
        calls = result.events.query("event_type=='apnoea_hypopnoea'")
        assert list(calls.subtype) == ([] if seconds == 8 else [subtype])


def test_flat_rip_with_sensor_noise_is_unconfirmed_and_freeze_is_excluded():
    fs = 25
    t = np.arange(100 * fs) / fs
    q = np.sin(2 * np.pi * t / 4)
    hold = (t >= 40) & (t < 56)
    q[hold] = np.random.default_rng(34).normal(0, 0.002, hold.sum())
    r = detect_events(q, fs, sensor="rip")
    assert list(r.events.query("event_type=='pause_or_hold'").subtype) == ["flat_belt_candidate"]
    q[hold] = q[np.flatnonzero(hold)[0] - 1]
    r = detect_events(q, fs, sensor="rip")
    assert not set(r.events.event_type) & {"pause_or_hold", "apnoea_hypopnoea"}


def test_acquisition_gap_splits_support_and_preserves_absolute_clock():
    fs = 25
    times = np.arange(fs * 100) / fs
    x = np.sin(times * np.pi / 2)
    times[times >= 50] += 40
    r = detect_events(x, fs, time_s=times, sensor="airflow")
    assert r.summary["observed_s"] == 100
    assert not ((r.breaths.start_s < 50) & (r.breaths.end_s >= 90)).any()


def test_forward_rail_applies_to_single_sample():
    fs = 25
    t = np.arange(120 * fs) / fs
    x = np.sin(np.pi * t / 2)
    x[1100] = 2.0
    r = detect_events(
        x,
        fs,
        breaths=cycles(30),
        sensor="ac_belt",
        use_phrenic_model=True,
        summary={"belt_upper_rail": 2.0},
    )
    assert r.summary["phrenic_model_used"]
    assert r.breaths.event_censored.any() and r.scores["sigh_rate_per_min"] is None


def test_harp_event_kinds_and_evidence():
    cases = [
        ("sigh", "isolated_sigh", 4, "sigh"),
        ("tapering_burst", "descending_envelope", 20, "burst"),
        ("pause_or_hold", "prolonged_pause", 4, "pause"),
        ("pause_or_hold", "flat_belt_candidate", 8, "breath_hold"),
        ("pause_or_hold", "confirmed_hold", 7, "breath_hold"),
        ("apnoea_hypopnoea", "central", 12, "apnoea"),
        ("apnoea_hypopnoea", "obstructive_hypopnoea", 14, "hypopnoea"),
        ("periodic_breathing", "crescendo_decrescendo", 100, "periodic_breathing"),
        ("swallow_or_motion", "swallow", 0.4, "swallow"),
        ("swallow_or_motion", "motion", 0.8, "motion_spike"),
    ]
    rows = [
        (i, i + d, d, event, sub, 0.8, "clipped_timing_only", "rail_clipping", "ac_belt", np.nan, 1)
        for i, (event, sub, d, _) in enumerate(cases)
    ]
    result = EventResult(pd.DataFrame(rows, columns=EVENT_COLUMNS), pd.DataFrame(), {}, {}, {})
    resp, sensor = to_harp_event_tables(
        result,
        "r1",
        source_channel="chest",
        evidence_channels=("chest", "flow"),
        source_clock_id="belt-clock",
    )
    assert list(resp) == [
        "run_id",
        "event_number",
        "kind",
        "onset_s",
        "duration_s",
        "onset_sd_s",
        "score",
        "evidence_channels",
        "detector",
        "detector_version",
        "time_reference_id",
        "details",
    ]
    assert list(sensor) == [
        "run_id",
        "event_number",
        "source_channel",
        "kind",
        "onset_s",
        "duration_s",
        "severity",
        "detector",
        "detector_version",
        "source_clock_id",
        "time_reference_id",
        "details",
    ]
    assert resp.kind.tolist() + sensor.kind.tolist() == [c[-1] for c in cases]
    assert resp.event_number.tolist() == list(range(1, 10)) and sensor.event_number.tolist() == [1]
    assert resp.evidence_channels.tolist() == [["chest", "flow"]] * 9 and resp.score.eq(0.8).all()
    for frame in (resp, sensor):
        assert frame.time_reference_id.eq("r1").all() and frame.detector_version.eq(__version__).all()
        assert frame.detector.eq("neuroresp.events").all()
    assert sensor.source_channel.item() == "chest" and sensor.source_clock_id.item() == "belt-clock"
    assert json.loads(resp.details.iloc[0]) == {
        "subtype": "isolated_sigh",
        "evidence_tier": "clipped_timing_only",
        "censored_reason": "rail_clipping",
        "peak_ratio": None,
        "n_breaths": 1,
    }
    assert json.loads(sensor.details.item())["subtype"] == "motion"
    assert resp.to_dict("records")[0]["onset_sd_s"] is None


def test_harp_mask_spans_on_acquisition_clock_and_empty_tables():
    t = np.array([2.0, 2.25, 2.5, 8.0, 8.25])
    result = EventResult(
        pd.DataFrame(columns=EVENT_COLUMNS),
        pd.DataFrame(),
        {},
        {"time_s": t},
        {"source_sensor": "ac_belt", "sampling_rate_hz": 4.0},
    )
    resp, sensor = to_harp_event_tables(
        result,
        "r2",
        clip_mask=np.array([0, 1, 1, 1, 0], bool),
        loose_mask=np.array([0, 0, 0, 1, 1], bool),
        time_reference_id="scanner",
    )
    assert resp.empty and sensor.event_number.tolist() == [1, 2, 3]
    assert sensor.kind.tolist() == ["rail_clip", "rail_clip", "strap_loose"]
    assert sensor.onset_s.tolist() == [2.25, 8.0, 8.0] and sensor.duration_s.tolist() == [0.5, 0.25, 0.5]
    assert sensor.source_channel.eq("ac_belt").all() and sensor.time_reference_id.eq("scanner").all()
    assert sensor.to_dict("records")[0]["severity"] is None
    _, empty = to_harp_event_tables(result, "r2")
    assert empty.empty and empty.dtypes.equals(sensor.dtypes)
    with pytest.raises(ValueError, match="grid"):
        to_harp_event_tables(result, "r2", loose_mask=np.ones(3, bool))
