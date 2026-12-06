"""Write MRI respiratory derivatives and reload their full event time series."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__
from .breaths import segment_breaths, summarize_respiration
from .types import ExtractionResult, RespSeries


def _json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot serialise {type(value).__name__} in extraction metadata")


def check_output_collisions(inputs, outputs):
    """Reject any planned output resolving to an input before writing files."""
    sources = {Path(path).resolve() for path in inputs if path is not None}
    for output in outputs:
        if Path(output).resolve() in sources:
            raise ValueError(f"Output {output} would overwrite an input file; choose a different output directory")


def respiration_table(resp: RespSeries) -> pd.DataFrame:
    """Common sample and event columns for MRI and hardware-belt trackers."""
    fields = ("time_s", "raw_pe_mm", "respiration", "respiration_z", "phase_rad",
              "stillness_mask", "motion_spike_mask", "rv_amp", "rvt")
    table = pd.DataFrame({name: getattr(resp, name) for name in fields})
    table["observed_mask"] = np.isfinite(resp.raw_pe_mm)
    for event, indices in (("peak", resp.peaks_idx), ("trough", resp.troughs_idx)):
        table[event] = False
        table.loc[indices, event] = True
    return table


def write_extraction_outputs(
    output_dir, result: ExtractionResult, resp: RespSeries, bids_prefix=None
) -> dict[str, Path]:
    """Write the shot table, processed series, run metadata and BIDS derivative."""
    out = Path(output_dir)
    if bids_prefix is not None and (not bids_prefix or Path(bids_prefix).name != bids_prefix):
        raise ValueError("bids_prefix must be a file prefix without directory components")
    stem = f"{bids_prefix}_" if bids_prefix else ""
    stem += "desc-mri_physio"
    paths = {
        "physio_tsv": out / f"{stem}.tsv.gz",
        "physio_json": out / f"{stem}.json",
        "respiration_csv": out / "respiration.csv",
        "slice_stacks_csv": out / "slice_stacks.csv",
        "metadata_json": out / "metadata.json",
        "breaths_tsv": out / "breaths.tsv",
        "summary_json": out / "summary.json",
    }
    out.mkdir(parents=True, exist_ok=True)
    table = respiration_table(resp)
    table.to_csv(paths["respiration_csv"], index=False)
    breaths = segment_breaths(resp.respiration, resp.time_s, resp.sampling_rate_hz,
                            source="mri", polarity_known="false", quiet=resp.stillness_mask,
                            spikes=resp.motion_spike_mask, observed=table["observed_mask"],
                            turning_points=(resp.peaks_idx, resp.troughs_idx))
    breaths.to_csv(paths["breaths_tsv"], sep="\t", index=False, na_rep="n/a")
    summary = summarize_respiration(breaths, time_s=resp.time_s, fs=resp.sampling_rate_hz,
                                    observed_mask=table["observed_mask"], stillness_mask=resp.stillness_mask)
    summary["units"] = "mm"
    summary["neuroresp_version"] = __version__
    paths["summary_json"].write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    result.shots.to_csv(paths["slice_stacks_csv"], index=False)
    if result.whole_volume is not None:
        paths["whole_volume_csv"] = out / "whole_volume.csv"
        result.whole_volume.to_csv(paths["whole_volume_csv"], index=False)

    # BIDS physio tables are headerless. The sidecar describes column ordering.
    physio = table.drop(columns=["time_s", "respiration_z", "peak", "trough"]).rename(
        columns={"respiration": "respiratory"}
    )
    for mask in ("stillness_mask", "motion_spike_mask", "observed_mask"):
        physio[mask] = physio[mask].astype(int)
    physio.to_csv(paths["physio_tsv"], sep="\t", header=False, index=False, na_rep="n/a")
    caveat = ("Positive displacement follows the extraction PE sign convention. "
              "Inspiration and expiration require an independent polarity reference.")
    acq = result.acquisition
    sidecar = {
        "SamplingFrequency": float(resp.sampling_rate_hz),
        "StartTime": float(resp.time_s[0]),
        "Columns": list(physio.columns),
        "PhaseEncodingDirection": acq.phase_direction,
        "ExtractionPolarity": acq.polarity,
        "PolarityConvention": caveat,
        "raw_pe_mm": {"Units": "mm", "Description": "Stack-centred PE displacement."},
        "respiratory": {"Units": "mm", "Description": "Filtered MRI-derived respiratory displacement. " + caveat},
        "phase_rad": {"Units": "rad", "Description": "Signed amplitude-rank phase, missing during gaps, stillness and spikes."},
        "observed_mask": {"Description": "1 for a regular sample supported by shot data. "
                                         "0 denotes missing coverage."},
        "stillness_mask": {"Description": "1 during sustained low displacement excursion."},
        "motion_spike_mask": {"Description": "1 for samples flagged as motion spikes."},
        "rv_amp": {"Units": "mm", "Description": "Centred rolling SD of despiked respiratory displacement."},
        "rvt": {"Units": "mm/s", "Description": "Interpolated breath excursion divided by inter-breath duration."},
    }
    metadata = {
        "acquisition": asdict(acq),
        "backend": result.backend,
        "reference_strategy": result.reference_strategy,
        "extraction_metadata": result.metadata,
        "sampling_rate_hz": resp.sampling_rate_hz,
        "units": "mm",
        "qc": resp.qc,
    }
    for key, data in (("physio_json", sidecar), ("metadata_json", metadata)):
        paths[key].write_text(json.dumps(data, default=_json_value, indent=2, allow_nan=False) + "\n")
    return paths


def load_resp_csv(path) -> RespSeries:
    """Reload a respiration.csv written above, including QC when metadata is present."""
    path = Path(path)
    table = pd.read_csv(path)
    required = {"time_s", "raw_pe_mm", "respiration", "respiration_z", "phase_rad", "rv_amp",
                "rvt", "peak", "trough", "stillness_mask", "motion_spike_mask"}
    missing = required.difference(table.columns)
    if missing:
        raise ValueError(f"{path} lacks required tracker columns: {', '.join(sorted(missing))}. "
                         "Use a respiration.csv from extract, belt, airflow or motion track.")
    time = table["time_s"].to_numpy(dtype=float)
    dt = np.diff(time)
    if not dt.size or not np.all(np.isfinite(dt)) or dt.min() <= 0 or not np.allclose(dt, dt[0]):
        raise ValueError("Expected a regular, increasing respiratory time grid")
    metadata_file = path.with_name("metadata.json")
    metadata = json.loads(metadata_file.read_text()) if metadata_file.exists() else {}
    masks = {}
    for name in ("peak", "trough", "stillness_mask", "motion_spike_mask"):
        if not table[name].isin([True, False]).all():
            raise ValueError(f"Invalid boolean mask in {name}")
        masks[name] = table[name].to_numpy(dtype=bool)
    observed = np.isfinite(table["raw_pe_mm"].to_numpy())
    if "observed_mask" in table and not np.array_equal(table["observed_mask"], observed):
        raise ValueError("Observed mask disagrees with raw PE coverage")
    qc = dict(metadata.get("qc", {}))
    qc.update(coverage_frac=float(observed.mean()), gap_frac=float((~observed).mean()))
    return RespSeries(
        time_s=time,
        sampling_rate_hz=metadata.get("sampling_rate_hz", 1 / np.median(dt)),
        raw_pe_mm=table["raw_pe_mm"].to_numpy(),
        respiration=table["respiration"].to_numpy(),
        respiration_z=table["respiration_z"].to_numpy(),
        phase_rad=table["phase_rad"].to_numpy(),
        stillness_mask=masks["stillness_mask"],
        motion_spike_mask=masks["motion_spike_mask"],
        peaks_idx=np.flatnonzero(masks["peak"]),
        troughs_idx=np.flatnonzero(masks["trough"]),
        rv_amp=table["rv_amp"].to_numpy(),
        rvt=table["rvt"].to_numpy(),
        qc=qc,
    )
