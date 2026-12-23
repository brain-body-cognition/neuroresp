"""Respiratory measurement, quality control, cycle fusion and fMRI denoising."""

from importlib import import_module

from neuroresp.types import Acquisition, DenoiseDesign, ExtractionResult, RespSeries

__version__ = "0.4.0"
_modules = {
    "denoise_fnirs": "fnirs",
    "respiration_from_fnirs": "fnirs",
    "load_snirf": "fnirs",
    "load_snirf_pulse": "fnirs",
    "analyse_airflow": "airflow",
    "respiration_from_ppg": "ppg",
    "analyse_capnogram": "capno",
    "estimate_capno_delay": "capno",
    "build_etco2_confounds": "capno",
    "run_extraction": "backends",
    "process_extraction": "signal",
    "build_design": "denoise",
    "orthogonalise_against_tedana": "denoise",
    "denoise_nifti": "denoise",
    "discover_bids_runs": "batch",
    "aggregate_cohort": "batch",
    "summarize_respiration": "breaths",
    "segment_breaths": "breaths",
    "clean_belt": "belt",
    "BeltStateConfig": "belt_states",
    "segment_belt_states": "belt_states",
    "respiration_from_ecg": "meg",
    "extract_from_raw": "meg",
    "respiration_from_chpi": "chpi",
    "preflight_chpi": "chpi",
    "chpi_resp_qc": "chpi",
    "respiration_from_hlc": "ctf",
    "preflight_ctf_hlc": "ctf",
    "fuse_cycles": "fuse",
    "fuse_waveforms": "fuse",
    "decensor": "motion",
    "field_energy_share": "motion",
    "framewise_displacement": "motion",
    "respiratory_gains": "motion",
    "separate_polarities": "motion",
    "track_breaths_from_motion": "motion",
    "displacement_to_ppb": "motion",
}
__all__ = [
    "Acquisition",
    "BeltStateConfig",
    "DenoiseDesign",
    "ExtractionResult",
    "RespSeries",
    "__version__",
    "aggregate_cohort",
    "analyse_airflow",
    "analyse_capnogram",
    "build_design",
    "build_etco2_confounds",
    "chpi_resp_qc",
    "clean_belt",
    "decensor",
    "denoise_fnirs",
    "denoise_nifti",
    "discover_bids_runs",
    "displacement_to_ppb",
    "estimate_capno_delay",
    "extract_from_raw",
    "field_energy_share",
    "framewise_displacement",
    "fuse_cycles",
    "fuse_waveforms",
    "load_snirf",
    "load_snirf_pulse",
    "orthogonalise_against_tedana",
    "preflight_chpi",
    "preflight_ctf_hlc",
    "process_extraction",
    "respiration_from_chpi",
    "respiration_from_ecg",
    "respiration_from_fnirs",
    "respiration_from_hlc",
    "respiration_from_ppg",
    "respiratory_gains",
    "run_extraction",
    "segment_belt_states",
    "segment_breaths",
    "separate_polarities",
    "summarize_respiration",
    "track_breaths_from_motion",
]


def __getattr__(name):
    if name not in _modules:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    function = getattr(import_module(f".{_modules[name]}", __name__), name)
    globals()[name] = function
    return function
