"""Respiratory measurement, quality control, cycle fusion and fMRI denoising."""

from importlib import import_module

from neuroresp.types import Acquisition, DenoiseDesign, ExtractionResult, RespSeries

__version__ = "0.1.0"
_modules = {
    "analyse_airflow": "airflow",
    "simulate_respiration": "simulate",
    "simulate_sensors_from_flow": "simulate",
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
    "decensor": "motion",
    "framewise_displacement": "motion",
    "separate_polarities": "motion",
    "displacement_to_ppb": "motion",
}
__all__ = [
    "Acquisition", "DenoiseDesign", "ExtractionResult", "RespSeries", "__version__",
    "analyse_airflow", "simulate_respiration", "simulate_sensors_from_flow",
    "run_extraction", "process_extraction",
    "build_design", "orthogonalise_against_tedana", "denoise_nifti",
    "discover_bids_runs", "aggregate_cohort", "summarize_respiration", "segment_breaths",
    "clean_belt", "BeltStateConfig", "segment_belt_states",
    "respiration_from_ecg", "extract_from_raw", "respiration_from_chpi", "preflight_chpi",
    "chpi_resp_qc", "respiration_from_hlc", "preflight_ctf_hlc",
    "fuse_cycles", "decensor", "framewise_displacement", "separate_polarities", "displacement_to_ppb",
]


def __getattr__(name):
    if name not in _modules:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    function = getattr(import_module(f".{_modules[name]}", __name__), name)
    globals()[name] = function
    return function
