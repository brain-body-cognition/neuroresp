"""Respiratory measurement, quality control, cycle fusion and fMRI denoising."""

from importlib import import_module

from neuroresp.types import Acquisition, DenoiseDesign, ExtractionResult, RespSeries

__version__ = "0.1.0"
_modules = {
    "analyse_airflow": "airflow",
    "simulate_respiration": "sim.api",
    "simulate_sensors_from_flow": "sim.api",
    "solve_lung_mechanics": "sim.mechanics",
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
    "Acquisition",
    "BeltStateConfig",
    "DenoiseDesign",
    "ExtractionResult",
    "RespSeries",
    "__version__",
    "aggregate_cohort",
    "analyse_airflow",
    "build_design",
    "chpi_resp_qc",
    "clean_belt",
    "decensor",
    "denoise_nifti",
    "discover_bids_runs",
    "displacement_to_ppb",
    "extract_from_raw",
    "framewise_displacement",
    "fuse_cycles",
    "orthogonalise_against_tedana",
    "preflight_chpi",
    "preflight_ctf_hlc",
    "process_extraction",
    "respiration_from_chpi",
    "respiration_from_ecg",
    "respiration_from_hlc",
    "run_extraction",
    "segment_belt_states",
    "segment_breaths",
    "separate_polarities",
    "simulate_respiration",
    "simulate_sensors_from_flow",
    "solve_lung_mechanics",
    "summarize_respiration",
]


def __getattr__(name):
    if name not in _modules:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    function = getattr(import_module(f".{_modules[name]}", __name__), name)
    globals()[name] = function
    return function
