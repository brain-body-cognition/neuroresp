"""Command-line entry points for neuroresp."""

from __future__ import annotations

import argparse
from importlib import import_module
import json
from pathlib import Path
import sys

from . import __version__


def _add_header_options(parser):
    from .bids import DIRECTIONS

    parser.add_argument("--pe-direction", choices=DIRECTIONS, help="Supply or override BIDS PhaseEncodingDirection")
    parser.add_argument("--slice-direction", choices=DIRECTIONS, help="Supply or override BIDS SliceEncodingDirection")
    parser.add_argument("--trust-sidecar-tr", action="store_true",
                        help="Use sidecar RepetitionTime even when the NIfTI header disagrees")


def _extract(args):
    from .backends import run_extraction
    from .io import write_extraction_outputs
    from .qc import compute_qc
    from .signal import process_extraction

    result = run_extraction(args.image, sidecar_path=args.sidecar, backend=args.backend,
                            mode=args.mode, skip_initial=args.skip_initial,
                            reference=args.reference, whole_volume=args.whole_volume, jobs=args.jobs,
                            pe_direction=args.pe_direction, slice_direction=args.slice_direction,
                            trust_sidecar_tr=args.trust_sidecar_tr)
    resp = process_extraction(result)
    if "status" not in resp.qc:
        resp.qc.update(compute_qc(resp, result))
    image = Path(result.metadata["source_image"])
    prefix = image.name.removesuffix(".gz").removesuffix(".nii").removesuffix("_bold")
    paths = write_extraction_outputs(args.out, result, resp, bids_prefix=prefix)
    if not args.no_plot:
        from .report import save_qc_figure

        save_qc_figure(resp, result, args.out / "qc.png")
    print(f"QC {resp.qc['status']} | {paths['respiration_csv']}")
    return 0


def _denoise(args):
    import nibabel as nib
    import numpy as np

    from .denoise import (build_design, denoise_nifti, load_motion_table,
                          orthogonalise_against_tedana, resolve_target_sidecar,
                          write_confounds_tsv)
    from .io import load_resp_csv

    if bool(args.tedana_mixing) != bool(args.tedana_metrics):
        raise ValueError("Supply --tedana-mixing and --tedana-metrics together")
    if not args.motion and args.motion_expansion != "auto":
        raise ValueError("--motion-expansion requires --motion")
    if args.nifti_out and not args.nifti_in:
        raise ValueError("--nifti-out requires --nifti-in")
    if args.out_confounds.suffix != ".tsv":
        raise ValueError("--out-confounds requires a .tsv path")

    sidecar, sidecar_paths = resolve_target_sidecar(args.sidecar, args.nifti_in, return_paths=True)
    inputs = {p.resolve() for p in (args.tracker, args.nifti_in, args.sidecar, *sidecar_paths,
                                     args.tedana_mixing, args.tedana_metrics, args.motion) if p}
    outputs = [args.out_confounds, args.out_confounds.with_suffix(".json")]
    if args.nifti_out:
        outputs.append(args.nifti_out)
    if any(p.resolve() in inputs for p in outputs):
        raise ValueError("Choose output paths distinct from the input files")

    resp = load_resp_csv(args.tracker)
    meta_path = args.tracker.with_name("metadata.json")
    metadata = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    acq = metadata.get("acquisition", {})
    if "VolumeTiming" in sidecar:
        raise ValueError("Denoising requires a constant repetition time")

    image = nib.load(args.nifti_in) if args.nifti_in else None
    tr_values = [v for v in (args.tr, sidecar.get("RepetitionTime"), acq.get("tr_s")) if v is not None]
    n = args.n_volumes
    header_axis = None
    if image is not None:
        if len(image.shape) != 4:
            raise ValueError("--nifti-in requires a 4D image")
        if n is not None and n != image.shape[3]:
            raise ValueError("--n-volumes must match the input image")
        n = image.shape[3]
        header_axis = image.header.get_dim_info()[2]
        unit = image.header.get_xyzt_units()[1]
        scale = {"sec": 1, "msec": 0.001, "usec": 0.000001}.get(unit)
        if scale:
            tr_values.append(float(image.header.get_zooms()[3]) * scale)
    if not tr_values:
        raise ValueError("Supply --tr, a BOLD sidecar, or a NIfTI with temporal units")
    if not np.allclose(tr_values, tr_values[0], atol=1e-5):
        raise ValueError("TR disagrees between the supplied timing sources")
    if n is None:
        if "n_frames" not in acq:
            raise ValueError("Supply --n-volumes or --nifti-in for a standalone tracker")
        n = acq["n_frames"] - args.discarded

    offsets = None
    axis = 2
    if args.timing == "slice-exact":
        direction = sidecar.get("SliceEncodingDirection", acq.get("slice_direction"))
        if direction is None:
            direction = "ijk"[2 if header_axis is None else header_axis]
        if direction not in ("i", "j", "k", "i-", "j-", "k-"):
            raise ValueError("Invalid BIDS SliceEncodingDirection")
        axis = "ijk".index(direction[0])
        if header_axis is not None and header_axis != axis:
            raise ValueError("BIDS and NIfTI slice axes disagree")
        if "SliceTiming" not in sidecar:
            raise ValueError("Native slice-exact timing requires --sidecar with SliceTiming")
        offsets = np.asarray(sidecar["SliceTiming"], dtype=float)
        if direction.endswith("-"):
            offsets = offsets[::-1]
        if image is not None and offsets.shape != (image.shape[axis],):
            raise ValueError("SliceTiming length disagrees with the image slice dimension")

    slow = () if args.slow == "none" else tuple(args.slow.split(","))
    motion = load_motion_table(args.motion, args.motion_expansion) if args.motion else None
    design = build_design(resp, tr_values[0], n, args.discarded, offsets, args.timing,
                          include_slow=slow, motion=motion,
                          volume_offset_s=args.volume_offset,
                          sidecar_start_time_s=sidecar.get("StartTime"))
    if args.tedana_mixing:
        design = orthogonalise_against_tedana(design, args.tedana_mixing, args.tedana_metrics)
    if args.nifti_out:
        denoise_nifti(args.nifti_in, design, args.nifti_out, slice_axis=axis)
    write_confounds_tsv(design, args.out_confounds)
    print(args.out_confounds)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="neuroresp", description="Measure and recover human breathing from neuroimaging and respiratory recordings.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    extract = sub.add_parser("extract", help="Extract respiration from a native 4D EPI run")
    extract.add_argument("image", type=Path)
    extract.add_argument("--sidecar", type=Path, help="Native BOLD JSON (default: adjacent sidecar)")
    _add_header_options(extract)
    extract.add_argument("--out", type=Path, required=True, help="Run-specific output directory")
    extract.add_argument("--backend", choices=["python2d", "afni"], default="python2d")
    extract.add_argument("--mode", choices=["auto", "multiband_stack", "whole_volume", "single_band_2d", "interleaved_2pass"], default="auto")
    extract.add_argument("--skip-initial", type=int, default=5, help="Initial volumes excluded from the median reference")
    extract.add_argument("--reference", choices=["median", "frame0"], default="median")
    extract.add_argument("--whole-volume", action="store_true", help="Also export volume-wise displacement")
    extract.add_argument("--no-plot", action="store_true", help="Skip the QC figure")
    extract.add_argument("--jobs", default=4, type=int, help="Number of registration workers")

    denoise = sub.add_parser("denoise", help="Export respiratory regressors or regress a 4D NIfTI")
    denoise.add_argument("tracker", type=Path, help="respiration.csv from neuroresp extract, belt or airflow")
    denoise.add_argument("--out-confounds", type=Path, required=True, help="Output TSV (also writes a JSON sidecar)")
    denoise.add_argument("--tr", type=float, help="Repetition time in seconds")
    denoise.add_argument("--n-volumes", type=int, help="Number of retained volumes")
    denoise.add_argument("--discarded", type=int, default=0, help="Volumes removed since tracker acquisition")
    denoise.add_argument("--sidecar", type=Path, help="BOLD JSON with RepetitionTime and native SliceTiming")
    denoise.add_argument("--timing", choices=["midpoint", "slice-exact"], default="midpoint")
    denoise.add_argument("--volume-offset", type=float,
                         help="Per-volume sampling offset in seconds for midpoint mode (overrides target StartTime)")
    denoise.add_argument("--slow", choices=["rv,rvt", "rv", "rvt", "none"], default="rv", metavar="PREDICTORS", help="Slow predictor(s): rv (default), rvt, rv,rvt, or none")
    denoise.add_argument("--motion", type=Path, help="Volume-aligned rigid-body or expanded motion table")
    denoise.add_argument("--motion-expansion", choices=["auto", "6", "24", "none"], default="auto",
                         help="Auto expands six parameters to 24. Use none to keep all supplied columns.")
    denoise.add_argument("--tedana-mixing", type=Path, help="tedana ICA mixing TSV")
    denoise.add_argument("--tedana-metrics", type=Path, help="Matching tedana component metrics TSV")
    denoise.add_argument("--nifti-in", type=Path, help="4D target NIfTI (also supplies volume count)")
    denoise.add_argument("--nifti-out", type=Path, help="Write the denoised image to this path")
    delegated = {
        "phase": "Recover a respiratory-band field proxy from native EPI phase",
        "ppg": "Recover respiration from a pulse waveform",
        "capno": "Measure end-tidal CO2 and expiratory plateau slopes",
        "fnirs": "Extract optical respiration or denoise long-channel haemoglobin",
        "airflow": "Measure breath timing, flow shape and calibrated ventilation",
        "batch": "Process BIDS cohorts locally or with Slurm and summarise run QC",
        "belt": "Clean a respiratory belt recording and measure individual breaths",
        "motion": "Measure respiratory motion and adjust framewise displacement",
        "fuse": "Combine belt and MRI cycles on a common clock",
        "meg": "Extract respiration from ECG or active MEG head coils",
    }
    for name, description in delegated.items():
        sub.add_parser(name, help=description, add_help=False)

    tokens = list(sys.argv[1:] if argv is None else argv)
    try:
        if tokens and tokens[0] in delegated:
            module = import_module(f".{tokens[0]}", __package__)
            return module.cli_run(tokens[1:])
        args = parser.parse_args(tokens)
        return _extract(args) if args.command == "extract" else _denoise(args)
    except (ValueError, OSError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())

