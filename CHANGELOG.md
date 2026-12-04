# Changelog

## 0.1.1 (2026-12-04)

- Archival release minting the permanent Zenodo DOI alongside PyPI distribution.

## 0.1.0 (2026-12-04)

- **fMRI extraction and batch processing (`extract`, `batch`):** Pure-Python 2D shot registration (`python2d`) and optional AFNI `3dvolreg` across multiband, two-pass interleaved single-band, slice-wise single-band, and whole-volume modes, plus BIDS cohort planning, Slurm array scripts, and cohort QC summaries.
- **fMRI denoising and motion tools (`denoise`, `motion`):** Midpoint (honouring target `StartTime` and `--volume-offset`) and slice-exact Glover RETROICOR harmonics, 6 s RV/RVT with Birn RRF, Friston-24 motion expansion, joint orthogonalisation against rejected `tedana` components, residual-DOF guards, and multi-format motion tracking/FD decensoring (AFNI, HCP, fMRIPrep, SPM).
- **Belts, direct airway flow, and hybrid repair (`belt`, `airflow`, `fuse`):** Rail-saturation and loose-strap QC with sigh-rate censoring, opt-in four-state chest-wall segmentation (`--states --dc-coupled`) and dual-band RIP summing (`--second-column`), gain-invariant direct airflow landmark/pause extraction with calibrated ventilation, and scan-windowed belt-plus-MRI cycle fusion.
- **MEG and EEG recovery (`meg`):** QRS morphology plus whitened spectral fusion with a physical modulation gate and rate-transition handling for chest ECG, plus Elekta `cHPI` and CTF `HLC` continuous head-coil breathing extraction.
- **Coupled multi-sensor simulation (`simulate`):** Analytic and nonlinear Rohrer-RC + Konno-Mead lung-mechanics engines with 13 physiology, posture, airway-narrowing, and sleep presets (including Cheyne-Stokes and obstructive apnoea), real-airflow replay (`simulate_sensors_from_flow`), clinical/imaging sensor adapters, ground-truth breath tables, and five-row overview plots.
