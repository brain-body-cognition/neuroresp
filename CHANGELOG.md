# Changelog

## 0.3.0 (2026-12-06)

- **Zero-training fNIRS optical extraction and denoising (`fnirs`):** Added `neuroresp fnirs extract` and `neuroresp fnirs denoise` alongside Python APIs `load_snirf`, `respiration_from_fnirs`, and `denoise_fnirs`, with optional SNIRF support via `pip install "neuroresp[fnirs]"` (`h5py>=3.10`).
- **Head-PPG optical breath tracking:** Screens continuous-wave optode pairs by intensity CV and cardiac Scalp Coupling Index (SCI), recovers pulse-amplitude and beat-interval (RSA) modulation from the upsampled cardiac pulse, combines direct optical and head-PPG cues in a 1/f-whitened consensus spectrum, orientates polarity approximately via optical RSA, falls back cleanly to direct optical cues when cardiac modulation is absent, and flags native rates below 5 Hz.
- **Post-SSR optical harmonic denoising:** `denoise_fnirs` pairs joint short-channel PCA with orthogonalised optical respiratory phase harmonics (and opt-in slow RV-RRF terms via `--include-slow-rv` for long runs), fixing montage-dependent fast HbR injection under zero-lag SSR while preserving cortical task contrast.
- **Documentation and Tutorial 6:** Added fNIRS methodology, cross-cohort benchmarks, boundaries, CLI/Python usage, outputs, FAQ entries, and runnable Tutorial 6 (`docs/tutorials/fnirs-optical-respiration.qmd`).

## 0.2.0 (2026-12-06)

- When migrating from 0.1.2 to 0.2.0, update CSV readers from `respiration_mm` to `respiration`, with explicit units for each signal. `summary.json` records `neuroresp_version`.
- `clean_belt` defaults to `polarity_known="unknown"` when belt orientation is unspecified.
- ECG-derived MEG respiration distinguishes observed ECG coverage (`observed`) from samples passing respiratory quality checks (`valid`). `time_s` and `fs_hz` expose the 4 Hz feature clock.
- Interoperability tests use `phrenic>=0.2.0` from PyPI.

## 0.1.2 (2026-12-05)

- **Motion and FD decensoring (`motion`):** Added 2D quadrature respiratory gains and `field_energy_share` to `neuroresp.motion`; added separate `--raw-threshold-mm` support for rescaled low-pass FD comparisons; and made `--edge` trimming explicit across all decensoring methods (defaulting to `10` for reference-locked `pe`/`field` and `0` for filter-only methods).
- **Hybrid waveform rescue and belt timing (`fuse`, `belt`):** Added `fuse_waveforms` for precision-weighted belt + MRI B0 + ECG rescue across clipped or dropped stretches, and widened `clean_belt`'s default timing band to `0.05-1.00 Hz` to prevent AR(1) filter ringing.
- **Forward simulator split into `phrenic`:** Moved the mechanistic forward simulator (`simulate`) into the standalone sister package [`phrenic`](https://github.com/brain-body-cognition/phrenic) while keeping full output and workflow interoperability (`phrenic simulate` outputs plug directly into `neuroresp`).
- **Documentation and repository home:** Migrated the repository to `brain-body-cognition/neuroresp`, deployed MkDocs documentation with rendered tutorials to GitHub Pages, and added the interactive respiratory motion explainer.

## 0.1.1 (2026-12-04)

- Archival release minting the permanent Zenodo DOI alongside PyPI distribution.

## 0.1.0 (2026-12-04)

- **fMRI extraction and batch processing (`extract`, `batch`):** Pure-Python 2D shot registration (`python2d`) and optional AFNI `3dvolreg` across multiband, two-pass interleaved single-band, slice-wise single-band, and whole-volume modes, plus BIDS cohort planning, Slurm array scripts, and cohort QC summaries.
- **fMRI denoising and motion tools (`denoise`, `motion`):** Midpoint (honouring target `StartTime` and `--volume-offset`) and slice-exact Glover RETROICOR harmonics, 6 s RV/RVT with Birn RRF, Friston-24 motion expansion, joint orthogonalisation against rejected `tedana` components, residual-DOF guards, and multi-format motion tracking/FD decensoring (AFNI, HCP, fMRIPrep, SPM).
- **Belts, direct airway flow, and hybrid repair (`belt`, `airflow`, `fuse`):** Rail-saturation and loose-strap QC with sigh-rate censoring, opt-in four-state chest-wall segmentation (`--states --dc-coupled`) and dual-band RIP summing (`--second-column`), gain-invariant direct airflow landmark/pause extraction with calibrated ventilation, and scan-windowed belt-plus-MRI cycle fusion.
- **MEG and EEG recovery (`meg`):** QRS morphology plus whitened spectral fusion with a physical modulation gate and rate-transition handling for chest ECG, plus Elekta `cHPI` and CTF `HLC` continuous head-coil breathing extraction.
- **Coupled multi-sensor simulation (`simulate`):** Analytic and nonlinear Rohrer-RC + Konno-Mead lung-mechanics engines with 13 physiology, posture, airway-narrowing, and sleep presets (including Cheyne-Stokes and obstructive apnoea), real-airflow replay (`simulate_sensors_from_flow`), clinical/imaging sensor adapters, ground-truth breath tables, and five-row overview plots.
