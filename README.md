<p align="center">
  <picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/brain-body-cognition/neuroresp/main/docs/assets/logos/neuroresp-lockup-dark.svg"><img src="https://raw.githubusercontent.com/brain-body-cognition/neuroresp/main/docs/assets/logos/neuroresp-lockup-light.svg" height="52" alt="neuroresp"></picture>
</p>

<p align="center">
  <strong>Open-source Python toolkit for recovering, cleaning, and denoising human breathing in neuroimaging and physiology.</strong>
</p>

<p align="center">
  <a href="https://github.com/brain-body-cognition/neuroresp/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-0d9488.svg" alt="License: MIT"></a>
  <a href="https://doi.org/10.5281/zenodo.24832244"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.24832244.svg" alt="DOI"></a>
  <img src="https://img.shields.io/badge/BIDS-Physio-2563eb.svg" alt="BIDS Physio">
</p>

<p align="center">
  <a href="https://brain-body-cognition.github.io/neuroresp/">Documentation</a> &nbsp;
  <a href="https://brain-body-cognition.github.io/neuroresp/explainers/respiratory-motion/">Respiratory Motion Explainer</a> &nbsp;
  <a href="https://github.com/brain-body-cognition/neuroresp/blob/main/docs/approach.md">Scientific Approach</a> &nbsp;
  <a href="https://github.com/brain-body-cognition/neuroresp/blob/main/docs/comparisons.md">Comparisons &amp; Limits</a> &nbsp;
  <a href="https://github.com/brain-body-cognition/neuroresp/blob/main/docs/applications.md">Applications</a> &nbsp;
  <a href="https://github.com/brain-body-cognition/neuroresp/blob/main/docs/usage.md">Usage</a> &nbsp;
  <a href="https://github.com/brain-body-cognition/neuroresp/blob/main/docs/tutorials/index.md">Tutorials</a> &nbsp;
  <a href="https://github.com/brain-body-cognition/neuroresp/blob/main/docs/outputs.md">Outputs &amp; QC</a> &nbsp;
  <a href="https://github.com/brain-body-cognition/neuroresp/blob/main/docs/faq.md">FAQ</a> &nbsp;
  <a href="https://huggingface.co/datasets/brain-body-cognition/harp-public">HARP Archive</a> &nbsp;
  <a href="https://github.com/brain-body-cognition/phrenic">phrenic (Forward Model)</a>
</p>

---

> [!NOTE]
> [HARP](https://github.com/brain-body-cognition/harp) brings human respiratory recordings into a common format. neuroresp recovers breathing from recordings and removes respiratory artefacts from fMRI. [phrenic](https://github.com/brain-body-cognition/phrenic) models how breathing generates sensor signals.

`neuroresp` is a Python toolkit for recovering, cleaning, and denoising human breathing in neuroimaging and physiology studies.

- **Measure breathing from peripheral sensors:** Clean pneumatic and dual-band RIP belts (with clipping and loose-strap detection and optional four-state chest-wall segmentation), extract breath timing, relative pauses, motor shape, and calibrated ventilation from spirometers and nasal cannulas, and measure breath-resolved end-tidal CO₂ and Phase III plateau slopes from capnograms.
- **Recover breathing from brain scans and pulse sensors when belts are missing or clipped:** Extract breathing directly from raw multiband or single-band fMRI slices, fast-TR motion logs, continuous-wave fNIRS caps, finger or scanner pulse oximetry (PPG), chest ECG in MEG/EEG, and continuous MEG head-position coils, or bridge clipped belt stretches with fMRI breaths from the same scan.
- **Remove respiratory artefacts from fMRI and fNIRS:** Build fast phase and slow vascular nuisance regressors for `fMRIPrep`, `nilearn`, and post-`tedana` multi-echo pipelines, clean residual fast breathing after short-separation regression in fNIRS, and strip respiratory field shifts from framewise displacement before volume censoring.

Every method relies on signal physics with no training data, writing breath tables, BIDS-style physiology streams, and visual quality reports in one shared format.

![Real human recordings: breathing recovered from brain scans and ECG vs. direct references](https://raw.githubusercontent.com/brain-body-cognition/neuroresp/main/docs/figures/hero_real_overlays.png)

*Figure 1. Sixty-second real-data overlays comparing breathing recovered by `neuroresp` (orange) against physical belts (teal) and exhaled CO₂ (dashed blue) across 7T multiband fMRI (WAND; McNabb et al., 2025), legacy single-band 3T fMRI above the volume Nyquist limit, and single-lead chest ECG (Autonomic Aging dataset; Schumann & Bär, 2022). See [Comparisons & Limits](https://github.com/brain-body-cognition/neuroresp/blob/main/docs/comparisons.md) for cohort benchmarks and [Outputs & QC](https://github.com/brain-body-cognition/neuroresp/blob/main/docs/outputs.md#example-qc-and-alignment-figures) for four-panel quality reports.*

## Methodological contributions

- **Using MRI field shifts as a breathing sensor (`motion`, `fuse`):** Breathing shifts echo-planar images along the phase-encoding axis (Raj et al., 2001; Van de Moortele et al., 2002; Power et al., 2019; Fair et al., 2020). `neuroresp` tracks breathing from that shift at short TRs, removes it from framewise displacement before censoring, and uses it to patch clipped belt stretches from the same scan.
- **Breath-by-breath sub-TR fMRI extraction without model training (`extract`):** Most fMRI respiratory estimators use neural networks trained on cortical BOLD to predict only slow respiratory variation (RV; Addeh et al., 2025, 2026). Building on multiband slice-stack registration (Hocke & Frederick, 2021), `neuroresp` runs out of the box in pure NumPy and SciPy with no training data or BOLD circularity, recovering individual breath timing and phase alongside slow RV and RVT regressors across both multiband and legacy two-pass single-band scans.
- **Echo-1 multi-echo extension for `tedana` cleanup (`denoise`):** Multi-echo ICA removes focal motion while leaving fast and slow respiratory T2* variance inside accepted components (Power et al., 2018; DuPre et al., 2021). `neuroresp` extracts a respiratory trace directly from the nearly BOLD-free first echo (`TE ≈ 10–14 ms`) and projects motion and breathing regressors orthogonal to rejected components (Lindquist et al., 2019).
- **Belt QC, chest-wall states, and direct airflow (`belt`, `airflow`):** Routine belt pipelines often bridge dropouts and clipped sighs, distorting multi-run samples (Power et al., 2020). `neuroresp` separates rail clipping from loose straps, withholds sigh rates when clipping occurs, adds four-state chest-wall segmentation and dual-band RIP summing for DC belts, and defines airflow pauses relative to each breath's peak flow.
- **ECG and head-coil breathing in MEG and EEG (`meg`):** Heart-rate estimators lose accuracy as respiratory sinus arrhythmia fades with age. `neuroresp` combines heartbeat QRS shape (Moody et al., 1985) with whitened spectral fusion, a physical modulation check, and RSA sign orientation (Yasuma & Hayano, 2004) to keep belt-level rate accuracy in older adults. It also recovers breathing from Elekta `cHPI` and CTF `HLC` head-position coils.
- **Zero-training fNIRS optical extraction and post-SSR cleanup (`fnirs`):** Direct respiratory-band fNIRS haemoglobin traces are often swamped by ~0.10 Hz Mayer blood-pressure waves. `neuroresp` extracts the ~1.2 Hz cardiac pulse as a head-mounted PPG across SCI-screened optodes, combines pulse amplitude, beat-interval RSA, and direct optical cues in a whitened consensus spectrum (with approximate RSA sign orientation), and projects fast optical phase harmonics orthogonal to short-channel PCs to fix montage-dependent fast HbR injection without attenuating cortical task responses.
- **Gated peripheral pulse oximetry (`ppg`):** Extracts breathing rate and cycle phase from beat-to-beat pulse amplitude and midpoint negative RR intervals while enforcing physical sampling and spectral modulation gates so unmodulated pulse trains fail cleanly instead of returning noise. Validated across five HARP cohorts (0.53 bpm median absolute rate error, 78% within 2 bpm) with explicit limits on slow breath-depth tracking (slow RV r = 0.12).
- **Breath-resolved capnography and end-tidal CO₂ (`capno`):** Segments expired CO₂ cycles across rest and hypercapnic gas challenges, converts `%` CO₂ to mmHg, fits late-expiratory Phase III plateau slopes, estimates gas transport delay against simultaneous flow or belts, flags candidate breath holds, and builds lagged end-tidal CO₂ confound matrices.

## Commands

Choose the command that matches your recording (each workflow is also available from Python):

| Input | Command | Purpose |
| :--- | :--- | :--- |
| **Raw 4D fMRI (multiband or single-band)** | [neuroresp extract](https://github.com/brain-body-cognition/neuroresp/blob/main/docs/usage.md#extract-breathing-from-raw-fmri) | Recovers sub-TR breathing from slice-group magnetic field shifts |
| **fMRI or `tedana` multi-echo outputs** | [neuroresp denoise](https://github.com/brain-body-cognition/neuroresp/blob/main/docs/usage.md#build-confounds-for-fmriprep-and-nilearn) | Builds fast phase and slow vascular regressors, orthogonal to rejected `tedana` components |
| **Raw continuous-wave fNIRS (`.snirf`)** | [neuroresp fnirs](https://github.com/brain-body-cognition/neuroresp/blob/main/docs/usage.md#extract-and-denoise-breathing-in-fnirs) | Recovers breath timing via head-PPG modulation and cleans fast respiratory variance after short-channel PCA |
| **Six-parameter motion file** | [neuroresp motion](https://github.com/brain-body-cognition/neuroresp/blob/main/docs/usage.md#motion-tracking-and-fd-decensoring) | Tracks breathing at short TRs and strips respiratory shifts from framewise displacement |
| **Respiratory belt or dual-band RIP** | [neuroresp belt](https://github.com/brain-body-cognition/neuroresp/blob/main/docs/usage.md#hardware-belts) | Flags clipping and loose straps, sums paired RIP bands, and optionally segments four chest-wall states |
| **Spirometer, pneumotachograph, or nasal cannula** | [neuroresp airflow](https://github.com/brain-body-cognition/neuroresp/blob/main/docs/usage.md#measure-direct-airway-flow) | Extracts breath landmarks, relative pauses, motor shape, and calibrated ventilation |
| **Clipped belt + fMRI (+ optional ECG)** | [neuroresp fuse](https://github.com/brain-body-cognition/neuroresp/blob/main/docs/usage.md#hybrid-belt-and-mri-cycle-fusion) | Bridges clipped belt cycles and repairs clipped belt waveforms with MRI B0 and optional ECG |
| **Peripheral pulse oximeter / PPG** | [neuroresp ppg](https://github.com/brain-body-cognition/neuroresp/blob/main/docs/usage.md#recover-breathing-from-peripheral-ppg) | Recovers breathing rate and cycle phase from pulse amplitude and RSA with modulation QC |
| **Capnogram / expired CO₂** | [neuroresp capno](https://github.com/brain-body-cognition/neuroresp/blob/main/docs/usage.md#measure-end-tidal-co2-and-capnography) | Extracts breath-by-breath EtCO₂, Phase III plateau slopes, gas-delay estimates, and EtCO₂ confounds |
| **MEG or EEG with ECG or head coils (Elekta cHPI, CTF HLC)** | [neuroresp meg](https://github.com/brain-body-cognition/neuroresp/blob/main/docs/usage.md#recover-breathing-from-meg-and-eeg) | Recovers breathing from QRS morphology, RSA, and continuous head-coil motion |
| **Full BIDS study** | [neuroresp batch](https://github.com/brain-body-cognition/neuroresp/blob/main/docs/usage.md#batch-processing-and-slurm-arrays) | Discovers runs, executes locally or on Slurm, and builds cohort QC tables and plots |

## Install

See the [package metadata](https://pypi.org/project/neuroresp/) for supported Python versions. The default fMRI solver uses only NumPy and SciPy with no external binaries.

```sh
python -m pip install neuroresp
```

Install `python -m pip install "neuroresp[meg]"` to read raw MEG and EEG files with MNE, install `python -m pip install "neuroresp[fnirs]"` to read `.snirf` files with `h5py`, or pass `--backend afni` if AFNI `3dvolreg` is installed.

---

## Recover breathing from raw fMRI (`neuroresp extract`)

Every breath changes the amount of air in the lungs and shifts the magnetic field at the head, nudging echo-planar fMRI images back and forth along the phase-encoding axis (Raj et al., 2001; Van de Moortele et al., 2002). Standard motion correction samples that shift only once per volume, which aliases faster breathing whenever TR is 1.4 seconds or longer.

`neuroresp extract` aligns slice groups at their native acquisition times instead, sampling the same field shift 8 to 20 times per second in multiband scans (Hocke & Frederick, 2021) or across interleaved passes and slices in legacy single-band scans. For multi-run BIDS cohorts, `neuroresp batch` plans and runs extractions locally or as Slurm job arrays.

```sh
neuroresp extract sub-01_task-rest_echo-1_bold.nii.gz --out derivatives/neuroresp/sub-01/rest
```

This writes a BIDS physiology file (`*_desc-mri_physio.tsv.gz`), a processed waveform (`respiration.csv`), a breath table (`breaths.tsv`), run summaries (`summary.json`), and a four-panel quality report (`qc.png`). Scan polarity sets the sign of the shift, so telling inhalation from exhalation requires an external reference. Large head movements and unusually regular breathing locked to the repetition rate can also distort the trace. See [Scientific Approach](https://github.com/brain-body-cognition/neuroresp/blob/main/docs/approach.md#sub-tr-sampling-from-multiband-slice-stacks), [Comparisons & Limits](https://github.com/brain-body-cognition/neuroresp/blob/main/docs/comparisons.md#measurement-limits), and [Usage](https://github.com/brain-body-cognition/neuroresp/blob/main/docs/usage.md#extract-breathing-from-raw-fmri).

---

## Remove breathing noise and motion artefacts (`neuroresp denoise`, `neuroresp motion`)

Breathing enters fMRI at two timescales: fast ripples with every breath, and slow cortical blood-flow waves driven by arterial CO₂ 8 to 15 seconds later (Glover et al., 2000; Birn et al., 2008). Multi-echo ICA (`tedana`) removes focal motion cleanly but keeps much of this respiratory variance because CO₂ alters T2* oxygenation much like neural activity (Power et al., 2018; DuPre et al., 2021).

The first echo in a multi-echo scan (`TE ≈ 10–14 ms`) carries minimal BOLD contrast while still capturing the magnetic field shift of every breath. `neuroresp denoise` uses that Echo-1 trace to clean both fast and slow respiratory variance, projecting motion and breathing regressors orthogonal to rejected `tedana` components so sequential regression cannot reintroduce removed noise (Lindquist et al., 2019).

![Real multi-echo Echo-1 tracking vs nasal CO2 and post-tedana cleanup](https://raw.githubusercontent.com/brain-body-cognition/neuroresp/main/docs/figures/readme_multiecho_echo1.png)

*Figure 2. Left: Echo-1 slice stacking tracks direct nasal CO₂ across a TR 2.0 s multi-echo scan where whole-volume motion aliases (OpenNeuro `ds004662`). Right: orthogonal post-`tedana` Echo-1 regression cuts surviving fast breath-phase and slow respiratory variance across 30 resting scans (OpenNeuro `ds006926`).*

```sh
# fMRIPrep / nilearn confounds
neuroresp denoise derivatives/neuroresp/sub-01/rest/respiration.csv \
  --nifti-in sub-01_task-rest_desc-preproc_bold.nii.gz \
  --out-confounds sub-01_task-rest_desc-resp_confounds.tsv

# Post-tedana multi-echo cleanup with joint motion and respiratory orthogonalisation
neuroresp denoise derivatives/neuroresp/sub-01/rest/respiration.csv \
  --nifti-in desc-denoised_bold.nii.gz --nifti-out desc-respclean_bold.nii.gz \
  --motion motion.1D --tedana-mixing desc-ICA_mixing.tsv --tedana-metrics desc-tedana_metrics.tsv \
  --out-confounds desc-resp_confounds.tsv

# Strip respiratory field shifts from FD (pe_bandstop preserves non-PE motion; use lowpass with a rescaled threshold for ICA-denoised rest)
neuroresp motion decensor Movement_Regressors.txt --tr 0.72 --method pe_bandstop --pe-axis 0 --out fd-rest
```

`neuroresp motion` also tracks breathing directly from fast-TR motion tables (`track`) and separates field shifts from physical nodding across opposite phase-encoding scans (`separate`), supporting AFNI, HCP, fMRIPrep, and SPM motion files. The [interactive respiratory motion explainer](https://brain-body-cognition.github.io/neuroresp/explainers/respiratory-motion/) shows why, with HCP-calibrated polarity, censoring and TR examples and the matching command for each setting. See [Multi-echo ICA and Echo 1](https://github.com/brain-body-cognition/neuroresp/blob/main/docs/approach.md#multi-echo-ica-and-echo-1), [Motion censoring and head nodding](https://github.com/brain-body-cognition/neuroresp/blob/main/docs/approach.md#motion-censoring-and-head-nodding), and [Usage](https://github.com/brain-body-cognition/neuroresp/blob/main/docs/usage.md#clean-tedana-outputs-with-joint-orthogonalisation).

---

## Measure breathing from belts and airway sensors (`neuroresp belt`, `neuroresp airflow`)

Chest-wall belts and direct airway sensors measure different physical quantities, so `neuroresp` gives each its own command while keeping their outputs compatible with `neuroresp denoise`.

- **`neuroresp belt`** cleans pneumatic and RIP belts, separating rail saturation from loose straps before writing breath tables and `respiration.csv`. On calibrated DC-coupled bands, `--states --polarity-known true --dc-coupled` segments chest-wall expansion, recoil, and peak or trough dwell, and `--second-column` sums paired chest and abdomen RIP bands for within-person contour and hold comparisons.
- **`neuroresp airflow`** analyses spirometry, pneumotachography, and nasal-cannula recordings using per-breath relative flow thresholds, keeping pauses and flow shape comparable across changes in gain. Pass `--calibrated` to compute tidal volume and both accepted-cycle and observed-time minute ventilation in L/s; `respiration.csv` exports an integrated lung-volume proxy for denoising.

```sh
# Scanner belt QC and cycle timing
neuroresp belt sub-01_task-rest_physio.tsv.gz --out belt-rest

# Calibrated dual-band RIP with four-state chest-wall segmentation
neuroresp belt rip.csv --fs 100 --column chest --second-column abdomen --states --polarity-known true --dc-coupled --out rip-states

# Direct airway flow and nasal pressure
neuroresp airflow cannula.csv --column pressure --fs 6 --sensor nasal_pressure --out nasal-rest
neuroresp airflow spirometry.csv --column flow --fs 100 --calibrated --out spirometry-rest
```

See [Hardware belts](https://github.com/brain-body-cognition/neuroresp/blob/main/docs/usage.md#hardware-belts), [Measure direct airway flow](https://github.com/brain-body-cognition/neuroresp/blob/main/docs/usage.md#measure-direct-airway-flow), and [Chest-wall movement versus airway timing](https://github.com/brain-body-cognition/neuroresp/blob/main/docs/comparisons.md#chest-wall-movement-versus-airway-timing).

---

## Repair clipped scanner belts with fMRI (`neuroresp fuse`)

Scanner belts often hit their digital ceiling during deep sighs or slip loose mid-scan. `neuroresp fuse` keeps clean belt cycles inside the scan window and fills saturated or dropped stretches with complete MRI cycles from the same scan. Each sensor switch starts a new segment so breath-to-breath variability stays within one sensor, and sigh counts are withheld whenever belt clipping occurs.

```sh
neuroresp fuse belt-rest derivatives/neuroresp/sub-01/rest --out fused-rest
```

![Rescuing clipped belt breaths with fMRI magnetic-field shifts](https://raw.githubusercontent.com/brain-body-cognition/neuroresp/main/docs/figures/readme_clipping_rescue.png)

*Figure 3. Raw 400 Hz abdominal belt (teal, left axis) alongside 3T fMRI phase-encoding shift (orange, right axis, TR 0.72 s) from a Human Connectome Project resting scan (Van Essen et al., 2013). During the sigh, the belt flattens at its 4095 upper rail (shaded) and then hits its 0 lower rail while the fMRI shift continues tracking the full excursion.*

See [Hybrid belt and MRI cycle fusion](https://github.com/brain-body-cognition/neuroresp/blob/main/docs/usage.md#hybrid-belt-and-mri-cycle-fusion) and [Outputs](https://github.com/brain-body-cognition/neuroresp/blob/main/docs/outputs.md#command-specific-outputs).

---

## Peripheral PPG and breath-resolved capnography (`neuroresp ppg`, `neuroresp capno`)

When a study records a scanner pulse oximeter or nasal capnograph alongside neuroimaging, `neuroresp` handles both directly into the same breath table and BIDS-physio format:

- **`neuroresp ppg`** recovers breathing rate and cycle phase from beat-to-beat pulse amplitude and midpoint negative RR intervals (`>= 5 Hz`, at least 24 s), rejecting unmodulated pulse traces through physical curvature, sampling, and spectral noise floors. Across 226 paired HARP recordings (five cohorts), 169 passed QC with 0.53 breaths/min median absolute rate error (78% within 2 bpm, breath F1 0.76, PLV 0.72); slow respiratory variation tracked references weakly (median r = 0.12), so use PPG for breathing rate and phase rather than breath depth.
- **`neuroresp capno`** extracts breath-by-breath end-tidal CO₂ (converting `%` CO₂ to mmHg at configurable barometric pressure, or keeping `a.u.` for uncalibrated channels), late-expiratory Phase III plateau slopes, elevated inspired-CO₂ flags, and >= 4 s near-zero candidate hold masks, alongside an interpolated `etco2.csv` trace and `estimate_capno_delay` / `build_etco2_confounds` helpers in Python. Across 1,028 recordings (634,007 cycles), CapnoBase achieved 0.988 inspiratory-onset F1, 0.027 bpm rate MAE, and 0.11 mmHg EtCO₂ MAE, while `ds005418` gas-challenge runs matched mask flow at 0.92 s lag (r = 0.82).

```sh
# Recover breathing rate and phase from a BIDS pulse oximeter or CSV PPG
neuroresp ppg sub-01_task-rest_physio.tsv.gz --out derivatives/neuroresp/sub-01/ppg

# Extract breath-resolved EtCO2, Phase III slopes, and delay-corrected timing from a capnogram
neuroresp capno sub-01_task-rest_desc-gas_physio.tsv.gz --delay-s 1.5 --out derivatives/neuroresp/sub-01/capno
```

See [Breathing from peripheral PPG](https://github.com/brain-body-cognition/neuroresp/blob/main/docs/approach.md#breathing-from-peripheral-ppg), [Breath-resolved capnography](https://github.com/brain-body-cognition/neuroresp/blob/main/docs/approach.md#breath-resolved-capnography-and-end-tidal-co2), [Comparisons & Limits](https://github.com/brain-body-cognition/neuroresp/blob/main/docs/comparisons.md#peripheral-ppg-across-five-harp-cohorts), and [Usage](https://github.com/brain-body-cognition/neuroresp/blob/main/docs/usage.md#recover-breathing-from-peripheral-ppg).

---

## Recover breathing in MEG and EEG (`neuroresp meg`)

Most MEG and EEG studies record chest ECG without a breathing belt. Heart-rate variability estimators weaken with age, whereas chest expansion keeps tilting the heart relative to the electrodes on every beat (Moody et al., 1985). `neuroresp meg` recovers breathing from beat-by-beat QRS amplitude and area, strips slow vasomotor drift, leaves beat dropouts as gaps, and combines morphology with respiratory sinus arrhythmia (RSA; Yasuma & Hayano, 2004) for rate and approximate inspiratory sign. Built-in checks reject unmodulated ECG traces and flag runs where breathing rate shifts substantially mid-recording.

![Single-lead ECG recovery vs. physical chest belt and NeuroKit2 across adult ageing](https://raw.githubusercontent.com/brain-body-cognition/neuroresp/main/docs/figures/readme_ecg_schumann.png)

*Figure 4. Left: ECG-derived breathing vs. a physical chest belt and heart-rate-only estimation in a 68-year-old adult. Right: rate concordance against physical chest belts across young adults, older adults, and one-week retest sessions in the PhysioNet Autonomic Aging dataset (51 adults, 98 resting runs; Schumann & Bär, 2022).*

```sh
neuroresp meg sub-01_task-rest_meg.fif --ecg-ch ECG001 --out derivatives/neuroresp/sub-01/meg --prefix sub-01_task-rest
```

Raw MEG recordings with continuous head localisation also capture breathing through small nodding and front-to-back head movements. Elekta/MEGIN `.fif` files supply active head-position indicator coils (`cHPI`), and CTF `.ds` datasets supply the nine `HLC` fiducial channels, which `neuroresp` converts to the same head poses. Pass `--source chpi` for head-motion extraction, or `--source both` to export both trackers and orient the mechanical trace using ECG.

![MEG head-coil motion vs. ECG-derived breathing](https://raw.githubusercontent.com/brain-body-cognition/neuroresp/main/docs/figures/readme_meg_chpi_vs_ecg.png)

*Figure 5. Mechanical head-coil motion (`cHPI`) aligned against independent ECG-derived respiration in a real human MEG recording (OpenNeuro `ds008861`).*

See [ECG shape and heart rate in MEG and EEG](https://github.com/brain-body-cognition/neuroresp/blob/main/docs/approach.md#ecg-shape-and-heart-rate-in-meg-and-eeg), [Comparisons & Limits](https://github.com/brain-body-cognition/neuroresp/blob/main/docs/comparisons.md#benchmarks), and [Usage](https://github.com/brain-body-cognition/neuroresp/blob/main/docs/usage.md#recover-breathing-from-meg-and-eeg) for validation tables, `.npz` inputs, and polarity flags.

---

## Recover breathing and clean haemoglobin in fNIRS (`neuroresp fnirs`)

Continuous-wave fNIRS caps sampled at 5 Hz or faster capture the arterial heartbeat across scalp optodes. Because ~0.10 Hz Mayer blood-pressure waves frequently overpower breathing in direct haemoglobin traces, `neuroresp fnirs extract` screens optode pairs by intensity CV and cardiac Scalp Coupling Index (SCI), tracks cardiac pulse amplitude and beat-interval RSA as a head-mounted PPG, and combines them with direct optical cues in a 1/f-whitened spectrum. When cardiac modulation is absent or sampling drops too low to resolve beats, it falls back to direct optical cues and flags the run for review. Sign orientation uses optical RSA as an approximate polarity anchor rather than spirometric airflow.

Standard zero-lag short-separation regression (SSR) fits slow scalp drift and can leave substantial fast respiratory variance in long-channel HbO, or actively inject fast breathing into long-channel HbR in montages where short and long HbR sit out of phase. `neuroresp fnirs denoise` combines joint short-channel PCA with orthogonalised optical respiratory phase harmonics to remove residual fast breathing while leaving cortical task responses intact, with slow RV-RRF regressors kept opt-in (`--include-slow-rv`) for longer runs.

```sh
# Recover breathing from a raw continuous-wave SNIRF file (>= 5 Hz)
neuroresp fnirs extract sub-01_task-motor_nirs.snirf --out derivatives/neuroresp/sub-01/fnirs

# Run joint short-channel PCA plus orthogonalised optical harmonics
neuroresp fnirs denoise sub-01_task-motor_nirs.snirf \
  --resp derivatives/neuroresp/sub-01/fnirs \
  --out derivatives/neuroresp/sub-01/fnirs_clean
```

See [Optical head-PPG extraction and short-channel denoising](https://github.com/brain-body-cognition/neuroresp/blob/main/docs/approach.md#optical-head-ppg-extraction-and-short-channel-denoising-in-fnirs), [fNIRS cross-cohort benchmarks and boundaries](https://github.com/brain-body-cognition/neuroresp/blob/main/docs/comparisons.md#fnirs-cross-cohort-benchmarks-and-boundaries), [Usage](https://github.com/brain-body-cognition/neuroresp/blob/main/docs/usage.md#extract-and-denoise-breathing-in-fnirs), and [Tutorial 6](https://github.com/brain-body-cognition/neuroresp/blob/main/docs/tutorials/fnirs-optical-respiration.md).

---

## Forward modelling and synthetic data (`phrenic`)

Need synthetic ground truth to test a pipeline, demonstrate belt clipping, slow-TR aliasing, and two-layer fNIRS short-channel lag, or explore lung and chest-wall mechanics? Use our sister package [`phrenic`](https://github.com/brain-body-cognition/phrenic) (or try its [interactive breathing simulator](https://brain-body-cognition.github.io/phrenic/) directly in your browser). The CSV, BIDS-physio TSV/JSON, NPZ, and optical outputs written by `phrenic` plug straight into `neuroresp`:

```sh
phrenic simulate --out demo --preset quiet_rest --duration-s 90 --sigh-times 18 \
  --hold 42:6 --hold-phase peak --belt-clip-quantile 0.92 --loose 68:5
neuroresp airflow demo/flow.csv --fs 100 --calibrated --out demo/airflow
neuroresp belt demo/sub-sim_task-rest_desc-rip_physio.tsv.gz --dc-coupled --states --polarity-known true --loose-min-s 0 --out demo/belt
neuroresp meg demo/ecg.npz --source ecg --out demo/meg
```

---

## Documentation

The documentation site is at [brain-body-cognition.github.io/neuroresp](https://brain-body-cognition.github.io/neuroresp/).

- [Overview and Workflow Selector](https://github.com/brain-body-cognition/neuroresp/blob/main/docs/index.md)
- [Installation](https://github.com/brain-body-cognition/neuroresp/blob/main/docs/installation.md)
- [Scientific Approach](https://github.com/brain-body-cognition/neuroresp/blob/main/docs/approach.md)
- [Method Comparisons and Measurement Limits](https://github.com/brain-body-cognition/neuroresp/blob/main/docs/comparisons.md)
- [Research Applications](https://github.com/brain-body-cognition/neuroresp/blob/main/docs/applications.md)
- [Usage (CLI & Python API)](https://github.com/brain-body-cognition/neuroresp/blob/main/docs/usage.md)
- [Tutorials (Runnable Quarto Walkthroughs)](https://github.com/brain-body-cognition/neuroresp/blob/main/docs/tutorials/index.md)
- [Outputs and Quality Control](https://github.com/brain-body-cognition/neuroresp/blob/main/docs/outputs.md)
- [FAQ](https://github.com/brain-body-cognition/neuroresp/blob/main/docs/faq.md)
- [HARP archive on Hugging Face](https://huggingface.co/datasets/brain-body-cognition/harp-public), [Dataset adapters on GitHub](https://github.com/brain-body-cognition/harp)
- [Companion forward simulator: `phrenic`](https://github.com/brain-body-cognition/phrenic) ([interactive browser simulator](https://brain-body-cognition.github.io/phrenic/))

## Key References

- **Sub-TR fMRI extraction (`extract`)**: Raj, Anderson, & Gore (2001, *Phys. Med. Biol.*); Van de Moortele et al. (2002, *Magn. Reson. Med.*); Hocke & Frederick (2021, *Magn. Reson. Med.*, 85(1), 309–315).
- **BOLD denoising and multi-echo ICA (`denoise`)**: Glover, Li, & Ress (2000, *Magn. Reson. Med.*); Birn et al. (2006, 2008, *NeuroImage*); Chang & Glover (2009, *NeuroImage*); Kundu et al. (2012, *NeuroImage*); Power et al. (2018, *PNAS*); Lindquist et al. (2019, *Hum. Brain Mapp.*); Lynch et al. (2020, *Cell Rep.*); DuPre et al. (2021, *JOSS*); Moia et al. (2021, *NeuroImage*); Kovářová & Mikl (2025, *Hum. Brain Mapp.*).
- **Respiratory motion and FD decensoring (`motion`, `fuse`)**: Power et al. (2019, *NeuroImage*); Fair et al. (2020, *NeuroImage*); Gratton et al. (2020, *NeuroImage*); Pipoly et al. (2026, *Hum. Brain Mapp.*); Sadil et al. (2026, *bioRxiv*).
- **ECG-derived respiration (`meg`)**: Moody et al. (1985, *Comput. Cardiol.*); Yasuma & Hayano (2004, *Chest*).
- **Optical fNIRS extraction and short-channel denoising (`fnirs`)**: Kirilina et al. (2013, *Front. Hum. Neurosci.*); Tachtsidis & Scholkmann (2016, *Neurophotonics*); von Lühmann et al. (2020, *NeuroImage*); Santosa et al. (2020, *Neurophotonics*); Scholkmann et al. (2022, *Neurophotonics*); Shahbakhti et al. (2023, *Sensors*).
- **Related image-based comparators**: Aslan, Hocke, Schwarz, & Frederick (2019, *NeuroImage*, `happy`); Jaffray et al. (2024, *Imaging Neurosci.*); Addeh et al. (2025, *Magn. Reson. Med.*; 2026, *Imaging Neurosci.*).

## Validation Datasets & Acknowledgements

Computational work was supported by the Viper and Vardent high-performance computing clusters at the University of Hull. Benchmark figures and validation tables were evaluated on open-access recordings from the following datasets:

- McNabb, C., Driver, I., Hyde, V., et al. (2025). WAND: A multi-modal dataset integrating advanced MRI, MEG, and TMS for multi-scale brain analysis. *Scientific Data*. https://doi.org/10.1038/s41597-024-04154-7
- Nooner, K. B., Colcombe, S. J., Tobe, R. H., et al. (2012). The NKI-Rockland Sample: A model for accelerating the pace of discovery science in psychiatry. *Frontiers in Neuroscience*. https://doi.org/10.3389/fnins.2012.00152
- Schumann, A., & Bär, K.-J. (2022). Autonomic aging: A dataset to quantify changes of cardiovascular autonomic function during healthy aging. *Scientific Data*. https://doi.org/10.1038/s41597-022-01202-y
- Van Essen, D. C., Smith, S. M., Barch, D. M., et al. (2013). The WU-Minn Human Connectome Project: An overview. *NeuroImage*. https://doi.org/10.1016/j.neuroimage.2013.05.041 *(Data were provided in part by the Human Connectome Project, WU-Minn Consortium, Principal Investigators David Van Essen and Kamil Ugurbil, 1U54MH091657, funded by the 16 NIH Institutes and Centers supporting the NIH Blueprint for Neuroscience Research and by the McDonnell Center for Systems Neuroscience at Washington University.)*
- Wakeman, D. G., & Henson, R. N. (2015). A multi-subject, multi-modal human neuroimaging dataset. *Scientific Data*. https://doi.org/10.1038/sdata.2015.1
- Additional OpenNeuro multi-echo, cortico-spinal, gas-challenge, sleep, MEG, and fNIRS recordings (`ds004662`, `ds006926`, `ds008861`, `ds005883`, `ds004514`, `ds005418`, `ds003192`, `ds005555` BOAS), cross-device fNIRS and physiological cohorts (MULPA, von Lühmann Dataset I, DOMRIBrain, Adib et al., CapnoBase, BIDMC, VitalDB), and calibrated spirometry/RIP recordings used for airflow, belt-state, PPG, capnography, and optical benchmarks (see [Comparisons & Limits](https://github.com/brain-body-cognition/neuroresp/blob/main/docs/comparisons.md)).

## Citation & License

If you use `neuroresp` in published work, please cite [CITATION.cff](https://github.com/brain-body-cognition/neuroresp/blob/main/CITATION.cff) (DOI: [10.5281/zenodo.24832244](https://doi.org/10.5281/zenodo.24832244)). Released under the [MIT License](https://github.com/brain-body-cognition/neuroresp/blob/main/LICENSE).
