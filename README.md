<p align="center">
  <picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/brain-body-cognition/neuroresp/main/docs/assets/logos/neuroresp-lockup-dark.svg"><img src="https://raw.githubusercontent.com/brain-body-cognition/neuroresp/main/docs/assets/logos/neuroresp-lockup-light.svg" height="52" alt="neuroresp"></picture>
</p>

<p align="center">
  <strong>Open-source Python toolkit for recovering breathing from neuroimaging data and removing respiratory artefacts.</strong>
</p>

<p align="center">
  <a href="https://github.com/brain-body-cognition/neuroresp/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-0d9488.svg" alt="License: MIT"></a>
  <a href="https://doi.org/10.5281/zenodo.24832244"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.24832244.svg" alt="DOI"></a>
  <img src="https://img.shields.io/badge/BIDS-Physio-2563eb.svg" alt="BIDS Physio">
</p>

<p align="center">
  <a href="https://brain-body-cognition.github.io/neuroresp/">Documentation</a> &nbsp;&nbsp;
  <a href="https://brain-body-cognition.github.io/neuroresp/explainers/respiratory-motion/">Respiratory Motion Explainer</a> &nbsp;&nbsp;
  <a href="https://brain-body-cognition.github.io/neuroresp/tutorials/">Tutorials</a> &nbsp;&nbsp;
  <a href="https://brain-body-cognition.github.io/neuroresp/comparisons/">Benchmarks &amp; Limits</a> &nbsp;&nbsp;
  <a href="https://pypi.org/project/neuroresp/">PyPI</a>
</p>

---

`neuroresp` is a suite of physics-based Python tools for neuroimaging studies where breathing is missing, distorted, or contaminating brain signals:

- **Recover breathing from brain scans and companion channels:** Extract breathing from raw multiband or single-band fMRI slices (`extract`), fast-TR motion logs (`motion`), chest ECG or MEG head-position coils (`meg`), continuous-wave or TD-moments fNIRS caps (`fnirs`), peripheral or SNIRF `aux` pulse oximetry (`ppg`), and expired CO₂ capnograms (`capno`), or bridge clipped scanner belts with fMRI breaths from the same scan (`fuse`).
- **Remove respiratory artefacts from fMRI and fNIRS:** Build fast breath-phase and slow vascular regressors for `fMRIPrep`, `nilearn`, and post-`tedana` multi-echo pipelines (`denoise`), clean residual fast breathing after short-separation regression in fNIRS (`fnirs denoise`), and strip thoracic field shifts from framewise displacement before volume censoring (`motion`).

Every tool runs in pure NumPy and SciPy with no training data, writing breath tables, BIDS-style physiology streams, and visual quality reports in one shared format.

![Real human recordings: breathing recovered from brain scans and ECG vs. direct references](https://raw.githubusercontent.com/brain-body-cognition/neuroresp/main/docs/figures/hero_real_overlays.png)

*Figure 1. Sixty-second real-data overlays comparing breathing recovered by `neuroresp` (orange) against physical belts (teal) and exhaled CO₂ (dashed blue) across 7T multiband fMRI (WAND), legacy single-band 3T fMRI above the volume Nyquist limit, and single-lead chest ECG (Autonomic Aging dataset). See [Comparisons & Limits](https://brain-body-cognition.github.io/neuroresp/comparisons/) for full cohort benchmarks.*

## Tools at a glance

| Input | Command | Purpose |
| :--- | :--- | :--- |
| **Raw 4D fMRI (multiband or single-band)** | [`neuroresp extract`](https://brain-body-cognition.github.io/neuroresp/usage/#extract-breathing-from-raw-fmri) | Recovers sub-TR breathing from slice-group magnetic field shifts |
| **fMRI or `tedana` multi-echo outputs** | [`neuroresp denoise`](https://brain-body-cognition.github.io/neuroresp/usage/#build-confounds-for-fmriprep-and-nilearn) | Builds fast phase and slow vascular regressors, orthogonal to rejected `tedana` components |
| **Six-parameter motion file** | [`neuroresp motion`](https://brain-body-cognition.github.io/neuroresp/usage/#motion-tracking-and-fd-decensoring) | Tracks breathing at short TRs, separates field shifts from nodding, and strips respiratory shifts from FD |
| **Clipped belt + fMRI (+ optional ECG)** | [`neuroresp fuse`](https://brain-body-cognition.github.io/neuroresp/usage/#hybrid-belt-and-mri-cycle-fusion) | Bridges clipped belt stretches with MRI B0 cycles from the same scan |
| **MEG or EEG (ECG or Elekta cHPI / CTF HLC)** | [`neuroresp meg`](https://brain-body-cognition.github.io/neuroresp/usage/#recover-breathing-from-meg-and-eeg) | Recovers breathing from QRS morphology, RSA, and continuous head-coil motion |
| **Raw CW or TD-moments fNIRS (`.snirf`)** | [`neuroresp fnirs`](https://brain-body-cognition.github.io/neuroresp/usage/#extract-and-denoise-breathing-in-fnirs) | Recovers breath timing from SCI-screened optical channels and cleans fast breathing after short-channel PCA |
| **Peripheral or SNIRF `aux` PPG** | [`neuroresp ppg`](https://brain-body-cognition.github.io/neuroresp/usage/#recover-breathing-from-peripheral-ppg) | Recovers breathing rate and cycle phase from pulse amplitude and RSA with modulation QC |
| **Capnogram / expired CO₂** | [`neuroresp capno`](https://brain-body-cognition.github.io/neuroresp/usage/#measure-end-tidal-co2-and-capnography) | Extracts breath-resolved EtCO₂, Phase III plateau slopes, gas delays, and EtCO₂ confounds |
| **Full BIDS study** | [`neuroresp batch`](https://brain-body-cognition.github.io/neuroresp/usage/#batch-processing-and-slurm-arrays) | Discovers runs, executes locally or on Slurm, and builds cohort QC tables |

## Install

```sh
python -m pip install neuroresp
```

Install `python -m pip install "neuroresp[meg]"` for raw MEG/EEG files (MNE), or `python -m pip install "neuroresp[fnirs]"` for `.snirf` optical files.

---

## Recover breathing from raw fMRI (`neuroresp extract`)

Every breath changes the amount of air in the lungs and shifts the magnetic field at the head, nudging echo-planar fMRI images back and forth along the phase-encoding axis. Standard motion correction samples that shift only once per volume, which aliases faster breathing whenever TR is 1.4 seconds or longer.

`neuroresp extract` aligns slice groups at their native acquisition times instead, sampling the same field shift 8 to 20 times per second in multiband scans or across interleaved passes in legacy single-band scans. For multi-run BIDS cohorts, `neuroresp batch` runs extractions locally or as Slurm job arrays.

```sh
neuroresp extract sub-01_task-rest_echo-1_bold.nii.gz --out derivatives/neuroresp/sub-01/rest
```

Scan polarity sets the sign of the shift, so telling inhalation from exhalation requires an external reference. See [Scientific Approach](https://brain-body-cognition.github.io/neuroresp/approach/) and [Comparisons & Limits](https://brain-body-cognition.github.io/neuroresp/comparisons/#measurement-limits) for full output specs and boundaries.

---

## Remove breathing noise and motion artefacts (`neuroresp denoise`, `neuroresp motion`)

Breathing enters fMRI at two timescales: fast ripples with every breath, and slow cortical blood-flow waves driven by arterial CO₂ 8 to 15 seconds later. Multi-echo ICA (`tedana`) removes focal motion cleanly but keeps substantial respiratory variance because CO₂ alters T2* oxygenation much like neural activity.

The first echo in a multi-echo scan carries minimal BOLD contrast while still capturing the magnetic field shift of every breath. `neuroresp denoise` uses that Echo-1 trace to clean both fast and slow respiratory variance, projecting motion and breathing regressors orthogonal to rejected `tedana` components so sequential regression cannot reintroduce removed noise.

![Real multi-echo Echo-1 tracking vs nasal CO2 and post-tedana cleanup](https://raw.githubusercontent.com/brain-body-cognition/neuroresp/main/docs/figures/readme_multiecho_echo1.png)

*Figure 2. Left: Echo-1 slice stacking tracks direct nasal CO₂ across a TR 2.0 s multi-echo scan where whole-volume motion aliases (OpenNeuro `ds004662`). Right: orthogonal post-`tedana` Echo-1 regression cuts surviving fast breath-phase and slow respiratory variance across resting scans (OpenNeuro `ds006926`).*

```sh
# Post-tedana multi-echo cleanup with joint motion and respiratory orthogonalisation
neuroresp denoise derivatives/neuroresp/sub-01/rest/respiration.csv \
  --nifti-in desc-denoised_bold.nii.gz --nifti-out desc-respclean_bold.nii.gz \
  --motion motion.1D --tedana-mixing desc-ICA_mixing.tsv --tedana-metrics desc-tedana_metrics.tsv \
  --out-confounds desc-resp_confounds.tsv

# Strip respiratory field shifts from framewise displacement before censoring
neuroresp motion decensor Movement_Regressors.txt --tr 0.72 --method pe_bandstop --pe-axis 0 --out fd-rest
```

`neuroresp motion` also tracks breathing directly from fast-TR motion tables (`track`) and separates field shifts from physical nodding across opposite phase-encoding scans (`separate`). Try the [interactive Respiratory Motion Explainer](https://brain-body-cognition.github.io/neuroresp/explainers/respiratory-motion/) to see how respiratory field shifts affect motion censoring across TRs and phase-encoding directions.

---

## Repair clipped scanner belts with fMRI (`neuroresp fuse`)

Scanner belts often hit their digital ceiling during deep sighs or slip loose mid-scan. `neuroresp fuse` keeps clean belt cycles inside the scan window and fills saturated or dropped stretches with complete MRI cycles from the same scan, starting a new segment at each switch so breath-to-breath variability stays within one sensor.

```sh
neuroresp fuse belt-rest derivatives/neuroresp/sub-01/rest --out fused-rest
```

![Rescuing clipped belt breaths with fMRI magnetic-field shifts](https://raw.githubusercontent.com/brain-body-cognition/neuroresp/main/docs/figures/readme_clipping_rescue.png)

*Figure 3. Raw 400 Hz abdominal belt (teal) alongside 3T fMRI phase-encoding shift (orange, TR 0.72 s) from a Human Connectome Project resting scan. During the sigh, the belt flattens at its upper and lower rails (shaded) while the fMRI shift continues tracking the full breath.*

---

## Recover breathing in MEG and EEG (`neuroresp meg`)

Most MEG and EEG studies record chest ECG without a breathing belt. Heart-rate variability weakens with age, whereas chest expansion keeps tilting the heart relative to the electrodes on every beat. `neuroresp meg` combines beat-by-beat QRS amplitude and area with respiratory sinus arrhythmia (RSA) for rate and approximate inspiratory sign, rejecting unmodulated traces cleanly.

![Single-lead ECG recovery vs. physical chest belt and NeuroKit2 across adult ageing](https://raw.githubusercontent.com/brain-body-cognition/neuroresp/main/docs/figures/readme_ecg_schumann.png)

*Figure 4. Left: ECG-derived breathing vs. a physical chest belt and heart-rate-only estimation in a 68-year-old adult. Right: rate concordance against physical belts across young adults, older adults, and retest sessions (PhysioNet Autonomic Aging dataset).*

Raw MEG recordings with continuous head localisation (Elekta `cHPI` or CTF `HLC`) also capture breathing through small nodding and front-to-back head movements. Pass `--source chpi` for head-coil extraction, or `--source both` to pair coils with ECG polarity.

![MEG head-coil motion vs. ECG-derived breathing](https://raw.githubusercontent.com/brain-body-cognition/neuroresp/main/docs/figures/readme_meg_chpi_vs_ecg.png)

*Figure 5. Mechanical head-coil motion (`cHPI`) aligned against independent ECG-derived respiration in a human MEG recording (OpenNeuro `ds008861`).*

```sh
neuroresp meg sub-01_task-rest_meg.fif --ecg-ch ECG001 --out derivatives/neuroresp/sub-01/meg
```

---

## Recover breathing and clean haemoglobin in fNIRS (`neuroresp fnirs`)

Because slow ~0.10 Hz Mayer blood-pressure waves frequently overpower breathing in direct haemoglobin traces, `neuroresp fnirs extract` screens optode pairs by cardiac Scalp Coupling Index (SCI) and tracks the ~1.2 Hz arterial heartbeat as a head-mounted PPG (with physical spline modulation QC) alongside direct optical cues. Both continuous-wave (`dataType = 1`) and time-domain moments (`dataType = 301`, 0th-moment photon counts, e.g. Kernel Flow2) `.snirf` recordings are supported, with approximate inspiratory sign resolved from optical RSA, pulse-amplitude RIAV, or cranial venous `-OD` drainage (`> 0.16` Hz).

Standard short-separation regression (SSR) can leave substantial fast respiratory variance in long-channel HbO, or inject fast breathing into HbR when scalp and cortical HbR sit out of phase. `neuroresp fnirs denoise` pairs joint short-channel PCA with orthogonalised optical respiratory harmonics to remove residual fast breathing while preserving cortical task responses.

![Belt-free time-domain fNIRS vs. companion aux PPG across the adult lifespan](docs/figures/readme_fnirs_ds009191.png)

*Figure 6. Left: signed 4.76 Hz cortical TD-fNIRS breathing waveform (`neuroresp fnirs extract`, amber) overlaid on independent 9.52 Hz companion `aux` pulse extraction (`neuroresp ppg`, teal) in a 79-year-old adult with no external belt (OpenNeuro `ds009191`, Kernel Flow2). Right: cross-band rate concordance across a stratified 48-participant lifespan sample (ages 18–87); four of the five >2.5 bpm divergences occur in bradycardic older fast breathers where direct fNIRS resolves fast breathing above beat-sampled PPG's cardiac Nyquist ceiling.*

```sh
neuroresp fnirs extract sub-01_task-motor_nirs.snirf --out derivatives/neuroresp/sub-01/fnirs
neuroresp fnirs denoise sub-01_task-motor_nirs.snirf --resp derivatives/neuroresp/sub-01/fnirs --out derivatives/neuroresp/sub-01/fnirs_clean
```

---

## Peripheral PPG and capnography (`neuroresp ppg`, `neuroresp capno`)

When a neuroimaging study records a pulse oximeter (BIDS physio, CSV/TSV, or an embedded SNIRF `aux` pulse channel such as `nirs-physio_counts`) or nasal capnograph, `neuroresp` exports both into the same breath table and BIDS-physio format:

- **`neuroresp ppg`** recovers breathing rate and cycle phase from pulse amplitude and beat intervals while enforcing modulation quality gates (use PPG for rate and phase, not breath depth).
- **`neuroresp capno`** extracts breath-resolved end-tidal CO₂, late-expiratory Phase III plateau slopes, gas-delay estimates, hold masks, and lagged EtCO₂ confound matrices.

```sh
neuroresp ppg sub-01_task-rest_physio.tsv.gz --out derivatives/neuroresp/sub-01/ppg
neuroresp capno sub-01_task-rest_desc-gas_physio.tsv.gz --delay-s 1.5 --out derivatives/neuroresp/sub-01/capno
```

---

## Direct respiratory sensors, forward modelling, and archives

- **Direct respiratory recordings & forward modelling:** For breath landmarks, pauses, events, AC-belt phase-lead checks, HTML quality reports, and mechanistic multi-sensor simulation, use our sister package [`phrenic`](https://github.com/brain-body-cognition/phrenic) (or explore respiratory physics in the browser with [phrenic Lab](https://brain-body-cognition.github.io/phrenic/)).
- **Harmonised datasets:** Multi-cohort respiratory physiology datasets live in [HARP](https://github.com/brain-body-cognition/harp) ([public dataset on Hugging Face](https://huggingface.co/datasets/brain-body-cognition/harp-public)).
- **Full documentation, tutorials, benchmarks, and references:** [brain-body-cognition.github.io/neuroresp](https://brain-body-cognition.github.io/neuroresp/).

## Citation & Licence

If you use `neuroresp` in published work, please cite [CITATION.cff](https://github.com/brain-body-cognition/neuroresp/blob/main/CITATION.cff) (DOI: [10.5281/zenodo.24832244](https://doi.org/10.5281/zenodo.24832244)). Released under the [MIT Licence](https://github.com/brain-body-cognition/neuroresp/blob/main/LICENSE).
