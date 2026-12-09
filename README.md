<p align="center">
  <picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/brain-body-cognition/neuroresp/main/docs/assets/logos/neuroresp-lockup-dark.svg"><img src="https://raw.githubusercontent.com/brain-body-cognition/neuroresp/main/docs/assets/logos/neuroresp-lockup-light.svg" height="52" alt="neuroresp"></picture>
</p>

<p align="center">
  <strong>Recover human breathing from brain scans and pulse sensors, and remove respiratory artefacts from neuroimaging data.</strong>
</p>

<p align="center">
  <a href="https://brain-body-cognition.github.io/neuroresp/">Documentation</a> &nbsp;&nbsp;
  <a href="https://brain-body-cognition.github.io/neuroresp/explainers/respiratory-motion/">Respiratory Motion Explainer</a> &nbsp;&nbsp;
  <a href="https://pypi.org/project/neuroresp/">PyPI</a> &nbsp;&nbsp;
  <a href="https://doi.org/10.5281/zenodo.24832244">Zenodo DOI</a>
</p>

---

Many neuroimaging archives omit breathing belts, or record scanner belts that clip and slip mid-scan. `neuroresp` recovers breath-by-breath timing and slow respiratory variation directly from fMRI, MEG, fNIRS, and peripheral pulse recordings, and removes respiratory artefacts from fMRI and fNIRS pipelines.

Every method runs on signal physics in pure NumPy and SciPy with no model training, writing shared BIDS-style physiology streams, breath tables, and visual quality reports.

![Real human recordings: breathing recovered from brain scans and ECG vs. direct references](https://raw.githubusercontent.com/brain-body-cognition/neuroresp/main/docs/figures/hero_real_overlays.png)

## Install

```sh
python -m pip install neuroresp
```

Optional extras: `neuroresp[meg]` for raw MEG and EEG files, and `neuroresp[fnirs]` for `.snirf` optical files.

---

## fMRI extraction and denoising

Breathing shifts echo-planar fMRI images along the phase-encoding axis. `neuroresp extract` tracks that shift at native slice-acquisition times across multiband and legacy single-band scans, avoiding whole-volume aliasing at standard repetition times.

`neuroresp denoise` builds fast breath-phase and slow vascular regressors for `fMRIPrep`, `nilearn`, and post-`tedana` multi-echo pipelines using the nearly BOLD-free first echo. `neuroresp motion` strips respiratory field shifts from framewise displacement before volume censoring.

```sh
# Recover sub-TR breathing directly from raw 4D fMRI
neuroresp extract sub-01_task-rest_echo-1_bold.nii.gz --out derivatives/neuroresp/sub-01/rest

# Remove residual breathing after multi-echo tedana without reintroducing rejected noise
neuroresp denoise derivatives/neuroresp/sub-01/rest/respiration.csv \
  --nifti-in desc-denoised_bold.nii.gz --nifti-out desc-respclean_bold.nii.gz \
  --motion motion.1D --tedana-mixing desc-ICA_mixing.tsv --tedana-metrics desc-tedana_metrics.tsv

# Strip respiratory field shifts from framewise displacement
neuroresp motion decensor Movement_Regressors.txt --tr 0.72 --method pe_bandstop --pe-axis 0 --out fd-rest
```

![Real multi-echo Echo-1 tracking vs nasal CO2 and post-tedana cleanup](https://raw.githubusercontent.com/brain-body-cognition/neuroresp/main/docs/figures/readme_multiecho_echo1.png)

For an interactive walkthrough of why breathing shifts fMRI motion traces, see the [Respiratory Motion Explainer](https://brain-body-cognition.github.io/neuroresp/explainers/respiratory-motion/). When a scanner belt clips on deep breaths, `neuroresp fuse` can bridge saturated stretches with MRI breaths from the same scan.

---

## MEG, fNIRS, and peripheral PPG

- **MEG and EEG (`neuroresp meg`):** Recovers breathing from single-lead chest ECG morphology and respiratory sinus arrhythmia, or from continuous head-position coils (Elekta `cHPI` and CTF `HLC`).
- **Optical fNIRS (`neuroresp fnirs`):** Tracks breathing from scalp head-PPG modulation (avoiding slow Mayer blood-pressure waves) and cleans residual fast breathing after short-separation regression.
- **Peripheral PPG (`neuroresp ppg`):** Recovers breathing rate and cycle phase from finger or scanner pulse oximeters with explicit modulation quality gates.

```sh
neuroresp meg sub-01_task-rest_meg.fif --ecg-ch ECG001 --out derivatives/neuroresp/sub-01/meg
neuroresp fnirs extract sub-01_task-motor_nirs.snirf --out derivatives/neuroresp/sub-01/fnirs
neuroresp ppg sub-01_task-rest_physio.tsv.gz --out derivatives/neuroresp/sub-01/ppg
```

---

## Documentation & Ecosystem

Full CLI and Python API guides, runnable tutorials, cohort benchmarks, measurement limits, and references live at [brain-body-cognition.github.io/neuroresp](https://brain-body-cognition.github.io/neuroresp/).

`neuroresp` is developed by the [Brain, Body & Cognition Group](https://brain-body-cognition.github.io/) at the University of Hull alongside [`phrenic`](https://github.com/brain-body-cognition/phrenic) (direct respiratory belt, airflow, and capnography detection, visual QC, and forward physiological modelling) and [HARP](https://github.com/brain-body-cognition/harp) (a harmonised multi-cohort archive of human respiratory recordings).

## Citation & Licence

If you use `neuroresp` in published work, please cite [CITATION.cff](https://github.com/brain-body-cognition/neuroresp/blob/main/CITATION.cff) (DOI: [10.5281/zenodo.24832244](https://doi.org/10.5281/zenodo.24832244)). Released under the [MIT Licence](https://github.com/brain-body-cognition/neuroresp/blob/main/LICENSE).
