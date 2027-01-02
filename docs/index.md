# neuroresp

neuroresp is a Python toolkit for recovering breathing from neuroimaging recordings and accounting for its effects in the analysis. In fMRI, breathing shifts the magnetic field and can make the images appear to move even when the head stays still. The toolkit uses those shifts to reconstruct a breathing trace when the belt recording is missing or unreliable. It can also estimate breathing from signals such as an ECG or a finger pulse.

A recovered trace can help you study breathing itself, or model its effects on the images. In fMRI, those effects include changes that follow individual breaths and slower fluctuations in the signal. What you can recover depends on the recording: a trace that gives a good estimate of breathing rate may not tell you how deep a breath was or precisely when it began. See the [measurement limits](comparisons.md#measurement-limits) before choosing a method.

For guidance on what to retain during acquisition and data sharing, see [Preserving cardiorespiratory information in neuroimaging archives](preserving-cardiorespiratory-information.md).

## Selecting a workflow

Choose the command matching your recording format. Find harmonised respiratory recordings in the [HARP public archive](https://huggingface.co/datasets/brain-body-cognition/harp-public) and dataset adapters in the [HARP repository](https://github.com/brain-body-cognition/harp). For synthetic coupled recordings with known breath timing and lung mechanics, see the sister package [`phrenic`](https://github.com/brain-body-cognition/phrenic).
For how breathing shifts fMRI images and inflates framewise displacement, try the [interactive respiratory motion explainer](https://brain-body-cognition.github.io/neuroresp/explainers/respiratory-motion/).

| Available data | Command | What it recovers |
| :--- | :--- | :--- |
| **Multi-echo multiband fMRI (`MB ≥ 2`)** | [neuroresp extract](usage.md#extract-breathing-from-raw-fmri) on Echo 1, then [neuroresp denoise](usage.md#clean-tedana-outputs-with-joint-orthogonalisation) | Sub-TR phase-encoding shift from Echo 1 (`TE ≈ 10–14 ms`), projected orthogonal to rejected `tedana` ICA components |
| **Single-echo multiband fMRI (`MB ≥ 2`)** | [neuroresp extract](usage.md#extract-breathing-from-raw-fmri), then [neuroresp denoise](usage.md#build-confounds-for-fmriprep-and-nilearn) | Phase-encoding displacement at `5–25 Hz`, resolving breathing above the `1 / (2·TR)` volume Nyquist limit |
| **Single-band fMRI (`MB = 1`)** | [neuroresp extract](usage.md#extract-breathing-from-raw-fmri) (`interleaved_2pass` or `whole_volume`) | Two observations per TR on odd/even interleaved schedules, or one observation per volume |
| **Fast TR motion logs (`TR ≤ 0.8 s`)** | [neuroresp motion](usage.md#motion-tracking-and-fd-decensoring) | Breath timing from phase-encoding translation, filtered framewise displacement, and opposite-polarity separation |
| **CW or TD-moments fNIRS (`.snirf`)** | [neuroresp fnirs](usage.md#extract-and-denoise-breathing-in-fnirs) | Estimate breathing from the pulse or changes in light absorption and remove its effects from haemoglobin signals |
| **Hardware respiratory belt** | [neuroresp belt](usage.md#hardware-belts) and [neuroresp fuse](usage.md#hybrid-belt-and-mri-cycle-fusion) | Rail saturation and loose strap masks, clean breath cycles, and hybrid cycle tables bridged with MRI breaths |
| **Spirometer, pneumotachograph, or nasal cannula** | [neuroresp airflow](usage.md#measure-direct-airway-flow) | Active inspiratory and expiratory edges, relative pauses, motor shape, calibrated ventilation, and a volume proxy for denoising |
| **Peripheral or SNIRF `aux` PPG** | [neuroresp ppg](usage.md#recover-breathing-from-peripheral-ppg) | Breathing rate and phase from changes in pulse height and time between beats |
| **Capnogram / expired CO₂** | [neuroresp capno](usage.md#measure-end-tidal-co2-and-capnography) | Breath-resolved end-tidal CO₂ (mmHg or a.u.), Phase III plateau slopes, gas-delay estimates, hold masks, and lagged EtCO₂ confounds |
| **MEG or EEG with chest ECG** | [neuroresp meg](usage.md#recover-breathing-from-meg-and-eeg) | 4 Hz waveform and rate from QRS shape and heart rate, with modulation and polarity QC |
| **Raw MEG with head-position coils (Elekta cHPI or CTF HLC)** | [neuroresp meg --source chpi](usage.md#recover-breathing-from-meg-and-eeg) | Continuous 4 Hz breathing trace from nodding and front-to-back head motion, with optional ECG sign orientation |

## Guide structure

1. [Installation](installation.md) covers Python setup, optional `MNE`, `h5py` (SNIRF), and `AFNI` support, and raw file requirements.
2. [Scientific Approach](approach.md) explains magnetic susceptibility physics, multiband slice registration, multi-echo `T2*` dynamics, subspace projection, cardiac and PPG physiology, capnography, and two-layer fNIRS optical physics.
3. [Method Comparisons and Measurement Limits](comparisons.md) compares `neuroresp` across fMRI, fNIRS, PPG, capnography, MEG/EEG, belts, and airflow, reports cross-cohort benchmarks, and states which quantities remain uncalibrated.
4. [Research Applications](applications.md) describes workflows for multi-echo connectivity, beltless neuroimaging, motion censoring, hybrid belt repair, peripheral physiology, and breath-hold reactivity.
5. [Usage](usage.md) gives command and Python examples for `fMRIPrep`, `tedana`, `nilearn`, `MNE`, SNIRF fNIRS, and Slurm clusters.
6. [Tutorials](tutorials/index.md) provides six runnable Quarto walkthroughs covering belts and airflow, fMRI extraction and fusion, multi-echo denoising and FD decensoring, ECG/MEG head-coil tracking, waveform rescue, and fNIRS optical extraction and denoising.
7. [Outputs and Quality Control](outputs.md) defines every generated file, column, JSON field, and quality flag.
8. [FAQ](faq.md) covers volume trimming, inhalation sign conventions, slow predictor choices, single-band scans, PPG and capnography limits, why scalp-only EEG is excluded, and fNIRS boundaries.

## License

`neuroresp` is released under the [MIT License](https://github.com/brain-body-cognition/neuroresp/blob/main/LICENSE).
