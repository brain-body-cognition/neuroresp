# Preserving cardiorespiratory information in neuroimaging archives

Neuroimaging recordings contain information about respiration and cardiac activity that is frequently overlooked or discarded during reconstruction, preprocessing and data sharing. Some of this information can be recovered retrospectively, including in studies conducted without dedicated physiological monitoring.

One example is the treatment of phase information in functional MRI. Conventional BOLD analyses rely primarily on magnitude images, and the corresponding phase images are often omitted from shared datasets. Yet MR phase is highly sensitive to respiration-induced fluctuations in the main magnetic field. Methods such as PREPAIR (Bancelin et al., 2023) exploit complementary information in magnitude and phase images to estimate both respiratory and cardiac signals.

NeuroResp implements several approaches to retrospective physiological signal recovery across fMRI, fNIRS, MEG and EEG. The following recommendations draw on the development and validation of these methods and the wider literature on physiological signal recovery.

## Modality-specific archiving recommendations

| Recording | Data and metadata to retain | Methodological rationale | NeuroResp |
|---|---|---|---|
| **fMRI phase** | Complete phase time series alongside magnitude images, including phase scaling information. | Temporal changes in MR phase permit recovery of respiratory and cardiac fluctuations (Bancelin et al., 2023). | `phase` (in development) |
| **fMRI magnitude** | Native EPI images before spatial resampling and slice-timing correction, with slice acquisition times and phase-encoding direction. | Slice-group registration permits respiratory sampling at substantially higher temporal resolution than the volume acquisition rate (Hocke & Frederick, 2021). | `extract` |
| **Multi-echo fMRI** | All individual echoes, including magnitude and phase where available, with their respective echo times. | Short-TE images facilitate respiratory tracking. The complete echo series permits characterisation of the echo-time dependence of physiological fluctuations. | `extract`, `denoise`; `phase` (in development) |
| **fMRI realignment** | Unfiltered six-parameter motion estimates for all volumes, with coordinate conventions and phase-encoding polarity. | Respiratory field fluctuations produce apparent displacement along the phase-encoding axis (Power et al., 2019; Fair et al., 2020). | `motion` |
| **fNIRS** | Unfiltered optical intensity at native sampling resolution for all wavelengths and source–detector pairs, including short-separation channels. | Cardiac pulsatility and its respiratory modulation may be attenuated or eliminated during haemoglobin preprocessing. | `fnirs` |
| **MEG** | Continuous head-localisation recordings, coil geometry and coordinate information. | Respiratory movements of the head provide an independent source of respiratory information. | `meg` |
| **Simultaneous EEG–fMRI** | Carbon-wire loop recordings before artefact correction. | Movement-related voltages contain information about respiratory motion within the magnetic field. | `meg --source cwl` |
| **ECG** | Original waveform, sampling frequency, lead configuration and filter settings. | Respiration modulates both cardiac intervals and QRS morphology. Beat timings alone preserve only the former. | `meg` |
| **Photoplethysmography** | Original pulse waveform, sampling frequency, sensor location and gain settings. | Respiratory modulation of pulse amplitude and interbeat intervals provides complementary estimates of breathing. | `ppg` |

## Acquisition and export

Some recording systems require explicit configuration to export signals acquired during routine scanning. MRI phase images, continuous head-localisation data and auxiliary physiological channels are particularly relevant examples.

For fMRI, magnitude and phase images can be represented using the existing BIDS `part-mag` and `part-phase` conventions. For fNIRS, preservation of cardiac pulsatility also depends on the original acquisition frequency. SNIRF supports retention of native intensity measurements, probe geometry, timestamps and auxiliary recordings.

## Temporal synchronisation and metadata

Retrospective estimation of respiratory phase relative to experimental events depends on accurate temporal alignment between imaging, physiological and behavioural recordings.

Relevant metadata include:

- **MRI:** `SliceTiming`, `SliceEncodingDirection`, `PhaseEncodingDirection`, `RepetitionTime`, `EchoTime` and `MultibandAccelerationFactor`.
- **Physiological recordings:** `SamplingFrequency`, `StartTime`, `Columns`, measurement units and sensor configuration.
- **Synchronisation:** scanner triggers, synchronisation markers, discarded volumes, recording interruptions and clock offsets.

Where dedicated respiratory monitoring was performed, original recordings should be retained alongside processed derivatives. Partially compromised recordings can still provide independent information about respiratory timing, polarity and signal quality.

## Storage requirements

Motion parameters, acquisition metadata and auxiliary physiological recordings generally account for a small fraction of total imaging storage. Retaining phase images alongside magnitude images approximately doubles the uncompressed image volume at equivalent bit depth. Multi-echo acquisitions increase storage requirements in proportion to the number of echoes retained.
