# Research Applications

Researchers use respiratory traces both to remove physiological artefacts from brain imaging data and to study how breathing relates to neural, autonomic, and behavioural activity. Below are the main workflows `neuroresp` supports.

---

## Multi-echo functional connectivity

Multi-echo fMRI (`tedana`) separates abrupt motion artefacts from T2* decay (Lynch et al., 2020; DuPre et al., 2021), but carbon dioxide vasodilation and venous oxygenation swings from breathing also alter T2* and remain inside accepted components (Power et al., 2018). Extract breathing from raw Echo 1 (`TE ≈ 10–14 ms`) with `neuroresp extract`, then pass it to `neuroresp denoise` with `--motion` and `--tedana-mixing`. Together they remove much of that surviving fast and slow respiratory variance without reintroducing rejected ICA components or shifting baseline correlations toward zero (see [Clean tedana outputs](usage.md#clean-tedana-outputs-with-joint-orthogonalisation)).

## Beltless fMRI, fNIRS, MEG, and EEG studies

Many archival and clinical neuroimaging datasets omit breathing belts altogether. `neuroresp extract` recovers breath timing and slow respiratory variation from raw multiband or interleaved single-band fMRI slices, `neuroresp fnirs` recovers breathing from continuous-wave or time-domain moments `.snirf` caps (with cross-band verification via `neuroresp ppg` when an embedded `aux` pulse channel is present), and `neuroresp meg` recovers breathing from chest ECG or continuous MEG head-position coils. Establish sign against a simultaneous reference before interpreting inhalation versus exhalation in fMRI or standalone head coils, because MRI field-shift sign depends on scan polarity; in fNIRS, PPG, and chest ECG, inspect `polarity_known` and `polarity_source` alongside modulation QC before breath-locked analyses (see [Extract breathing](usage.md#extract-breathing-from-raw-fmri), [fNIRS](usage.md#extract-and-denoise-breathing-in-fnirs), and [MEG and EEG](usage.md#recover-breathing-from-meg-and-eeg)).

## Motion censoring without respiratory bias

A fixed framewise displacement cutoff on raw motion logs mistakes thoracic magnetic-field shifts for head movement, disproportionately excluding participants with larger body size, children, and older adults (Power et al., 2019; Fair et al., 2020; Pipoly et al., 2026; Sadil et al., 2026). On fast-TR scans (`TR ≤ 0.8 s`), `neuroresp motion decensor` filters respiratory shifts out of the motion parameters before computing framewise displacement and censor masks. On longer-TR scans where breathing folds below fixed notch filters, `neuroresp extract` recovers the true breathing rate from slice stacks first (see [Motion tracking and FD decensoring](usage.md#motion-tracking-and-fd-decensoring)).

## Repairing clipped scanner belts across multi-run designs

Pneumatic scanner belts frequently saturate on deep inspirations or slip loose mid-scan (Power et al., 2020). Screen belts with `neuroresp belt` and fill clipped or dropped intervals with MRI cycles in `neuroresp fuse` to retain complete breath timing across multi-run panels while isolating sensor switches in separate segments. Mixed-sensor depth summaries and clipped sigh rates are withheld rather than reporting silent zeros (see [Hybrid belt and MRI cycle fusion](usage.md#hybrid-belt-and-mri-cycle-fusion)).

## Peripheral belt and direct airway studies

For dedicated physiology or psychophysiology recordings, `neuroresp airflow` extracts active inspiration, expiration, relative pauses, peak-flow timing, and calibrated tidal volume and minute ventilation from spirometers, pneumotachographs, and nasal cannulas. For calibrated DC-coupled chest and abdomen RIP bands, `neuroresp belt --states --dc-coupled` (with `--second-column`) tracks within-person shifts in active expansion, recoil, and peak or trough holds without treating belt turnarounds as absolute airway zero-flow.

## Breath-hold and vascular reactivity paradigms

Cued breath-hold paradigms map cerebrovascular reactivity from hypercapnic BOLD waves, yet recovery gasps routinely clip pneumatic belts. Slice-stack displacement provides an unsaturated companion trace and flags low-excursion intervals in `stillness_mask`. For calibrated airflow recordings, `neuroresp airflow` reports observed-time ventilation alongside complete-cycle ventilation so prolonged holds are reflected accurately.
