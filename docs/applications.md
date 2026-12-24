# Research Applications

Start with the measurement your question needs. A trace that follows the breathing rhythm can help remove artefacts even when you cannot identify the start of inspiration.

---

<a id="multi-echo-functional-connectivity"></a>

## Why does breathing remain after multi-echo ICA?

Multi-echo fMRI (`tedana`) separates abrupt motion artefacts from T2* decay (Lynch et al., 2020; DuPre et al., 2021), but carbon dioxide vasodilation and venous oxygenation swings from breathing also alter T2* and remain inside accepted components (Power et al., 2018). Extract breathing from raw Echo 1 (`TE ≈ 10–14 ms`) with `neuroresp extract`, then pass it to `neuroresp denoise` with `--motion` and `--tedana-mixing`. Together they remove much of that surviving fast and slow respiratory variance without reintroducing rejected ICA components or shifting baseline correlations toward zero (see [Clean tedana outputs](usage.md#clean-tedana-outputs-with-joint-orthogonalisation)).

<a id="beltless-fmri-fnirs-meg-and-eeg-studies"></a>

## Can I recover breathing without a belt?

For [fMRI](usage.md#extract-breathing-from-raw-fmri), use the raw slices. For [MEG or EEG](usage.md#recover-breathing-from-meg-and-eeg), look for a chest ECG channel. Continuous head-position coils are another option in MEG.

For [fNIRS](usage.md#extract-and-denoise-breathing-in-fnirs), start with raw intensity or photon counts. If the file includes a pulse channel, compare the two rate estimates. They can share information from the heartbeat.

If you need to distinguish inspiration from expiration, check [how the sign was determined](outputs.md). For fMRI and head motion alone, establish the sign against a simultaneous reference.

<a id="motion-censoring-without-respiratory-bias"></a>

## Which volumes should I censor?

A fixed framewise displacement cutoff on raw motion logs mistakes thoracic magnetic-field shifts for head movement, disproportionately excluding participants with larger body size, children, and older adults (Power et al., 2019; Fair et al., 2020; Pipoly et al., 2026; Sadil et al., 2026). On fast-TR scans (`TR ≤ 0.8 s`), `neuroresp motion decensor` filters respiratory shifts out of the motion parameters before computing framewise displacement and censor masks. On longer-TR scans where breathing folds below fixed notch filters, `neuroresp extract` recovers the true breathing rate from slice stacks first (see [Motion tracking and FD decensoring](usage.md#motion-tracking-and-fd-decensoring)).

<a id="repairing-clipped-scanner-belts-across-multi-run-designs"></a>

## Can I keep a run if the belt clipped?

Check where the belt saturated or slipped with `neuroresp belt` (Power et al., 2020). [Fill gaps with MRI breaths](usage.md#hybrid-belt-and-mri-cycle-fusion) when the scan covers the same interval. Keep the segments separate when measuring depth because the two sensors have different scales.

<a id="peripheral-belt-and-direct-airway-studies"></a>

## Should I measure chest movement or airflow?

For the onset of inspiratory flow or a pause in airflow, use [airway measurements](usage.md#measure-direct-airway-flow). Measuring tidal volume requires calibrated flow. If the question concerns chest expansion and recoil, use `neuroresp belt --states --dc-coupled` with calibrated bands. The chest can change direction at a different time from airflow.

<a id="breath-hold-and-vascular-reactivity-paradigms"></a>

## How can I identify a breath hold?

Cued breath-hold paradigms map cerebrovascular reactivity from hypercapnic BOLD waves, yet recovery gasps routinely clip pneumatic belts. Slice-stack displacement provides an unsaturated companion trace and flags low-excursion intervals in `stillness_mask`. For calibrated airflow recordings, `neuroresp airflow` reports observed-time ventilation alongside complete-cycle ventilation so prolonged holds are reflected accurately.
