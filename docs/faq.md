# FAQ

## Can `neuroresp extract` run on `fMRIPrep` `desc-preproc_bold.nii.gz` images?

Run `neuroresp extract` on the **raw native BIDS BOLD file** (`sub-*_bold.nii.gz` or `sub-*_echo-1_bold.nii.gz`) before `fMRIPrep`. Motion correction, slice timing interpolation, and spatial warping resample slices across the volume and erase the tiny phase-encoding shifts between slice groups that carry the breathing signal. Once `respiration.csv` has been extracted from the raw file, pass it to `neuroresp denoise` alongside your `fMRIPrep` or `tedana` outputs (see [Input requirements](installation.md#input-requirements-for-fmri-extraction) and [Usage](usage.md)).

## How do `--skip-initial` and `--discarded` differ?

The two flags act at separate stages while keeping all timestamps on the original scan clock. In `neuroresp extract`, `--skip-initial 5` leaves the first five dummy frames out of the temporal median reference image while keeping volume 0 at the start of `respiration.csv`. In `neuroresp denoise`, `--discarded K` states how many leading volumes were physically removed from the target BOLD image or `tedana` mixing matrix. Keep `--discarded 0` when `desc-preproc_bold.nii.gz` retains every frame, and pass `--discarded 8` if eight dummy volumes were dropped before `tedana`. This sets the leading volume count, not the sampling time within each volume. The default volume-timed design reads the target JSON’s `StartTime` when available, falls back to TR/2, and can be overridden with `--volume-offset`.

## Does positive `respiration` correspond to inhalation?

The sign of `pe_mm` depends on `PhaseEncodingDirection` (`AP` versus `PA`, or `LR` versus `RL`) and scanner field orientation. Reversing phase-encoding polarity between paired runs flips the sign of the magnetic field shift. Sine and cosine `RETROICOR` harmonics and `RV` regressors are unaffected by a sign flip. Studies that compare inhalation directly against exhalation in MRI need an external sign reference such as a belt, an opposite-polarity scan pair, nasal CO2, or a task cue. In `neuroresp meg`, vagal respiratory sinus arrhythmia (`-RR`) orients the waveform toward the end of inhalation automatically whenever `polarity_ambiguous` is `false` (see [ECG shape and heart rate](approach.md#ecg-shape-and-heart-rate-in-meg-and-eeg)).

## When should I choose `--slow rv` versus `--slow rv,rvt`?

Use `--slow rv` by default. Rolling 6 s standard deviation (`rv`) is defined across every observed stretch of the waveform, whereas `rvt` requires uninterrupted peak intervals and left slightly more slow belt variance than `rv` at `TR = 1.8 s` in multi-echo benchmarks.

## Why use Echo-1 regression after `tedana` when global signal regression also reduces slow `CO2` waves?

Global signal regression subtracts the mean cortical time series from every voxel, centring connectivity matrices near zero and shifting network correlations. In addition, roughly half of the slow respiratory variance retained in accepted `tedana` components varies across cortical regions and survives removing the uniform cortical mean. Orthogonalised Echo-1 regression removes ~80%–89% of fast and ~61% of slow belt variance using an early echo trace while preserving baseline correlation structure.

## Can slice-stack registration recover ~1 Hz cardiac pulses?

Rigid slice-stack registration targets the breathing band (`0.05–0.75 Hz`). Between `0.8` and `2.0 Hz`, small static geometry differences across slice groups create spectral peaks at multiples of the volume rate (`1 / TR` and `2 / TR`) that overlap the heart rate. For cardiac phase estimation from multiband EPI without a pulse oximeter, pair `neuroresp` with vascular intensity tools such as `happy` (Aslan et al., 2019).

## How reliable is single-band (`MB = 1`) extraction?

When a single-band scan acquires odd and even slices in two separate passes across the TR, `interleaved_2pass` pools half the brain in each pass and doubles the Nyquist limit (`30 breaths/min` at `TR = 2.0 s`) with good stability. When slices are acquired sequentially without odd/even passes, `single_band_2d` aligns individual 2D slices. That works on scans with strong tissue contrast and loses lock when apical slices or head pitch degrade alignment on a single slice, so always inspect `qc.png` and `resp.qc['status']` on `MB = 1` runs (see [Quality metrics](outputs.md#quality-metrics)).

## Why use QRS morphology instead of heart-rate variability (RSA) or pulse oximetry?

Heart-rate respiratory sinus arrhythmia (`RSA`) drops by roughly half to two-thirds across adult ageing, weakening pure `R–R` estimators in older and low-HRV cohorts. Chest expansion mechanically tilts the heart relative to the ECG electrodes on every beat regardless of vagal tone, so when a chest ECG is available, `neuroresp meg` uses `R`-wave amplitude and `QRS` area alongside RSA to carry the 4 Hz breathing waveform and rate (`CCC = 0.97` in adults aged 50–73) and uses RSA to orient the waveform approximately toward inhalation. When only a peripheral pulse oximeter is recorded, use `neuroresp ppg`, which combines pulse amplitude with midpoint negative RR intervals under a strict modulation gate for breathing rate and cycle phase (see below).

## Can `neuroresp meg` recover breathing from scalp EEG without a chest ECG channel?

No. `neuroresp meg` requires a dedicated chest ECG channel, active MEG head-position coils (Elekta `cHPI` or CTF `HLC`), or EEG–fMRI carbon-wire motion loops (`--source cwl`), not scalp-only EEG. We benchmarked three scalp-only pseudo-ECG strategies (bipolar scalp derivations, 5 to 25 Hz FastICA, and QRS-band envelope PCA) across 149 held-out two-minute windows in five HARP cohorts (UCD sleep apnoea, PhysioNet Challenge sleep, BOAS sleep, 64-channel Rybář motor imagery, and CMx7 seated tasks). Even where bipolar derivations detected many sleep heartbeats (beat F1 0.66 to 0.80), extra detections caused 21.9 to 27.5 bpm heart-rate errors and corrupted beat-to-beat timing. Passing those pseudo-ECGs into `respiration_from_ecg()` produced 6.4 to 7.0+ breaths/min rate errors on sleep and task benchmarks (4.87 to 8.99 bpm across all five cohorts, PLV 0.11 to 0.16), losing to a fixed 15 breaths/min guess on the within-2-bpm metric in every physical-belt cohort. In the same sleep cohorts, simultaneous chest ECG achieved 1.28 to 1.99 bpm MAE (PLV 0.58 to 0.66). Non-ECG scalp-EEG mechanisms (low-frequency drift, 30–100 Hz EMG, and alpha/beta envelopes) also failed in awake recordings across BBBD (43 upright adults) and BOAS (12 supine adults), while supine sleep `O1`/`O2` motion reflects pillow contact and is circular for EEG–breathing coupling. Scalp-only EEG extraction is therefore intentionally not provided; EEG–fMRI studies with carbon-wire caps should use `neuroresp meg --source cwl` instead (see [Why scalp EEG without ECG is not supported](comparisons.md#why-scalp-eeg-without-ecg-is-not-supported)).

## When should I use `neuroresp ppg`, and why does PPG not measure breath depth?

Use a finger, scanner or embedded SNIRF pulse channel to estimate breathing rate and phase when you lack a belt. Pulse height also varies with blood flow and sensor pressure, so it is a poor guide to breath depth. See [PPG outputs](outputs.md#peripheral-ppg-neuroresp-ppg).

## How should I choose `--delay-s` in `neuroresp capno`?

Sidestream capnographs draw gas through narrow tubing to an analyser outside the bore or beside the chair, delaying the CO₂ trace by roughly 1 to 10 seconds depending on tubing length and pump flow. If your lab has measured the tubing transit delay directly, pass it as `--delay-s`. Otherwise, when a simultaneous inspiration-positive flow or belt channel is available, estimate the effective lag in Python with `estimate_capno_delay(co2, ref_resp, fs_hz, reference_kind="flow" | "belt")`. In HARP benchmarks, effective lags were 0.92 s against mask flow in `ds005418` (r = 0.82), 8.44 s against effort belts in WAND (r = 0.84), and 7.70 s against short-separation optical density in DOMRIBrain (19/25 runs, r = 0.60). Because regular paced breathing can create cycle-length aliases, bound `max_delay_s` using known tubing geometry, and remember that effective lag bundles tubing transit with airway dead-space washout and reference phase.

## When should I use `neuroresp belt --states` versus `neuroresp airflow`?

Use `neuroresp airflow` whenever you have spirometry, pneumotachography, or nasal-cannula pressure and want absolute airway timing (`Ti`, `Te`, zero-flow pauses) or calibrated tidal volume and minute ventilation. Use `neuroresp belt --states --dc-coupled` (ideally with dual chest and abdomen RIP bands via `--second-column`) for within-person comparisons of chest-wall expansion, recoil, and peak or trough holds across experimental conditions. Avoid reading single AC-coupled scanner belt dwells as airway pauses, because high-pass filtering decays plateaus back toward baseline.

## Where did the respiratory simulator go?

Forward lung-mechanics, gas-exchange, and coupled multi-sensor simulation now lives in the sister package [`phrenic`](https://github.com/brain-body-cognition/phrenic) (with an [interactive browser simulator](https://brain-body-cognition.github.io/phrenic/)). The files written by `phrenic simulate` plug directly into `neuroresp airflow`, `neuroresp belt`, and `neuroresp meg`.

From that single breathing state, the sensor layer generates calibrated airflow, nasal pressure, a dead-space CO2 capnogram (flat square wave at rest, rising shark-fin under heterogeneity), a sleep thermistor, paired DC RIP, a clipped and decaying AC belt, bedside thoracic impedance, ECG and finger PPG on a shared RSA and Mayer-wave beat clock, two-layer continuous-wave fNIRS optics (short and long wavelengths and HbO/HbR), MEG head coils, sub-TR and volume MRI shifts, and a delayed cortical BOLD CO2 wave. Recorded spirometry can also drive the same sensor layer via `simulate_sensors_from_flow()`.

## What sampling rate and file format does `neuroresp fnirs` need?

Use raw continuous-wave or TD-moments SNIRF files, or pass intensities in Python. Below 5 Hz you get a warning. The software still uses the pulse if it can follow its modulation. Check [`head_ppg_used`](outputs.md#fnirs-optical-extraction-and-denoising-neuroresp-fnirs).

## Why can zero-lag short-channel regression amplify fast breathing in HbR, and should I pass `--include-slow-rv`?

The breathing rhythm can peak at different times in scalp and deeper signals. Subtracting one from the other can then increase the oscillation. Keep the default harmonics for short runs. Add `--include-slow-rv` only if the recording captures enough slow cycles to estimate their effect.

## Does `neuroresp fnirs` tell inhalation from exhalation?

Approximately. Check [`polarity_known` and `polarity_source`](outputs.md#fnirs-optical-extraction-and-denoising-neuroresp-fnirs). If the sign is ambiguous, avoid labelling inspiration and expiration. For precise onset timing, record airflow.
