# Method Comparisons and Measurement Limits

Choosing a respiratory method depends on which recordings you have and which physiological quantity you need. Average breathing rate, individual breath timing, inspiratory phase, relative breath depth, and rare deep sighs each place different demands on the sensor. See [Scientific Approach](approach.md) for the underlying signal models and [Usage](usage.md) for command syntax.

---

## Choosing a respiratory measurement method

| Method | Representative tools | Required inputs | Temporal resolution | Best suited for | Main limits |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Direct airway flow** | `neuroresp airflow`, BreathMetrics | Spirometer, pneumotachograph, or nasal cannula | Native sensor rate (upsampled to 60 Hz when slower) | Breath landmarks, active inspiration and expiration, pauses, flow shape, and calibrated ventilation | Requires airway hardware; nasal pressure requires square-root linearisation and is uncalibrated by default |
| **Capnography (expired CO₂)** | `neuroresp capno` | Sidestream or mainstream CO₂ trace (`%`, `mmHg`, or `a.u.`) | Native sensor rate | Breath-resolved end-tidal CO₂, Phase III plateau slopes, gas-challenge tracking, and lagged EtCO₂ confounds | Gas transitions include dead-space washout and tubing lag; 4 s near-zero stretches can reflect holds or tubing loss |
| **Pneumatic or RIP belt** | `neuroresp belt`, NeuroKit2, physiopy | Chest or abdominal belt (single or paired RIP bands) | Native sensor rate | Breathing rate, breath intervals, slow variation, and within-person chest-wall contour shifts on DC-coupled bands | Scanner straps clip on deep breaths and drift during holds under AC coupling; turnarounds lag or lead airway zero-flow across people |
| **Multiband slice stacks** | `neuroresp extract`, Hocke & Frederick (2021) | Raw 4D multiband EPI + BIDS `SliceTiming` and `PhaseEncodingDirection` | shots / TR (typically 5 to 25 Hz) | Beltless breath timing and phase at long TRs, and Echo-1 extraction in multi-echo fMRI | Requires unrealigned 4D NIfTIs; polarity depends on scan phase-encoding direction; degrades during large head nodding |
| **Interleaved single-band passes** | `neuroresp extract` (`interleaved_2pass`) | Raw single-band 4D EPI with odd/even `SliceTiming` passes | 2 / TR (typically 0.7 to 1.0 Hz) | Legacy single-band scans where breathing exceeds the volume Nyquist limit | Requires separated odd and even slice passes; lower sampling rate than multiband stacks |
| **Full-volume PE motion** | `neuroresp motion`, Power et al. (2019), Fair et al. (2020) | Six-parameter rigid motion file | 1 / TR | Fast-TR scans (TR ≤ 0.8 s) and filtering respiratory shifts from framewise displacement | Aliases fast breathing at TR ≥ 1.4 s; mixes thoracic field shifts with head pitch |
| **Belt and MRI cycle fusion** | `neuroresp fuse` | Belt and MRI breath tables from the same scan | Complete breath cycles | Recovering continuous breath timing when a scanner belt clips or slips loose mid-scan | Mixed units prevent pooled depth analysis; belt clipping still censors sigh counts |
| **Complex phase unwrapping** | Jaffray et al. (2024) | Reconstructed magnitude and phase EPI | 1 / TR | Direct background field measurement without tissue-edge weighting | Raw phase images are rarely saved or shared in public archives |
| **Cardiac slice sorting** | `happy` in `rapidtide` (Aslan et al., 2019) | Raw 4D multiband EPI | ~10 to 25 Hz | Cardiac pulsation around 1 Hz | Targets cardiac pulsation; complements respiratory extraction |
| **BOLD deep learning** | Addeh et al. (2025, 2026) | Preprocessed 4D BOLD | Slow envelope (~0.01 to 0.1 Hz) | Estimating slow respiratory variation when raw images and belts are unavailable | Produces slow envelopes without individual breath phase; reads physiology from cortical BOLD |
| **Chest ECG morphology + RSA** | `neuroresp meg`, Moody et al. (1985) | M/EEG file or 1D ECG trace (> 80 Hz) | 4 Hz waveform (1 Hz slow variation) | Beltless MEG and EEG studies, including older adults where heart-rate variability declines | Requires clean R peaks and a dedicated chest ECG (scalp-only EEG fails); inspiratory sign is approximate and becomes uncertain when vagal RSA is flat |
| **Peripheral or SNIRF `aux` PPG** | `neuroresp ppg` | 1D finger, scanner, or SNIRF `aux` pulse trace (≥ 5 Hz, ≥ 24 s) | 4 Hz waveform | Breathing rate and cycle phase when only a pulse channel is recorded | Fails gate when modulation is absent; weak slow-RV tracking (r = 0.12), so unsuitable for breath depth; approximate RSA or `-RIAV` sign |
| **Continuous MEG head coils** | `neuroresp meg --source chpi` | Pre-MaxFilter Elekta cHPI or CTF HLC MEG | 4 Hz | Independent mechanical breath timing in raw MEG, even without ECG | Large head movements interrupt tracking; standalone inhalation sign is uncalibrated |
| **CW & TD-moments fNIRS** | `neuroresp fnirs`, Shahbakhti et al. (2023) | Raw CW (`dataType 1`) or TD-moments (`dataType 301`) `.snirf` intensity | 4 Hz waveform (native clock for denoising) | Beltless fNIRS breath timing under Mayer waves, and post-SSR fast harmonic cleanup | Head-PPG requires ≥ 5 Hz and passing SCI; sub-5 Hz TD-fNIRS uses standardised direct `-OD`/`HbT` (`low_sampling_rate_warning`); approximate sign above 0.16 Hz |

---

## How neuroresp fits alongside existing packages

Packages such as NeuroKit2, BreathMetrics, and physiopy (`phys2bids`, `phys2denoise`) handle clean peripheral physiology well. `neuroresp` focuses on the cases where scanner and laboratory recordings break down, including missing or saturated belts and respiratory T2* variance that survives multi-echo `tedana` ICA (Lindquist et al., 2019). Across all sensors, it separates clipping from loose straps, protects breath-to-breath variability and sigh counts from artefacts, and writes one shared set of breath tables and confound matrices.

---

## Chest-wall movement versus airway timing

A belt tracks chest or abdominal movement, whereas a spirometer or cannula measures air passing through the airway. That physical gap determines what a belt can measure:

- **Between-person airway timing:** Chest-wall hysteresis, strap placement, and individual differences in ribcage-to-abdomen sharing shift belt turnarounds relative to airway zero-flow. Rise fraction, I:E, and dwell times from a belt therefore differ systematically from inline airflow across participants. Use `neuroresp airflow` for absolute inspiratory, expiratory, and pause timing.
- **AC-coupled scanner straps:** Pneumatic scanner belts include an analog high-pass filter that decays back toward baseline during a breath hold, making a flat plateau look like early recoil.
- **Within-person comparisons on DC-coupled bands:** When the same participant wears calibrated DC-coupled chest and abdomen RIP bands across conditions, strap geometry stays fixed and chest-wall plateaus stay flat during holds. `neuroresp belt --states --dc-coupled` (with `--second-column` for paired bands) tracks within-person shifts in active expansion, recoil, and peak or trough holds down to a practical dwell resolution floor of roughly 0.3 s.

---

## Repetition time and aliasing

Sampling once per volume sets a Nyquist limit of 1 / (2·TR) Hz (30 / TR breaths/min).

- At **short TRs (TR ≤ 0.8 s)**, standard motion logs sample above 37 breaths/min and resolve normal breathing cleanly. Use `neuroresp motion` to track breaths or remove respiratory shifts from framewise displacement.
- At **moderate to long TRs (TR 1.4 to 2.5 s)**, the volume Nyquist limit drops to 12 to 21 breaths/min, folding faster resting breathing, task breathing, and children's breathing into lower frequencies. Aligning multiband slice groups (`neuroresp extract`) raises sampling to 5 to 25 Hz; on legacy single-band scans with odd/even interleaved passes, two-pass extraction doubles the single-band limit.

---

## Measurement limits

A passing quality grade means the trace tracks breathing reliably, while each sensor supports a different set of physiological claims. Agreement between two surrogates, such as MEG head coils and ECG, confirms shared timing without establishing absolute airway phase.

| Modality | Average rate | Breath-by-breath timing | Inspiratory polarity | Relative depth | Rare deep sighs |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Direct airway flow** | Direct | Direct active-flow landmarks | Known with oriented flow | Relative or calibrated tidal volume | Direct in unclipped flow; explicit rail clipping censors sigh rate |
| **Capnography (expired CO₂)** | Direct on complete gas cycles | Gas-transition timing (includes dead-space washout and tubing lag) | Known (CO₂ drops on inspiration, rises on expiration) | Measures expired CO₂ (mmHg or a.u.), not tidal volume | End-tidal changes tracked; holds >= 4 s interpolate EtCO₂ and flag `stillness_mask` |
| **Chest or abdominal belt** | Reliable on clean belts | Reliable chest-wall cycles; offset from airway zero-flow across people | Expansion direction if known; offset from airway phase | Within-person proxy when strap fit and gain stay fixed | Prone to rail saturation; any detected clipping censors sigh rate |
| **MRI slice stacks / volume motion** | Reliable within sampling and motion limits | Strong on quiet multiband and two-pass scans; volume logs alias at long TR | Flips with `PhaseEncodingDirection`; requires external reference | Within-person field excursion only; scales with body size across people | Can rescue timing of clipped belt sighs; absolute depth remains uncalibrated |
| **ECG morphology + RSA** | Reliable across adult ageing when modulation passes QC | Reliable on stationary quiet ECG; flagged when rate shifts sharply | Approximate via RSA when sign gate resolves; ambiguous when RSA is flat | Uncalibrated cardiac morphology proxy | Unvalidated |
| **Peripheral or SNIRF `aux` PPG** | Reliable when pulse and modulation gates pass (0.53 bpm median abs error) | Moderate to strong on clean rest (F1 0.76, PLV 0.72); bounded by `0.45 * heart_rate` | Approximate via RSA (`"rsa"`) or inverted pulse amplitude (`"riav"`) | Weak (median slow RV r = 0.12); do not use as breath depth | Unvalidated |
| **MEG head coils** | Reliable in quiet runs passing coil preflight | Varies with head stability; validated against ECG | Uncalibrated standalone; approximate when oriented by ECG | Mechanical head-motion excursion only | Unvalidated |
| **Belt + MRI fusion** | Combines clean belt and MRI cycles inside the scan window | Strict within-sensor segments across switches and gaps | Follows source polarity when single-sensor; unknown when mixed | Withheld when belt and MRI units mix | Timing rescued; sigh rate censored whenever belt clipping occurs |
| **CW & TD-moments fNIRS** | Reliable with passing cardiac SCI (CW head-PPG or ~4.8 Hz TD-moments direct `-OD`/`HbT`) | ECG-grade with head-PPG; moderate-to-strong under multi-channel TD-moments direct `-OD` | Approximate via `"rsa"`, `"riav"`, or direct `"optical_od"` above 0.16 Hz (ambiguous ≤ 0.16 Hz) | Uncalibrated optical proxy | Unvalidated |

Three MRI limits are worth checking before interpreting extracted traces:

- **Between-person amplitude:** Field displacement in millimetres or parts per billion scales strongly with body size and chest-to-head geometry. Use MRI excursion for within-person depth changes across a scan, and calibrated airflow for tidal volume across people.
- **Large deliberate head motion:** Heavy nodding rotates slices through anatomy and mixes physical head movement into the phase-encoding shift. Both Python and AFNI backends can agree closely with each other during deliberate nodding while losing agreement with true breathing.
- **Task-fMRI denoising and harmonic locking:** In task scans where breathing locks to stimulus timing, regressing respiratory confounds can reduce task contrast estimates alongside physiological noise. Unusually regular paced breathing sitting directly on a multiple of 1 / TR can also be partially absorbed by slice-group reference medians and triggers a `near_tr_harmonic_lock` warning.

---

## Benchmarks

Reproducible ageing benchmark scripts, waveform overlays, and summary tables are included in `benchmarks/ecg_schumann/` (single-lead ECG vs. physical chest belts and NeuroKit2) and `benchmarks/fnirs_ds009191/` (Kernel Flow2 time-domain fNIRS vs. companion `aux` PPG across ages 18–87). Cohort validation papers covering sub-TR fMRI extraction, multi-echo `tedana` denoising, MEG head-coil tracking, and belt-versus-airflow mechanics will be linked here once preprinted.

### Peripheral PPG across five HARP cohorts

`neuroresp ppg` was evaluated on 226 paired recordings spanning five HARP cohorts (HCP resting belts, BIDMC ICU thoracic impedance, MULPA resting respiration channels, CapnoBase capnograms with human rater annotations, and BOAS sleep thermistors). Of 226 attempts, 169 passed the cardiac prominence and physical modulation gates (all 57 unscored recordings failed the gate cleanly rather than returning noise). Across the 169 scored runs, median absolute rate error was **0.53 breaths/min** (mean 2.46 bpm; median signed error -0.17 bpm), **78%** fell within 2 breaths/min (132/169 scored; 58% of all 226 attempts), median polarity-independent breath F1 (±0.75 s) was **0.76**, and median phase-locking value (PLV) was **0.72**.

| Cohort and reference | Scored / attempted | Median signed error (bpm) | MAE (bpm) | Within 2 bpm, scored | Breath F1 | PLV | Slow RV *r* |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **MULPA**, respiration channel | 48 / 50 | -0.15 | 0.98 | 90% | 0.92 | 0.87 | 0.33 |
| **HCP**, respiratory belt | 34 / 50 | -0.18 | 1.91 | 79% | 0.69 | 0.65 | 0.13 |
| **CapnoBase**, capnogram and rater annotations | 34 / 42 | +0.01 | 2.39 | 79% | 0.67 | 0.78 | -0.13 |
| **BIDMC**, thoracic impedance (ICU) | 28 / 53 | -0.66 | 2.12 | 71% | 0.61 | 0.50 | 0.04 |
| **BOAS**, thermistor airflow (sleep) | 25 / 31 | -1.15 | 6.56 | 60% | 0.67 | 0.51 | 0.18 |
| **All recordings** | **169 / 226** | **-0.17** | **2.46** | **78%** | **0.76** | **0.72** | **0.12** |

Three empirical boundaries apply to peripheral PPG:

- **Rate and phase, not breath depth:** Slow 6-second respiratory variation in PPG correlated weakly with simultaneous references (median slow RV *r* = **0.12** across all 169 scored runs). Do not treat PPG respiratory amplitude as tidal volume or slow CO₂ depth.
- **Clinical and fast-breathing limits:** Quiet resting recordings (MULPA, HCP) gave the strongest agreement, whereas only 20 of 53 attempted BIDMC ICU recordings fell within 2 bpm. In BOAS sleep runs, thermistor reference rates reached 36 breaths/min at the 90th percentile, above the extractor's default 30 breaths/min (0.50 Hz) ceiling.
- **Approximate inspiratory onset:** On CapnoBase rater-labelled inspiratory starts, approximate RSA polarity was assigned to 20 of 34 scored runs. On those 20 runs, median signed-onset F1 was **0.58**, with matched PPG troughs falling a median 0.38 s early (0.41 s median absolute timing error).

### Capnography across 1,028 recordings

`neuroresp capno` was evaluated across **1,028 recordings** from seven datasets, recovering **634,007 complete cycles** across 878 recordings (including 188 of 188 recordings across CapnoBase, `ds005418`, DOMRIBrain, `ds004662`, and `ds003192`). On the 42 CapnoBase recordings with human rater annotations, median inspiratory-onset F1 was **0.988** (within 0.5 s), median absolute rate error was **0.027 breaths/min** (largest run error 5.29 bpm), and extracted end-tidal peaks matched the native cycle maximum to **0.11 mmHg** (median absolute difference).

| Cohort | Runs with cycles / available | Complete cycles | EtCO₂, mmHg (IQR) | Phase III slope, mmHg/s (IQR) |
| :--- | ---: | ---: | ---: | ---: |
| **CapnoBase** | 42 / 42 | 4,934 | 41.8 (34.5 to 53.3) | 0.66 (0.30 to 1.59) |
| **`ds005418`**, gas challenge (`%` to mmHg) | 35 / 35 | 2,444 | 40.1 (37.4 to 41.6) | 0.99 (0.69 to 1.26) |
| **DOMRIBrain** | 25 / 25 | 3,455 | 36.0 (33.5 to 37.4) | 2.79 (1.65 to 3.12) |
| **`ds004662`** (grip) | 16 / 16 | 1,814 | | |
| **`ds003192`** | 70 / 70 | 5,971 | | |
| **VitalDB** | 421 / 438 | 508,015 | 37.8 (30.7 to 44.4) | 1.28 (0.58 to 2.31) |
| **WAND** | 269 / 402 | 107,374 | 39.9 (33.9 to 43.1) | 2.88 (1.96 to 3.86) |

Empty summary cells mark cohorts with fewer than ten participants. Of the 133 WAND files without a detected cycle, 89 lasted under 10 s; 12 of the 17 VitalDB misses had a central 94% gas range below 2 mmHg.

Effective gas delay and independent rate agreement were measured on paired recordings (fitting lag on the first half and scoring signed correlation on the second half):

| Paired reference | Runs with lag / available | Effective lag, s (IQR) | Held-out *r* | Absolute rate diff (bpm) |
| :--- | ---: | ---: | ---: | ---: |
| **`ds005418`** mask flow | 35 / 35 | 0.92 (0.72 to 1.18) | 0.82 | 0.18 |
| **WAND** respiratory effort belt | 149 / 402 | 8.44 (8.24 to 8.92) | 0.84 | 0.22 |
| **DOMRIBrain** short-separation optical density | 19 / 25 | 7.70 (5.71 to 7.87) | 0.60 | 1.85 |

In DOMRIBrain, the 7.70 s optical-to-gas lag combines optical physiological phase, clock alignment, airway washout, and sampling-line transit, so it does not act as a standalone tubing calibration. Across all cohorts, capnogram landmarks reflect gas arrival transitions rather than mechanical zero-flow, and 4 s near-zero intervals can represent either breath holds or tubing dropouts.

### Why scalp EEG without ECG is not supported

We tested whether scalp-only EEG could replace a chest ECG channel in `neuroresp meg` by evaluating bipolar scalp derivations, 5 to 25 Hz FastICA, and QRS-band envelope PCA across 149 held-out two-minute windows in five HARP cohorts (UCD sleep apnoea, PhysioNet Challenge sleep, BOAS sleep, 64-channel Rybář motor imagery, and CMx7 seated tasks). Although bipolar scalp derivations picked up many genuine sleep heartbeats (UCD beat F1 0.80, Challenge beat F1 0.66), false detections inflated heart-rate MAE to 21.9 to 27.5 bpm in sleep (35.5 bpm in seated tasks). Feeding those pseudo-ECG traces into `respiration_from_ecg()` yielded breathing rate MAEs of **6.95 bpm** (UCD), **6.43 bpm** (Challenge), **4.87 bpm** (BOAS), **8.99 bpm** (Rybář), and **7.23 bpm** (CMx7), with only 11% to 28% of windows within 2 bpm and PLV of 0.11 to 0.16. In all four physical-belt cohorts, a fixed 15 breaths/min guess beat every scalp strategy on the within-2-bpm endpoint, whereas simultaneous chest ECG achieved 1.28 bpm MAE (PLV 0.66) in UCD and 1.99 bpm (PLV 0.58) in Challenge. Scalp-only EEG is therefore intentionally excluded from `neuroresp meg` (see [FAQ](faq.md#can-neuroresp-meg-recover-breathing-from-scalp-eeg-without-a-chest-ecg-channel)).

### fNIRS cross-cohort benchmarks and boundaries

The frozen two-stage head-PPG hybrid and post-SSR denoising workflow were developed on MULPA v1.1 (57 adults, 443 runs, 39.99 h at 12.60 Hz against thoracic impedance) and evaluated without retuning across five external cohorts covering different hardware, sampling rates, and respiratory references. All values below are participant medians.

| Cohort and method | N | Rate MAE (bpm) | Breath F1 (±1 s) | Phase PLV | Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **MULPA rest (12.6 Hz, hybrid)** | 57 | 0.12 | 0.962 | 0.854 | Matches 500 Hz chest ECG benchmark (F1 0.964, PLV 0.869) |
| **MULPA motor (12.6 Hz, hybrid)** | 57 | 0.12 | 0.974 | 0.867 | Forehead-only subset retains F1 0.958, PLV 0.846 across all tasks |
| **von Lühmann I (50 Hz, strict hybrid)** | 12 | 0.12 | 0.883 | 0.821 | Against chest belt; strict SCI >= 0.70, CV < 0.25 |
| von Lühmann I direct HbT | 12 | 0.47 | 0.686 | 0.344 | Direct optical fallback without head-PPG |
| von Lühmann I naive broadband HbO | 12 | 10.78 | 0.664 | 0.331 | Locks onto ~0.10 Hz Mayer waves (9.38 bpm error in MULPA) |
| von Lühmann I finger PPG | 14 | 1.23 | 0.725 | 0.399 | Simultaneous peripheral reference comparator |
| **Rybář `ds004514` (7.81 / 8.93 Hz, hybrid)** | 5 / 5 | 0.59 / 2.11 | 0.878 / 0.802 | 0.689 / 0.591 | 14.54 h long imagery recordings against EEG-clock belt |
| **Adib et al. (10 Hz, single-channel hybrid)** | 11 | 1.41 | 0.785 | 0.730 | Paced breathing, single long pair (chest ECG: F1 0.646, PLV 0.464) |
| **DOMRIBrain visual (14.8 Hz, hybrid)** | 12 | 0.12 | 0.641 | 0.301 | Strong rate; capnography phase limited by uncalibrated gas transit delay |
| Music processed Hb only (negative control) | 5 | n/a | 0.422 | 0.030 | Direct HbT only (no raw intensity); confirms raw pulsatile OD is needed |

Four empirical boundaries guide practical use:

- **Practical sampling floor (≥ 5 Hz):** Anti-alias downsampling the 12 strict von Lühmann runs from 50 Hz down to 4 Hz kept F1 between 0.873 and 0.902 and PLV between 0.778 and 0.821. Phase degraded sharply at 3 Hz (PLV 0.650) and failed at 2.5 Hz (PLV 0.245). Use **≥ 5 Hz** as the practical floor (ideally **≥ 8 to 10 Hz**) alongside cardiac SCI screening; runs below 5 Hz raise `low_sampling_rate_warning`.
- **Mayer-wave separation:** In 45-second von Lühmann windows where continuous arterial blood pressure sat at 0.08 to 0.12 Hz while the breathing belt was ≥ 0.15 Hz, the strict hybrid locked strongly to the belt (PLV 0.801) and stayed decoupled from blood pressure (PLV 0.064), whereas direct HbT (0.399 vs 0.283) and naive HbO (0.360 vs 0.284) mixed both oscillations.
- **Approximate RSA, RIAV, and direct optical polarity (ages 18–87) and capnography limits:** Orientating optical sign from optical `-RR` achieved signed onset F1 of 0.961 (MULPA rest), 0.975 (MULPA motor), and 0.876 (von Lühmann), with matched onset MAE of 0.36 to 0.40 s and median absolute phase offsets of 35° to 44° against belts/impedance. On 71 resting-state time-domain SNIRF runs spanning ages 18 to 87 (42 adults, OpenNeuro `ds009191`, Kernel Flow2 4.76 Hz TD-moments plus 9.52 Hz companion aux pulse), sign-locked direct optical `-OD` and inverted aux pulse amplitude (`-RIAV`) matched RSA polarity across the full adult lifespan with no significant age drift (`-RIAV` vs RSA slope +0.6°/decade, *p* = 0.82; `ΔOD` vs `RIAV` above 0.16 Hz mean −6.3°, *R* = 0.842, 22/22 same sign; median within-person repeat difference 10.7°). End-to-end, patched `neuroresp fnirs` and `neuroresp ppg` assigned `"approximate"` polarity to 54/71 fNIRS and 45/49 passing PPG runs (including all 6 RSA-dropout `RIAV`-only PPG runs), agreeing in waveform sign on **24/24 (100%)** rate-matched approximate pairs (median *r* = +0.51) while guarding slow-breathing Mayer-band rotations (`f_resp <= 0.16` Hz, where cranial optical phase rotated +106° within-subject at 0.135 Hz) and localised PC1 artefacts (`|r| < 0.50`) as `"ambiguous"`. In DOMRIBrain capnography, signed onset F1 was 0.351 (circular mean error +94°) and measured EtCO2 lag correlations were weak (r = 0.08 to 0.13, hitting the 20 s search boundary in short channels), showing that uncalibrated gas tubing transport delay prevents validating individual breath onset timing or fixing a slow CO2 time constant from those runs.
- **Montage-dependent HbR injection under zero-lag SSR:** Held-out split-half fast respiratory variance (expressed as paired percent of original raw absolute concentration variance) shows that zero-lag joint short-channel PCA amplified fast breathing in long-channel HbR in MULPA in absolute units (12.9 to 18.1 × 10^-6 uM² at rest; 6.70 to 12.81 × 10^-6 uM² during motor action) because short and long HbR sat near quadrature (+89° rest, +94° motor). That amplification did not appear in DOMRIBrain (-21° visual, +7° holds) or relaxed-QC von Lühmann (+33°). Adding orthogonalised optical harmonics cut fast leakage sharply across every cohort while keeping held-out MULPA motor beta intact relative to ordinary SSR:

| Held-out fast variance (% of raw absolute uM²) | Zero-lag SSR | SSR + optical | Lagged FIR (±3 s) | tCCA | Short-to-long HbR lag |
| :--- | ---: | ---: | ---: | ---: | ---: |
| MULPA rest HbO / HbR (N = 57) | 15% / **140%** | **5% / 53%** | 1% / 13% | 10% / 66% | +89° |
| MULPA motor HbO / HbR (N = 57) | 22% / **181%** | **7% / 72%** | 2% / 25% | 12% / 85% | +94° |
| DOMRIBrain visual HbO / HbR (N = 12) | 9% / 24% | **3% / 8%** | 4% / 9% | 9% / 25% | -21° |
| DOMRIBrain hold HbO / HbR (N = 13) | 14% / 33% | **8% / 29%** | 1% / 14% | 4% / 28% | +7° |
| von Lühmann relaxed QC HbO / HbR (N = 10) | 29% / 78% | **25% / 29%** | 25% / 30% | 32% / 45% | +33° |

Within-band (0.12 to 0.50 Hz) MULPA fast leakage fell from 41% HbO and 108% HbR after zero-lag joint SSR PCA down to 2.7% HbO and 6.9% HbR with orthogonalised optical harmonics. Held-out MULPA motor-execution median beta stayed unchanged between ordinary SSR (HbO +0.079 uM, HbR -0.035 uM) and SSR + optical harmonics (HbO +0.079 uM, HbR -0.036 uM), whereas lagged FIR attenuated motor HbO beta to +0.065 uM (and visual HbR in DOMRIBrain from -0.025 to -0.015 uM). Slow 0.01 to 0.05 Hz RV denoising yielded only modest out-of-sample gains on 3 to 9 minute MULPA runs (72% to 62% of raw HbO slow variance), so `--include-slow-rv` remains opt-in.

### Belt-free lifespan TD-fNIRS across adult ageing (OpenNeuro `ds009191`)

Large wearable optical cohorts increasingly omit external respiratory belts while recording both sub-5 Hz time-domain moments (`dataType = 301`, 0th-moment integrated photon counts) across cortical optodes and a faster companion `aux` pulse channel (`nirs-physio_counts`) inside the same SNIRF file (Chekin et al., 2026). Because direct cortical blood-volume waves (`< 0.55` Hz) and beat-to-beat cardiac modulation (`> 0.55` Hz) occupy disjoint frequency bands, evaluating `neuroresp fnirs extract` against `neuroresp ppg` provides an internal cross-band check across the adult lifespan (`benchmarks/fnirs_ds009191/`).

Across a stratified 48-participant resting-state sample (`task-restinscape`, eight adults per decade from 18 to 87 years on Kernel Flow2 headsets at 4.76 Hz TD-moments and 9.52 Hz `aux` PPG), three physiological patterns emerged:

- **Cross-band concordance and signed phase lock:** Companion `aux` PPG passed physical modulation QC evenly across age decades, agreeing closely in rate and signed waveform with direct cortical TD-fNIRS (including 19 of 19 positive signed matches where both modalities resolved `"approximate"` polarity).
- **Resilience to midlife vagal RSA decline:** Beat-interval RSA modulation fell by roughly half after age 50 (Spearman ρ = −0.43, *p* = 0.0029), whereas pulse-amplitude SNR stayed age-invariant (ρ = +0.004, *p* = 0.98) and the count of cardiac-coupled cortical optode pairs (`SCI >= 0.70`) roughly tripled in older adults (ρ = +0.63, *p* < 10⁻⁵).
- **Direct fNIRS resolves fast breathing above PPG's cardiac Nyquist ceiling:** Four of the five runs diverging by more than 2.5 breaths/min occurred in older adults combining slow resting heart rates (53 to 69 beats/min) with genuinely fast resting breathing (18 to 30 breaths/min in the unaliased 9.52 Hz optical spectrum). Direct 4.76 Hz fNIRS tracked those fast cycles directly, whereas beat-sampled PPG approached or hit its cardiac Nyquist bound (`0.45 * heart_rate`).

| Endpoint (`N = 48` stratified, 8 per decade, ages 18–87) | Result | Notes |
| :--- | ---: | :--- |
| Companion `aux` PPG modulation QC pass rate | 25 / 48 (52.1%) | Flat across decades (50% in 18–29 and 70–87) |
| Cross-band median `|fNIRS − PPG|` rate difference (`n = 25`) | **0.47 bpm** | IQR 0.12 to 2.23 bpm (0.76 bpm median `|Δ|` on 22 gated runs) |
| Rate concordance within ≤ 2.5 bpm / ≤ 1.0 bpm (`n = 25`) | **80.0%** / **60.0%** | 4 of 5 >2.5 bpm cases are slow-HR fast breathers |
| Concordant waveform correlation (`n = 20`, zero-lag / ≤ 3.5 s lag) | **+0.54** / **0.63** | IQR 0.50 to 0.85, up to *r* = 0.955 (19 / 19 signed polarity match) |
| SCI-passing optode pairs (`SCI >= 0.70`, under 50 vs. 60–87 yr) | ~112–180 vs. **566–587** | Spearman ρ = +0.63 with age (*p* = 1.9 × 10⁻⁶) |
| Long-channel `denoise_fnirs` total variance removed (HbO / HbR) | **78%** / **74%** | Narrowband `f_resp ± 0.05` Hz power cut by 40% HbO / 12% HbR |
