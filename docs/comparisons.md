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
| **Peripheral or SNIRF pulse** | `neuroresp ppg` | Finger, scanner or embedded pulse trace | 4 Hz waveform | Breathing rate and phase | Requires detectable changes in pulse height or timing. Poor guide to depth. |
| **Continuous MEG head coils** | `neuroresp meg --source chpi` | Pre-MaxFilter Elekta cHPI or CTF HLC MEG | 4 Hz | Independent mechanical breath timing in raw MEG, even without ECG | Large head movements interrupt tracking; standalone inhalation sign is uncalibrated |
| **EEG–fMRI carbon-wire loops** | `neuroresp meg --source cwl` | Simultaneous EEG–fMRI with `CWL1`–`CWL8` channels | 4 Hz | Beltless breath timing inside MRI when in-bore ECG is gradient-corrupted | Faraday voltage sits at ~90° quadrature until integrated; standalone polarity is uncalibrated |
| **CW and TD-moments fNIRS** | `neuroresp fnirs`, Shahbakhti et al. (2023) | Raw SNIRF intensity or photon counts | 4 Hz waveform | Estimate breath timing and remove breathing effects from haemoglobin signals | When the pulse is weak, blood-pressure waves can obscure breathing. |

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
| **Peripheral or SNIRF `aux` PPG** | Median absolute error of 0.53 breaths/min on usable recordings | Moderate to strong on clean rest (F1 0.76, PLV 0.72); limited by heart rate | Approximate via RSA (`"rsa"`) or inverted pulse amplitude (`"riav"`) | Weak (median slow RV r = 0.12); do not use as breath depth | Unvalidated |
| **MEG head coils** | Reliable in quiet runs passing coil preflight | Varies with head stability; validated against ECG | Uncalibrated standalone; approximate when oriented by ECG | Mechanical head-motion excursion only | Unvalidated |
| **Belt + MRI fusion** | Combines clean belt and MRI cycles inside the scan window | Strict within-sensor segments across switches and gaps | Follows source polarity when single-sensor; unknown when mixed | Withheld when belt and MRI units mix | Timing rescued; sigh rate censored whenever belt clipping occurs |
| **CW and TD-moments fNIRS** | Best when the pulse is clear | Varies with sampling rate and optode contact | Approximate from beat intervals, pulse amplitude or optical density | Uncalibrated | Unvalidated |

Three MRI limits are worth checking before interpreting extracted traces:

- **Between-person amplitude:** Field displacement in millimetres or parts per billion scales strongly with body size and chest-to-head geometry. Use MRI excursion for within-person depth changes across a scan, and calibrated airflow for tidal volume across people.
- **Large deliberate head motion:** Heavy nodding rotates slices through anatomy and mixes physical head movement into the phase-encoding shift. Both Python and AFNI backends can agree closely with each other during deliberate nodding while losing agreement with true breathing.
- **Task-fMRI denoising and harmonic locking:** In task scans where breathing locks to stimulus timing, regressing respiratory confounds can reduce task contrast estimates alongside physiological noise. Unusually regular paced breathing sitting directly on a multiple of 1 / TR can also be partially absorbed by slice-group reference medians and triggers a `near_tr_harmonic_lock` warning.

---

## Benchmarks

The [ECG benchmark](https://github.com/brain-body-cognition/neuroresp/tree/main/benchmarks/ecg_schumann) compares estimates with chest belts. The [TD-fNIRS benchmark](https://github.com/brain-body-cognition/neuroresp/tree/main/benchmarks/fnirs_ds009191) compares two estimates from the same recording without a belt.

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

For analyses of individual breaths, consider how the pulse was recorded.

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

We tested whether scalp-only EEG could replace a chest ECG channel in `neuroresp meg` by evaluating bipolar scalp derivations, 5 to 25 Hz FastICA, and QRS-band envelope PCA across 149 held-out two-minute windows in five HARP cohorts (UCD sleep apnoea, PhysioNet Challenge sleep, BOAS sleep, 64-channel Rybář motor imagery, and CMx7 seated tasks). Although bipolar scalp derivations picked up many genuine sleep heartbeats (UCD beat F1 0.80, Challenge beat F1 0.66), false detections inflated heart-rate MAE to 21.9 to 27.5 bpm in sleep (35.5 bpm in seated tasks). Feeding those pseudo-ECG traces into `respiration_from_ecg()` yielded breathing rate MAEs of **6.95 bpm** (UCD), **6.43 bpm** (Challenge), **4.87 bpm** (BOAS), **8.99 bpm** (Rybář), and **7.23 bpm** (CMx7), with only 11% to 28% of windows within 2 bpm and PLV of 0.11 to 0.16. In all four physical-belt cohorts, a fixed 15 breaths/min guess beat every scalp strategy on the within-2-bpm endpoint, whereas simultaneous chest ECG achieved 1.28 bpm MAE (PLV 0.66) in UCD and 1.99 bpm (PLV 0.58) in Challenge. Non-ECG scalp mechanisms also failed to generalise: across BBBD (43 upright awake adults) and BOAS (12 supine wake/sleep adults), zero-shot recovery failed across low-frequency drift, 30–100 Hz EMG, and alpha/beta envelopes. Supine sleep `O1`/`O2` channels tracked pillow-contact motion with flipping polarity, which is circular for studying EEG–breathing coupling. Scalp-only EEG is therefore intentionally excluded from `neuroresp meg` (see [FAQ](faq.md#can-neuroresp-meg-recover-breathing-from-scalp-eeg-without-a-chest-ecg-channel)); for simultaneous EEG–fMRI caps fitted with carbon-wire motion loops, use `neuroresp meg --source cwl`.

### Carbon-wire loops in simultaneous EEG–fMRI (OpenNeuro ds007216)

In [OpenNeuro ds007216](https://openneuro.org/datasets/ds007216) (24 adults, 59 matched runs across 46 sessions: 53 Siemens E11, 6 XA30), four carbon-wire loops (`Bergen_CWreg`, 250 Hz) were compared against 13.5 Hz `neuroresp` MB3 fMRI displacement (`TR = 2.0 s`, where 66.0% of respiratory power lay above the 0.25 Hz volume Nyquist limit) and concurrent in-bore ECG. Integrating the bandpassed loop voltage resolved the expected ~90° Faraday quadrature into in-phase displacement across every run, far outperforming gradient-contaminated in-bore ECG (which passed cardiac QC in only 22 of 59 runs).

![Carbon-wire loop integration, Faraday quadrature, and cross-sensor PLV across 59 ds007216 runs](figures/readme_cwl_ds007216.png)

| Comparison (n = 59 runs) | Median PLV (IQR) | Median \|*r*₀\| | Median \|phase offset\| | Median \|Δ rate\| (bpm) | *p* < 0.05 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `CWL3_int` vs. fMRI displacement | 0.837 (0.757–0.893) | 0.649 | 26.5° | 0.00 | 59 / 59 |
| `CWL2_int` vs. fMRI displacement | 0.801 (0.676–0.853) | 0.612 | 16.4° | 0.00 | 59 / 59 |
| `CWL2_raw` vs. fMRI velocity | 0.857 (0.754–0.903) | 0.695 | 15.2° | 0.00 | 59 / 59 |
| `CWL2_raw` vs. fMRI displacement (quadrature) | 0.839 (0.732–0.878) | 0.168 | 101.4° | 0.00 | 59 / 59 |
| `ECG_RSA` vs. fMRI displacement | 0.159 (0.077–0.325) | 0.103 | 25.4° | 9.38 | 38 / 59 |
| `ECG_EDR` vs. fMRI displacement | 0.145 (0.087–0.232) | 0.099 | 133.3° | 4.69 | 34 / 59 |

Loop sign stayed 100% consistent within all 13 multi-run sessions, and `CWL` remained strong across both E11 (`CWL2_int` PLV 0.797, `CWL3_int` 0.836) and XA30 (`0.810`, `0.888`) builds. See the [full ds007216 benchmark](https://github.com/brain-body-cognition/neuroresp/tree/main/benchmarks/eegfmri_cwl_ds007216).

### fNIRS cross-cohort benchmarks and boundaries

For breath timing, start with raw intensities if available. In the von Lühmann recordings, pulse information improved timing compared with using total haemoglobin (HbT) alone. The method was developed on MULPA (443 runs from 57 adults, with thoracic impedance as the reference). The table gives participant medians using the same settings across datasets.

| Cohort and method | N | Rate MAE (bpm) | Breath F1 (±1 s) | Phase PLV | Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **MULPA rest (12.6 Hz, hybrid)** | 57 | 0.12 | 0.962 | 0.854 | Matches 500 Hz chest ECG benchmark (F1 0.964, PLV 0.869) |
| **MULPA motor (12.6 Hz, hybrid)** | 57 | 0.12 | 0.974 | 0.867 | Forehead-only subset retains F1 0.958, PLV 0.846 across all tasks |
| **von Lühmann I (50 Hz, hybrid)** | 12 | 0.12 | 0.883 | 0.821 | Chest belt reference |
| von Lühmann I direct HbT | 12 | 0.47 | 0.686 | 0.344 | Direct optical fallback without head-PPG |
| von Lühmann I naive broadband HbO | 12 | 10.78 | 0.664 | 0.331 | Locks onto ~0.10 Hz Mayer waves (9.38 bpm error in MULPA) |
| von Lühmann I finger PPG | 14 | 1.23 | 0.725 | 0.399 | Simultaneous peripheral reference comparator |
| **Rybář `ds004514` (7.81 / 8.93 Hz, hybrid)** | 5 / 5 | 0.59 / 2.11 | 0.878 / 0.802 | 0.689 / 0.591 | 14.54 h long imagery recordings against EEG-clock belt |
| **Adib et al. (10 Hz, single-channel hybrid)** | 11 | 1.41 | 0.785 | 0.730 | Paced breathing, single long pair (chest ECG: F1 0.646, PLV 0.464) |
| **DOMRIBrain visual (14.8 Hz, hybrid)** | 12 | 0.12 | 0.641 | 0.301 | Strong rate; capnography phase limited by uncalibrated gas transit delay |
| Music processed Hb only (negative control) | 5 | n/a | 0.422 | 0.030 | Direct HbT only (no raw intensity); confirms raw pulsatile OD is needed |

**Sampling rate.** When we downsampled the von Lühmann recordings from 50 to 4 Hz, phase locking to the belt remained high (PLV 0.778–0.821). It fell to 0.650 at 3 Hz and 0.245 at 2.5 Hz. Aim for at least 5 Hz when recording. At lower rates, check `head_ppg_used` to see whether the pulse still supplied breath timing.

**Blood pressure.** In 45-second intervals where blood pressure oscillated at 0.08–0.12 Hz and breathing was faster (≥ 0.15 Hz), the hybrid estimate followed the belt more closely than blood pressure (PLV 0.801 vs 0.064). The difference was smaller for HbT alone (0.399 vs 0.283).

**Inspiratory timing.** With beat intervals used to identify inspiration, onset F1 was 0.961 at rest and 0.975 during movement in MULPA, and 0.876 against the von Lühmann belt. Matched onsets differed by 0.36–0.40 s on average. Median absolute phase differences were 35–44°. Allow for this uncertainty when assigning events to inspiration or expiration.

**Capnography.** In DOMRIBrain the estimated rate was close to the capnogram rate, but onset F1 was only 0.351. Gas took an unknown time to reach the analyser, so the phase difference cannot be attributed to the optical estimate alone.

#### Does short-channel regression remove breathing?

In MULPA, the short and long channels differed by about a quarter of a breathing cycle in HbR. Subtracting the short-channel signal at zero lag increased respiratory variance in the long channels. Adding terms for breathing phase reduced it. Values above 100% mean that more respiratory variance remained after regression than was present in the raw signal.

| Respiratory variance remaining in held-out data (% of raw) | Zero-lag SSR | SSR + optical | Lagged FIR (±3 s) | tCCA | Short-to-long HbR lag |
| :--- | ---: | ---: | ---: | ---: | ---: |
| MULPA rest HbO / HbR (N = 57) | 15% / **140%** | **5% / 53%** | 1% / 13% | 10% / 66% | +89° |
| MULPA motor HbO / HbR (N = 57) | 22% / **181%** | **7% / 72%** | 2% / 25% | 12% / 85% | +94° |
| DOMRIBrain visual HbO / HbR (N = 12) | 9% / 24% | **3% / 8%** | 4% / 9% | 9% / 25% | -21° |
| DOMRIBrain hold HbO / HbR (N = 13) | 14% / 33% | **8% / 29%** | 1% / 14% | 4% / 28% | +7° |
| von Lühmann relaxed QC HbO / HbR (N = 10) | 29% / 78% | **25% / 29%** | 25% / 30% | 32% / 45% | +33° |

Lower residual variance can come at a cost. In MULPA, the median motor response in HbO was 0.079 µM with short-channel regression alone and with added breathing terms. It fell to 0.065 µM with the lagged filter. For short runs, start with the default breathing terms. The slower respiratory variation model gave only modest gains over 3–9 minutes.

<a id="belt-free-lifespan-td-fnirs-across-adult-ageing-openneuro-ds009191"></a>

### How closely do fNIRS and a separate pulse channel agree?

In [OpenNeuro ds009191](https://openneuro.org/datasets/ds009191), 48 adults aged 20–80 had simultaneous time-domain fNIRS and pulse recordings. The pulse channel yielded a breathing estimate for 25. No belt was available to tell which estimate was closer to the true breathing rate.

| Comparison | Result |
| --- | --- |
| Median absolute rate difference across 25 pairs | 0.47 breaths/min (IQR 0.12–2.23) |
| Rates within 1 and 2.5 breaths/min | 15 of 25 and 20 of 25, respectively |
| Positive zero-lag correlation when both signs were approximate | 20 of 22 overall, including all 19 within 2.5 breaths/min |

Four of the 48 fNIRS estimates used the scalp pulse, including three of the 25 paired estimates. The two methods can therefore share pulse information. In four older participants with large discrepancies, three fNIRS rates approached the pulse algorithm’s upper limit and one exceeded it. See the [sample, individual discrepancies and age associations](https://github.com/brain-body-cognition/neuroresp/tree/main/benchmarks/fnirs_ds009191).
