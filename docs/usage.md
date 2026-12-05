# Usage

`neuroresp` provides nine CLI subcommands (`simulate`, `extract`, `denoise`, `belt`, `airflow`, `motion`, `fuse`, `meg`, and `batch`) together with Python functions for scripts and cluster jobs. See [Outputs and Quality Control](outputs.md) for column definitions and [Scientific Approach](approach.md) for the underlying models.

---

## Simulate coupled multi-sensor breathing

Generate a recording with a sigh, a peak hold, and a loose strap. All sensors follow the same lung-volume trajectory. See [Simulation Model](simulation.md) for how the lung core and sensor adapters work.

```sh
neuroresp simulate --out demo --duration-s 90 --rate-bpm 14 --rate-sd-bpm 0.8 \
  --exp-pause-s 0.45 --vt-cv 0.06 --sigh-times 18 --hold 42:6 --hold-phase peak \
  --belt-clip-quantile 0.92 --loose 68:5 --mri-tr-s 2.0 --mri-shots-per-tr 8 \
  --qrs-mod-depth 0.22 --seed 4
```

![Simulated airway, belt, MRI and ECG recordings with planted events](figures/readme_simulator_coupled.png)

The output directory contains the sensor inputs, the known breath landmarks in `truth.tsv`, and the parameters in `metadata.json`. See [Simulation outputs](outputs.md#simulation-outputs) for file formats. Read the flow CSV with `neuroresp airflow demo/flow.csv --fs 100 --calibrated --out demo/airflow`. For the pressure CSV use `--sensor nasal_pressure`. Use the sampling rate passed to `--fs` when reading either file.

| CLI options | Meaning and defaults |
| --- | --- |
| `--out`, `--duration-s`, `--fs` | Required output directory, recording duration (180 s), and airway and belt sampling rate (100 Hz). |
| `--model`, `--preset` | Waveform engine: `analytic` (default exact lobes) or `mechanics` (nonlinear RC lung + Konno-Mead chest wall). Named presets select `mechanics` automatically: rest/posture (`quiet_rest`, `seated_rest`, `slow_deep`, `fast_stressed`, `healthy_ageing`), lung mechanics (`mild_bronchoconstriction`, `moderate_bronchoconstriction`, `restrictive_stiff`, `air_trapping`), and sleep (`nrem_sleep`, `rem_sleep`, `cheyne_stokes`, `obstructive_apnoea`). |
| `--resistance`, `--rohrer-k2`, `--compliance` | Linear airway resistance R1 (4.0 cmH2O·s/L in `quiet_rest`), quadratic Rohrer resistance R2 (1.5 cmH2O·s²/L²), and compliance C (0.10 L/cmH2O). |
| `--exp-resistance-ratio`, `--volume-resistance-slope`, `--braking-tau-s`, `--peak-pmus` | Expiratory/inspiratory resistance ratio (1.0), near-FRC narrowing slope (0.0), post-inspiratory muscle relaxation (0.44 s), and optional fixed peak P_mus (cmH2O) overriding `vt_l` calibration. |
| `--ventilation-heterogeneity`, `--capno-delay-s`, `--dead-space-l`, `--thermistor-tau-s` | Two-unit parallel lung heterogeneity in [0, 1) for shark-fin capnography (0.0 healthy, 0.35 mild, 0.60 moderate), sidestream capnography tubing delay (2.0 s; 0 for mainstream), anatomical dead space (0.15 L), and sleep thermistor thermal lag (0.70 s). |
| `--rc-fraction`, `--rc-ab-lag-s`, `--ar1-phi`, `--drift-amp-frac`, `--post-sigh-pause-s`, `--post-sigh-scale`, `--swallow-times` | Ribcage volume share (0.40 supine, 0.60 seated), ribcage-to-abdomen lead (−0.16 s supine so abdomen leads; +0.06 s seated), breath-to-breath AR(1) persistence (0.35), broadband slow ventilation drift fraction (0.06), post-sigh pause/recovery scaling (0.50 s, 0.85), and ~0.6 s glottic swallow pause times. |
| `--periodic-cycle-s`, `--periodic-apnoea-frac`, `--obstructive START:DURATION` | Prescribed Cheyne-Stokes waxing-waning cycle period (0 s off, 48 s in `cheyne_stokes`), central apnoea fraction (0.25), and repeatable occluded obstructive apnoea windows with 180° paradoxical ribcage-abdomen effort. |
| `--rate-bpm`, `--rate-sd-bpm`, `--duty-cycle` | Mean and SD of breath rate (14 and 1 breaths/min) and inspiratory fraction of the baseline cycle (0.40). |
| `--inh-pause-s`, `--exp-pause-s` | Pauses after inspiration and expiration (0.15 and 0.40 s). |
| `--vt-l`, `--vt-cv` | Mean tidal volume (0.50 L) and coefficient of variation (0.08). |
| `--sigh-times`, `--sigh-scale` | Comma-separated times in seconds. The breath containing each time is deepened by the multiplier (2.2). |
| `--hold START:DURATION`, `--hold-phase` | Repeat to specify holds in seconds, all at trough (default) or peak. |
| `--ac-highpass-hz`, `--belt-clip-quantile`, `--loose START:DURATION` | AC belt cutoff (0.05 Hz), optional upper clipping quantile between 0 and 1, and repeatable strap-freeze windows in seconds. By default there are no sighs, holds, loose intervals or clipping. |
| `--motion START:DURATION` | Repeatable head-fidget or movement windows disturbing MRI PE shifts, MEG head coils, PPG, and thoracic impedance while leaving airway flow and capnography clean. |
| `--mri-tr-s`, `--mri-shots-per-tr`, `--mri-pe-scale`, `--mri-polarity` | Volume repetition time (1.5 s), shots per volume (8), displacement gain (1.2 mm/L), and sign (1 or -1, default 1). |
| `--ectopic-rate-per-min` | Premature beats per minute of eligible rhythm (default 0). Each advances a scheduled beat and leaves a compensatory pause. The ECG and pulse sensors share the altered clock. |
| `--ecg-fs`, `--heart-rate-bpm`, `--rsa-amp-bpm`, `--mayer-amp-bpm`, `--qrs-mod-depth`, `--ppg-pwa-scale` | ECG rate (500 Hz), baseline heart rate (68 beats/min), respiratory heart-rate amplitude (3 bpm mechanics, 6 bpm analytic), broadband ~0.1 Hz Mayer-wave HR amplitude (0 analytic, 2.5 bpm mechanics), fractional QRS modulation (0.20), and PPG respiratory pulse-wave amplitude multiplier (1.0 default ≈ 3.8%/SD, 0.60 ≈ 2.2%/SD in `healthy_ageing`). |
| `--insp-drive-exp`, `--ar1-phi`, `--ar1-phi-depth`, `--etco2-mmhg`, `--oral-leak-frac` | Mechanics/sensor trait controls: inspiratory drive exponent (0.60), breath-timing and breath-depth AR(1) persistence (0.25 and 0.50 in quiet rest), baseline end-tidal CO2 (38 mmHg), and oral-breathing fraction [0, 1] attenuating nasal cannula pressure. |
| `--noise-level`, `--seed`, `--no-plot` | Relative sensor noise (0.01), random seed (0), and option to skip the overview figure. |

Use `simulate_respiration` in Python to generate coupled recordings on shared clocks using either exact `analytic` lobes (default) or the quiet-rest Rohrer-RC and Konno-Mead `mechanics` model (see [Simulation Model](simulation.md)).

```python
from neuroresp import simulate_respiration, clean_belt, respiration_from_ecg

sim = simulate_respiration(sigh_times_s=(25,), belt_clip_quantile=0.92,
                           hold_intervals_s=((60, 8),), hold_phase="peak",
                           loose_intervals_s=((100, 6),), rsa_amp_bpm=0.5)
resp, breaths, summary, masks = clean_belt(
    sim["ac_belt"], sim["fs"], upper_rail=sim["belt_upper_rail"])
ecg_resp = respiration_from_ecg(sim["ecg"], sim["ecg_fs"])
```

- Compare `flow_l_s` (L/s), `nasal_pressure` and `rip_volume` (litres above end expiration) against the complete-breath `truth` table. Holds extend the specified pause; sighs deepen the breath containing the requested time. Truth landmarks use zero flow; the airflow extractor uses a relative peak-flow threshold.
- Plot `ac_belt` alongside `rip_volume` on `time_s`: the former decays during holds, clips at the planted rail and flattens during loose-strap windows. `belt_clip_mask` marks clipping outside loose-strap windows. For intentional long holds in the DC signal, use `clean_belt(..., dc_coupled=True, states=True, loose_min_s=0)`.
- The ECG model assumes that lung expansion increases QRS amplitude and heart rate. A hold keeps modelled heart rate at that level. Lowering `rsa_amp_bpm` weakens heart-rate modulation while preserving QRS amplitude modulation. The ECG has its own `ecg_time_s` and `ecg_fs`.

To demonstrate sampling-induced aliasing with ideal MRI displacement traces:

```python
fast = simulate_respiration(rate_bpm=24, rate_sd_bpm=0, mri_tr_s=2,
                            mri_shots_per_tr=8)
```

Compare `mri_vol_pe_mm` and `mri_subtr_pe_mm` against their respective `mri_vol_time_s` and `mri_subtr_time_s` clocks. The volume trace aliases the breathing peak to 6 breaths/min; the shot trace retains the 24 breaths/min peak. Changing `mri_polarity` flips both signals.

To simulate quiet-rest lung mechanics, paired ribcage/abdomen RIP bands, and resting bronchoconstriction signatures (lower `tPTEF/Te`, prolonged passive emptying, dynamic hyperinflation, and single-belt turnaround lag):

```sh
neuroresp simulate --out demo-mech --preset mild_bronchoconstriction --duration-s 90 \
  --sigh-times 25 --hold 55:5 --hold-phase peak --swallow-times 75 --belt-clip-quantile 0.92
neuroresp belt demo-mech/sub-sim_task-rest_desc-ripdual_physio.tsv.gz \
  --column chest --second-column abdomen --dc-coupled --states --loose-min-s 0 --out demo-mech/belt
```

To pass any recorded calibrated airflow trace (L/s) directly through the Konno-Mead chest-wall split and all coupled sensor adapters (nasal pressure, capnogram, thermistor, dual RIP, clipped AC belt, thoracic impedance, ECG, PPG, MEG head coils, MRI shifts, and BOLD RRF):

```python
from neuroresp import simulate_sensors_from_flow

replayed = simulate_sensors_from_flow(
    flow_l_s, fs=100.0, belt_clip_quantile=0.92, mri_tr_s=2.0, rsa_amp_bpm=1.0
)
```

To project a single recorded sensor (`airflow`, `belt`, `dual_rip`, `capnogram`, or `ecg`) across the remaining sensors with 5th–95th percentile intervals, pass optional demographics (`age`, `sex`, `height_cm`, `bmi`) to narrow the volume and cardiac priors. Use `simulate_two_pool_co2` to model arterial CO₂ and delayed BOLD directly from airflow:

```python
from neuroresp import replay_sensor_array, simulate_two_pool_co2

array = replay_sensor_array(belt_signal, fs=50.0, source="belt", age=68, sex="F", height_cm=165)
gas = simulate_two_pool_co2(flow_l_s, fs=100.0)
```

---

## Extract breathing from raw fMRI

Run `neuroresp extract` on one raw unrealigned 4D BOLD NIfTI per output folder. During very regular paced breathing, check `near_tr_harmonic_lock`: a rhythm near k/TR can be distorted by stack centring even when a plausible waveform is returned. Adjacent or root BIDS JSON sidecars are found automatically, and Echo 1 is chosen automatically when given a multi-echo run prefix.

```sh
neuroresp extract sub-01_ses-01_task-rest_echo-1_bold.nii.gz \
  --out derivatives/neuroresp/sub-01/ses-01/rest \
  --backend python2d \
  --mode auto \
  --reference median \
  --skip-initial 5 \
  --jobs 4
```

| Option | Default | Description |
| :--- | :--- | :--- |
| `--sidecar PATH` | Auto BIDS lookup | Explicit BIDS JSON sidecar path |
| `--backend {python2d,afni}` | `python2d` | Pure Python 2D Gauss-Newton solver or external AFNI `3dvolreg` |
| `--mode {auto,multiband_stack,interleaved_2pass,single_band_2d,whole_volume}` | `auto` | Uses `multiband_stack` when `MB ≥ 2`, `interleaved_2pass` on odd/even `MB = 1` passes, `single_band_2d` on other `MB = 1` slice timings, and `whole_volume` without `SliceTiming` |
| `--reference {median,frame0}` | `median` | Temporal median after `--skip-initial` frames, or frame 0 |
| `--skip-initial INT` | `5` | Leading frames omitted from the median reference (kept on the output clock) |
| `--whole-volume` | `False` | Also write `whole_volume.csv` at the mean slice offset |
| `--no-plot` | `False` | Skip saving `qc.png` |
| `--jobs INT` | `4` | Worker threads across slice groups |

---

## Build confounds for fMRIPrep and nilearn

The default `--timing midpoint` mode outputs one row per retained volume. It uses the target BOLD JSON sidecar’s `StartTime` when present, otherwise the middle of the TR. Pass `--volume-offset SECONDS` to override either value (the offset must be within the TR); `--sidecar` explicitly selects the target JSON. Set `--discarded` to the number of leading volumes physically removed from the target NIfTI since extraction, leaving it at zero if the target retains all frames. The sidecar records the timing source and the extent of slow-predictor imputation; inspect these when physiology is missing (see [Outputs and Quality Control](outputs.md#command-specific-outputs)).

```sh
neuroresp denoise derivatives/neuroresp/sub-01/ses-01/rest/respiration.csv \
  --nifti-in derivatives/fmriprep/sub-01/ses-01/func/sub-01_ses-01_task-rest_space-MNI152NLin2009cAsym_desc-preproc_bold.nii.gz \
  --motion derivatives/fmriprep/sub-01/ses-01/func/sub-01_ses-01_task-rest_desc-confounds_timeseries.tsv \
  --motion-expansion 24 \
  --slow rv \
  --out-confounds derivatives/neuroresp/sub-01/ses-01/rest/sub-01_ses-01_task-rest_desc-resp_confounds.tsv
```

Pass the exported TSV (with any aligned fMRIPrep cosine drift columns) to nilearn. If removing the first five volumes at this stage, trim the image and confounds together:

```python
import pandas as pd
from nilearn.image import clean_img, index_img

confounds = pd.read_csv("sub-01_ses-01_task-rest_desc-resp_confounds.tsv", sep="\t")
bold = index_img(
    "sub-01_ses-01_task-rest_space-MNI152NLin2009cAsym_desc-preproc_bold.nii.gz",
    slice(5, None),
)
cleaned = clean_img(
    bold,
    confounds=confounds.iloc[5:],
    t_r=1.8,
    detrend=True,
    standardize="psc",
)
```

---

## Clean tedana outputs with joint orthogonalisation

Supply `desc-ICA_mixing.tsv`, `desc-tedana_metrics.tsv`, and the aligned motion parameters (`--motion`). With `--motion-expansion auto`, six rigid parameters expand to 24 columns (parameters, backward first differences with zero in row 0, and squares of both), an existing 24-column table passes through unchanged, and `fMRIPrep` TSVs select rigid motion columns by name (`6`, `24`, and `none` are also supported). All 30 motion and Echo-1 columns are projected orthogonal to `tedana` rejected ICA time courses before regression.

```sh
neuroresp denoise derivatives/neuroresp/sub-01/rest/respiration.csv \
  --discarded 8 \
  --motion motion.1D \
  --motion-expansion auto \
  --slow rv \
  --tedana-mixing derivatives/tedana/sub-01/rest/desc-ICA_mixing.tsv \
  --tedana-metrics derivatives/tedana/sub-01/rest/desc-tedana_metrics.tsv \
  --nifti-in derivatives/tedana/sub-01/rest/desc-denoised_bold.nii.gz \
  --nifti-out derivatives/tedana/sub-01/rest/desc-respclean_bold.nii.gz \
  --out-confounds derivatives/tedana/sub-01/rest/desc-resp_confounds.tsv
```

For native echoes before slice timing interpolation, add `--sidecar` and `--timing slice-exact` to sample and regress each native slice at its own `SliceTiming` offset.

---

## Measure direct airway flow

Use `airflow` with signed flow from a spirometer or pneumotachograph, or signed pressure from a nasal cannula (positive inspiration by default, or pass `--inspiration-negative`). BIDS physio sidecars supply the sampling rate, start time, and channel names automatically; for plain CSV or TSV files, pass `--fs` and pick the airway channel by name or zero-based index with `--column`.

```bash
neuroresp airflow sub-01_task-rest_physio.tsv.gz --column flow --calibrated --out flow-rest
neuroresp airflow cannula.csv --fs 6 --column pressure --sensor nasal_pressure \
    --inspiration-negative --out nasal-rest
neuroresp denoise nasal-rest/respiration.csv --tr 2 --n-volumes 120 --out-confounds confounds.tsv
```

By default (`--baseline auto`), calibrated linear flow keeps its hardware zero. Uncalibrated flow and nasal pressure use `balanced` drift removal, choosing a local 60-second offset so inspired and expired volumes average to zero (for nasal pressure, after signed square-root linearisation). You can override this with `--baseline none` when zero is already known, or `--baseline median` for explicit rolling-median subtraction, bearing in mind that asymmetric breathing can have a nonzero median even when volumes match.

Before finding landmarks, the extractor builds a 2 Hz guide contour, lightly smooths high-rate nasal pressure so noise near zero does not inflate under the square root, and uses shape-preserving cubic interpolation whenever the native rate is below 60 Hz. Clipping is flagged only against explicit `--lower-rail` and `--upper-rail` bounds in input units so quantised peaks and sighs stay intact. Missing samples and sustained off-zero flatlines (4 s or longer) split the recording into separate segments, while genuine near-zero breath holds remain observed.

Add `--calibrated` when you want absolute tidal volume and minute ventilation. BIDS linear flow in mL/s, L/min, or mL/min is converted to L/s automatically, whereas plain files without unit metadata must already be in L/s. Uncalibrated nasal cannulas still return full relative motor-shape metrics. The exported BIDS `respiratory` channel stores linearised flow, while `respiration.csv` stores the integrated lung-volume proxy expected by `neuroresp denoise`. Pass `--no-plot` to skip the QC figure. The ventilation summaries distinguish accepted complete-cycle exposure from total observed time, including holds; an additional flow-integral estimate includes partial cycles. Rail loss can remove a breath altogether from the complete-cycle table and censors the sigh rate; see [Direct airway outputs](outputs.md#direct-airway-outputs). Keep derivatives in a separate directory. The airflow and belt commands reject output paths that would overwrite the input recording or an explicitly supplied sidecar.

```python
from neuroresp import analyse_airflow

result = analyse_airflow(flow_l_s, fs=100, calibrated=True)
breaths = result["breaths"]
median_vt = result["summary"]["vt_median_l"]
```

## Clean belts and motion logs and hybrid runs

### Hardware belts

`neuroresp belt` cleans a BIDS belt recording over a 0.05–1.00 Hz timing band (covering slow breathers down to 3 breaths/min while preserving breath harmonics without filter ringing), flags rail saturation and loose straps, and writes `respiration.csv`, `breaths.tsv`, and `summary.json`. Pass `--polarity-known false` when inhalation direction is uncertain. Because chest-wall belt hysteresis shifts turnarounds relative to true airway zero-flow, belt rise fraction and I:E are withheld by default; pass `compute_shape=True` to `clean_belt` in Python if you explicitly want chest-wall rise/fall asymmetry.

```sh
neuroresp belt sub-01_task-rest_physio.tsv.gz --out derivatives/neuroresp/sub-01/belt
```

For calibrated DC-coupled bands with known expansion polarity, `--states` adds four-state chest-wall segmentation on the un-high-passed displacement contour, separating active expansion and recoil from flat dwells at the top and bottom of each cycle. For paired chest and abdomen RIP bands in matching units, pass `--second-column` to sum both centred channels over their jointly finite samples (a correlation below −0.2 flags a likely inverted strap).

```sh
neuroresp belt rip.csv --fs 100 --column chest --second-column abdomen \
  --states --dc-coupled --out rip-states
```

Pass `--dc-coupled` so clipping checks use only explicit `--lower-rail` and `--upper-rail` limits (applied to the centred sum for dual bands) rather than flagging genuine top-of-breath holds at empirical extrema. Because loose-strap detection defaults to 4 seconds of low excursion, raise `--loose-min-s` above your expected hold length in breath-hold studies, or pass `0` to disable loose-strap masking. The state estimator has a 0.3 s minimum flat-run duration and roughly 0.2–0.3 s boundary erosion, even on the 10 Hz state grid; true half-second dwells may be missed. See [Chest-wall movement versus airway timing](comparisons.md#chest-wall-movement-versus-airway-timing) for when belt dwell supports within-person comparisons versus when direct airflow is required. Clipped belt cycles may still contribute timing, but their depths are excluded from summaries and the run’s sigh rate is censored.

```python
from neuroresp import clean_belt, segment_belt_states

resp, breaths, summary, masks = clean_belt(chest, fs=100, dc_coupled=True, states=True)
cycles = resp.belt_states.cycles
# Or segment an already quality-masked belt directly.
states = segment_belt_states(chest, fs=100, observed=observed)
```

In Python, `BeltStateSegmentation.signal` and `cleaned` are oriented by `BeltStateConfig.polarity` (set to `-1` for inverted straps), after anti-alias low-pass filtering onto the 10 Hz state grid.

### Motion tracking and FD decensoring

The motion subcommands accept `--format {auto,afni_1d,hcp,fmriprep,spm,plain_6}`. Auto detects named fMRIPrep rigid-body columns (mm, radians), HCP Movement_Regressors.txt (the first six of 12 columns, mm and degrees), indexed AFNI files, and six-column SPM `rp_*.txt` files (translations in mm followed by rotations in radians). Six-column .1D files are interpreted in AFNI roll, pitch, yaw, superior, left, posterior order; other six-column files default to x, y, z translation followed by x, y, z rotation (mm and degrees). Specify the format explicitly for ambiguous files and use `--rotation-units {auto,deg,rad}` to override the rotation convention. The loader returns translations in mm followed by rotations in degrees, retaining physical axis signs; `--pe-axis` is zero-based in translation order. Paired runs must use the same physical axes and signs.

```sh
# HCP 3T (TR = 0.72 s) encodes LR/RL along x (--pe-axis 0); AP/PA scans such as HCP 7T use --pe-axis 1.
neuroresp motion track Movement_Regressors.txt --tr 0.72 --pe-axis 0 --out derivatives/neuroresp/sub-01/motion_track

# Task or non-ICA pipelines: filter the phase-encoding axis only so non-PE head movement stays intact.
neuroresp motion decensor Movement_Regressors.txt --tr 0.72 --method pe_bandstop --pe-axis 0 --out derivatives/neuroresp/sub-01/motion_fd

# ICA-denoised resting connectivity: 0.10 Hz low-pass FD with a rescaled threshold against 0.20 mm raw FD.
neuroresp motion decensor Movement_Regressors.txt --tr 0.72 --method lowpass --threshold-mm 0.025 --raw-threshold-mm 0.20 --out derivatives/neuroresp/sub-01/motion_fd_lp
```

Choose the decensoring method to match the downstream pipeline. For task fMRI or non-ICA pipelines where non-PE movement matters, use `pe_bandstop` (passing `--pe-axis`) or a reference-locked `field` fit so respiratory filtering leaves non-PE axes untouched. For ICA-denoised resting-state connectivity, six-axis `lowpass` (0.10 Hz default) works well, but low-pass filtering compresses framewise displacement by roughly an order of magnitude at short TR (for example from a median of 0.153 mm to 0.017 mm at TR = 0.72 s in HCP); lower `--threshold-mm` accordingly (such as `0.02` to `0.03` mm) and pass `--raw-threshold-mm 0.20` to compare against standard 0.20 mm raw censoring. Reference-locked fits (`pe`, `field`) trim 10 boundary volumes by default; filter-only methods keep all volumes (`--edge 0`) so censor masks cover the full run, and passing `--edge 10` trims filter boundary transients from evaluation.

### Hybrid belt and MRI cycle fusion

Keeps clean belt cycles (excluding cycles touching flagged samples and their immediate neighbours within a bout) and fills uncovered stretches with complete MRI cycles from the same run, starting a new segment at every sensor switch or gap greater than 0.20 s. When source `respiration.csv` traces exist, `neuroresp fuse` also writes `fused_respiration.csv` with a continuous repaired waveform and 5th–95th percentile intervals across clipped or dropped belt stretches. Pass `--ecg` (a `neuroresp meg` output directory or respiration CSV) to include ECG alongside belt and MRI B0.

```sh
neuroresp fuse derivatives/neuroresp/sub-01/belt derivatives/neuroresp/sub-01/rest \
  --ecg derivatives/neuroresp/sub-01/meg \
  --out derivatives/neuroresp/sub-01/fused
```

In Python, call `fuse_waveforms` directly to repair clipped or dropped belt stretches using MRI B0, ECG, or both together:

```python
from neuroresp import fuse_waveforms

rescued = fuse_waveforms(
    belt_time_s, belt_signal, clip_mask,
    {"mri": (mri_time_s, mri_pe_mm), "ecg": (ecg_time_s, ecg_wave)},
)
```

---

## Recover breathing from MEG and EEG

```sh
neuroresp meg sub-01_task-rest_meg.fif \
  --ecg-ch ECG003 \
  --out derivatives/neuroresp/sub-01/meg \
  --prefix sub-01_task-rest
```

Install the MEG extra with `python -m pip install "neuroresp[meg]"` (or `python -m pip install ".[meg]"` from a local checkout) to read raw recordings. Use a separate output directory per recording.

| `--source` | Output |
| --- | --- |
| `auto` (default) | Exports one tracker. Prefers ECG and tries cHPI if ECG is unavailable, fails QC or has ambiguous polarity. If ECG was extracted and cHPI is unavailable or fails QC, exports ECG with the cHPI diagnostic. |
| `ecg` | Forces a single ECG-derived tracker. Accepts raw M/EEG or an NPZ with `ecg` and scalar `fs_ecg`. |
| `chpi` | Forces a single head-motion tracker. A usable simultaneous ECG can orient its sign. |
| `both` | Requires both sources. Writes the cHPI tracker at the output root and the ECG tracker in `ecg/`. With plotting enabled, overlapping valid spans yield `overlay_qc.png`. |

For active continuous head-position indicator (cHPI) coils, use a pre-MaxFilter raw MEG recording. The preflight checks coil-status bits, carrier power above the local spectral background and sustained head-pose sampling. At least three strong carriers must be active together. The QC JSON records the checks so a configured but inactive coil set can be identified.

```sh
neuroresp meg sub-01_task-rest_meg.fif --source chpi --chpi-method pitch_ap --out derivatives/neuroresp/sub-01/chpi
```

Select the motion waveform with `--chpi-method {pitch_ap,z_trans,pc1}`. The anatomical `pitch_ap` estimate combines head pitch and front-to-back translation after quiet-interval standard-deviation scaling and sign alignment. Run rate uses the median of the two axis-specific cycle rates when they are available, agree within 3 breaths/min and the combined rate is valid. Discordant axes fail the rate check. The alternatives use z translation or the first principal component of the motion features. Use `--skip-start SECONDS` to exclude startup time from cHPI tracking while retaining recording-relative timestamps.

CTF recordings work the same way. Pass the `.ds` directory, and `neuroresp` reads the nine continuous `HLC` fiducial channels in place of fitting coil fields. Any recording whose channels include `HLC0011`–`HLC0033` takes this route. The CTF gate checks that all nine channels exist and move, that the fiducial triangle is plausible and that at least 60 s of glitch-free head positions remain. A failure names the failed check.

```sh
neuroresp meg sub-01_ses-01_task-resting_meg.ds --source both --out derivatives/neuroresp/sub-01/meg
```

Already extracted HLC traces can be passed as an NPZ with `hlc` (samples × 9 in metres, ordered nasion, left ear, right ear, each as x, y, z) and scalar `fs_hlc`, through `--chpi-pos` or as the input file.

Standalone cHPI has an uncalibrated sign. An ECG that passes the polarity and quality gates can orient it approximately using the [head-coil polarity gate](approach.md#breathing-from-continuous-head-position-coils), without shifting the waveform in time. ECG tracking itself checks for actual beat-to-beat respiratory modulation (null or weak modulation fails QC); changing rates widen the tracking band and raise `rate_nonstationary` for review.

Use `--ecg-ch NAME` to select an ECG stored as an auxiliary channel or to choose among multiple ECGs. A cHPI gate failure in `chpi` or `both` mode exits with the failed check before writing a trace. The motion and ECG series share recording time zero even when tracking starts late.

```python
from neuroresp.meg import extract_from_raw

motion = extract_from_raw("sub-01_task-rest_meg.fif", source="both")
ecg = motion["ecg"]
usable_phase = motion["phase"][motion["valid"]]
```

For an already open MNE Raw object, `neuroresp.respiration_from_chpi(raw)` returns the standalone motion estimate. Its `qc` entry includes the gate measurements and the polarity convention.
For a CTF Raw object, or an array of HLC positions with its sampling rate, use `neuroresp.respiration_from_hlc(raw)` or `respiration_from_hlc(hlc, fs)`. `neuroresp.preflight_ctf_hlc` runs the gate alone and returns its measurements without raising.

In Python without `mne` installed, call `respiration_from_ecg` directly on a 1D NumPy array.

```python
from neuroresp.meg import respiration_from_ecg, write_meg_physio_bids

res = respiration_from_ecg(ecg_1khz, fs=1000.0)
write_meg_physio_bids("derivatives/neuroresp/sub-01/meg", res, prefix="sub-01_task-rest")
```

---

## Batch processing and Slurm arrays

Plan a cohort once to inspect the selected images and belt recordings. The output paths in `manifest.tsv` are relative to the batch output root. Participant, session, task, acquisition and run filters accept multiple values. Labels retain leading zeroes.

```sh
neuroresp batch plan /data/bids --out /data/derivatives/neuroresp --task rest \
  --workflow extract-fuse --write-slurm /data/rest.sbatch
neuroresp batch run /data/derivatives/neuroresp/manifest.tsv --out /data/derivatives/neuroresp \
  --workers 4 --jobs 2 --skip-existing
```

Choose `extract` for native MRI trackers, `belt` for physiological recordings including belt-only runs, `extract-fuse` for hybrid cycles with MRI-only output when a belt is absent, or `denoise` for a tracker and midpoint confounds. Use a separate output root for each workflow to retain distinct results. A denoise run can reuse a completed extraction in the same root with `--skip-existing`. For local execution, `--workers` controls concurrent runs and `--jobs` controls registration workers within each run.

For Slurm, submit the generated script with `sbatch /data/rest.sbatch` from the environment containing neuroresp. Each array task processes one zero-based manifest row. After the array finishes, run `neuroresp batch aggregate /data/derivatives/neuroresp`. A local batch aggregates automatically unless `--no-aggregate` is supplied. Failed runs record their error and the batch command returns a nonzero exit code after processing the selected rows. Correct the input and repeat with `--skip-existing` to retry failed runs. Batch creates a BIDS 1.11.2 derivative `dataset_description.json` when absent. Reuse is existence-based: the successful status, selected inputs, backend, mode, workflow and required output files must match, but changed file contents, inherited sidecars, processing defaults or software versions are not checked. Omit `--skip-existing` to recompute after such changes.
