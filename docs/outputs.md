# Outputs and Quality Control

Extraction commands write run-level summaries, breath events and sampled waveforms into `--out`. Waveform columns and diagnostic files vary by source. See [Usage](usage.md) for command syntax and [FAQ](faq.md) for common interpretation questions.

---

## Shared outputs

A typical fMRI extraction produces the following files.

```text
sub-01/rest/
├── qc.png                               # Four-panel diagnostic plot
├── summary.json                         # Run-level rate, variability, and QC status
├── breaths.tsv                          # One row per complete breath cycle
├── respiration.csv                      # Continuous waveform, phase, RV, RVT, and masks
├── sub-01_task-rest_desc-mri_physio.tsv.gz
├── sub-01_task-rest_desc-mri_physio.json
└── metadata.json                        # Run settings and acquisition details
```

| File | What to use it for |
| :--- | :--- |
| `qc.png` | Open first to check the spectrum, zoomed waveform, slow drift or motion, and summary card. Pass `--no-plot` to skip it. |
| `summary.json` | Run-level table for group analysis: breathing rate, timing variability, depth variability, coverage, and QC status. |
| `breaths.tsv` | One row per complete breath with onset, peak, and end times, duration, rate, excursion, `clipped` flag, and `segment` ID. |
| `respiration.csv` | For denoise-compatible trackers, the uniform-grid waveform, Glover phase, `rv_amp`, `rvt`, and quality masks. Pass this file directly to `neuroresp denoise`. |
| `*_physio.tsv.gz` + `.json` | Headerless BIDS-style physiology stream and sidecar with sampling rate, start time, columns, units, and polarity convention. |

Every standalone CLI command records `neuroresp_version` and waveform `units` in `summary.json` (`mm` for MRI and motion tracking, `L` for calibrated airflow volume proxies, `mmHg` for calibrated capnograms, native sidecar units when supplied for belts, and `a.u.` otherwise), with matching `units` in `metadata.json` when written.

Every gap, loose-strap interval, or sensor switch starts a new `segment`. Lagged variability metrics (`duration_rmssd_s`, `innov_sd_ar1_s`, `amp_lsd`) and spectral shares are always computed inside uninterrupted segments from a single sensor.

---

## Quality metrics

Each run records an overall `status` of `pass`, `warn`, or `fail`, along with descriptive `flags`.

| Modality | What is checked | Main screening thresholds |
| :--- | :--- | :--- |
| **fMRI (`extract`)** | Unfiltered spectral SNR, PE time-series coverage, stillness, motion spikes, and harmonic locking | SNR below 3 dB warns. Coverage below 90% warns and below 75% fails. Stillness of 20% or more, spikes of 5% or more, or a narrow spectral line near a `k / TR` harmonic warns. Fewer than two peaks fails. |
| **Belt & airflow (`belt`, `airflow`)** | Rail saturation, loose-strap dropouts, clipped cycles, and sigh censoring | Clipped cycles are excluded from depth variability, and any rail clipping censors `sigh_rate_per_min`. Rail clipping above 5% marks `depth_valid` false. |
| **ECG (`meg`)** | Physical modulation above quantisation noise, RSA polarity confidence, and rate shifts | Unmodulated ECG traces fail QC and have phase invalidated. Sustained rate shifts of at least 6 bpm and a 1.5x ratio set `rate_nonstationary`. |
| **MEG head coils (`meg --source chpi`)** | Active carrier or fiducial geometry preflight, quiet coverage, and head fidgets | Coverage below 75% warns and below 25% fails. |
| **fNIRS (`fnirs`)** | Intensity variation, scalp coupling, sampling rate and pulse quality | Head-PPG requires positive finite intensity, CV < 0.25 and cardiac SCI ≥ 0.70 by default. Check `head_ppg_used` for timing and `polarity_source` for sign (RSA, RIAV or direct optical density). |
| **PPG (`ppg`)** | Pulse quality, gaps, beat intervals and amplitude | Requires ≥ 5 Hz, spans of ≥ 24 s with ≥ 20 beats, a cardiac peak ≥ 4 times background and measurable modulation. Flat holds ≥ 2 s split spans. Sign can come from RSA or RIAV. |
| **Capnography (`capno`)** | Expiratory lobe height, inspired CO₂ baseline, candidate holds, and missing intervals | Segments complete downstroke-to-downstroke cycles above an adaptive local threshold. Flags `elevated_inspired_co2` when calibrated inspired baseline exceeds 15% of EtCO₂, and marks >= 4 s near-zero intervals in `stillness_mask` and `contains_hold`. |

---

## Command-specific outputs

### fMRI extraction (`neuroresp extract`)

In addition to the five shared files, `extract` saves per-shot registration estimates in `slice_stacks.csv` and acquisition metadata in `metadata.json`, including the share of respiratory power that lies above the volume Nyquist limit.

| `respiration.csv` column | Units | Meaning |
| :--- | :--- | :--- |
| `time_s` | s | Timestamp from volume 0 onset |
| `raw_pe_mm` | mm | Centred PE displacement across observed spans, `NaN` in gaps |
| `respiration` | mm | Filtered 0.10–0.50 Hz displacement, set to 0 during stillness (native units in `summary.json` / `metadata.json` for other sensors) |
| `respiration_z` | z | Standardised waveform over active observed samples |
| `phase_rad` | rad | Glover signed rank phase in `[-pi, pi]`, `NaN` in gaps, stillness, and spikes |
| `stillness_mask` | 0 / 1 | Sustained low excursion lasting 3 s or longer |
| `motion_spike_mask` | 0 / 1 | Isolated shot jumps above 5 MAD masked before interpolation |
| `rv_amp`, `rvt` | mm, mm/s | Six-second rolling SD and breath excursion divided by cycle duration |
| `observed_mask` | 0 / 1 | Grid support from finite shots, 0 across extended gaps |

For fMRI, `coverage_frac` is the fraction of regular samples with finite `raw_pe_mm` (`observed_mask = 1`), and `gap_frac` is the remaining fraction. Short pauses at stacks with no finite PE anywhere in the run are interpolated between neighbouring measurements. Transient failures on supported stacks, long gaps and missing ends remain uncovered. Use `slice_stacks.csv` to count directly measured shots.

### fMRI denoising (`neuroresp denoise`)

Writes `<prefix>_confounds.tsv` with one row per retained volume, a matching JSON sidecar, and optionally the cleaned 4D NIfTI via `--nifti-out`. Interior unobserved spans are zeroed in fast RETROICOR harmonics while slow predictors interpolate across finite observed anchors.

The JSON sidecar records three groups of provenance metadata:

- **Timing:** `TimingMode`, `RepetitionTime`, `VolumeOffsetSec`, `TimingSource` (`explicit`, `sidecar_starttime`, or `midpoint_default`), and `DiscardedVolumes`.
- **Design and orthogonalisation:** `SlowPredictors`, `MotionColumns`, `OrthogonalisedAgainstTedana`, and `RejectedComponents`.
- **Gap imputation:** `UnobservedFraction`, `ImputedSlowFraction`, `MaxImputedSlowGapSec`, and `ImputedSlowVolumeIndices`. Gaps longer than 10 s raise an imputation warning.

### Hardware belts and chest-wall states (`neuroresp belt`)

Separates rail saturation from loose-strap dropouts and defaults to `polarity_known: unknown` unless the caller supplies `--polarity-known true` or `false`. By default, saturation detects explicit ADC rails or flat runs of at least 80 ms at empirical extrema. Passing `--dc-coupled` restricts clipping checks to explicit rails so genuine breath holds stay intact. Any rail clipping censors `sigh_rate_per_min`, and dual-band runs (`--second-column`) flag negative channel correlations below `-0.2`.

Passing `--states` adds a `belt_states` summary block and two 10 Hz chest-wall tables using state codes `1` (expansion), `-1` (recoil), `2` (flat after expansion), `0` (flat after recoil), and `999` (uncertain):

- **`belt_states.tsv`:** Complete expansion-to-expansion cycles with active `expansion_s` and `recoil_s`, terminal `peak_dwell_s` and `trough_dwell_s`, separate mid-movement interruption durations, `expansion_recoil_ratio`, and cycle fractions.
- **`belt_state_runs.tsv`:** Contiguous state intervals whose `state_name` separates terminal peak or trough dwell from within-movement interruptions.

### Direct airway outputs

`neuroresp airflow` writes linearised airway flow to the BIDS `*_desc-airflow_physio.tsv.gz` stream alongside observed, clipped, flatline, and pause masks. In `respiration.csv`, it stores the detrended integral of flow as a relative lung-volume proxy so `neuroresp denoise` assigns opposite phases to full-lung and empty-lung pauses. Sustained zero-flow holds of 4 s or longer drop `rvt` to zero.

| `breaths.tsv` fields | Meaning |
| :--- | :--- |
| `start_s`, `insp_end_s`, `exp_start_s`, `exp_end_s`, `end_s` | Active flow edges at 10% of each phase's peak, closed by the next inspiratory onset |
| `insp_peak_s`, `exp_peak_s`, `q_peak_in`, `q_peak_ex` | Peak times and positive flow magnitudes for inspiration and expiration |
| `duration_s`, `inst_rate_bpm`, `ti_s`, `te_active_s`, `inh_pause_s`, `exp_pause_s` | Cycle duration, instantaneous rate, active phase durations, and pause durations |
| `duty_cycle`, `ie_ratio`, `tptif_ti`, `tptef_te`, `peak_timing_asym` | Active `Ti / duration`, active `Ti / Te`, relative peak times, and peak-timing asymmetry |
| `flatness_in`, `flatness_ex`, `log_peak_flow_ratio` | Mean-to-peak flow ratio in each active phase and log ratio of peak flows |
| `vt_l`, `vt_ti_l_s` | Inspiratory volume in litres and mean inspiratory flow, `n/a` unless calibrated and unclipped |
| `clipped`, `segment`, `source`, `polarity_known` | Per-cycle rail flag, contiguous segment ID, source label, and orientation |

Calibrated recordings with usable depths and at most 5% rail clipping report three ventilation estimands in `summary.json`:

- **`ve_l_min`** (also `ve_complete_cycles_l_min`): summed complete-cycle volume divided by complete-cycle time.
- **`ve_observed_l_min`:** summed complete-cycle volume divided by total observed time, including zero-flow breath holds.
- **`ve_observed_flow_l_min`:** integral of all observed positive flow over total observed time, including partial edge breaths.

Airflow defines sighs above 1.75 times median VT, compared with twice median excursion on belts, and its `ie_ratio_median` compares active inspiration to active expiration without pauses.

### Motion logs and belt/MRI fusion (`neuroresp motion`, `neuroresp fuse`)

- **`neuroresp motion`:** `decensor` writes `fd.tsv` (`raw_fd_mm`, `adjusted_fd_mm`, and censor masks) and `qc.png`. `track` writes the five shared tracker and breath files with `polarity_known: false`. `separate` and `ppb` write `components.tsv` and `field.tsv`. `metadata.json` records the detected motion format and units.
- **`neuroresp fuse`:** Writes `fused_breaths.tsv`, `summary.json`, `qc.png`, and `overlay_qc.png` when source waveforms exist. With source waveforms present, it also writes `fused_respiration.csv` (`time_s`, `respiration`, `respiration_sd`, `p05`, `p95`, `belt_bad`), repairing clipped or dropped belt stretches using MRI B0 and optional `--ecg`. Each cycle records its `source`, and `segment` increments at every sensor switch. Depth summaries set `depth_valid: false` when belt and MRI units mix, and sigh rate is censored whenever belt clipping occurs or clipped belt cycles are dropped. `fused_coverage_frac` reports the temporal union of retained cycles over the scan window alongside separate `belt_coverage_frac` and `mri_coverage_frac`.

### MEG and EEG (`neuroresp meg`)

Writes a standardised waveform in the `respiration_z` column of `respiration.csv`. MEG outputs omit `rv_amp`, `rvt` and `metadata.json`. The CSV keeps `observed_mask` (samples bracketed by observed beats or accepted head poses) separate from `valid` (observed samples passing envelope and modulation QC). ECG runs write `*_desc-ecg_physio.tsv.gz`. Elekta cHPI and CTF HLC runs write `*_desc-chpi_physio.tsv.gz` and a 4 Hz CSV containing anatomical `pitch_deg` and `ap_mm`. Standalone head-coil runs write `qc.png`. Paired runs (`--source both`) write `chpi_qc.png`, place the ECG outputs inside `ecg/` and write `overlay_qc.png`.

Standalone head-coil cycles set `polarity_known: false`, changing to `approximate` when an unambiguous simultaneous ECG passes the [head-coil polarity gate](approach.md#breathing-from-continuous-head-position-coils). `<prefix>_qc.json` stores carrier and pose checks for Elekta, or `hardware: ctf_hlc` fiducial-geometry checks for CTF, alongside quiet coverage, fidget fraction, axis rates, and the independent 1/f spectral guard.

### fNIRS optical extraction and denoising (`neuroresp fnirs`)

`neuroresp fnirs extract` writes the shared extraction files (`respiration.csv`, `breaths.tsv`, `summary.json`, `metadata.json`, `*_desc-fnirs_physio.tsv.gz`, `*_desc-fnirs_physio.json`, and `qc.png` unless `--no-plot` is passed) on a 4 Hz output clock. The BIDS physiology stream stores `respiratory`, `phase_rad`, `rv_amp`, `rvt`, and `observed`, with `units: "a.u."` and `PolarityKnown` in the sidecar.

| `summary.json` / `qc` field | Meaning |
| :--- | :--- |
| `fs_hz`, `low_sampling_rate_warning` | Native optical sampling rate in Hz. Below 5 Hz the warning is true. Head-PPG can still supply timing if pulse modulation passes quality checks. |
| `n_good_channels`, `cardiac_sci_median` | Optode pairs passing both intensity CV (< 0.25) and cardiac SCI (>= `sci_min`), plus median cardiac SCI across measurable eligible pairs |
| `n_good_short_channels`, `n_good_long_channels` | Good short and long optode pair counts when `is_short` geometry is supplied |
| `head_ppg_used` | `true` when cardiac pulse-amplitude or RSA cues drove breath timing; `false` when direct optical fallback was used |
| `polarity_source` | `rsa` uses shorter beat intervals, `riav` uses smaller pulses when RSA is unavailable, and `optical_od` uses falling optical density for direct estimates. |
| `polarity_known`, `polarity_confidence` | `approximate` requires an RSA margin ≥ 0.20, or strong RIAV with a modulation margin ≥ 0.20. For direct optical estimates only, the absolute correlation with mean optical density must reach 0.50 and `f_resp_hz` must exceed 0.16 Hz. Otherwise the sign is `ambiguous`. With `orient_polarity=False`, the flag is `false` and the source is `none`. |
| `f_resp_hz` | Consensus breathing frequency in Hz selected from the 1/f-whitened optical spectrum |

`neuroresp fnirs denoise` writes four files into a separate `--out` directory on the native optical clock (trimmed by `edge_s` when specified in Python):

- **`hbo_clean.tsv.gz` and `hbr_clean.tsv.gz`:** Cleaned long-channel HbO and HbR concentration tables in `uM` (preserving channel means), with columns named `S{source}_D{detector}` across finite long-channel pairs.
- **`confounds.tsv`:** Fitted design matrix containing joint short-channel PCs (`short_pc1` to `short_pcK`), orthogonalised fast optical respiratory harmonics (`resp_sin1`, `resp_cos1`, `resp_sin2`, `resp_cos2`), and opt-in slow RV-RRF columns when `--include-slow-rv` is passed.
- **`summary.json`:** Records `neuroresp_version`, `units` (`"uM"`), `n_short_pcs`, `n_harmonics`, `edge_s`, `include_slow_rv`, `excluded_nonfinite_pairs`, and overall `hbo_variance_fraction_removed` and `hbr_variance_fraction_removed`.

### Peripheral PPG (`neuroresp ppg`)

Writes `respiration.csv`, `breaths.tsv` (`source: "ppg"`), `summary.json`, `metadata.json`, `*_desc-ppg_physio.tsv.gz`, `*_desc-ppg_physio.json`, and `qc.png` (unless `--no-plot` is passed) on a 4 Hz output clock (configurable in Python via `output_fs`). The BIDS physiology stream stores `respiratory`, `phase_rad`, `rv_amp`, `rvt`, and `observed` with `units: "a.u."` and `PolarityKnown` in the sidecar. Existing output files and input collisions are rejected.

| `summary.json` / `qc` field | Meaning |
| :--- | :--- |
| `fs_hz`, `pulse_quality_ok` | Native pulse sampling rate in Hz and confirmation that at least one span passed the cardiac and modulation gates |
| `coverage_frac` | Fraction of the output clock covered by usable pulse spans (gaps and >= 2 s flat holds are excluded) |
| `heart_rate_bpm`, `f_resp_hz` | Coverage-weighted mean heart rate (beats/min) and consensus breathing frequency (Hz) |
| `cues` | Modulation cues passing noise floors across spans (`amplitude`, `rsa`, or both) |
| `band_hz` | Configured respiratory search band in Hz (capped below `0.45 * heart_rate` inside each span) |
| `polarity_known`, `polarity_confidence`, `polarity_source` | `"approximate"` via RSA (`"rsa"`, dual-cue margin >= 0.20) or inverted pulse amplitude (`"riav"`, strong amplitude-only cue with margin >= 0.20); `"ambiguous"` below those thresholds, single-cue RSA, or inconsistent across spans; `"false"` (`"none"`) when `orient_polarity=False` |

### Capnography (`neuroresp capno`)

Writes `respiration.csv` (including an `etco2_interp_mmhg` or `etco2_interp_au` column), `breaths.tsv`, `etco2.csv` (`time_s` plus the interpolated end-tidal column), `summary.json`, `metadata.json`, `*_desc-capno_physio.tsv.gz`, `*_desc-capno_physio.json` (including `DelayCorrectionSeconds`), and `qc.png` (unless `--no-plot` is passed). The `qc.png` figure plots raw CO₂ with end-tidal peaks, the interpolated EtCO₂ envelope, piecewise cycle phase, and per-breath Phase III slope.

The `respiration` column stores inverted smoothed CO₂ so inhalation rises positively (`polarity_known: "true"`), keeping `respiration.csv` directly usable with `neuroresp denoise`. Across candidate holds (4 s or longer near zero), the linear `etco2_trace` envelope interpolates between measured expiratory peaks while `stillness_mask` marks the unmeasured interval; missing (`NaN`) spans split the recording and remain `NaN`.

| `breaths.tsv` fields | Meaning |
| :--- | :--- |
| `start_s`, `exp_start_s`, `phase3_start_s`, `etco2_time_s`, `end_s` | Inspiratory downstroke start, expiratory upstroke start, Phase III plateau start, end-tidal peak time, and cycle end (delay-corrected) |
| `duration_s`, `insp_duration_s`, `exp_duration_s`, `inst_rate_bpm` | Complete-cycle duration, gas-transition inspiratory and expiratory durations, and instantaneous rate (`insp_duration_s` and `inst_rate_bpm` are `n/a` when `contains_hold` is true) |
| `etco2`, `etco2_mmhg` | End-tidal CO₂ in output units and in mmHg (`n/a` for uncalibrated `a.u.` runs) |
| `phase3_slope`, `phase3_slope_mmhg_s` | Time-domain late-expiratory plateau slope in output units/s and mmHg/s (`n/a` when uncalibrated or plateau is too short) |
| `inspired_co2`, `elevated_inspired_co2` | 10th-percentile inspired baseline and boolean flag when calibrated baseline exceeds 15% of `etco2` |
| `contains_hold` | True when the cycle overlaps a >= 4 s near-zero interval in `stillness_mask` |

`summary.json` records `units_in`, `units`, `polarity_known`, `barometric_mmhg`, `delay_s`, `n_breaths`, `etco2_median_mmhg`, `rate_median_bpm`, `phase3_slope_median_mmhg_s`, `candidate_hold_count`, and `candidate_hold_s`.

### Batch outputs (`neuroresp batch`)

Each manifest row writes a run folder under `sub-XX/[ses-YY/]func/<run_id>/` with BIDS-style `_physio.tsv.gz` streams, summary tables, QC plots, and `run_status.json`. This is a custom cohort layout rather than a strict `bids-validator` derivative tree. The batch root also writes a `dataset_description.json` with `GeneratedBy` provenance when none exists.

| Cohort file | Contents |
| :--- | :--- |
| `manifest.tsv` | Selected BIDS entities, source paths, and relative output folders |
| `cohort_runs.tsv` | One row per planned run with execution status, QC flags, metrics, source `coverage_frac`, separate `fused_coverage_frac`, sensor shares, and errors |
| `participants_summary.tsv` | Per-participant run and QC counts, median rate and variability, mean coverage, and mean spectral SNR |
| `cohort_qc.json`, `cohort_qc.png` | Cohort totals, flag frequencies, Nyquist-aliasing share, and cohort QC figure |

---

## Example QC and alignment figures

Run-level extraction commands generate a four-panel `qc.png`, zooming Panel B to a 60-second window on recordings longer than 90 seconds. Paired belt/MRI and head-coil/ECG runs also save `overlay_qc.png`.

### Single-band TR 2.0 s extraction (`neuroresp extract`) and belt alignment

![MRI-derived respiration QC report with 60 s zoom](figures/qc/extract_qc.png)

![Single-band TR 2.0 s 2-pass MRI waveform lined up against a 50 Hz belt](figures/qc/overlay_2pass_vs_belt.png)

### Direct airway flow (`neuroresp airflow`)

![Direct airway flow QC report showing calibrated spirometry peaks, inspiratory/expiratory pauses, and ventilation summary](figures/qc/airflow_qc.png)

### Hardware belt clipping (`neuroresp belt`), MRI rescue overlay, and cycle fusion (`neuroresp fuse`)

![Hardware respiratory belt QC report zoomed on 12-bit rail clipping](figures/qc/belt_qc.png)

![3T fMRI PE motion lined up against a 400 Hz belt across rail clipping](figures/qc/overlay_mri_vs_belt_clipping.png)

![Hybrid belt and MRI cycle fusion QC report](figures/qc/fuse_qc.png)

### Framewise displacement decensoring (`neuroresp motion decensor`)

![Bandstop framewise displacement decensoring QC report](figures/qc/motion_qc.png)

### ECG-derived respiration (`neuroresp meg`)

![ECG-derived respiration QC report with 60 s zoom](figures/qc/meg_qc.png)

### Active-coil MEG cHPI respiration (`neuroresp meg --source chpi|both`)

![Active-coil MEG cHPI respiratory QC report on real human MEG data](figures/qc/chpi_qc.png)

![Real human MEG active-coil cHPI waveform lined up against ECG-derived respiration](figures/qc/overlay_chpi_vs_ecg.png)
