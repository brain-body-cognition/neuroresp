# Carbon-wire loop breathing recovery in simultaneous EEG–fMRI (OpenNeuro ds007216)

Can carbon-wire loops (`CWL`) mounted on an EEG cap recover breathing during simultaneous fMRI without a belt or usable chest ECG? In [OpenNeuro ds007216](https://openneuro.org/datasets/ds007216), 24 adults completed simultaneous 3T multiband fMRI (`TR = 2.0 s`, `MB = 3`, 13.5 Hz shot rate via `neuroresp extract`) and gradient-/CWL-cleaned 250 Hz EEG with four carbon-wire loops plus in-bore ECG across 59 matched runs (46 sessions across two Siemens Prisma software builds, E11 and XA30; 46 sustained-attention `GradCPT` runs and 13 resting `ExperienceSampling` runs).

![Carbon-wire loop integration, Faraday quadrature, and cross-sensor PLV across 59 ds007216 runs](../../docs/figures/readme_cwl_ds007216.png)

In `sub-014_ses-001_task-GradCPT_run-001`, raw `CWL2` induced voltage sits near 90° quadrature with the fMRI displacement trace (*r* = −0.07 in the plotted 60 s window; 91.2° across the full run). Integrating the bandpassed loop signal brings it straight into phase with fMRI displacement (full-run *r* = 0.93, best 60 s window *r* = 0.96, PLV = 0.96).

## Main results across 59 matched runs

No respiratory belt was recorded in `ds007216`, so `neuroresp` MB3 shot-level fMRI displacement (`13.5 Hz`) serves as the mechanical reference. Two-thirds of fMRI respiratory power (median 66.0%) sat above the 0.25 Hz (15 breaths/min) volume Nyquist limit, making sub-TR slice-stack extraction necessary to validate the loops.

| Comparison (n = 59 runs) | Median PLV (IQR) | Median \|*r*₀\| | Median \|phase offset\| | Median \|Δ rate\| (bpm) | *p* < 0.05 (shift null) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `CWL3_int` vs. fMRI displacement | 0.837 (0.757–0.893) | 0.649 | 26.5° | 0.00 | 59 / 59 |
| `CWL2_int` vs. fMRI displacement | 0.801 (0.676–0.853) | 0.612 | 16.4° | 0.00 | 59 / 59 |
| `CWL3_raw` vs. fMRI velocity | 0.885 (0.855–0.930) | 0.713 | 26.6° | 0.00 | 59 / 59 |
| `CWL2_raw` vs. fMRI velocity | 0.857 (0.754–0.903) | 0.695 | 15.2° | 0.00 | 59 / 59 |
| `CWL2_raw` vs. fMRI displacement (quadrature check) | 0.839 (0.732–0.878) | 0.168 | 101.4° | 0.00 | 59 / 59 |
| `ECG_RSA` vs. fMRI displacement | 0.159 (0.077–0.325) | 0.103 | 25.4° | 9.38 | 38 / 59 |
| `ECG_EDR` vs. fMRI displacement | 0.145 (0.087–0.232) | 0.099 | 133.3° | 4.69 | 34 / 59 |

Every single run cleared the circular-shift null (*p* < 0.05) for both `CWL2` and `CWL3`, and median rate difference against 13.5 Hz MB3 fMRI was 0.00 breaths/min. Comparing raw loop voltage directly to fMRI displacement leaves high phase locking (PLV 0.839) but collapses zero-lag correlation (|r₀| = 0.168) around a median 101.4° quadrature offset. Faraday integration collapses that offset to 16.4° (`CWL2`) and 26.5° (`CWL3`).

## Loop polarity and in-bore ECG

Individual carbon-wire loops can reverse sign depending on cap geometry and loop winding (for example, `CWL2` and `CWL3` frequently have opposite signs within the same run). Across all 13 sessions with two matched runs, loop polarity stayed 100% consistent within session for both `CWL2` and `CWL3`. Standalone `neuroresp meg --source cwl` therefore fuses correlated loops after sign alignment and marks output polarity as `uncalibrated` unless calibrated against a simultaneous reference (`--ref-resp` or ECG).

Concurrent in-bore ECG passed cardiac QC in only 22 of 59 runs. Gradient and ballistocardiogram contamination degraded ECG-derived breathing substantially on E11 runs (`ECG_RSA` median PLV = 0.156 vs. 0.459 on the 6 XA30 runs; `ECG_EDR` 0.132 vs. 0.230), whereas integrated `CWL` stayed strong across both scanner builds (`CWL2_int` median PLV = 0.797 on E11 and 0.810 on XA30; `CWL3_int` 0.836 and 0.888).

## Reproduce the figure

```sh
python benchmarks/eegfmri_cwl_ds007216/make_figure.py
```
