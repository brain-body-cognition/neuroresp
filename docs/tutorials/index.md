# Tutorials

Six short walkthroughs cover each workflow in `neuroresp`, rendered with executed code and inline figures directly on GitHub alongside runnable Quarto (`.qmd`) sources. Every tutorial pairs simulated ground truth from `simulate_respiration()` with open-access human recordings downloaded without logins or data use agreements.

| Tutorial | Workflows covered | Open-access data used | Typical runtime |
| :--- | :--- | :--- | :--- |
| **[1. Belts, dual-band RIP, and direct airflow](breathing-signals-walkthrough.md)** ([.qmd](breathing-signals-walkthrough.qmd)) | `simulate`, `belt`, `belt --states`, `airflow` | PhysioNet CPAP spirometry and dual-band RIP (`Subject_11`, normal and deep; Guy et al., 2023) | ~12 s |
| **[2. Recovering breathing from fMRI and repairing clipped belts](fmri-extraction-and-fusion.md)** ([.qmd](fmri-extraction-and-fusion.qmd)) | `simulate`, `extract`, `belt`, `fuse` | OpenNeuro `ds003974` (`sub-01`, TR 2.0 s single-band EPI, 56 MB, + 50 Hz clipped belt) | ~35 s |
| **[3. Denoising fMRI and decensoring head motion](fmri-denoising-and-motion.md)** ([.qmd](fmri-denoising-and-motion.qmd)) | `extract` (multiband Echo 1), `denoise`, `tedana` orthogonalisation, `motion decensor` | OpenNeuro `ds004662` (`sub-01`, TR 2.0 s MB 4 Echo 1, 175 MB, + 20 Hz nasal CO2) | ~3 min first run (cached after) |
| **[4. Recovering breathing from ECG and MEG head coils](meg-ecg-and-head-coils.md)** ([.qmd](meg-ecg-and-head-coils.qmd)) | `simulate`, `meg` (ECG morphology, RSA polarity, modulation QC, `cHPI` / `HLC`) | Schumann & Bär (2022) older-adult 1 kHz ECG + physical chest belt (`04_1`, `12_1`, Figshare) | ~15 s |
| **[5. Simulating lung mechanics and coupled breathing sensors](lung-mechanics-and-sensors.md)** ([.qmd](lung-mechanics-and-sensors.qmd)) | `simulate --model mechanics`, `solve_lung_mechanics`, `simulate_sensors_from_flow` | PhysioNet CPAP calibrated spirometry (`Subject_11`, 0 cmH2O normal; Guy et al., 2023) | ~12 s |
| **[6. Cross-sensor replay, waveform rescue, and two-pool CO₂](cross-sensor-replay-and-fusion.md)** ([.qmd](cross-sensor-replay-and-fusion.qmd)) | `replay_sensor_array`, `fuse_waveforms`, `simulate_two_pool_co2` | PhysioNet CPAP (`Subject_11`) and Schumann & Bär (2022) ECG + chest belt (`04_1`, Figshare) | ~15 s |

## Running the tutorials locally

Install `neuroresp` alongside `jupyter` (and [Quarto](https://quarto.org/) if you want to render HTML pages), then render any `.qmd` file from a clone of the repository:

```sh
python -m pip install neuroresp jupyter
quarto render docs/tutorials/breathing-signals-walkthrough.qmd
```

Each tutorial downloads its open-access sample recording into `/tmp/` on first run and reuses the cached copy on subsequent runs.
