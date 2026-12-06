# Installation

`neuroresp` runs on Python 3.11 and newer on Linux and macOS. Install it from PyPI into a virtual environment:

```sh
python -m pip install neuroresp
```

For development work or running the test suite from a local clone, install the `dev`, `meg`, and `fnirs` extras together.

```sh
git clone https://github.com/brain-body-cognition/neuroresp.git
cd neuroresp
python -m pip install -e ".[dev,meg,fnirs]"
pytest
```

## Optional dependencies

The default fMRI registration solver (`python2d`) uses only NumPy and SciPy. Three optional integrations extend input support and backend comparison.

- **Raw MEG and EEG readers:** run `python -m pip install "neuroresp[meg]"` to install `mne>=1.6` so `neuroresp meg` can open `.fif`, CTF `.ds`, 4D/BTi, BrainVision, and EDF files directly. Saved 1D ECG arrays stored in `.npz` files work without `mne`.
- **SNIRF fNIRS files:** run `python -m pip install "neuroresp[fnirs]"` to install `h5py>=3.10` so `neuroresp fnirs` and `load_snirf()` can read `.snirf` recordings directly. In-memory optical intensity arrays passed to `respiration_from_fnirs()` and `denoise_fnirs()` work without `h5py`.
- **AFNI registration (`3dvolreg`):** when AFNI's `3dvolreg` binary is on `PATH`, passing `--backend afni` to `neuroresp extract` performs 3D rigid registration on sparse slice stacks or full volumes.

Run `neuroresp --help` to confirm that the CLI entry point is active.

## Input requirements for fMRI extraction

Sub-TR extraction depends on the native slice grid and acquisition timing recorded at the scanner. Before running `neuroresp extract`, check that your input files meet three conditions.

First, supply the raw, unrealigned 4D BOLD NIfTI from the BIDS `func/` directory (`sub-*_bold.nii.gz`, or `sub-*_echo-1_bold.nii.gz` in a multi-echo dataset). Preprocessed images such as `fMRIPrep`'s `desc-preproc_bold.nii.gz` have already been spatially realigned, interpolated in slice time, or resampled to a template. Because spatial interpolation mixes adjacent slices, those steps erase the phase-encoding shifts between slice groups that carry the respiratory signal. `neuroresp` checks input filenames and warns when tokens suggest a preprocessed derivative.

Second, ensure that a BIDS JSON sidecar supplies `RepetitionTime` and `PhaseEncodingDirection` (`i`, `i-`, `j`, `j-`, `k`, or `k-`). `neuroresp` looks for an adjacent sidecar first and walks up to the BIDS root (`dataset_description.json`) when parameters are inherited from a root JSON. Sub-TR modes also require `SliceTiming` with one offset in `[0, TR)` seconds per slice. If `SliceTiming` is absent, `--mode auto` falls back to full-volume registration at the midpoint of each TR and records that choice in `metadata.json` (see [Outputs and Quality Control](outputs.md#quality-metrics)).

Third, the native NIfTI header must define an orthogonal voxel grid in millimetres, which standard `dcm2niix` conversions satisfy.

## Input requirements for MEG and EEG

`neuroresp meg` accepts either a raw recording readable by `MNE-Python` with a named ECG channel or a `.npz` archive containing a finite 1D `ecg` array and its sampling rate `fs_ecg` in Hz. Sampling rates above 80 Hz (typically 250 Hz to 2 kHz) are required so the `0.5–40 Hz` filter resolves QRS morphology accurately. Once installed, continue to [Usage](usage.md) for command examples.

## Input requirements for fNIRS

`neuroresp fnirs` expects a raw continuous-wave `.snirf` recording containing one `nirs` group, one continuous data block (`dataType = 1`), a regular increasing time axis, positive source-detector distances from 2D or 3D probe coordinates, and the same distinct wavelengths at every optode pair.

Head-PPG breath extraction requires a native sampling rate of at least 5 Hz (ideally 8 to 12+ Hz) so the ~1.2 Hz cardiac pulse is resolved cleanly across optode pairs passing cardiac Scalp Coupling Index (`SCI >= 0.70`) and intensity CV (`< 0.25`) screening. Runs sampled below 5 Hz raise `low_sampling_rate_warning`, and recordings without a measurable cardiac pulse (including already-processed haemoglobin series that lack raw pulsatile optical intensity) fall back to weaker direct optical cues rather than head-PPG.
