# Native EPI phase

The experimental `neuroresp phase` command measures relative field-equivalent changes from complex gradient-echo EPI. It returns one value per distinct acquisition time, with the unfiltered slice measurements retained for inspection. The filtered trace is a candidate breathing waveform. Validate it against simultaneous physiology before interpreting cycles or amplitudes.

## Run the extractor

Use native, unresampled 4D data. Give only echoes of one acquisition. One file requests a single-echo measurement. Multiple files request a fit across the supplied echo times. The optional magnitude images define common spatial support. A 3D mask can further restrict it.

```bash
neuroresp phase sub-01_task-rest_part-phase_bold.nii.gz \
  --magnitude sub-01_task-rest_part-mag_bold.nii.gz --out phase-se

neuroresp phase sub-01_task-rest_echo-*_part-phase_bold.nii.gz \
  --magnitude sub-01_task-rest_echo-*_part-mag_bold.nii.gz --out phase-me
```

```python
from pathlib import Path
from neuroresp.phase import extract_phase

images = sorted(Path("func").glob("sub-01_task-rest_echo-*_part-phase_bold.nii.gz"))
result = extract_phase(images, mask="brain_mask.nii.gz")
result.write("phase-run")
```

BIDS JSON inheritance uses NeuroResp's resolver. Explicit `--sidecars` replace the JSON inputs, one per image in the same order. Supply `RepetitionTime`, `EchoTime` and `SliceTiming` in seconds. Give `SliceEncodingDirection` unless the native header or default k axis is appropriate. A negative direction reverses the timing vector into voxel-index order. Equal offsets identify simultaneous slices. Preserve each offset even for interleaved single-band runs. No volume-midpoint fallback is used.

Echoes must agree on timing. For documented rounding discrepancies only, `--timing-tolerance-ms 2.5` permits a difference of up to 2.5 ms from the earliest echo's clock, without changing group membership or acquisition order. The earliest echo's clock is retained. The output records the largest difference. Check the scanner timing and any time discarded before the first stored volume separately.

### Native complex input with an external clock

For a complex NIfTI the extractor uses the argument and modulus of the image. Validate the acquisition order independently. For example, the Sleep1 reproduction uses 50 slices acquired at 60 ms intervals, zero-based odd k first, and a 36 ms phase window starting 3.5 ms after slice onset. The replacement JSON below encodes this specific assumption.

```python
import json
from pathlib import Path
import numpy as np

order = np.r_[1:50:2, 0:50:2]
clock = dict(RepetitionTime=3.0, EchoTime=0.036, SliceEncodingDirection="k",
             SliceTiming=(np.argsort(order) * 0.060).tolist())
Path("clock.json").write_text(json.dumps(clock))
```

```bash
neuroresp phase complex_bold.nii.gz --sidecars clock.json --time-offset-s 0.0215 --out sleep-phase
```

### Phase scale

NiBabel first applies the stored NIfTI slope and intercept. The following conversions act on those **scaled** values. They never estimate conversion factors from observed extrema.

| Mode | Conversion |
| --- | --- |
| auto | Complex argument, floating-point data labelled rad, or Siemens uint16 with slope 2 and intercept −4096 |
| rad | Verified wrapped radians between −2π and 2π |
| counts4096 | Signed counts in [−4096, 4096] multiplied by π/4096 |
| unsigned12 | Counts in [0, 4095] mapped by (2 × value − 4096) × π/4096 |

For the recognised Siemens signature, auto uses counts4096 even when JSON says rad. Other integer encodings need an explicit choice after header and reconstruction verification. Range checks alone cannot establish correct units or polarity.

## Method and outputs

For each echo, subtract voxel phases at the first volume on the circle. Fit an intercept and two linear in-plane terms after wrapping relative to the circular slice centre. The origin is the retained voxel centroid. These are the identifiable restrictions of degree-zero and degree-one spatial harmonics to a single plane. A through-plane gradient is inseparable from the intercept within one slice.

Use fixed support across echoes. Complex modulus and each supplied magnitude reference must exceed 35% of their own 95th percentile, using the first 12 volumes or all available if shorter. For real phase without magnitude, remove all-zero reference voxels and, with at least six reference frames, require temporal resultant ≥0.6 after removing common phase. Each plane requires at least nine voxels and full rank. A slice time with a spatial resultant below 0.5 in any echo is omitted. The common phase unwraps over reliable successive observations of each native slice, assuming changes under π even across gaps. Low coherence, steep spatial gradients, motion or a poor first frame can invalidate the fit.

Median-centre each coefficient within slice and echo. Single-echo changes in radians divided by 2πTE give field-equivalent Hz. For multiple echoes, fit the slope with a free intercept by ordinary least squares and divide by 2π. The single-echo timestamp is listed slice time plus TE/2. With multiple echoes, use the first moment of the slope's field integration kernel, Σ wᵢ TEᵢ²/2 for the fitted slope weights wᵢ. `--time-offset-s` replaces that delay.

* `phase.tsv` gives seconds since the first stored volume start, relative field in Hz and a 0.10–0.50 Hz respiratory-band trace in **field Hz**, not breathing frequency. Simultaneous slices are averaged by retained voxel count. Missing shots remain NaN. Filtering interpolates to the nominal group rate, applies a third-order Butterworth filter forwards and backwards, and samples back on the original clock. Gaps above one second split the data into separately filtered stretches. Each needs at least 30 seconds, 30 observations and more than one observation per second on average. Shorter or undersampled stretches remain missing. Inspect filter edges, gaps and repeating slice offsets before using this signal.
* `phase_slices.npz` gives volume × native slice arrays. The last dimension of `coefficients_hz` contains the constant in Hz and two slopes in Hz/mm along ascending remaining voxel axes. `phase_rad` and `coherence` have a final echo dimension. `intercept_rad` is undefined for one echo. `voxels` contains the fixed slice support counts. These are relative measurements with arbitrary static baselines.
* `phase.json` records paths, scaling, clock, echo times, missing-shot count and band availability. Use a fresh output directory and keep participant-level derivatives private.

Sub-TR assembly relies on a shared process across different locations. A signal phase-locked to the TR can disappear during slice centring. Motion, changing receive phase, blood flow and local susceptibility can confound field estimates. Reversing the complex convention reverses the measured sign. This output alone cannot establish inspiratory direction, physical motion, venous oxygen saturation or tidal volume.
