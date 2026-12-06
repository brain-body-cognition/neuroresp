# Optical breathing extraction and short-channel denoising in fNIRS
Shane Lindsay

Continuous-wave fNIRS caps sampled at 5 Hz or faster record two distinct
breathing signatures: direct respiratory haemoglobin oscillations (which
often sit underneath much stronger ~0.10 Hz Mayer blood-pressure waves)
and cardiac pulse modulation riding on the ~1.2 Hz arterial heartbeat.
Meanwhile, because shallow scalp vessels and deeper cortical vessels can
oscillate out of phase at breathing frequencies, standard zero-lag
short-separation regression (SSR) can leave fast breathing in HbO or
actively inject fast breathing into long-channel HbR.

This walkthrough demonstrates the full `neuroresp fnirs` workflow on a
two-layer scalp-plus-cortex optical recording generated with our sister
package [`phrenic`](https://github.com/brain-body-cognition/phrenic):

1.  Simulate a 12.5 Hz two-layer fNIRS recording with a strong 0.10 Hz
    Mayer wave, an 85° short-to-long HbR respiratory phase lag, and a
    known block-design motor haemodynamic response (HRF).
2.  Recover signed breath timing with `respiration_from_fnirs()` and
    compare head-PPG tracking against naive broadband HbO.
3.  Compare zero-lag SSR against SSR plus orthogonalised optical
    harmonics via `denoise_fnirs()`, verifying that HbR amplification
    disappears while motor activation stays intact.
4.  Package the simulated cap as a standard `.snirf` file and run the
    `neuroresp fnirs extract` and `neuroresp fnirs denoise` CLI commands
    end to end.

Install both packages with SNIRF support in Python 3.11 or newer using
`python -m pip install "neuroresp[fnirs]" phrenic`.

``` python
import json
import tempfile
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal
from scipy.stats import gamma

from neuroresp import denoise_fnirs, load_snirf, respiration_from_fnirs
from neuroresp.cli import main as neuroresp_cli
from phrenic import Hardware, Physiology, Protocol, simulate

plt.rcParams.update({
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 140,
})
TEAL = "#086d70"
ORANGE = "#b45125"
SLATE = "#334155"
BLUE = "#0284c7"
```

## 1. Simulating a two-layer fNIRS cap with Mayer waves and short-to-long HbR lag

We simulate three minutes of spontaneous breathing around 15 breaths/min
at 12.5 Hz using `phrenic`’s two-layer optical model (8 mm short scalp
separation, 35 mm long scalp-plus-cortex separation, 760 and 850 nm
wavelengths). Setting `mayer_amp_bpm=3.5` and `fnirs_mayer_scale=2.5`
introduces a realistic ~0.10 Hz Mayer wave that overpowers direct
respiratory HbO, while `fnirs_short_long_hbr_lag_deg=85.0` reproduces
the near-quadrature short-to-long HbR phase offset measured empirically
in MULPA.

We then assemble a six-pair cap (two short pairs at 8 mm and four long
pairs at 35 mm) with small independent sensor noise, and construct a
known block-design motor HRF (+0.25 uM HbO, -0.10 uM HbR across four
15-second task blocks) to add to the long channels.

``` python
fs = 12.5
sim = simulate(
    physiology=Physiology(rate_bpm=15.0, rate_sd_bpm=0.7, mayer_amp_bpm=3.5),
    protocol=Protocol(duration_s=180.0),
    hardware=Hardware(
        sensors=("fnirs",),
        fnirs_fs_hz=fs,
        fnirs_short_long_hbr_lag_deg=85.0,
        fnirs_mayer_scale=2.5,
        noise_level=0.3,
    ),
    seed=7,
)
t = sim["fnirs_time_s"]
truth_bpm = float(np.median(60.0 / sim["truth"]["duration_s"]))
true_volume = np.interp(t, sim["state"].latent_time_s, sim["state"].volume)

# Assemble a 6-pair cap: 2 short pairs (8 mm) + 4 long pairs (35 mm)
rng = np.random.default_rng(7)
cols, wavelengths_nm, distances_mm, is_short = [], [], [], []
for _ in range(2):
    cols.append(sim["fnirs_short_raw_760"] * np.exp(rng.normal(0, 0.0003, len(t))))
    cols.append(sim["fnirs_short_raw_850"] * np.exp(rng.normal(0, 0.0003, len(t))))
    wavelengths_nm.extend([760.0, 850.0])
    distances_mm.extend([8.0, 8.0])
    is_short.extend([True, True])
for _ in range(4):
    cols.append(sim["fnirs_long_raw_760"] * np.exp(rng.normal(0, 0.0003, len(t))))
    cols.append(sim["fnirs_long_raw_850"] * np.exp(rng.normal(0, 0.0003, len(t))))
    wavelengths_nm.extend([760.0, 850.0])
    distances_mm.extend([35.0, 35.0])
    is_short.extend([False, False])
raw_intensity = np.column_stack(cols)

# Synthetic block-design motor HRF (four 15 s movement blocks)
u = np.arange(0.0, 32.0, 1.0 / fs)
hrf = gamma.pdf(u, 6.0) - gamma.pdf(u, 16.0) / 6.0
hrf /= hrf.max()
task_blocks = (
    ((t >= 20) & (t < 35))
    | ((t >= 65) & (t < 80))
    | ((t >= 110) & (t < 125))
    | ((t >= 150) & (t < 165))
)
motor_hrf = np.convolve(task_blocks.astype(float), hrf)[: len(t)]
motor_hrf /= motor_hrf.max()

true_beta_hbo = 0.25
true_beta_hbr = -0.10
print(f"Simulated 6-pair cap: {len(t)} samples at {fs} Hz, true median rate = {truth_bpm:.2f} bpm")
```

    Simulated 6-pair cap: 2250 samples at 12.5 Hz, true median rate = 14.67 bpm

## 2. Recovering signed breath timing under strong Mayer waves

`respiration_from_fnirs()` screens each optode pair for intensity CV
(`CV < 0.25`) and cardiac Scalp Coupling Index (`SCI >= 0.70`), extracts
cardiac pulse amplitude and beat-interval RSA from the upsampled ~1.2 Hz
pulse, combines them with direct optical cues in a 1/f-whitened spectrum
to select breathing rate, and orientates polarity approximately against
optical `-RR`.

Let us compare that two-stage head-PPG extractor against a naive
broadband HbO spectrum (0.06 to 0.50 Hz):

``` python
resp, breaths, summary = respiration_from_fnirs(
    raw_intensity,
    fs,
    wavelengths_nm=wavelengths_nm,
    distances_mm=distances_mm,
    is_short=is_short,
)

# Naive broadband HbO spectrum (0.06-0.50 Hz)
hbo_long = sim["fnirs_long_hbo_um"]
sos_broad = signal.butter(3, [0.06, 0.50], btype="bandpass", fs=fs, output="sos")
hbo_broad = signal.sosfiltfilt(sos_broad, hbo_long - hbo_long.mean())
f_hbo, p_hbo = signal.welch(hbo_broad, fs, nperseg=min(len(t), int(64 * fs)), nfft=4096)
band_mask = (f_hbo >= 0.08) & (f_hbo <= 0.50)
naive_hbo_bpm = float(f_hbo[band_mask][np.argmax(p_hbo[band_mask])] * 60.0)

f_rec, p_rec = signal.welch(
    resp.respiration_z,
    resp.sampling_rate_hz,
    nperseg=min(len(resp.time_s), int(64 * resp.sampling_rate_hz)),
    nfft=4096,
)

# Compare recovered signed waveform against bandpassed ground-truth lung volume
vol_on_resp = np.interp(resp.time_s, t, true_volume)
sos_resp = signal.butter(3, [0.10, 0.50], btype="bandpass", fs=resp.sampling_rate_hz, output="sos")
vol_bp = signal.sosfiltfilt(sos_resp, vol_on_resp - vol_on_resp.mean())
vol_bp_z = (vol_bp - vol_bp.mean()) / vol_bp.std()
signed_r = float(np.corrcoef(resp.respiration_z, vol_bp_z)[0, 1])

print(pd.DataFrame([{
    "true_bpm": round(truth_bpm, 2),
    "head_ppg_bpm": round(summary["f_resp_hz"] * 60.0, 2),
    "cycle_median_bpm": round(summary["cycle_rate_median_bpm"], 2),
    "naive_hbo_bpm": round(naive_hbo_bpm, 2),
    "signed_r": round(signed_r, 3),
    "head_ppg_used": summary["head_ppg_used"],
    "polarity_known": summary["polarity_known"],
    "polarity_conf": round(summary["polarity_confidence"], 3),
    "sci_median": round(summary["cardiac_sci_median"], 3),
}]).to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.6))

# Left: normalised spectra showing Mayer-wave capture vs head-PPG tracking
ax = axes[0]
m_h = f_hbo <= 0.55
m_r = f_rec <= 0.55
ax.plot(f_hbo[m_h] * 60, p_hbo[m_h] / p_hbo[m_h].max(), color=ORANGE, lw=1.6, label=f"Naive broadband HbO ({naive_hbo_bpm:.1f} bpm)")
ax.plot(f_rec[m_r] * 60, p_rec[m_r] / p_rec[m_r].max(), color=TEAL, lw=1.8, label=f"neuroresp head-PPG ({summary['f_resp_hz'] * 60:.1f} bpm)")
ax.axvline(truth_bpm, color=SLATE, ls="--", lw=1.1, label=f"True rate ({truth_bpm:.1f} bpm)")
ax.axvspan(4.8, 7.2, color=ORANGE, alpha=0.10, label="Mayer band (~0.10 Hz)")
ax.set(xlim=(2, 30), xlabel="Frequency (breaths/min)", ylabel="Normalised power", title="Mayer-wave resistance in spectrum")
ax.legend(frameon=False, fontsize=7.8, loc="upper right")

# Right: 50 s signed waveform overlay against true lung volume
ax = axes[1]
win = (resp.time_s >= 40.0) & (resp.time_s <= 90.0)
ax.plot(resp.time_s[win], vol_bp_z[win], color=SLATE, lw=1.4, ls="--", label="True lung volume (z)")
ax.plot(resp.time_s[win], resp.respiration_z[win], color=TEAL, lw=1.6, label=f"Recovered optical (r = {signed_r:.2f})")
troughs = resp.troughs_idx[(resp.time_s[resp.troughs_idx] >= 40.0) & (resp.time_s[resp.troughs_idx] <= 90.0)]
ax.scatter(resp.time_s[troughs], resp.respiration_z[troughs], color=ORANGE, s=22, zorder=4, label="Inspiratory onsets")
ax.set(xlim=(40, 90), ylim=(-2.2, 2.75), xlabel="Time (s)", ylabel="Amplitude (z)", title="Signed optical trace vs true breathing")
ax.legend(frameon=False, fontsize=7.8, ncol=2, loc="upper center")

fig.tight_layout()
plt.show()
```

     true_bpm  head_ppg_bpm  cycle_median_bpm  naive_hbo_bpm  signed_r  head_ppg_used polarity_known  polarity_conf  sci_median
        14.67         14.65              15.0           6.04     0.906           True    approximate          0.949       0.992

![](fnirs-optical-respiration_files/figure-commonmark/cell-4-output-2.png)

Naive broadband HbO locks straight onto the 0.10 Hz Mayer blood-pressure
oscillation (~6 bpm), whereas `respiration_from_fnirs()` recovers the
true ~14.7 bpm breathing rhythm and signed cycle timing via the ~1.2 Hz
cardiac carrier.

## 3. Zero-lag SSR versus orthogonalised optical harmonics (`denoise_fnirs`)

Now we add our synthetic motor HRF (+0.25 uM HbO, -0.10 uM HbR) to the
long channel and compare two cleanup stages:

- **Zero-lag SSR only:**
  `denoise_fnirs(..., n_short_pcs=6, n_harmonics=0)`, regressing only
  the joint short-channel principal components.
- **SSR + orthogonalised optical harmonics:**
  `denoise_fnirs(..., n_short_pcs=6, n_harmonics=2)`, adding two optical
  respiratory phase harmonics (four sine and cosine columns) projected
  orthogonal to the short-channel basis.

Because short and long HbR are 85° out of phase at the breathing
frequency, zero-lag SSR fitted to the dominant slow Mayer and vascular
drift subtracts a phase-shifted wave from long HbR and amplifies fast
respiratory HbR noise above 100% of raw power.

``` python
hbo_task = (sim["fnirs_long_hbo_um"] + true_beta_hbo * motor_hrf)[:, None]
hbr_task = (sim["fnirs_long_hbr_um"] + true_beta_hbr * motor_hrf)[:, None]
short_hbo = sim["fnirs_short_hbo_um"][:, None]
short_hbr = sim["fnirs_short_hbr_um"][:, None]

ssr_only = denoise_fnirs(
    hbo_task, hbr_task, resp, fs,
    short_hbo=short_hbo, short_hbr=short_hbr,
    n_short_pcs=6, n_harmonics=0,
)
ssr_opt = denoise_fnirs(
    hbo_task, hbr_task, resp, fs,
    short_hbo=short_hbo, short_hbr=short_hbr,
    n_short_pcs=6, n_harmonics=2,
)

def fast_resp_var(arr):
    sos = signal.butter(3, [0.18, 0.35], btype="bandpass", fs=fs, output="sos")
    filt = signal.sosfiltfilt(sos, arr[:, 0] - arr[:, 0].mean())
    return float(np.var(filt))

def motor_beta(arr):
    X = np.column_stack([motor_hrf, np.ones(len(motor_hrf))])
    return float(np.linalg.lstsq(X, arr[:, 0], rcond=None)[0][0])

raw_hbo_v, raw_hbr_v = fast_resp_var(hbo_task), fast_resp_var(hbr_task)
metrics = pd.DataFrame([
    {
        "Stage": "Raw long channel",
        "HbO fast (% raw)": 100.0,
        "HbR fast (% raw)": 100.0,
        "Motor HbO beta (uM)": round(motor_beta(hbo_task), 3),
        "Motor HbR beta (uM)": round(motor_beta(hbr_task), 3),
    },
    {
        "Stage": "Zero-lag SSR only",
        "HbO fast (% raw)": round(100 * fast_resp_var(ssr_only["hbo_clean"]) / raw_hbo_v, 1),
        "HbR fast (% raw)": round(100 * fast_resp_var(ssr_only["hbr_clean"]) / raw_hbr_v, 1),
        "Motor HbO beta (uM)": round(motor_beta(ssr_only["hbo_clean"]), 3),
        "Motor HbR beta (uM)": round(motor_beta(ssr_only["hbr_clean"]), 3),
    },
    {
        "Stage": "SSR + optical harmonics",
        "HbO fast (% raw)": round(100 * fast_resp_var(ssr_opt["hbo_clean"]) / raw_hbo_v, 1),
        "HbR fast (% raw)": round(100 * fast_resp_var(ssr_opt["hbr_clean"]) / raw_hbr_v, 1),
        "Motor HbO beta (uM)": round(motor_beta(ssr_opt["hbo_clean"]), 3),
        "Motor HbR beta (uM)": round(motor_beta(ssr_opt["hbr_clean"]), 3),
    },
])
print(metrics.to_string(index=False))

# Verify strict orthogonality between short-channel PCs and optical respiratory harmonics
Z = ssr_opt["confounds"]
short_cols = [c for c in Z.columns if c.startswith("short_pc")]
resp_cols = [c for c in Z.columns if c.startswith("resp_")]
max_dot = float(np.max(np.abs(Z[short_cols].to_numpy().T @ Z[resp_cols].to_numpy())))
print(f"Max |short_pc^T resp_harmonic| = {max_dot:.2e}")

fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.6))

# Left: residual fast respiratory variance (% of raw)
ax = axes[0]
x_pos = np.arange(3)
width = 0.34
b1 = ax.bar(x_pos - width / 2, metrics["HbO fast (% raw)"], width, color=TEAL, label="HbO")
b2 = ax.bar(x_pos + width / 2, metrics["HbR fast (% raw)"], width, color=ORANGE, label="HbR")
ax.axhline(100, color=SLATE, ls="--", lw=1.0)
for bars in (b1, b2):
    for bar in bars:
        h = bar.get_height()
        label = f"{h:.1f}%" if h < 10 else f"{h:.0f}%"
        ax.text(bar.get_x() + bar.get_width() / 2, h + 3, label, ha="center", va="bottom", fontsize=8)
ax.set_xticks(x_pos)
ax.set_xticklabels(["Raw", "Zero-lag SSR", "SSR + optical"])
ax.set(ylim=(0, 160), ylabel="Fast resp. variance (% of raw)", title="Zero-lag SSR injects HbR; optical harmonics fix it")
ax.legend(frameon=False, fontsize=8.5, loc="upper right")

# Right: cleaned long-channel HbO and HbR tracking the synthetic motor HRF
ax = axes[1]
ax.plot(t, ssr_opt["hbo_clean"][:, 0] - ssr_opt["hbo_clean"][:, 0].mean(), color=TEAL, lw=1.2, alpha=0.9, label="Cleaned HbO")
ax.plot(t, true_beta_hbo * (motor_hrf - motor_hrf.mean()), color=SLATE, lw=1.3, ls="--", label="True motor HbO")
ax.plot(t, ssr_opt["hbr_clean"][:, 0] - ssr_opt["hbr_clean"][:, 0].mean(), color=ORANGE, lw=1.2, alpha=0.9, label="Cleaned HbR")
ax.plot(t, true_beta_hbr * (motor_hrf - motor_hrf.mean()), color=BLUE, lw=1.3, ls=":", label="True motor HbR")
ax.set(xlim=(0, 180), ylim=(-0.21, 0.285), xlabel="Time (s)", ylabel="Concentration change (uM)", title="Motor HRF preserved after SSR + optical cleanup")
ax.legend(frameon=False, fontsize=7.8, ncol=2, loc="upper center")

fig.tight_layout()
plt.show()
```

                      Stage  HbO fast (% raw)  HbR fast (% raw)  Motor HbO beta (uM)  Motor HbR beta (uM)
           Raw long channel             100.0             100.0                0.258               -0.095
          Zero-lag SSR only               0.7             135.5                0.269               -0.096
    SSR + optical harmonics               0.1               1.2                0.268               -0.096
    Max |short_pc^T resp_harmonic| = 1.55e-14

![](fnirs-optical-respiration_files/figure-commonmark/cell-5-output-2.png)

Zero-lag SSR inflates fast respiratory HbR variance to roughly 136% of
raw in this 85°-lag montage, while adding orthogonalised optical
harmonics cuts residual fast variance to ~1% for both HbO and HbR
without disturbing either motor beta.

## 4. Running the `neuroresp fnirs` CLI on a SNIRF file

In practice, continuous-wave fNIRS recordings are stored in SNIRF
(`.snirf`) files. Here we write our six-pair cap (with the motor HRF
included in the long channels) into a temporary SNIRF 1.1 file and run
both `neuroresp fnirs extract` and `neuroresp fnirs denoise`.

At the terminal, the exact commands are:

``` sh
neuroresp fnirs extract sub-01_task-motor_nirs.snirf --out extract_out
neuroresp fnirs denoise sub-01_task-motor_nirs.snirf --resp extract_out --out denoise_out
```

Let us run them directly from Python via `neuroresp.cli.main` and
inspect the generated files and summaries:

``` python
# Add the synthetic motor HRF into the 4 long pairs' optical densities using Prahl extinction (760, 850 nm)
ext_matrix = np.array([[586.0, 1548.52], [1058.0, 691.32]]) * (np.log(10) / 1000.0)
task_od = (np.column_stack([true_beta_hbo * motor_hrf, true_beta_hbr * motor_hrf]) @ ext_matrix.T) * (6.0 * 35.0 / 10000.0)
snirf_raw = raw_intensity.copy()
for pair_idx in range(2, 6):
    snirf_raw[:, 2 * pair_idx] *= np.exp(-task_od[:, 0])
    snirf_raw[:, 2 * pair_idx + 1] *= np.exp(-task_od[:, 1])

with tempfile.TemporaryDirectory(prefix="neuroresp_fnirs_") as tmp_dir:
    work = Path(tmp_dir)
    snirf_path = work / "sub-01_task-motor_nirs.snirf"
    extract_dir = work / "extract_out"
    denoise_dir = work / "denoise_out"

    # Write a valid SNIRF 1.1 file (2 short detectors at 8 mm, 4 long detectors at 35 mm)
    with h5py.File(snirf_path, "w") as f:
        f["formatVersion"] = "1.1"
        nirs = f.create_group("nirs")
        nirs["metaDataTags/SubjectID"] = "sub-01"
        nirs["metaDataTags/MeasurementDate"] = "2026-12-06"
        nirs["metaDataTags/MeasurementTime"] = "12:00:00"
        nirs["metaDataTags/LengthUnit"] = "mm"
        nirs["metaDataTags/TimeUnit"] = "s"
        nirs["metaDataTags/FrequencyUnit"] = "Hz"
        nirs["probe/sourcePos3D"] = [[0.0, 0.0, 0.0]]
        nirs["probe/detectorPos3D"] = [
            [8.0, 0.0, 0.0],
            [-8.0, 0.0, 0.0],
            [35.0, 0.0, 0.0],
            [-35.0, 0.0, 0.0],
            [0.0, 35.0, 0.0],
            [0.0, -35.0, 0.0],
        ]
        nirs["probe/wavelengths"] = [760.0, 850.0]
        data = nirs.create_group("data1")
        data["time"] = t
        data["dataTimeSeries"] = snirf_raw
        for idx in range(snirf_raw.shape[1]):
            m = data.create_group(f"measurementList{idx + 1}")
            m["sourceIndex"] = 1
            m["detectorIndex"] = idx // 2 + 1
            m["wavelengthIndex"] = idx % 2 + 1
            m["dataType"] = 1
            m["dataTypeIndex"] = 1

    assert neuroresp_cli(["fnirs", "extract", str(snirf_path), "--out", str(extract_dir)]) == 0
    assert neuroresp_cli(["fnirs", "denoise", str(snirf_path), "--resp", str(extract_dir), "--out", str(denoise_dir)]) == 0

    print("Extract outputs:", sorted(p.name for p in extract_dir.iterdir()))
    print("Denoise outputs:", sorted(p.name for p in denoise_dir.iterdir()))

    ext_summary = json.loads((extract_dir / "summary.json").read_text())
    dn_summary = json.loads((denoise_dir / "summary.json").read_text())
    print("\nExtract summary highlights:")
    for key in ("fs_hz", "n_good_channels", "n_good_short_channels", "n_good_long_channels", "head_ppg_used", "polarity_known", "low_sampling_rate_warning", "f_resp_hz"):
        print(f"  {key}: {ext_summary[key]}")

    print("\nDenoise summary:")
    print(json.dumps(dn_summary, indent=2))
```

    Extract outputs: ['breaths.tsv', 'metadata.json', 'qc.png', 'respiration.csv', 'sub-01_task-motor_desc-fnirs_physio.json', 'sub-01_task-motor_desc-fnirs_physio.tsv.gz', 'summary.json']
    Denoise outputs: ['confounds.tsv', 'hbo_clean.tsv.gz', 'hbr_clean.tsv.gz', 'summary.json']

    Extract summary highlights:
      fs_hz: 12.500000000000266
      n_good_channels: 6
      n_good_short_channels: 2
      n_good_long_channels: 4
      head_ppg_used: True
      polarity_known: approximate
      low_sampling_rate_warning: False
      f_resp_hz: 0.244140625

    Denoise summary:
    {
      "neuroresp_version": "0.3.0",
      "n_short_pcs": 4,
      "n_harmonics": 2,
      "edge_s": 0.0,
      "include_slow_rv": false,
      "hbo_variance_fraction_removed": 0.7590300671144572,
      "hbr_variance_fraction_removed": 0.24537317290656635,
      "units": "uM",
      "excluded_nonfinite_pairs": 0
    }

## Practical notes and boundaries

- **Sampling rate:** Head-PPG breath timing requires a native optical
  rate of at least 5 Hz (ideally 8 to 10+ Hz) alongside passing cardiac
  SCI. Runs below 5 Hz set `low_sampling_rate_warning: true` and fall
  back to weaker direct optical cues if cardiac beats cannot be
  resolved.
- **Polarity:** Optical RSA orientates the trace approximately toward
  inhalation without using an external belt, leaving typical phase
  offsets around 35° to 44° against physical belts. Treat
  `polarity_known: "approximate"` as a sign guide rather than calibrated
  spirometric flow.
- **Montage dependence and slow RV:** Zero-lag SSR HbR amplification
  appears when short and long HbR sit near quadrature (as in MULPA) and
  does not appear in montages with small short-to-long phase lag. Keep
  fast orthogonalised harmonics as the default on 3 to 9 minute runs,
  and add `--include-slow-rv` only on longer recordings with enough 0.01
  to 0.05 Hz cycles to fit slow lag weights cleanly.
