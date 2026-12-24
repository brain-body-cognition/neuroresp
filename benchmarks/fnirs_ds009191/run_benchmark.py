"""Stratified 48-participant lifespan TD-fNIRS vs. aux PPG benchmark on OpenNeuro ds009191.

Streams 48 resting-state (`task-restinscape`) Kernel Flow2 SNIRF recordings (8 adults per age group
across 18-29, 30-39, 40-49, 50-59, 60-69, and 70-87 years) from the public OpenNeuro S3 bucket
(`s3://openneuro.org/ds009191`), compares 4.76 Hz TD-moments extraction
(`respiration_from_fnirs`) against companion 9.52 Hz `nirs-physio_counts` pulse extraction
(`respiration_from_ppg`), evaluates long-channel `denoise_fnirs`, and writes `summary.csv` and
the highest-correlating 60-second example window (`waveform.csv`).
"""

from __future__ import annotations

import concurrent.futures
import tempfile
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal as sp

from neuroresp import (
    denoise_fnirs,
    load_snirf,
    load_snirf_pulse,
    respiration_from_fnirs,
    respiration_from_ppg,
)
from neuroresp.fnirs import _band, _pulse_floors, _pulse_modulation, _rate
from neuroresp.meg import FS_FEAT, _modulation_quality

BENCH_DIR = Path(__file__).resolve().parent
S3_BASE = "https://s3.amazonaws.com/openneuro.org"
SHOWCASE_SUB = "sub-2907392f"
STRATA = (
    ("18-29", 18, 29),
    ("30-39", 30, 39),
    ("40-49", 40, 49),
    ("50-59", 50, 59),
    ("60-69", 60, 69),
    ("70-87", 70, 87),
)


def _fetch_bytes(url: str, timeout: float = 45.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "neuroresp-benchmark/0.4"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _find_restinscape(sub_id: str) -> tuple[str, str] | None:
    url = f"{S3_BASE}?list-type=2&prefix=ds009191/{sub_id}/&max-keys=60"
    root = ET.fromstring(_fetch_bytes(url))
    ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    hits = [
        c.find("s3:Key", ns).text
        for c in root.findall("s3:Contents", ns)
        if c.find("s3:Key", ns) is not None
        and c.find("s3:Key", ns).text.endswith("task-restinscape_nirs.snirf")
    ]
    if not hits:
        return None
    preferred = [k for k in hits if "/ses-5/" in k or "/ses-6/" in k]
    chosen = min(preferred or hits)
    session = next(tok for tok in chosen.split("/") if tok.startswith("ses-"))
    return chosen, session


def _lagged_corr(
    t_f: np.ndarray,
    z_f: np.ndarray,
    t_p: np.ndarray,
    z_p: np.ndarray,
    max_lag_s: float = 3.5,
) -> tuple[float, float, float, float]:
    grid = np.arange(max(t_f[0], t_p[0]), min(t_f[-1], t_p[-1]), 0.25)
    if len(grid) < 40:
        return np.nan, np.nan, np.nan, np.nan
    wf = np.interp(grid, t_f, z_f)
    wp = np.interp(grid, t_p, z_p)
    obs = np.isfinite(wf) & np.isfinite(wp)
    if obs.sum() < 40:
        return np.nan, np.nan, np.nan, np.nan
    r0 = float(np.corrcoef(wf[obs], wp[obs])[0, 1])
    best_abs_r, best_lag, best_short = 0.0, 0.0, -2.0
    max_steps = round(max_lag_s * 4)
    for lag in range(-max_steps, max_steps + 1):
        a, b = (wf[lag:], wp[: len(wp) - lag]) if lag >= 0 else (wf[: len(wf) + lag], wp[-lag:])
        mask = np.isfinite(a) & np.isfinite(b)
        if mask.sum() >= 40:
            r = float(np.corrcoef(a[mask], b[mask])[0, 1])
            if abs(r) > abs(best_abs_r):
                best_abs_r, best_lag = r, lag * 0.25
            if abs(lag * 0.25) <= 1.25 and r > best_short:
                best_short = r
    return r0, best_abs_r, best_lag, (best_short if best_short > -1.5 else np.nan)


def _raw_aux_modulation(sig: np.ndarray, fs: float) -> dict[str, float | bool]:
    t = np.arange(len(sig)) / fs
    grid = np.arange(int(t[-1] * FS_FEAT) + 1) / FS_FEAT
    card = _band(sig - np.median(sig), fs, 0.55, min(5.0, 0.45 * fs))
    scale = float(np.ptp(np.percentile(card, [10, 90])))
    if scale <= 0:
        return {}
    card /= scale
    if -np.percentile(card, 5) > np.percentile(card, 95):
        card *= -1
    cues, hr = _pulse_modulation(card, t, grid)
    if not cues or hr is None or 0.45 * hr <= 0.10:
        return {"aux_hr_bpm": float(60 * hr) if hr else np.nan}
    rate = _rate(cues, FS_FEAT, (0.10, min(0.50, 0.45 * hr)))
    floors = _pulse_floors(card, fs, hr, cues, check_harmonic_fold=True)
    q, ok = _modulation_quality(cues, rate, floors)
    return {
        "aux_hr_bpm": float(60 * hr),
        "aux_ungated_rate_bpm": float(60 * rate),
        "aux_amp_rms_pct": float(q["amplitude"]["rms"]) if "amplitude" in q else np.nan,
        "aux_amp_snr": (
            float(q["amplitude"]["rms"] / max(q["amplitude"]["noise_floor"], 1e-9))
            if "amplitude" in q
            else np.nan
        ),
        "aux_rsa_rms_pct": float(q["rsa"]["rms"]) if "rsa" in q else np.nan,
        "aux_rsa_snr": (
            float(q["rsa"]["rms"] / max(q["rsa"]["noise_floor"], 1e-9)) if "rsa" in q else np.nan
        ),
        "aux_qc_ok": bool(ok),
    }


def _resp_band_reduction(
    y_raw: np.ndarray, y_clean: np.ndarray, fs_hz: float, f_resp_hz: float
) -> float:
    nperseg = min(len(y_raw), round(64 * fs_hz))
    freqs, p_raw = sp.welch(y_raw, fs_hz, nperseg=nperseg, axis=0)
    _, p_cln = sp.welch(y_clean, fs_hz, nperseg=nperseg, axis=0)
    band = np.abs(freqs - f_resp_hz) <= 0.05
    raw_sum = float(np.median(p_raw[band].sum(axis=0)))
    cln_sum = float(np.median(p_cln[band].sum(axis=0)))
    return 1.0 - cln_sum / raw_sum if raw_sum > 0 else np.nan


def _process_one(item: tuple[str, str, int, str, str, str]) -> dict[str, object]:
    sub_id, session, age, sex, stratum, s3_key = item
    t0 = time.monotonic()
    with tempfile.NamedTemporaryFile(suffix=".snirf", delete=True) as tmp:
        Path(tmp.name).write_bytes(_fetch_bytes(f"{S3_BASE}/{s3_key}", timeout=90.0))
        data = load_snirf(tmp.name)
        ch = data["channels"]
        resp_f, _, sum_f = respiration_from_fnirs(
            data["intensity"],
            data["fs_hz"],
            wavelengths_nm=ch.wavelength_nm,
            distances_mm=ch.distance_mm,
            is_short=ch.is_short,
            start_time_s=data["start_time_s"],
        )
        pairs = data["pairs"]
        finite = np.isfinite(data["hbo"]).all(axis=0) & np.isfinite(data["hbr"]).all(axis=0)
        short = pairs.is_short.to_numpy() & finite
        long = ~pairs.is_short.to_numpy() & finite
        den = denoise_fnirs(
            data["hbo"][:, long],
            data["hbr"][:, long],
            resp_f,
            data["fs_hz"],
            short_hbo=data["hbo"][:, short] if short.any() else None,
            short_hbr=data["hbr"][:, short] if short.any() else None,
            start_time_s=data["start_time_s"],
        )
        hbo_red = _resp_band_reduction(
            data["hbo"][:, long], den["hbo_clean"], data["fs_hz"], sum_f["f_resp_hz"]
        )
        hbr_red = _resp_band_reduction(
            data["hbr"][:, long], den["hbr_clean"], data["fs_hz"], sum_f["f_resp_hz"]
        )

        p_sig, p_fs, p_start, _ = load_snirf_pulse(tmp.name)
        aux_diag = _raw_aux_modulation(p_sig, p_fs)
        ppg_passed = False
        ppg_rate_bpm = np.nan
        ppg_cov = 0.0
        ppg_pol, ppg_pol_src, ppg_cues = "n/a", "none", ""
        r_zero, r_best, lag_s, r_short = np.nan, np.nan, np.nan, np.nan
        try:
            resp_p, _, sum_p = respiration_from_ppg(p_sig, p_fs, start_time_s=p_start)
            ppg_passed = True
            ppg_rate_bpm = float(sum_p["f_resp_hz"] * 60.0)
            ppg_cov = float(sum_p["coverage_frac"])
            ppg_pol = str(sum_p["polarity_known"])
            ppg_pol_src = str(sum_p["polarity_source"])
            ppg_cues = "+".join(sum_p["cues"])
            r_zero, r_best, lag_s, r_short = _lagged_corr(
                resp_f.time_s, resp_f.respiration_z, resp_p.time_s, resp_p.respiration_z
            )
            if sub_id == SHOWCASE_SUB:
                hbo_mean = np.nanmean(data["hbo"][:, long], axis=1)
                sos_b = sp.butter(3, [0.06, 0.50], btype="bandpass", fs=data["fs_hz"], output="sos")
                naive_hbo = sp.sosfiltfilt(sos_b, hbo_mean - np.mean(hbo_mean))
                best_r, best_t0 = -1.0, 60.0
                for cand_t0 in range(30, int(resp_f.time_s[-1]) - 75, 10):
                    grid = np.arange(cand_t0, cand_t0 + 60.0, 0.25)
                    zf = np.interp(grid, resp_f.time_s, resp_f.respiration_z)
                    zp = np.interp(grid, resp_p.time_s, resp_p.respiration_z)
                    if np.isfinite(zf).all() and np.isfinite(zp).all():
                        rc = float(np.corrcoef(zf, zp)[0, 1])
                        if rc > best_r:
                            best_r, best_t0 = rc, float(cand_t0)
                grid = np.arange(best_t0, best_t0 + 60.0, 0.25)
                zf = np.interp(grid, resp_f.time_s, resp_f.respiration_z)
                zp = np.interp(grid, resp_p.time_s, resp_p.respiration_z)
                zn = np.interp(grid, data["time_s"], naive_hbo)
                zf = (zf - zf.mean()) / (zf.std() + 1e-12)
                zp = (zp - zp.mean()) / (zp.std() + 1e-12)
                zn = (zn - zn.mean()) / (zn.std() + 1e-12)
                pd.DataFrame(
                    {
                        "time_s": np.round(grid - best_t0, 3),
                        "window_start_s": best_t0,
                        "fnirs_z": np.round(zf, 4),
                        "ppg_z": np.round(zp, 4),
                        "naive_hbo_z": np.round(zn, 4),
                    }
                ).to_csv(BENCH_DIR / "waveform.csv", index=False)
        except ValueError:
            pass

        fnirs_bpm = float(sum_f["f_resp_hz"] * 60.0)
        return {
            "participant_id": sub_id,
            "session": session,
            "age": age,
            "sex": sex,
            "age_group": stratum,
            "duration_s": round(float(data["time_s"][-1] - data["time_s"][0]), 1),
            "fs_nirs_hz": round(float(data["fs_hz"]), 3),
            "n_total_pairs": len(pairs),
            "n_short_pairs": int(short.sum()),
            "n_sci_pairs": int(sum_f["n_good_channels"]),
            "sci_median": round(float(sum_f["cardiac_sci_median"]), 3),
            "fnirs_head_ppg_used": bool(sum_f["head_ppg_used"]),
            "fnirs_polarity": sum_f["polarity_known"],
            "fnirs_polarity_source": sum_f["polarity_source"],
            "fnirs_rate_bpm": round(fnirs_bpm, 2),
            "fnirs_cycle_median_bpm": round(float(sum_f.get("cycle_rate_median_bpm", np.nan)), 2),
            "fnirs_duration_cv": round(float(sum_f.get("duration_cv", np.nan)), 3),
            "fnirs_n_breaths": int(sum_f["n_breaths"]),
            "ppg_passed": ppg_passed,
            "ppg_rate_bpm": round(ppg_rate_bpm, 2) if np.isfinite(ppg_rate_bpm) else np.nan,
            "ppg_coverage_frac": round(ppg_cov, 3),
            "ppg_cues": ppg_cues,
            "ppg_polarity": ppg_pol,
            "ppg_polarity_source": ppg_pol_src,
            "rate_diff_bpm": round(fnirs_bpm - ppg_rate_bpm, 2) if np.isfinite(ppg_rate_bpm) else np.nan,
            "abs_rate_diff_bpm": (
                round(abs(fnirs_bpm - ppg_rate_bpm), 2) if np.isfinite(ppg_rate_bpm) else np.nan
            ),
            "waveform_r_zerolag": round(r_zero, 3) if np.isfinite(r_zero) else np.nan,
            "waveform_r_shortlag_signed": round(r_short, 3) if np.isfinite(r_short) else np.nan,
            "waveform_r_lagged": round(r_best, 3) if np.isfinite(r_best) else np.nan,
            "abs_waveform_r_lagged": round(abs(r_best), 3) if np.isfinite(r_best) else np.nan,
            "optimal_lag_s": round(lag_s, 2) if np.isfinite(lag_s) else np.nan,
            "hbo_var_removed_frac": round(float(den["summary"]["hbo_variance_fraction_removed"]), 3),
            "hbr_var_removed_frac": round(float(den["summary"]["hbr_variance_fraction_removed"]), 3),
            "hbo_resp_band_red_frac": round(hbo_red, 3),
            "hbr_resp_band_red_frac": round(hbr_red, 3),
            **{
                k: (round(v, 3) if isinstance(v, float) and np.isfinite(v) else v)
                for k, v in aux_diag.items()
            },
            "elapsed_s": round(time.monotonic() - t0, 2),
        }


def main() -> None:
    pts = pd.read_csv(f"{S3_BASE}/ds009191/participants.tsv", sep="\t").dropna(subset=["age"])
    pts["age"] = pts["age"].astype(int)
    rng = np.random.default_rng(20261223)
    selected: list[tuple[str, str, int, str, str, str]] = []
    for label, lo, hi in STRATA:
        pool = pts[(pts["age"] >= lo) & (pts["age"] <= hi)].sample(
            frac=1.0, random_state=int(rng.integers(1_000_000))
        )
        found = 0
        for row in pool.itertuples():
            hit = _find_restinscape(row.participant_id)
            if hit is not None:
                s3_key, session = hit
                selected.append((row.participant_id, session, int(row.age), str(row.sex), label, s3_key))
                found += 1
                if found >= 8:
                    break
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        rows = list(ex.map(_process_one, selected))
    df = pd.DataFrame(rows).sort_values(["age", "participant_id"]).reset_index(drop=True)
    df.to_csv(BENCH_DIR / "summary.csv", index=False)


if __name__ == "__main__":
    main()
