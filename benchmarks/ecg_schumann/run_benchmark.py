#!/usr/bin/env python3
"""Benchmark neuroresp ECG recovery against NeuroKit2 ecg_rsp on Schumann (N = 51, 98 runs).

Compares packaged neuroresp.meg.respiration_from_ecg against all four NeuroKit2 ecg_rsp
methods (vangent2019, charlton2016, sarkar2015, soni2019) using both NeuroKit2's standard
rsp_peaks workflow and a matched 64 s Welch spectral rate estimator, plus 4 Hz waveform
correlation against the simultaneous physical chest belt and 1-week test-retest parity.
"""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import neurokit2 as nk
import neuroresp.meg as nm
import numpy as np
import pandas as pd
from scipy import signal, stats

DATA_ROOT = Path(os.path.expanduser(os.environ.get(
    "BRAIN_BODY_COGNITION_DATA_ROOT", "~/projects/brain-body-cognition-data"
)))
SCH_RAW = DATA_ROOT / "schumann" / "raw"
SCH_RUNS = DATA_ROOT / "external_axes_validation" / "schumann_runs.parquet"
OUT_DIR = Path(__file__).resolve().parent
FS_RAW = 1000.0
FS_FEAT = 4.0
NK_METHODS = ("vangent2019", "charlton2016", "sarkar2015", "soni2019")


def lin_ccc(x: np.ndarray, y: np.ndarray) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    if int(m.sum()) < 3:
        return np.nan
    x, y = x[m], y[m]
    vx = float(np.var(x, ddof=1))
    vy = float(np.var(y, ddof=1))
    cov = float(np.cov(x, y, ddof=1)[0, 1])
    denom = vx + vy + (float(np.mean(x)) - float(np.mean(y))) ** 2
    return float(2.0 * cov / denom) if denom > 1e-12 else np.nan


def agreement_metrics(est: np.ndarray, truth: np.ndarray, groups: np.ndarray, n_boot: int = 1000, seed: int = 1178) -> dict:
    m = np.isfinite(est) & np.isfinite(truth)
    x, y, g = est[m], truth[m], groups[m]
    if len(x) < 3:
        return {k: np.nan for k in ("n_runs", "n_subj", "r", "rho", "ccc", "ccc_lo", "ccc_hi", "mae", "mae_lo", "mae_hi", "within_2bpm_pct")}
    err = np.abs(x - y)
    r = float(stats.pearsonr(x, y).statistic)
    rho = float(stats.spearmanr(x, y).statistic)
    ccc = lin_ccc(x, y)
    mae = float(np.mean(err))
    w2 = float(100.0 * np.mean(err <= 2.0))

    uniq = np.unique(g)
    rng = np.random.default_rng(seed)
    idx_by = [np.flatnonzero(g == u) for u in uniq]
    cccs, maes = [], []
    for _ in range(n_boot):
        draw = rng.integers(0, len(uniq), size=len(uniq))
        sel = np.concatenate([idx_by[i] for i in draw])
        cccs.append(lin_ccc(x[sel], y[sel]))
        maes.append(float(np.mean(err[sel])))
    return dict(
        n_runs=int(len(x)),
        n_subj=int(len(uniq)),
        r=r,
        rho=rho,
        ccc=ccc,
        ccc_lo=float(np.nanquantile(cccs, 0.025)),
        ccc_hi=float(np.nanquantile(cccs, 0.975)),
        mae=mae,
        mae_lo=float(np.nanquantile(maes, 0.025)),
        mae_hi=float(np.nanquantile(maes, 0.975)),
        within_2bpm_pct=w2,
    )


def welch_peak_bpm(sig: np.ndarray, fs: float, f_lo: float = 0.08, f_hi: float = 0.60) -> float:
    x = np.asarray(sig, float)
    if len(x) < int(32 * fs) or not np.isfinite(x).all() or np.std(x) <= 1e-12:
        return np.nan
    nperseg = min(int(64 * fs), len(x))
    f, p = signal.welch(x - np.mean(x), fs=fs, window="hann", nperseg=nperseg, noverlap=nperseg // 2)
    m = (f >= f_lo) & (f <= f_hi)
    if not np.any(m):
        return np.nan
    cand = np.flatnonzero(m)
    k = int(cand[int(np.argmax(p[cand]))])
    fpk = float(f[k])
    if 0 < k < len(f) - 1 and m[k - 1] and m[k + 1]:
        y0, y1, y2 = np.log(p[k - 1] + 1e-30), np.log(p[k] + 1e-30), np.log(p[k + 1] + 1e-30)
        denom = y0 - 2.0 * y1 + y2
        if denom < -1e-12:
            df = float(f[1] - f[0])
            delta = np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5)
            fpk += float(delta * df)
    return float(60.0 * fpk)


def process_run(row_dict: dict) -> dict:
    subj = row_dict["subject"]
    sess = int(row_dict["session_num"])
    s_num = subj.lstrip("S")
    fpath = SCH_RAW / f"{s_num}_{sess}.txt"
    arr = np.loadtxt(fpath)
    ecg = arr[:, 1].astype(float)
    belt = arr[:, 2].astype(float)

    # Belt waveform on 4 Hz grid (bandpassed 0.08-0.60 Hz)
    b_sos = signal.butter(2, [0.08, 0.60], btype="bandpass", fs=FS_RAW, output="sos")
    belt_bp = signal.sosfiltfilt(b_sos, belt - np.mean(belt))
    belt_4 = signal.resample_poly(belt_bp, 1, int(FS_RAW // FS_FEAT))

    # 1. neuroresp.meg.respiration_from_ecg
    nr = nm.respiration_from_ecg(ecg, fs=FS_RAW)
    nr_qc = nm.meg_resp_qc(nr)
    n4 = min(len(belt_4), len(nr["wave"]))
    obs = np.isfinite(nr["wave"][:n4])
    r_nr_signed = float(np.corrcoef(nr["wave"][:n4][obs], belt_4[:n4][obs])[0, 1]) if obs.sum() > 40 else np.nan
    r_nr_abs = abs(r_nr_signed) if np.isfinite(r_nr_signed) else np.nan

    out = {
        "subject": subj,
        "session_num": sess,
        "age": float(row_dict["age"]),
        "belt_rate_bpm": float(row_dict["rate_bpm"]),
        "belt_spec_bpm": float(row_dict["rate_spectral_bpm"]),
        "nr_fusion_bpm": float(60.0 * nr["f_resp"]),
        "nr_morph_bpm": float(nr["rate_morph_bpm"]),
        "nr_rsa_bpm": float(nr["rate_rsa_bpm"]),
        "nr_hilb_med_bpm": float(np.nanmedian(nr["rate_bpm"])),
        "nr_qc_status": nr_qc["status"],
        "nr_has_modulation": nr["has_respiratory_modulation"],
        "nr_rate_nonstationary": nr["rate_nonstationary"],
        "nr_polarity_conf": float(nr["polarity_confidence"]),
        "nr_polarity_ambig": bool(nr["polarity_ambiguous"]),
        "nr_wave_r_signed": r_nr_signed,
        "nr_wave_r_abs": r_nr_abs,
    }

    # 2. NeuroKit2 ecg_peaks -> ecg_rate -> ecg_rsp
    ecg_cl = nk.ecg_clean(ecg, sampling_rate=int(FS_RAW))
    _, info = nk.ecg_peaks(ecg_cl, sampling_rate=int(FS_RAW))
    rate_1000 = nk.signal_rate(info["ECG_R_Peaks"], sampling_rate=int(FS_RAW), desired_length=len(ecg))
    rate_100 = rate_1000[::10]

    for m in NK_METHODS:
        edr_100 = nk.ecg_rsp(rate_100, sampling_rate=100, method=m)
        # Standard NK rsp_clean + rsp_peaks rate
        try:
            rsp_cl = nk.rsp_clean(edr_100, sampling_rate=100)
            _, rinfo = nk.rsp_peaks(rsp_cl, sampling_rate=100)
            pks = rinfo["RSP_Peaks"]
            nk_pk_bpm = float(np.nanmedian(nk.signal_rate(pks, sampling_rate=100))) if len(pks) >= 3 else np.nan
        except Exception:
            nk_pk_bpm = np.nan
        # Matched Welch peak rate
        nk_w_bpm = welch_peak_bpm(edr_100, fs=100.0)
        # Waveform correlation at 4 Hz
        edr_4 = edr_100[::25][:n4]
        if len(edr_4) == n4 and np.isfinite(edr_4).all() and np.std(edr_4) > 1e-12:
            r_nk = float(np.corrcoef(edr_4, belt_4[:n4])[0, 1])
        else:
            r_nk = np.nan
        out[f"nk_{m}_peaks_bpm"] = nk_pk_bpm
        out[f"nk_{m}_welch_bpm"] = nk_w_bpm
        out[f"nk_{m}_wave_r"] = r_nk
        out[f"nk_{m}_wave_abs_r"] = abs(r_nk) if np.isfinite(r_nk) else np.nan

    return out


def main() -> None:
    sr = pd.read_parquet(SCH_RUNS)
    qc = sr[sr["qc_pass"] == True].copy()
    items = qc[["subject", "session_num", "age", "rate_bpm", "rate_spectral_bpm"]].to_dict("records")
    print(f"Benchmarking {len(items)} QC-passing Schumann runs across {qc.subject.nunique()} adults...", flush=True)

    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(process_run, items))
    df = pd.DataFrame(rows)

    age_groups = [
        ("All (19-73)", np.ones(len(df), dtype=bool)),
        ("Young (19-39)", (df["age"] < 40).to_numpy()),
        ("Older (50-73)", (df["age"] >= 50).to_numpy()),
    ]
    estimators = [
        ("nr_fusion_bpm", "neuroresp Fusion (Morph + RSA)"),
        ("nr_morph_bpm", "neuroresp QRS Morphology"),
        ("nr_rsa_bpm", "neuroresp RSA only (1/f whitened)"),
    ]
    for m in NK_METHODS:
        estimators.append((f"nk_{m}_peaks_bpm", f"NeuroKit2 {m} (rsp_peaks)"))
        estimators.append((f"nk_{m}_welch_bpm", f"NeuroKit2 {m} (Welch)"))

    summary_rows = []
    for grp_name, gmask in age_groups:
        sub = df.loc[gmask]
        truth = sub["belt_rate_bpm"].to_numpy(float)
        groups = sub["subject"].to_numpy()
        for col, label in estimators:
            est = sub[col].to_numpy(float)
            res = agreement_metrics(est, truth, groups)
            summary_rows.append({"age_group": grp_name, "estimator": col, "label": label, **res})

    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(OUT_DIR / "summary.csv", index=False)

    # 1-week test-retest comparison (paired Session 1 vs Session 2)
    s1 = df[df["session_num"] == 1].set_index("subject")
    s2 = df[df["session_num"] == 2].set_index("subject")
    common = sorted(s1.index.intersection(s2.index))
    rt_rows = []
    for col, label in [("belt_rate_bpm", "Physical belt (ground truth)")] + estimators:
        v1 = s1.loc[common, col].to_numpy(float)
        v2 = s2.loc[common, col].to_numpy(float)
        ok = np.isfinite(v1) & np.isfinite(v2)
        rt_rows.append({
            "estimator": col,
            "label": label,
            "n_pairs": int(ok.sum()),
            "ccc": lin_ccc(v1[ok], v2[ok]),
            "r": float(stats.pearsonr(v1[ok], v2[ok]).statistic) if ok.sum() >= 3 else np.nan,
            "mae": float(np.mean(np.abs(v2[ok] - v1[ok]))) if ok.sum() >= 1 else np.nan,
        })
    rt_df = pd.DataFrame(rt_rows)
    rt_df.to_csv(OUT_DIR / "retest.csv", index=False)

    # All-run |r|, orientation coverage and signed comparisons on one common
    # recording set: resolved NeuroResp polarity and finite r for every
    # method. Also report the common subset excluding failed NeuroResp QC
    # (low coverage). NeuroKit2 returns a native sign without a polarity gate.
    methods = [("neuroresp Fusion", "nr_wave_r_signed", "nr_wave_r_abs")]
    methods += [(f"NeuroKit2 {m}", f"nk_{m}_wave_r", f"nk_{m}_wave_abs_r") for m in NK_METHODS]
    w_rows = []
    for grp_name, gmask in age_groups:
        sub = df.loc[gmask]
        nr_oriented = (~sub["nr_polarity_ambig"]) & sub["nr_has_modulation"]
        matched = nr_oriented & np.isfinite(sub[[signed for _, signed, _ in methods]]).all(axis=1)
        usable_matched = matched & (sub["nr_qc_status"] != "fail")
        for label, signed, absolute in methods:
            signed_r = sub.loc[matched, signed]
            oriented = nr_oriented if label == "neuroresp Fusion" else np.isfinite(sub[signed])
            w_rows.append({
                "age_group": grp_name,
                "method": label,
                "n_runs": len(sub),
                "n_finite_waveform": int(np.isfinite(sub[signed]).sum()),
                "median_abs_r": float(sub[absolute].median()),
                "iqr_abs_r": f"{sub[absolute].quantile(0.25):.3f}-{sub[absolute].quantile(0.75):.3f}",
                "polarity_rule": "RSA orientation gate" if label == "neuroresp Fusion" else "native sign; no gate",
                "n_polarity_oriented": int(oriented.sum()),
                "polarity_orientation_pct": float(100 * oriented.mean()),
                "signed_r_clear_pol": float(signed_r.median()),
                "n_clear_pol": int(matched.sum()),
                "n_positive_r_matched": int((signed_r > 0).sum()),
                "signed_r_qc_usable": float(sub.loc[usable_matched, signed].median()),
                "n_qc_usable_matched": int(usable_matched.sum()),
                "n_qc_fail": int((sub["nr_qc_status"] == "fail").sum()) if label == "neuroresp Fusion" else None,
                "n_weak_modulation": int((~sub["nr_has_modulation"]).sum()) if label == "neuroresp Fusion" else None,
                "n_rate_nonstationary": int(sub["nr_rate_nonstationary"].sum()) if label == "neuroresp Fusion" else None,
            })
        print(f"{grp_name}: NeuroResp QC {sub['nr_qc_status'].value_counts().to_dict()}, "
              f"weak modulation {(~sub['nr_has_modulation']).sum()}, "
              f"nonstationary {sub['nr_rate_nonstationary'].sum()}", flush=True)
    w_df = pd.DataFrame(w_rows)
    w_df.to_csv(OUT_DIR / "waveform.csv", index=False)

    print("\n=== ALL AGES (19-73, N=51, 98 runs) ===")
    print(sum_df[sum_df["age_group"] == "All (19-73)"][["label", "ccc", "mae", "within_2bpm_pct", "r"]].round(3).to_string(index=False))
    print("\n=== OLDER ADULTS (50-73) ===")
    print(sum_df[sum_df["age_group"] == "Older (50-73)"][["label", "n_subj", "ccc", "mae", "within_2bpm_pct"]].round(3).to_string(index=False))
    print("\n=== 1-WEEK RETEST ===")
    print(rt_df[["label", "n_pairs", "ccc", "mae"]].round(3).to_string(index=False))
    print("\n=== WAVEFORM |r| VS BELT ===")
    print(w_df[w_df["age_group"].isin(["All (19-73)", "Older (50-73)"])].round(3).to_string(index=False))


if __name__ == "__main__":
    main()

