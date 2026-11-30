# Copyright (c) 2026 Hoang Nhut Huynh
# Author: Hoang Nhut Huynh
# PERG-IOBA morphology models (BEAM-PERG and IOTA). Released under the MIT License.
"""Step 07 — G0-c: dataset-wide SNR census (revised analysis plan v2 §4). STRICTLY LABEL-FREE.

Reads only the signal files (csv/0001.csv ...); never opens participants_info.csv.
Per record and eye:
  K            number of QC-passed phases
  sigma        per-phase noise sd from drift-free replicate residuals (K >= 2; BEAM D5)
  rms          RMS of the drift-detrended mean waveform
  snr_phase    rms / sigma                       (single-phase SNR)
  snr_mean     rms / (sigma / sqrt(K))           (SNR of the averaged waveform)
  n_eff        effective number of independent samples in a residual (autocorrelation,
               truncated at the first non-positive lag) -> df_eff of sigma^2 = (K-1) * n_eff
K = 1 eyes use the pooled sigma (median over K >= 2 eyes of the same side); flagged.
Pre-specified "extinguished / unreliable" threshold (revised analysis plan v2): snr_mean < 2. Also
reported: < 1 and < 3.
Purpose: (a) how much of PERG-IOBA carries waveform information at all; (b) test the reviewer's
"df = 1 for K = 2" claim against the measured df_eff.

Outputs (results/snr_census/): snr_per_eye.csv, snr_summary.json
Run: python 07_snr_census.py [--figures]
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

import config
import data
from utils import run_metadata, save_json

OUT = config.RESULTS_DIR / "snr_census"
THRESHOLDS = (1.0, 2.0, 3.0)
PRIMARY_THRESHOLD = 2.0
MAX_LAG = 100


def n_eff(resid):
    """resid (K, N) drift-free replicate residuals -> effective sample count per residual."""
    r = resid - resid.mean(axis=1, keepdims=True)
    N = r.shape[1]
    den = np.sum(r * r)
    if den <= 0:
        return float("nan")
    s = 0.0
    for lag in range(1, MAX_LAG):
        rho = np.sum(r[:, lag:] * r[:, :-lag]) / den
        if rho <= 0:
            break
        s += rho
    return float(N / (1 + 2 * s))


def main(figures=False):
    files = sorted(glob.glob(str(config.CSV_DIR / "[0-9][0-9][0-9][0-9].csv")))
    rows = []
    for fp in files:
        rid = os.path.basename(fp)[:4]
        phases, _ = data.load_record(rid)
        for eye in ("RE", "LE"):
            P = phases[eye]
            K = len(P)
            if K == 0:
                continue
            row = {"id_record": rid, "eye": eye, "K": K,
                   "rms": float(np.sqrt(np.mean(data.detrend(P.mean(0)) ** 2)))}
            row["identical_replicates"] = False
            if K >= 2 and data.replicate_sigma(P) > 0:
                row["sigma"] = data.replicate_sigma(P)
                row["n_eff"] = n_eff(data.drift_free_residuals(P))
            else:                      # K = 1, or identical replicates (sigma = 0): pooled
                row["identical_replicates"] = K >= 2
                row["sigma"] = np.nan
                row["n_eff"] = np.nan
            rows.append(row)
    df = pd.DataFrame(rows)
    pooled = df[df["sigma"].notna()].groupby("eye")["sigma"].median().to_dict()
    df["sigma_pooled_used"] = df["sigma"].isna()
    df["sigma"] = df.apply(lambda r: pooled[r.eye] if np.isnan(r.sigma) else r.sigma, axis=1)
    df["snr_phase"] = df["rms"] / df["sigma"]
    df["snr_mean"] = df["rms"] / (df["sigma"] / np.sqrt(df["K"]))
    df["df_eff_sigma2"] = (df["K"] - 1) * df["n_eff"]
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "snr_per_eye.csv", index=False)

    rec_min = df.groupby("id_record")["snr_mean"].min()          # worse eye per record
    summ = {
        "n_records": int(df["id_record"].nunique()), "n_eyes": int(len(df)),
        "sigma_pooled_uV": pooled,
        "n_eyes_identical_replicates": int(df["identical_replicates"].sum()),
        "n_records_with_identical_replicates": int(
            df.loc[df["identical_replicates"], "id_record"].nunique()),
        "snr_mean_quantiles": df["snr_mean"].quantile([.05, .25, .5, .75, .95]).round(3).to_dict(),
        "snr_phase_quantiles": df["snr_phase"].quantile([.05, .25, .5, .75, .95]).round(3).to_dict(),
        "fraction_eyes_snr_mean_below": {str(t): float((df["snr_mean"] < t).mean()) for t in THRESHOLDS},
        "fraction_records_worse_eye_below": {str(t): float((rec_min < t).mean()) for t in THRESHOLDS},
        "primary_threshold": PRIMARY_THRESHOLD,
        "n_eyes_unreliable_primary": int((df["snr_mean"] < PRIMARY_THRESHOLD).sum()),
        "fraction_eyes_unreliable_among_K1": float(
            (df.loc[df.K == 1, "snr_mean"] < PRIMARY_THRESHOLD).mean()) if (df.K == 1).any() else None,
        "n_eff_per_residual_quantiles": df["n_eff"].quantile([.05, .25, .5, .75, .95]).round(2).to_dict(),
        "df_eff_sigma2_by_K": df.dropna(subset=["df_eff_sigma2"]).groupby("K")["df_eff_sigma2"]
                                .median().round(2).to_dict(),
        "reviewer_df1_claim_note": "compare df_eff_sigma2 at K=2 with 1",
        "meta": run_metadata(None, {"thresholds": THRESHOLDS, "max_lag": MAX_LAG,
                                    "label_free": True}),
    }
    save_json(summ, OUT / "snr_summary.json")
    print({k: v for k, v in summ.items() if k != "meta"})

    if figures:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        config.FIGS_DIR.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(4.5, 3))
        ax.hist(np.log10(df["snr_mean"].clip(lower=1e-2)), bins=40)
        ax.axvline(np.log10(PRIMARY_THRESHOLD), color="k", ls=":")
        ax.set_xlabel("log10 SNR of mean waveform")
        fig.savefig(config.FIGS_DIR / "snr_census.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--figures", action="store_true", help="also save PNG figures (off by default)")
    main(**vars(ap.parse_args()))
