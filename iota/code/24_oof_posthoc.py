# Copyright (c) 2026 Hoang Nhut Huynh
# Author: Hoang Nhut Huynh
# PERG-IOBA morphology models (BEAM-PERG and IOTA). Released under the MIT License.
"""Step 24: post hoc checks on saved out-of-fold predictions (Reviewer 2). No refitting.

  R2-17  pairwise AUROC decomposition by worse-eye SNR stratum (positive stratum x negative stratum)
         and the stratified AUROC that keeps only within-stratum pairs
  R2-07  AUROC on records whose two eyes both have a replicate-based noise estimate
  R2-28  AUROC excluding records whose operator optimizer did not converge
  R2-34  calibration intercept (calibration-in-the-large), calibration slope and Brier score
  R2-16  joint patient bootstrap of the S3 macro-average (tasks share healthy controls) and
         leave-one-task-out macro-averages
  R2-35  record and patient counts per cohort and S3 task
  R2-24  BEAM-PERG pilot fit error in microvolts and relative to the noise of the mean, by group
Run after 04 and 21 (and 23 if present).  Usage: python 24_oof_posthoc.py
Output: results/posthoc/posthoc.json
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
import config, metrics

RES = config.RESULTS_DIR
OUT = RES / "posthoc"
BEAM = config.PROJECT_DIR.parent / "Đề xuất 1 — BEAM-PERG" / "results" / "pilot"
METHODS = ["iota", "amp", "c1", "c2", "c3", "c4", "c5", "c6", "snr"]
N_BOOT = 2000


def pooled_preds():
    o = pd.read_csv(RES / "cv" / "oof_primary.csv", dtype={"id_record": str})
    d = o.groupby(["method", "id_record"])["p"].mean().unstack(0)
    a = pd.read_csv(RES / "snr_decomposition" / "oof_snr_decomposition.csv", dtype={"id_record": str})
    d["amp"] = a[a.variant == "amp"].groupby("id_record")["p"].mean()
    return d


def pair_auc(pp, pn):
    """AUROC over all (positive, negative) pairs, ties = 1/2; returns (auc, n_pairs)."""
    if len(pp) == 0 or len(pn) == 0:
        return float("nan"), 0
    diff = pp[:, None] - pn[None, :]
    return float(np.mean((diff > 0) + 0.5 * (diff == 0))), int(diff.size)


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def logistic_fit(X, y, offset=None, iters=50):
    """Newton-Raphson logistic regression with an optional fixed offset; returns coefficients."""
    off = np.zeros(len(y)) if offset is None else offset
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        mu = 1 / (1 + np.exp(-(X @ w + off)))
        H = X.T @ (X * (mu * (1 - mu))[:, None]) + 1e-9 * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (y - mu))
        w += step
        if np.max(np.abs(step)) < 1e-10:
            break
    return w


def calibration(y, p):
    lp = logit(p)
    one = np.ones((len(y), 1))
    return {"intercept_citl": float(logistic_fit(one, y, offset=lp)[0]),
            "slope": float(logistic_fit(np.c_[one, lp], y)[1]), "brier": metrics.brier(y, p)}


def s3_joint(oof_s3, n_boot=N_BOOT, seed=0):
    d = oof_s3.groupby(["task", "set", "id_record", "patient", "y"], as_index=False)["p"].mean()
    w = d.pivot_table(index=["task", "id_record", "patient", "y"], columns="set", values="p").reset_index()
    tasks = sorted(w.task.unique())

    def macro(sub):
        diffs = {}
        for t in tasks:
            s = sub[sub.task == t]
            if s.y.nunique() == 2:
                diffs[t] = metrics.auroc(s.y.to_numpy(), s["b1+iota"].to_numpy()) - metrics.auroc(s.y.to_numpy(), s["b1"].to_numpy())
        return diffs

    obs = macro(w)
    out = {"per_task": obs, "macro": float(np.mean(list(obs.values()))),
           "leave_one_task_out": {t: float(np.mean([v for k, v in obs.items() if k != t])) for t in obs}}
    rng = np.random.default_rng(seed)
    pats = w.patient.unique()
    by_pat = {p: w.index[w.patient == p].to_numpy() for p in pats}
    boots = []
    for _ in range(n_boot):
        idx = np.concatenate([by_pat[p] for p in rng.choice(pats, len(pats), replace=True)])
        m = macro(w.loc[idx])
        if len(m) == len(tasks):
            boots.append(np.mean(list(m.values())))
    out["macro_ci95_joint"] = np.percentile(boots, [2.5, 97.5]).tolist()
    out["n_boot_effective"] = len(boots)
    return out


def main():
    rec = pd.read_csv(RES / "prep" / "records.csv", dtype={"id_record": str}).set_index("id_record")
    prim = rec[rec.eligible_primary]
    cen = pd.read_csv(RES / "snr_census" / "snr_per_eye.csv", dtype={"id_record": str})
    worse = cen.groupby("id_record")["snr_mean"].min()
    ops = pd.read_csv(RES / "operators" / "full.csv", dtype={"id_record": str}).set_index("id_record")
    P = pooled_preds().loc[prim.index]
    y = prim.y_asym.astype(int).to_numpy(); g = prim.patient.to_numpy()
    low = (worse.loc[prim.index] < 2.0).to_numpy()
    out = {"n_records": int(len(prim)), "n_patients": int(prim.patient.nunique()), "n_pos": int(y.sum()),
           "prevalence": {"low_snr": [int(y[low].sum()), int(low.sum())], "high_snr": [int(y[~low].sum()), int((~low).sum())]}}
    methods = [m for m in METHODS if m in P.columns]

    dec = {}
    for m in methods:
        p = P[m].to_numpy(); cell = {}
        for pos_n, pm in (("low", low), ("high", ~low)):
            for neg_n, nm in (("low", low), ("high", ~low)):
                a, n = pair_auc(p[(y == 1) & pm], p[(y == 0) & nm])
                cell[f"pos_{pos_n}|neg_{neg_n}"] = {"auroc": a, "n_pairs": n}
        ll, hh = cell["pos_low|neg_low"], cell["pos_high|neg_high"]
        strat = (ll["auroc"] * ll["n_pairs"] + hh["auroc"] * hh["n_pairs"]) / (ll["n_pairs"] + hh["n_pairs"])
        dec[m] = {"overall": metrics.auroc(y, p), "cells": cell, "within_stratum_pairs_auroc": float(strat)}
    out["pairwise_decomposition"] = dec

    subsets = {"replicate_sigma_both_eyes": ((prim.sigma_src_RE == "replicate") & (prim.sigma_src_LE == "replicate")).to_numpy(),
               "operator_converged": ops.loc[prim.index, "success"].astype(bool).to_numpy()}
    out["subsets"] = {}
    for name, keep in subsets.items():
        yy, gg = y[keep], g[keep]
        r = metrics.paired_bootstrap_auc(yy, P.loc[keep, "iota"].to_numpy(), P.loc[keep, "amp"].to_numpy(), gg, n_boot=N_BOOT, seed=0)
        out["subsets"][name] = {"n_records": int(keep.sum()), "n_pos": int(yy.sum()),
                                "auroc": {m: metrics.auroc(yy, P.loc[keep, m].to_numpy()) for m in methods},
                                "iota - amp": {"diff": r["diff"], "ci95": r["ci95"]}}

    out["calibration"] = {m: calibration(y, P[m].to_numpy()) for m in methods}

    s3 = pd.read_csv(RES / "cv" / "oof_s3.csv", dtype={"id_record": str})
    out["s3_joint"] = s3_joint(s3)
    t = s3.drop_duplicates(["task", "id_record"])
    out["s3_counts"] = {k: {"records": int(len(v)), "patients": int(v.patient.nunique()), "pos": int(v.y.sum())}
                        for k, v in t.groupby("task")}
    ovh = rec[rec.eligible_ovh]
    out["cohort_counts"] = {"all": [int(len(rec)), int(rec.patient.nunique())],
                            "primary": [int(len(prim)), int(prim.patient.nunique())],
                            "one_vs_healthy_pool": [int(len(ovh)), int(ovh.patient.nunique())]}

    fits = pd.read_csv(BEAM / "pilot_fits.csv", dtype={"id_record": str})
    ppc = pd.read_csv(BEAM / "pilot_ppc_records.csv", dtype={"id_record": str}).set_index("id_record")
    fits["rel"] = fits.rmse_uV / fits.noise_sd_of_mean
    fits["normal"] = fits.id_record.map(rec.is_normal)
    fits["rejected"] = fits.id_record.map(ppc.rejected)
    out["beam_pilot_fit"] = {("normal" if k else "abnormal"): {
        "n_eyes": int(len(v)), "median_rmse_uV": float(v.rmse_uV.median()),
        "median_rmse_over_noise_of_mean": float(v.rel.median()),
        "median_noise_sd_of_mean_uV": float(v.noise_sd_of_mean.median()),
        "rejected_records": int(v.drop_duplicates("id_record").rejected.sum())} for k, v in fits.groupby("normal")}

    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT / "posthoc.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
