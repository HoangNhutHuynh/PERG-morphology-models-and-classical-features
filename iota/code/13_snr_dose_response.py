# Copyright (c) 2026 Hoang Nhut Huynh
# Author: Hoang Nhut Huynh
# PERG-IOBA morphology models (BEAM-PERG and IOTA). Released under the MIT License.
"""Step 13 — SNR dose-response experiment (panel review: Devil's Advocate CRITICAL, R1, R4).

Question: if the IOTA signal is limited by replicate noise, adding real-like noise should degrade
IOTA *relative to* comparators that rely less on per-record shape (C2 ratios, C4 CNN).
This is a NEW experiment, designed after the primary results; it is reported as exploratory.

Design (fixed before running):
  * Records: the 291-record primary cohort (--subset all) or the 168 records with worse-eye SNR >= 2
    (--subset high; only 28 positives, low power).
  * Noise bank: drift-free replicate residuals of every primary eye with K >= 2 (non-identical),
    rescaled by sqrt(K/(K-1)) and normalized to unit per-sample SD. These keep the real band-limited
    autocorrelation of PERG-IOBA noise.
  * Level a in LEVELS: every phase of every eye receives a * sigma_eye * (random bank residual),
    drawn from a different record (seeded). Per-phase noise SD becomes sigma*sqrt(1+a^2), so SNR
    falls by sqrt(1+a^2). a = 0 reproduces the unperturbed data (cached operators).
  * Every method is re-featurized on the perturbed data (IOTA operators re-estimated with the frozen
    hyperparameters; SNR features use the inflated sigma), then evaluated with the same
    patient-grouped nested CV as step 04 (seeds 1..n_seeds), probabilities averaged over seeds.
  * Readout: seed-averaged AUROC per method and level; AUROC drop from level 0; and the
    difference in drop, IOTA minus comparator, with a patient bootstrap (resampling the same
    patients across levels). Prediction under the SNR account: IOTA's drop > comparators' drop.

Outputs (results/dose_response/): oof_dose.csv, dose_response.json  (no figures)
Run:  python 13_snr_dose_response.py --subset all --n-seeds 5 --n-jobs 8
      quick smoke test:  python 13_snr_dose_response.py --limit 40 --n-seeds 1 --levels 0 1
Cost: dominated by IOTA re-estimation (records x levels) and C3/C4 training (levels x seeds x 5 folds).
"""
import argparse
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import config
import comparators
import cvlib
import data
import metrics
from utils import run_metadata, save_json, set_seeds

OUT = config.RESULTS_DIR / "dose_response"
METHODS = ["iota", "c1", "c2", "c3", "c4", "c5", "c6", "snr"]
NEURAL = ("c3", "c4")
LEVELS = (0.0, 0.5, 1.0, 2.0)
SEED = 20261126
N_BOOT = 1000


def noise_bank(cohort):
    bank, owner = [], []
    for i, rid in enumerate(cohort.df["id_record"]):
        ph, _ = data.load_record(rid)
        for eye in ("RE", "LE"):
            X = ph[eye]
            K = len(X)
            if K < 2:
                continue
            r = data.drift_free_residuals(X) * np.sqrt(K / (K - 1))
            sd = r.std()
            if sd <= 0:
                continue
            for k in range(K):
                bank.append(r[k] / sd)
                owner.append(i)
    return np.array(bank), np.array(owner)


def perturb_record(i, rid, sig, a, bank, owner, seed):
    rng = np.random.default_rng([seed, i, int(a * 1000)])
    ph, _ = data.load_record(rid)
    allowed = np.flatnonzero(owner != i)
    out = {}
    for e, eye in enumerate(("RE", "LE")):
        X = ph[eye].copy()
        if a > 0:
            for k in range(len(X)):
                X[k] = X[k] + a * sig[e] * bank[rng.choice(allowed)]
        out[eye] = X
    new_sig = (sig[0] * np.sqrt(1 + a * a), sig[1] * np.sqrt(1 + a * a))
    return cvlib.make_rec(out, new_sig)


def featurize_level(cohort, a, bank, owner, n_jobs, seed):
    df = cohort.df
    sig = list(zip(df["sigma_RE"], df["sigma_LE"]))
    if a == 0:
        recs = cohort.recs
    else:
        recs = Parallel(n_jobs=n_jobs)(delayed(perturb_record)(i, rid, sig[i], a, bank, owner, seed)
                                       for i, rid in enumerate(df["id_record"]))
    X = {}
    for m in METHODS:
        if m == "iota" and a == 0:
            X[m] = cohort.matrix("iota")
            continue
        rows = Parallel(n_jobs=n_jobs if m == "iota" else 1)(
            delayed(cvlib.featurize)(m, r, cohort.hp, None) for r in recs)
        Xm = np.array(rows, dtype=float)
        X[m] = Xm if m in NEURAL else np.nan_to_num(Xm)
    return X


def cv_seed(seed, X, y, g, ids, a):
    cvlib.RF_N_JOBS = 1
    set_seeds(SEED + seed)
    rows = []
    for fold, (tr, te) in enumerate(cvlib.outer_splits(y, g, seed)):
        assert not set(g[tr]) & set(g[te])
        for m in METHODS:
            fn, chosen = cvlib.fit(m, X[m][tr], y[tr], g[tr], seed)
            p = fn(X[m][te])
            rows += [{"level": a, "seed": seed, "fold": fold, "method": m, "id_record": ids[i],
                      "patient": g[i], "y": int(y[i]), "p": float(pi)} for i, pi in zip(te, p)]
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", choices=["all", "high"], default="all")
    ap.add_argument("--levels", type=float, nargs="*", default=list(LEVELS))
    ap.add_argument("--n-seeds", type=int, default=5)
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N records only")
    ap.add_argument("--noise-seed", type=int, default=0, help="noise realization; 0 = original run")
    ap.add_argument("--gpu", default=None, help=comparators.GPU_HELP)
    a_ = ap.parse_args()
    comparators.set_gpu(a_.gpu)
    t0 = time.time()
    co = cvlib.Cohort("primary")
    if a_.subset == "high":
        cen = pd.read_csv(config.RESULTS_DIR / "snr_census" / "snr_per_eye.csv", dtype={"id_record": str})
        worse = cen.groupby("id_record")["snr_mean"].min()
        keep = co.df["id_record"].map(worse).to_numpy() >= 2.0
        co.df = co.df[keep].reset_index(drop=True)
        co.recs = [r for r, k in zip(co.recs, keep) if k]
    if a_.limit:
        co.df = co.df.iloc[:a_.limit].reset_index(drop=True)
        co.recs = co.recs[:a_.limit]
    y = co.df["y_asym"].astype(int).to_numpy()
    g = co.df["patient"].to_numpy()
    ids = co.df["id_record"].to_numpy()
    bank, owner = noise_bank(co)
    print(f"records {len(y)} (positives {y.sum()}), noise bank {len(bank)} residuals", flush=True)

    rows = []
    for a in a_.levels:
        X = featurize_level(co, a, bank, owner, a_.n_jobs, SEED + 1000 * a_.noise_seed)
        print(f"level {a}: features ready ({(time.time() - t0) / 60:.1f} min)", flush=True)
        res = Parallel(n_jobs=min(a_.n_jobs, a_.n_seeds))(
            delayed(cv_seed)(s, X, y, g, ids, a) for s in range(1, a_.n_seeds + 1))
        rows += [r for part in res for r in part]
        print(f"level {a}: CV done ({(time.time() - t0) / 60:.1f} min)", flush=True)
    oof = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = f"{a_.subset}" + (f"_limit{a_.limit}" if a_.limit else "") + (f"_ns{a_.noise_seed}" if a_.noise_seed else "")
    oof.to_csv(OUT / f"oof_dose_{tag}.csv", index=False)

    pool = oof.groupby(["level", "method", "id_record", "patient", "y"], as_index=False)["p"].mean()
    levels = sorted(pool["level"].unique())
    P = {(l, m): pool[(pool.level == l) & (pool.method == m)].set_index("id_record").loc[ids, "p"].to_numpy()
         for l in levels for m in METHODS}
    auc = {str(l): {m: metrics.auroc(y, P[(l, m)]) for m in METHODS} for l in levels}
    rng = np.random.default_rng(SEED)
    uniq = np.unique(g)
    groups = [np.flatnonzero(g == u) for u in uniq]
    boot = {(l, m): [] for l in levels for m in METHODS}
    for _ in range(N_BOOT):
        idx = np.concatenate([groups[j] for j in rng.integers(0, len(uniq), len(uniq))])
        if y[idx].min() == y[idx].max():
            continue
        for l in levels:
            for m in METHODS:
                boot[(l, m)].append(metrics.auroc(y[idx], P[(l, m)][idx]))
    boot = {k: np.array(v) for k, v in boot.items()}
    l0 = levels[0]
    drop = {}
    for l in levels[1:]:
        drop[str(l)] = {}
        for c in [m for m in METHODS if m != "iota"]:
            d_iota = boot[(l0, "iota")] - boot[(l, "iota")]
            d_c = boot[(l0, c)] - boot[(l, c)]
            drop[str(l)][c] = {
                "drop_iota": auc[str(l0)]["iota"] - auc[str(l)]["iota"],
                "drop_comp": auc[str(l0)][c] - auc[str(l)][c],
                "diff_drop_iota_minus_comp": (auc[str(l0)]["iota"] - auc[str(l)]["iota"]) - (auc[str(l0)][c] - auc[str(l)][c]),
                "ci95": np.percentile(d_iota - d_c, [2.5, 97.5]).tolist()}
    out = {"subset": a_.subset, "n_records": int(len(y)), "n_pos": int(y.sum()), "levels": levels,
           "snr_factor": {str(l): float(1 / np.sqrt(1 + l * l)) for l in levels},
           "auroc": auc,
           "auroc_ci95": {str(l): {m: np.percentile(boot[(l, m)], [2.5, 97.5]).tolist() for m in METHODS} for l in levels},
           "drop_vs_level0": drop,
           "meta": run_metadata(SEED, {"levels": levels, "n_seeds": a_.n_seeds, "n_boot": N_BOOT,
                                        "subset": a_.subset, "limit": a_.limit, "noise_seed": a_.noise_seed, "methods": METHODS})}
    save_json(out, OUT / f"dose_response_{tag}.json")
    for l in levels:
        print(f"level {l} (SNR x{out['snr_factor'][str(l)]:.2f}):", {m: round(v, 3) for m, v in auc[str(l)].items()})
    print(f"total {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
