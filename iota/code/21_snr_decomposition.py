# Copyright (c) 2026 Hoang Nhut Huynh
# Author: Hoang Nhut Huynh
# PERG-IOBA morphology models (BEAM-PERG and IOTA). Released under the MIT License.
"""Decompose the SNR-only model (S7) into its amplitude and noise parts.

SNR features are swap-invariant summaries (min, max, |diff|, mean over eyes) of log(RMS/sigma).
Here the same summaries are built from log RMS alone (amplitude) and log sigma alone (noise),
and evaluated with the identical nested CV (cvlib.select_and_fit, seed-averaged probabilities).
If 'amp' matches 'snr' and 'noise' is near 0.5, the SNR model is an amplitude signal rather
than a noise-level shortcut.
Usage: python 21_snr_decomposition.py --n-seeds 10 --n-jobs 8
Output: results/snr_decomposition/snr_decomposition.json (metrics only, no figures)
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
import cvlib, metrics

OUT = Path(__file__).resolve().parent.parent / "results" / "snr_decomposition"
VARIANTS = ["snr", "amp", "noise", "amp_noise"]


def summ(a, b):
    return [min(a, b), max(a, b), abs(a - b), 0.5 * (a + b)]


def feats(rec):
    rR = np.log(max(np.sqrt(np.mean(rec["mR"] ** 2)), 1e-6)); rL = np.log(max(np.sqrt(np.mean(rec["mL"] ** 2)), 1e-6))
    sR, sL = np.log(rec["sR"]), np.log(rec["sL"])
    amp, noise = summ(rR, rL), summ(sR, sL)
    return {"snr": summ(rR - sR, rL - sL), "amp": amp, "noise": noise, "amp_noise": amp + noise}


def run_seed(seed, X, y, g, ids):
    cvlib.RF_N_JOBS = 1
    rows = []
    for tr, te in cvlib.outer_splits(y, g, seed):
        for v in VARIANTS:
            fn, _ = cvlib.select_and_fit(X[v][tr], y[tr], g[tr], seed)
            rows += [{"seed": seed, "variant": v, "id_record": ids[i], "patient": g[i], "y": int(y[i]), "p": float(p)}
                     for i, p in zip(te, fn(X[v][te]))]
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n-seeds", type=int, default=10); ap.add_argument("--n-jobs", type=int, default=4)
    a = ap.parse_args()
    co = cvlib.Cohort("primary")
    y = co.df["y_asym"].astype(int).to_numpy(); g = co.df["patient"].to_numpy(); ids = co.df["id_record"].to_numpy()
    F = [feats(r) for r in co.recs]
    X = {v: np.array([f[v] for f in F], dtype=float) for v in VARIANTS}
    res = Parallel(n_jobs=min(a.n_jobs, a.n_seeds))(delayed(run_seed)(s, X, y, g, ids) for s in range(1, a.n_seeds + 1))
    oof = pd.DataFrame([r for part in res for r in part])
    OUT.mkdir(parents=True, exist_ok=True); oof.to_csv(OUT / "oof_snr_decomposition.csv", index=False)
    pool = oof.groupby(["variant", "id_record", "patient", "y"], as_index=False)["p"].mean()
    P = {v: pool[pool.variant == v].set_index("id_record").loc[ids, "p"].to_numpy() for v in VARIANTS}
    out = {"n_records": int(len(y)), "n_pos": int(y.sum()), "n_seeds": a.n_seeds,
           "auroc": {v: metrics.auroc(y, P[v]) for v in VARIANTS}, "paired_vs_snr": {}}
    for v in ["amp", "noise", "amp_noise"]:
        r = metrics.paired_bootstrap_auc(y, P[v], P["snr"], g, n_boot=2000, seed=0)
        out["paired_vs_snr"][v] = {"diff": r["diff"], "ci95": r["ci95"]}
    json.dump(out, open(OUT / "snr_decomposition.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
