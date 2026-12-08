# Copyright (c) 2026 Hoang Nhut Huynh
# Author: Hoang Nhut Huynh
# PERG-IOBA morphology models (BEAM-PERG and IOTA). Released under the MIT License.
"""Step 30: order dependence of the neural comparators (round 2, R3-39). Exploratory.

C3 and C4 are refitted exactly as in 04 (same seeds, splits and recipe; no checkpoints were kept) and
evaluated on the held-out records as given, with the eyes swapped, and (C4) with the replicate order of
each eye reversed. Reports prediction changes and AUROC before and after test-time symmetrization,
p_sym = mean over the orderings.
Usage: python 30_cnn_symmetry.py --gpu 1 [--n-jobs 4]
Output: results/cnn_symmetry/{oof_symmetry.csv, cnn_symmetry.json}
"""
import argparse, json
import numpy as np, pandas as pd
from joblib import Parallel, delayed
import comparators, config, cvlib, metrics

OUT = config.RESULTS_DIR / "cnn_symmetry"
KM = config.K_MAX


def swap_eyes(X, method):
    return np.ascontiguousarray(X[:, ::-1]) if method == "c3" else np.concatenate([X[:, KM:], X[:, :KM]], axis=1)


def reverse_reps(X):
    Y = X.copy()
    for e in range(2):
        blk = Y[:, e * KM:(e + 1) * KM]
        for i in range(len(Y)):
            k = int(np.sum(np.abs(blk[i]).sum(1) > 0))
            blk[i, :k] = blk[i, :k][::-1]
    return Y


def run_seed(seed, X3, X4, y, g, ids):
    rows = []
    for tr, te in cvlib.outer_splits(y, g, seed):
        for m, X in (("c3", X3), ("c4", X4)):
            fn, _ = cvlib.fit(m, X[tr], y[tr], g[tr], seed)
            preds = {"orig": fn(X[te]), "swap": fn(swap_eyes(X[te], m))}
            if m == "c4":
                preds["rev"] = fn(reverse_reps(X[te]))
                preds["swap_rev"] = fn(reverse_reps(swap_eyes(X[te], m)))
            for k, p in preds.items():
                rows += [{"seed": seed, "method": m, "order": k, "id_record": ids[i], "y": int(y[i]), "p": float(q)} for i, q in zip(te, p)]
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--gpu", default=None, help=comparators.GPU_HELP)
    ap.add_argument("--n-jobs", type=int, default=2); a = ap.parse_args()
    comparators.set_gpu(a.gpu)
    co = cvlib.Cohort("primary")
    y = co.df["y_asym"].astype(int).to_numpy(); g = co.df["patient"].to_numpy(); ids = co.df["id_record"].to_numpy()
    X3, X4 = co.matrix("c3"), co.matrix("c4")
    oof = pd.DataFrame([r for part in Parallel(n_jobs=a.n_jobs)(delayed(run_seed)(s, X3, X4, y, g, ids) for s in config.CV_SEEDS) for r in part])
    OUT.mkdir(parents=True, exist_ok=True); oof.to_csv(OUT / "oof_symmetry.csv", index=False)
    out = {}
    for m, d in oof.groupby("method"):
        w = d.pivot_table(index=["seed", "id_record"], columns="order", values="p")
        pooled = d.groupby(["order", "id_record"]).p.mean().unstack(0).loc[ids]
        orders = list(pooled.columns)
        dsw = (w["swap"] - w["orig"]).abs()
        res = {"swap_abs_change": {"mean": float(dsw.mean()), "median": float(dsw.median()), "max": float(dsw.max())},
               "auroc": {k: metrics.auroc(y, pooled[k].to_numpy()) for k in orders},
               "auroc_symmetrized": metrics.auroc(y, pooled[orders].mean(1).to_numpy())}
        if "rev" in w:
            dr = (w["rev"] - w["orig"]).abs()
            res["replicate_reversal_abs_change"] = {"mean": float(dr.mean()), "median": float(dr.median()), "max": float(dr.max())}
        out[m] = res
    json.dump(out, open(OUT / "cnn_symmetry.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
