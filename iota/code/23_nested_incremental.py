# Copyright (c) 2026 Hoang Nhut Huynh
# Author: Hoang Nhut Huynh
# PERG-IOBA morphology models (BEAM-PERG and IOTA). Released under the MIT License.
"""Step 23: nested incremental models and VA-threshold sensitivity (Reviewer 2, R2-15 and R2-02).

S7 compared IOTA+SNR with C1+SNR, which is a replacement comparison. Here every IOTA comparison is
nested: base vs base+IOTA on the same records, outer splits, inner splits and tuning budget
(cvlib.select_and_fit, seed-averaged probabilities, patient bootstrap of the paired difference).
Bases: amplitude, amplitude+noise (log RMS / log sigma summaries of 21_snr_decomposition),
C1, C2, C1+SNR, C2+SNR.
Threshold sensitivity: the primary endpoint relabelled at |dVA| >= 0.1 and >= 0.3 logMAR
(rounded to 0.01, as in 00_prep), for amp, C1, C2, SNR, IOTA and amp+IOTA. C3/C4 are not
refitted here (fixed neural recipe, hours per run).
Exploratory, added in revision. Run after 00_prep (label fix) and 02.
Usage: python 23_nested_incremental.py --n-seeds 10 --n-jobs 8
Output: results/nested_incremental/{oof_nested.csv, nested_incremental.json}
"""
import argparse, json, importlib
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
import cvlib, metrics

OUT = Path(__file__).resolve().parent.parent / "results" / "nested_incremental"
snrdec = importlib.import_module("21_snr_decomposition")
PAIRS = [("amp", "amp+iota"), ("amp_noise", "amp_noise+iota"), ("c1", "c1+iota"),
         ("c2", "c2+iota"), ("c1+snr", "c1+snr+iota"), ("c2+snr", "c2+snr+iota")]
THR_SETS = ["amp", "c1", "c2", "snr", "iota", "amp+iota"]


def build_X(co):
    F = [snrdec.feats(r) for r in co.recs]
    blocks = {"amp": np.array([f["amp"] for f in F]), "amp_noise": np.array([f["amp_noise"] for f in F]),
              "snr": np.array([f["snr"] for f in F])}
    for m in ("c1", "c2", "iota"):
        blocks[m] = co.matrix(m)
    X = dict(blocks)
    for base, ext in PAIRS:
        X[base] = np.hstack([blocks[b] for b in base.split("+")])
        X[ext] = np.hstack([blocks[b] for b in ext.split("+")])
    X["amp+iota"] = np.hstack([blocks["amp"], blocks["iota"]])
    return X


def run_seed(seed, X, sets, y, g, ids, tag):
    cvlib.RF_N_JOBS = 1
    rows = []
    for tr, te in cvlib.outer_splits(y, g, seed):
        for v in sets:
            fn, _ = cvlib.select_and_fit(X[v][tr], y[tr], g[tr], seed)
            rows += [{"tag": tag, "seed": seed, "set": v, "id_record": ids[i], "patient": g[i], "y": int(y[i]),
                      "p": float(p)} for i, p in zip(te, fn(X[v][te]))]
    return rows


def pooled(oof, tag, sets, ids):
    d = oof[oof.tag == tag].groupby(["set", "id_record"])["p"].mean()
    return {v: d.loc[v].loc[ids].to_numpy() for v in sets}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n-seeds", type=int, default=10); ap.add_argument("--n-jobs", type=int, default=4)
    a = ap.parse_args()
    co = cvlib.Cohort("primary")
    g = co.df["patient"].to_numpy(); ids = co.df["id_record"].to_numpy()
    X = build_X(co)
    dva = co.df["dva"].abs().round(2).to_numpy()
    tasks = {"thr0.2": (sorted({s for p in PAIRS for s in p} | set(THR_SETS)), (dva >= 0.2).astype(int)),
             "thr0.1": (THR_SETS, (dva >= 0.1).astype(int)),
             "thr0.3": (THR_SETS, (dva >= 0.3).astype(int))}
    assert np.array_equal(tasks["thr0.2"][1], co.df["y_asym"].astype(int).to_numpy()), "labels differ from 00_prep"
    jobs = [delayed(run_seed)(s, X, sets, y, g, ids, tag) for tag, (sets, y) in tasks.items()
            for s in range(1, a.n_seeds + 1)]
    oof = pd.DataFrame([r for part in Parallel(n_jobs=a.n_jobs)(jobs) for r in part])
    OUT.mkdir(parents=True, exist_ok=True); oof.to_csv(OUT / "oof_nested.csv", index=False)
    out = {"n_records": int(len(ids)), "n_patients": int(len(np.unique(g))), "n_seeds": a.n_seeds}
    sets, y = tasks["thr0.2"]; P = pooled(oof, "thr0.2", sets, ids)
    out["nested"] = {}
    for base, ext in PAIRS:
        r = metrics.paired_bootstrap_auc(y, P[ext], P[base], g, n_boot=2000, seed=0)
        out["nested"][f"{ext} - {base}"] = {"auroc_base": metrics.auroc(y, P[base]), "auroc_ext": metrics.auroc(y, P[ext]),
                                            "diff": r["diff"], "ci95": r["ci95"]}
    out["threshold"] = {}
    for tag in ("thr0.1", "thr0.2", "thr0.3"):
        sets_t, y_t = tasks[tag]; P = pooled(oof, tag, [s for s in THR_SETS if s in sets_t], ids)
        out["threshold"][tag] = {"n_pos": int(y_t.sum()), "auroc": {v: metrics.auroc(y_t, P[v]) for v in P}}
        if "iota" in P and "amp" in P:
            r = metrics.paired_bootstrap_auc(y_t, P["iota"], P["amp"], g, n_boot=2000, seed=0)
            out["threshold"][tag]["iota - amp"] = {"diff": r["diff"], "ci95": r["ci95"]}
    json.dump(out, open(OUT / "nested_incremental.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
