# Copyright (c) 2026 Hoang Nhut Huynh
# Author: Hoang Nhut Huynh
# PERG-IOBA morphology models (BEAM-PERG and IOTA). Released under the MIT License.
"""S3 check requested in review: does response amplitude alone match the classical waveform
features (B1) in the six one-versus-healthy tasks?

Feature sets (same cohort 'ovh', same seeds and patient-grouped nested CV as 04_cv_eval S3):
  amp   : 4 swap-invariant summaries (min, max, |diff|, mean over eyes) of log RMS of the
          drift-free mean waveform (as in 21_snr_decomposition)
  iota  : IOTA operator features alone
B1 and B1+IOTA predictions are reused from results/cv/oof_s3.csv (identical splits: outer
splits depend only on task labels, patient groups and seed), so comparisons are paired.

Usage:  python 22_s3_amplitude.py --n-jobs 8
Output: results/s3_amplitude/oof_s3_amp.csv, s3_amplitude.json (metrics only, no figures)
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
import config, cvlib, metrics

R = Path(__file__).resolve().parent.parent / "results"
OUT = R / "s3_amplitude"
N_BOOT, SEED0 = 2000, 444


def amp_feats(rec):
    lr = np.log(max(np.sqrt(np.mean(rec["mR"] ** 2)), 1e-6))
    ll = np.log(max(np.sqrt(np.mean(rec["mL"] ** 2)), 1e-6))
    return [min(lr, ll), max(lr, ll), abs(lr - ll), 0.5 * (lr + ll)]


def task_seed(lbl, seed, X, labels, is_normal, g_all, ids):
    cvlib.RF_N_JOBS = 1
    idx = np.flatnonzero((labels == lbl) | is_normal)
    y = (labels[idx] == lbl).astype(int)
    g = g_all[idx]
    rows = []
    for tr, te in cvlib.outer_splits(y, g, seed):
        for name, Xm in X.items():
            fn, _ = cvlib.select_and_fit(Xm[idx][tr], y[tr], g[tr], seed)
            rows += [{"task": lbl, "seed": seed, "set": name, "id_record": ids[idx[i]],
                      "patient": g[i], "y": int(y[i]), "p": float(q)} for i, q in zip(te, fn(Xm[idx][te]))]
    print(f"{lbl} seed {seed} done", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n-jobs", type=int, default=4); a = ap.parse_args()
    co = cvlib.Cohort("ovh"); df = co.df
    X = {"amp": np.array([amp_feats(r) for r in co.recs], float), "iota": co.matrix("iota")}
    args = (X, df["label"].to_numpy(), df["is_normal"].to_numpy(), df["patient"].to_numpy(), df["id_record"].to_numpy())
    res = Parallel(n_jobs=a.n_jobs)(delayed(task_seed)(lbl, s, *args) for lbl in config.OVH_TASKS for s in config.CV_SEEDS)
    new = pd.DataFrame([r for part in res for r in part])
    OUT.mkdir(parents=True, exist_ok=True); new.to_csv(OUT / "oof_s3_amp.csv", index=False)
    old = pd.read_csv(R / "cv" / "oof_s3.csv", dtype={"id_record": str})
    new["id_record"] = new["id_record"].astype(str)
    oof = pd.concat([old, new], ignore_index=True)
    pool = oof.groupby(["task", "set", "id_record", "patient", "y"], as_index=False)["p"].mean()
    out = {"auroc": {}, "paired": {}}
    for lbl, gt in pool.groupby("task"):
        P = {s: d.sort_values("id_record") for s, d in gt.groupby("set")}
        ref = P["b1"]
        for s in P: assert (P[s]["id_record"].to_numpy() == ref["id_record"].to_numpy()).all(), (lbl, s)
        y, g = ref["y"].to_numpy(), ref["patient"].to_numpy()
        out["auroc"][lbl] = {"n": int(len(y)), "n_pos": int(y.sum()),
                             **{s: float(roc_auc_score(y, P[s]["p"])) for s in P}}
        out["paired"][lbl] = {}
        for A_, B_ in [("amp", "b1"), ("iota", "b1"), ("amp", "iota")]:
            r = metrics.paired_bootstrap_auc(y, P[A_]["p"].to_numpy(), P[B_]["p"].to_numpy(), g, n_boot=N_BOOT, seed=SEED0)
            out["paired"][lbl][f"{A_}-{B_}"] = {"diff": r["diff"], "ci95": r["ci95"], "p_perm": r["p_perm"]}
    out["macro"] = {s: float(np.mean([v[s] for v in out["auroc"].values()])) for s in ["b1", "b1+iota", "amp", "iota"]}
    json.dump(out, open(OUT / "s3_amplitude.json", "w"), indent=1)
    print("task                          n  pos   B1   B1+IOTA  amp   iota | amp-B1 [95% CI]")
    for lbl, v in out["auroc"].items():
        d = out["paired"][lbl]["amp-b1"]
        print(f"{lbl:28s} {v['n']:4d} {v['n_pos']:4d} {v['b1']:.3f} {v['b1+iota']:.3f} {v['amp']:.3f} {v['iota']:.3f} | "
              f"{d['diff']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]")
    print("macro:", {k: round(v, 3) for k, v in out["macro"].items()})


if __name__ == "__main__":
    main()
