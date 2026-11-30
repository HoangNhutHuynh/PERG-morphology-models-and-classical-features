# Copyright (c) 2026 Hoang Nhut Huynh
# Author: Hoang Nhut Huynh
# PERG-IOBA morphology models (BEAM-PERG and IOTA). Released under the MIT License.
"""Step 14 — additional baselines requested by the panel review (R3-W1). Exploratory, added after
the primary analysis; reported separately from the pre-specified comparison.

  C8  Per-eye ISCEV features: N35/P50/N95 amplitudes, P50-N95 and P50-N35 amplitudes and peak
      times of each eye (ISCEV windows, comparators.components), entered as the per-feature minimum
      and maximum over the two eyes (swap-invariant, no inter-ocular differencing). Same six
      candidate classifiers and inner CV as every feature method.
  C9  MiniRocket-style random-convolution features (our dependency-free implementation of the
      MiniRocket recipe: 84 fixed length-9 kernels with weights {-1, 2}, dilations up to the
      signal length, biases from quantiles of the training-fold convolution outputs, PPV pooling)
      on three channels (right mean, left mean, right-left difference), followed by L2 logistic
      regression with C chosen by inner patient-grouped CV. Biases are fitted on the training fold
      only. This is not the reference MiniRocket package; it follows the published recipe.

Splits, seeds and seed-averaging are identical to step 04, so OOF predictions can be paired with
those of IOTA, C2 and C4 saved in results/cv/oof_primary.csv.

Outputs (results/extra_baselines/): oof_extra.csv, extra_baselines.json  (no figures)
Run:  python 14_extra_baselines.py --n-jobs 5          (C9: a few minutes per seed on CPU)
"""
import argparse
from itertools import combinations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import comparators
import config
import cvlib
import metrics
from utils import run_metadata, save_json, set_seeds

OUT = config.RESULTS_DIR / "extra_baselines"
SEED = 20261127
KEYS = ["n35_amp", "p50_amp", "n95_amp", "p50_n95", "p50_n35", "n35_lat", "p50_lat", "n95_lat"]


# ---------------------------------------------------------------- C8
def c8_features(rec):
    cR, cL = comparators.components(rec["mR"]), comparators.components(rec["mL"])
    a = np.array([cR[k] for k in KEYS])
    b = np.array([cL[k] for k in KEYS])
    return np.r_[np.minimum(a, b), np.maximum(a, b)]


# ---------------------------------------------------------------- C9 (MiniRocket-style)
KERNELS = np.array([c for c in combinations(range(9), 3)])          # 84 kernels: positions of weight 2


def _conv(x, idx, d):
    """MiniRocket kernel: weights -1 everywhere, +2 at idx (sum 0), dilation d, 'same' padding."""
    n = len(x)
    pad = 4 * d
    xp = np.pad(x, pad)
    pos = np.arange(9) * d
    win = np.stack([xp[p:p + n] for p in pos])                     # (9, n)
    w = -np.ones(9)
    w[list(idx)] = 2.0
    return w @ win


class MiniRocketStyle:
    def __init__(self, n_features=6000, seed=0):
        self.n_features, self.seed = n_features, seed

    def fit(self, X):                                               # X: (n, C, L)
        rng = np.random.default_rng(self.seed)
        n, C, L = X.shape
        max_exp = np.log2((L - 1) / 8)
        dil = np.unique(np.floor(2 ** np.linspace(0, max_exp, 8)).astype(int))
        per = max(1, self.n_features // (len(KERNELS) * len(dil)))
        self.spec = []
        for d in dil:
            for k in KERNELS:
                c = rng.integers(C)
                ex = X[rng.integers(n), c]
                out = _conv(ex, k, d)
                qs = rng.uniform(0, 1, per)
                for b in np.quantile(out, qs):
                    self.spec.append((d, tuple(k), c, float(b)))
        return self

    def transform(self, X):
        cache, feats = {}, np.empty((len(X), len(self.spec)))
        for j, (d, k, c, b) in enumerate(self.spec):
            key = (d, k, c)
            if key not in cache:
                cache[key] = np.stack([_conv(x[c], k, d) for x in X])
            feats[:, j] = np.mean(cache[key] > b, axis=1)          # PPV
        return feats


def c9_input(rec):
    return np.stack([rec["mR"], rec["mL"], rec["mR"] - rec["mL"]])


def fit_c9(Xtr, ytr, gtr, seed):
    tf = MiniRocketStyle(seed=seed).fit(Xtr)
    Ftr = tf.transform(Xtr)
    inner = StratifiedGroupKFold(config.N_INNER_FOLDS, shuffle=True, random_state=seed)
    best, best_s = None, -np.inf
    for C in (0.001, 0.01, 0.1, 1.0):
        est = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))
        s = []
        for tr, va in inner.split(Ftr, ytr, gtr):
            if len(np.unique(ytr[va])) < 2:
                continue
            m = clone(est).fit(Ftr[tr], ytr[tr])
            s.append(metrics.auroc(ytr[va], m.predict_proba(Ftr[va])[:, 1]))
        if np.mean(s) > best_s:
            best, best_s = (C, est), np.mean(s)
    model = clone(best[1]).fit(Ftr, ytr)
    return (lambda X: model.predict_proba(tf.transform(X))[:, 1]), f"logreg_C{best[0]}"


# ---------------------------------------------------------------- CV
def run_seed(seed, X8, X9, y, g, ids):
    cvlib.RF_N_JOBS = 1
    set_seeds(SEED + seed)
    rows = []
    for fold, (tr, te) in enumerate(cvlib.outer_splits(y, g, seed)):
        assert not set(g[tr]) & set(g[te])
        fn8, ch8 = cvlib.select_and_fit(X8[tr], y[tr], g[tr], seed)
        fn9, ch9 = fit_c9(X9[tr], y[tr], g[tr], seed)
        for m, fn, ch, Xm in (("c8", fn8, ch8, X8), ("c9", fn9, ch9, X9)):
            p = fn(Xm[te])
            rows += [{"seed": seed, "fold": fold, "method": m, "id_record": ids[i], "patient": g[i],
                      "y": int(y[i]), "p": float(pi), "chosen": ch} for i, pi in zip(te, p)]
        print(f"[seed {seed}] fold {fold} done", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=5)
    a = ap.parse_args()
    co = cvlib.Cohort("primary")
    y = co.df["y_asym"].astype(int).to_numpy()
    g = co.df["patient"].to_numpy()
    ids = co.df["id_record"].to_numpy()
    X8 = np.nan_to_num(np.array([c8_features(r) for r in co.recs]))
    X9 = np.array([c9_input(r) for r in co.recs])
    res = Parallel(n_jobs=a.n_jobs)(delayed(run_seed)(s, X8, X9, y, g, ids) for s in config.CV_SEEDS)
    new = pd.DataFrame([r for part in res for r in part])
    OUT.mkdir(parents=True, exist_ok=True)
    new.to_csv(OUT / "oof_extra.csv", index=False)

    old = pd.read_csv(config.RESULTS_DIR / "cv" / "oof_primary.csv", dtype={"id_record": str})
    allo = pd.concat([old[old.method.isin(["iota", "c1", "c2", "c4", "snr"])], new.astype({"id_record": str})])
    pool = allo.groupby(["method", "id_record", "patient", "y"], as_index=False)["p"].mean()

    def vec(m):
        return pool[pool.method == m].set_index("id_record").loc[ids]
    out = {"auroc_seed_averaged": {m: metrics.auroc(vec(m)["y"].to_numpy(), vec(m)["p"].to_numpy())
                                   for m in ["iota", "c1", "c2", "c4", "snr", "c8", "c9"]},
           "paired": {}}
    for a_, b_ in (("iota", "c8"), ("iota", "c9"), ("c8", "c2"), ("c9", "c4")):
        A, B = vec(a_), vec(b_)
        out["paired"][f"{a_}_minus_{b_}"] = metrics.paired_bootstrap_auc(
            A["y"].to_numpy(), A["p"].to_numpy(), B["p"].to_numpy(), A["patient"].to_numpy(), seed=SEED)
    out["meta"] = run_metadata(SEED, {"exploratory": True, "c9": "MiniRocket-style, 84 kernels x dilations, PPV"})
    save_json(out, OUT / "extra_baselines.json")
    print(out["auroc_seed_averaged"])
    print({k: (round(v["diff"], 3), np.round(v["ci95"], 3).tolist(), v["p_perm"]) for k, v in out["paired"].items()})


if __name__ == "__main__":
    main()
