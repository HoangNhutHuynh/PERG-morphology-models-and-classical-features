# Copyright (c) 2026 Hoang Nhut Huynh
# Author: Hoang Nhut Huynh
# PERG-IOBA morphology models (BEAM-PERG and IOTA). Released under the MIT License.
"""Shared evaluation machinery for steps 04/05 (plan §5, §6, §9).

Method names: iota, iota_a1..iota_a7 (ablations, plan §7), c1..c6 (comparators, plan §6).
Every method is fitted with the same outer split, seed and tuning budget; fit() returns a
predict function so step 05 can re-predict on perturbed inputs with the trained model.
"""
import json

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import comparators
import config
import data
import iota_op
import metrics

NEURAL = ("c3", "c4")
ESTIMATOR_OF = {"iota": "full", "iota_a1": "full", "iota_a2": "a2_one_way",
                "iota_a3": "a3_warp_only", "iota_a4": "a4_gain_only",
                "iota_a5": "a5_mean_phase_only", "iota_a6": "a6_no_detrend", "iota_a7": "full",
                "iota_snr": "full"}
COMPARATORS = ["c1", "c2", "c3", "c4", "c5", "c6"]
ABLATIONS = [f"iota_a{i}" for i in range(1, 8)]
S7_METHODS = ["snr", "c7", "iota_snr"]     # SNR-confound check (pre-specified before any non-pilot run)


def load_hparams():
    fp = config.RESULTS_DIR / "hparams" / "iota_hparams.json"
    if not fp.exists():
        raise SystemExit("run 01_select_hparams.py first (hyperparameters are frozen there)")
    return json.loads(fp.read_text(encoding="utf-8"))


def make_rec(phases, sigma=(np.nan, np.nan)):
    """Record representation shared by all methods (raw phases + detrended means/stack).
    sigma = (sigma_RE, sigma_LE) from 00_prep (needed only by the S7 SNR features)."""
    R, L = phases["RE"], phases["LE"]
    stack = np.zeros((2 * config.K_MAX, config.N_SAMPLES))
    for e, P in enumerate((R, L)):
        k = min(len(P), config.K_MAX)
        stack[e * config.K_MAX: e * config.K_MAX + k] = data.detrend(P[:k])
    return {"R": R, "L": L, "mR": data.detrend(R.mean(0)), "mL": data.detrend(L.mean(0)),
            "stack": stack, "sR": float(sigma[0]), "sL": float(sigma[1])}


def snr_features(rec):
    """S7: swap-invariant SNR summary. Per eye log(RMS(mean wave) / sigma)."""
    # sigma > 0 is guaranteed by 00_prep (identical replicates -> pooled); floor rms against log(0)
    lr = np.log(max(np.sqrt(np.mean(rec["mR"] ** 2)), 1e-6) / rec["sR"])
    ll = np.log(max(np.sqrt(np.mean(rec["mL"] ** 2)), 1e-6) / rec["sL"])
    return np.array([min(lr, ll), max(lr, ll), abs(lr - ll), 0.5 * (lr + ll)])


def featurize(method, rec, hp, cache=None, signed=False):
    """One feature row. cache=(v, r_hat) from step 02; None -> re-estimate (perturbed inputs)."""
    if method == "snr":
        return snr_features(rec)
    if method == "c7":
        return np.r_[featurize("c1", rec, hp), snr_features(rec)]
    if method == "iota_snr":
        return np.r_[featurize("iota", rec, hp, cache=cache), snr_features(rec)]
    if method.startswith("iota"):
        if cache is None:
            est = iota_op.estimate(rec["R"], rec["L"], hp, ESTIMATOR_OF[method])
            v, r = est["v"], est["r_hat"]
        else:
            v, r = cache
        fvar = "a1_raw_coords" if method == "iota_a1" else "full"
        if signed:
            return iota_op.feature_vector(v, r, hp, fvar, signed=True, use_norm=False, use_resid=False)
        return iota_op.feature_vector(v, r, hp, fvar, use_resid=(method != "iota_a7"))
    mR, mL = rec["mR"], rec["mL"]
    if method == "c1":
        return comparators.c1_features(mR, mL, signed=signed)
    if method == "c2":
        return comparators.c2_features(mR, mL)
    if method == "c5":
        return comparators.c5_dtw(mR, mL)
    if method == "c6":
        return comparators.c6_srvf(mR, mL)
    if method == "c3":
        return np.stack([mR, mL])
    if method == "c4":
        return rec["stack"]
    raise SystemExit(f"unknown method {method}")


class Cohort:
    """Eligible records ('primary' or 'ovh') with cached operator estimates (step 02)."""

    def __init__(self, which="primary"):
        rec = pd.read_csv(config.RESULTS_DIR / "prep" / "records.csv", dtype={"id_record": str})
        col = "eligible_primary" if which == "primary" else "eligible_ovh"
        self.df = rec[rec[col]].reset_index(drop=True)
        self.hp = load_hparams()
        self.recs = [make_rec(data.load_record(r.id_record)[0], (r.sigma_RE, r.sigma_LE))
                     for r in self.df.itertuples()]
        self._ops = {}

    def op_cache(self, method, rid):
        var = ESTIMATOR_OF[method]
        if var not in self._ops:
            fp = config.RESULTS_DIR / "operators" / f"{var}.csv"
            if not fp.exists():
                raise SystemExit(f"missing {fp}: run 02_estimate_operators.py")
            self._ops[var] = pd.read_csv(fp, dtype={"id_record": str}).set_index("id_record")
        row = self._ops[var].loc[rid]
        vcols = [c for c in row.index if c.startswith("v_")]
        return row[vcols].to_numpy(dtype=float), float(row["r_hat"])

    def matrix(self, method, signed=False):
        rows = []
        for rid, rec in zip(self.df["id_record"], self.recs):
            cache = self.op_cache(method, rid) if method.startswith("iota") else None
            rows.append(featurize(method, rec, self.hp, cache=cache, signed=signed))
        X = np.array(rows, dtype=float)
        return X if method in NEURAL else np.nan_to_num(X)


# ---------------------------------------------------------------- splitting / fitting
def outer_splits(y, groups, seed):
    return StratifiedGroupKFold(config.N_OUTER_FOLDS, shuffle=True,
                                random_state=seed).split(np.zeros(len(y)), y, groups)


RF_N_JOBS = -1                # set to 1 inside parallel CV workers (04 --n-jobs)


def feature_candidates(seed):
    """Same candidate set (6 configs <= TUNING_BUDGET) for every feature-based method."""
    cands = [(f"logreg_C{c}", make_pipeline(StandardScaler(),
              LogisticRegression(C=c, max_iter=5000))) for c in (0.01, 0.1, 1.0, 10.0)]
    cands += [("gbdt", GradientBoostingClassifier(random_state=seed)),
              ("rf", RandomForestClassifier(n_estimators=500, random_state=seed, n_jobs=RF_N_JOBS))]
    return cands[: config.TUNING_BUDGET]


def select_and_fit(X, y, groups, seed):
    inner = StratifiedGroupKFold(config.N_INNER_FOLDS, shuffle=True, random_state=seed)
    best, best_score = None, -np.inf
    for name, est in feature_candidates(seed):
        aucs = []
        for tr, va in inner.split(X, y, groups):
            if len(np.unique(y[tr])) < 2 or len(np.unique(y[va])) < 2:
                continue
            m = clone(est).fit(X[tr], y[tr])
            aucs.append(metrics.auroc(y[va], m.predict_proba(X[va])[:, 1]))
        score = np.mean(aucs) if aucs else -np.inf
        if score > best_score:
            best, best_score = (name, est), score
    model = clone(best[1]).fit(X, y)
    return (lambda Xn: model.predict_proba(Xn)[:, 1]), best[0]


def fit(method, Xtr, ytr, gtr, seed):
    """Returns (predict_fn, chosen_config_name)."""
    if method == "c3":
        return comparators.train_torch_classifier(comparators.make_siamese(seed), Xtr, ytr, seed), "siamese"
    if method == "c4":
        return comparators.train_torch_classifier(comparators.make_stacked_cnn(seed), Xtr, ytr, seed), "stacked_cnn"
    return select_and_fit(Xtr, ytr, gtr, seed)


def fit_direction(Xs, ydir):
    """S1: logistic without intercept on antisymmetric features (swap flips the prediction)."""
    m = LogisticRegression(C=1.0, fit_intercept=False, max_iter=5000)
    sc = StandardScaler(with_mean=False).fit(Xs)
    m.fit(sc.transform(Xs), ydir)
    return lambda Xn: m.predict_proba(sc.transform(Xn))[:, 1]
