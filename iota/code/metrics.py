# Copyright (c) 2026 Hoang Nhut Huynh
# Author: Hoang Nhut Huynh
# PERG-IOBA morphology models (BEAM-PERG and IOTA). Released under the MIT License.
"""Frozen metrics and statistical tests (plan §4). Numbers only — no plotting here."""
import numpy as np
from sklearn.metrics import roc_auc_score, brier_score_loss

import config


def auroc(y, p):
    return float(roc_auc_score(y, p))


def nll(y, p, eps=1e-12):
    p = np.clip(p, eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier(y, p):
    return float(brier_score_loss(y, p))


def ece(y, p, n_bins=config.ECE_BINS):
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    total, err = len(y), 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            err += m.sum() / total * abs(np.mean(y[m]) - np.mean(p[m]))
    return float(err)


def paired_bootstrap_auc(y, p_a, p_b, patients, n_boot=config.N_BOOTSTRAP, seed=0):
    """Patient-level paired bootstrap of AUROC(A) - AUROC(B) + permutation p (plan §4).

    Resamples patients (the unit of randomization), keeping predictions paired.
    Returns dict: diff, ci95 (percentile), p_perm (two-sided sign-flip permutation).
    """
    rng = np.random.default_rng(seed)
    patients = np.asarray(patients)
    uniq = np.unique(patients)
    groups = {u: np.flatnonzero(patients == u) for u in uniq}
    diff_obs = auroc(y, p_a) - auroc(y, p_b)

    diffs = np.empty(n_boot)
    for i in range(n_boot):
        take = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([groups[u] for u in take])
        yy = y[idx]
        if yy.min() == yy.max():          # degenerate resample: skip
            diffs[i] = np.nan
            continue
        diffs[i] = auroc(yy, p_a[idx]) - auroc(yy, p_b[idx])
    diffs = diffs[~np.isnan(diffs)]
    ci = np.percentile(diffs, [2.5, 97.5])

    # permutation: swap A/B predictions within random half of patients
    perm = np.empty(n_boot)
    for i in range(n_boot):
        swap = rng.random(len(uniq)) < 0.5
        pa, pb = p_a.copy(), p_b.copy()
        for u, s in zip(uniq, swap):
            if s:
                ix = groups[u]
                pa[ix], pb[ix] = p_b[ix], p_a[ix]
        perm[i] = auroc(y, pa) - auroc(y, pb)
    p_perm = float(np.mean(np.abs(perm) >= abs(diff_obs)))
    return {"diff": float(diff_obs), "ci95": ci.tolist(), "p_perm": p_perm,
            "n_boot_effective": int(len(diffs))}


def holm(pvals: dict, alpha=config.ALPHA):
    """Holm step-down over named p-values -> dict name -> reject(bool)."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, stop = len(items), {}, False
    for i, (name, p) in enumerate(items):
        if not stop and p <= alpha / (m - i):
            out[name] = True
        else:
            stop = True
            out[name] = False
    return out


# ---------------------------------------------------------------- posterior quality (plan §8)
def sbc_ranks(theta_true, posterior_samples):
    """theta_true (D,), posterior_samples (S, D) -> rank per dim in [0, S]."""
    return (posterior_samples < theta_true[None, :]).sum(axis=0)


def sbc_chi2_pvalue(ranks, n_posterior, n_bins=20):
    """Uniformity chi-square p-value per parameter dim. ranks: (N_datasets, D)."""
    from scipy.stats import chisquare
    out = []
    edges = np.linspace(0, n_posterior + 1, n_bins + 1)
    for d in range(ranks.shape[1]):
        hist, _ = np.histogram(ranks[:, d], bins=edges)
        out.append(float(chisquare(hist).pvalue))
    return out


def coverage(theta_true, samples, levels=(0.5, 0.8, 0.9)):
    """Empirical central-credible-interval coverage. theta_true (N,D), samples (N,S,D)."""
    res = {}
    for lv in levels:
        lo = np.percentile(samples, (1 - lv) / 2 * 100, axis=1)
        hi = np.percentile(samples, (1 + lv) / 2 * 100, axis=1)
        res[f"cov_{int(lv*100)}"] = float(np.mean((theta_true >= lo) & (theta_true <= hi)))
    return res
