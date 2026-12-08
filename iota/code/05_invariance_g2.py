# Copyright (c) 2026 Hoang Nhut Huynh
# Author: Hoang Nhut Huynh
# PERG-IOBA morphology models (BEAM-PERG and IOTA). Released under the MIT License.
"""Step 05 — G2 invariance experiment (plan §8 G2, claim C3, H1b part b).

Trained models (outer folds of CV seed 1, same fitting as step 04) predict each test record
before and after a COMMON nuisance applied to both eyes' raw phases:
  (i)   constant gain c in G2_GAINS                      -> Proposition 1: IOTA |dp| < 1e-3
  (ii)  smooth gain field 1 +- 0.2 * x(t), x in [-1, 1]
  (iii) latency shift +-3 ms, time stretch 0.95 / 1.05   -> Proposition 3: first-order, grows with ||v||
IOTA re-estimates the operator on the perturbed record; comparators recompute their inputs.
Stats: patient-level bootstrap CI of mean(|dp|_IOTA - |dp|_C) for C1 and C3 per condition;
Spearman(|dp|_IOTA, ||v||) for (ii)/(iii).

Outputs (results/invariance/): g2_predictions.csv, g2_summary.json
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import config
import comparators
import cvlib
import data
from utils import run_metadata, save_json, set_seeds

OUT = config.RESULTS_DIR / "invariance"
SEED = 1                      # CV seed whose outer folds are used (frozen)
METHODS = ["iota"] + cvlib.COMPARATORS
T = data.T_MS


def conditions():
    c = [("gain", g) for g in config.G2_GAINS]
    c += [("field", +config.G2_FIELD_AMP), ("field", -config.G2_FIELD_AMP)]
    c += [("shift", s) for s in config.G2_SHIFTS_MS]
    c += [("stretch", s) for s in config.G2_STRETCHES]
    return c


def perturb(P, kind, val):
    """Common nuisance on raw zero-referenced phases P (K, N); keeps P[:, 0] == 0."""
    if kind == "gain":
        return P * val
    if kind == "field":
        return P * (1.0 + val * data.X_UNIT)
    if kind == "shift":
        return np.stack([np.interp(T - val, T, p, left=0.0) for p in P])
    if kind == "stretch":
        return np.stack([np.interp(T / val, T, p, left=0.0, right=p[-1]) for p in P])
    raise ValueError(kind)


def boot_mean_diff(a, b, patients, n_boot, seed):
    rng = np.random.default_rng(seed)
    pats = np.asarray(patients)
    uniq = np.unique(pats)
    groups = [np.flatnonzero(pats == u) for u in uniq]
    d = np.asarray(a) - np.asarray(b)
    stats = [d[np.concatenate([groups[i] for i in rng.integers(0, len(uniq), len(uniq))])].mean()
             for _ in range(n_boot)]
    return {"mean_diff": float(d.mean()), "ci95": np.percentile(stats, [2.5, 97.5]).tolist()}


def main(figures=False):
    set_seeds(SEED)
    co = cvlib.Cohort("primary")
    df = co.df
    y = df["y_asym"].astype(int).to_numpy()
    g = df["patient"].to_numpy()
    X = {m: co.matrix(m) for m in METHODS}
    vnorm = np.linalg.norm(np.array([co.op_cache("iota", r)[0] for r in df["id_record"]]), axis=1)
    rows = []
    for fold, (tr, te) in enumerate(cvlib.outer_splits(y, g, SEED)):
        assert not set(g[tr]) & set(g[te])
        fns = {m: cvlib.fit(m, X[m][tr], y[tr], g[tr], SEED)[0] for m in METHODS}
        p0 = {m: fns[m](X[m][te]) for m in METHODS}
        for kind, val in conditions():
            recs_p = [cvlib.make_rec({"RE": perturb(co.recs[i]["R"], kind, val),
                                      "LE": perturb(co.recs[i]["L"], kind, val)}) for i in te]
            for m in METHODS:
                Xp = np.array([cvlib.featurize(m, r, co.hp) for r in recs_p], dtype=float)
                if m not in cvlib.NEURAL:
                    Xp = np.nan_to_num(Xp)
                p1 = fns[m](Xp)
                rows += [{"fold": fold, "method": m, "kind": kind, "value": val,
                          "id_record": df["id_record"].iat[i], "patient": g[i], "norm_v": vnorm[i],
                          "p0": float(a), "p1": float(b), "abs_dp": float(abs(b - a))}
                         for i, a, b in zip(te, p0[m], p1)]
            print(f"fold {fold} {kind} {val} done")
    res = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT / "g2_predictions.csv", index=False)

    summary = {"mean_abs_dp": {}, "max_abs_dp": {}, "iota_vs": {}, "prop3_spearman": {}}
    for (kind, val), gk in res.groupby(["kind", "value"]):
        key = f"{kind}_{val}"
        summary["mean_abs_dp"][key] = gk.groupby("method")["abs_dp"].mean().to_dict()
        summary["max_abs_dp"][key] = gk.groupby("method")["abs_dp"].max().to_dict()
        gi = gk[gk.method == "iota"].sort_values("id_record")
        for c in ("c1", "c3"):
            gc = gk[gk.method == c].sort_values("id_record")
            summary["iota_vs"].setdefault(key, {})[c] = boot_mean_diff(
                gi["abs_dp"], gc["abs_dp"], gi["patient"], config.N_BOOTSTRAP, SEED)
        if kind != "gain":
            rho, p = spearmanr(gi["abs_dp"], gi["norm_v"])
            summary["prop3_spearman"][key] = {"rho": float(rho), "p": float(p)}
    gain_max = res[(res.kind == "gain") & (res.method == "iota")]["abs_dp"].max()
    summary["prop1_pass_(iota_gain_max_abs_dp<tol)"] = bool(gain_max < config.G2_EXACT_TOL)
    summary["iota_gain_max_abs_dp"] = float(gain_max)
    save_json({**summary, "meta": run_metadata(SEED, {"conditions": conditions(), "hp": co.hp})},
              OUT / "g2_summary.json")
    print("Prop. 1 pass:", summary["prop1_pass_(iota_gain_max_abs_dp<tol)"],
          f"(max |dp| = {gain_max:.2e})")

    if figures:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        config.FIGS_DIR.mkdir(parents=True, exist_ok=True)
        tab = res.groupby(["kind", "method"])["abs_dp"].mean().unstack()
        ax = tab.plot.bar(figsize=(6, 3), logy=True)
        ax.set_ylabel("mean |dp|")
        ax.figure.savefig(config.FIGS_DIR / "g2_invariance.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--figures", action="store_true", help="also save PNG figures (off by default)")
    ap.add_argument("--gpu", default=None, help=comparators.GPU_HELP)
    args = vars(ap.parse_args())
    comparators.set_gpu(args.pop("gpu"))
    main(**args)
