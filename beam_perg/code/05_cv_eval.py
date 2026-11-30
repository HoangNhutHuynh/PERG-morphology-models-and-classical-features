# Copyright (c) 2026 Hoang Nhut Huynh
# Author: Hoang Nhut Huynh
# PERG-IOBA morphology models (BEAM-PERG and IOTA). Released under the MIT License.
"""Step 05 — primary evaluation: nested patient-grouped CV, BEAM vs B1-B5 (plan §4-§6).

Protocol (frozen): outer 5-fold grouped by patient cluster x 10 seeds; inner 5-fold model
selection (budget <= TUNING_BUDGET); pilot patients excluded from primary eval (plan §3.3);
record-level predictions; per-eye baselines average the two eyes' probabilities.

Run:  python 05_cv_eval.py --methods beam b1 b2 b2plus b3 b4 b5 --tag full
      python 05_cv_eval.py --methods beam --tag a2_no_equivariance     # ablation rows
Outputs (results/cv/<tag>/): oof_predictions.csv, cv_metrics.csv, stats_comparisons.json
Verify: every (seed, task, method) has one prediction per eligible record; no patient appears
in both train and test of any fold (asserted); metrics finite.
"""
import argparse
import itertools

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import baselines
import config
import data
import metrics
from utils import run_metadata, save_json, set_seeds

SEED0 = 505


# ---------------------------------------------------------------- representations (computed once)
def build_inputs(df, tag):
    """Per-record inputs for every method. Index aligned with df rows."""
    mean_eye = {"RE": [], "LE": []}
    stacked = []  # B2+: (2*MAX_PHASES, 255) channels
    for rid in df["id_record"]:
        phases, _ = data.load_record(rid)
        ch = np.zeros((2 * config.MAX_PHASES, config.N_SAMPLES), np.float32)
        for e, eye in enumerate(("RE", "LE")):
            if phases[eye].shape[0]:
                mean_eye[eye].append(phases[eye].mean(axis=0))
                k = min(phases[eye].shape[0], config.MAX_PHASES)
                ch[e * config.MAX_PHASES: e * config.MAX_PHASES + k] = phases[eye][:k]
            else:
                mean_eye[eye].append(np.zeros(config.N_SAMPLES, np.float32))
        stacked.append(ch)
    inputs = {
        "mean_RE": np.stack(mean_eye["RE"]),
        "mean_LE": np.stack(mean_eye["LE"]),
        "stacked": np.stack(stacked),
    }
    feat_fp = config.RESULTS_DIR / "posteriors" / tag / "features.csv"
    if feat_fp.exists():
        pf = pd.read_csv(feat_fp, dtype={"id_record": str}).set_index("id_record")
        inputs["beam_features"] = pf.reindex(df["id_record"]).reset_index(drop=True)
    return inputs


def beam_matrix(inputs, point_estimate_only=False):
    pf = inputs["beam_features"]
    cols = [c for c in pf.columns if c.endswith("_mean")] if point_estimate_only else list(pf.columns)
    return pf[cols].to_numpy(dtype=np.float32)


# ---------------------------------------------------------------- method registry
def inner_select(cands, X, y, groups, seed):
    """Pick the candidate with best inner-CV AUROC. cands: list[(name, sklearn_est)]."""
    gkf = GroupKFold(n_splits=config.N_INNER_FOLDS)
    best = (None, -np.inf)
    for name, est in cands[: config.TUNING_BUDGET]:
        aucs = []
        for tr, va in gkf.split(X, y, groups):
            if len(np.unique(y[va])) < 2 or len(np.unique(y[tr])) < 2:
                continue
            from sklearn.base import clone
            m = clone(est).fit(X[tr], y[tr])
            aucs.append(metrics.auroc(y[va], m.predict_proba(X[va])[:, 1]))
        score = np.mean(aucs) if aucs else -np.inf
        if score > best[1]:
            best = ((name, est), score)
    return best[0]


def sk_fit_predict(cands, Xtr, ytr, gtr, Xte, seed):
    from sklearn.base import clone
    name, est = inner_select(cands, Xtr, ytr, gtr, seed)
    m = clone(est).fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1], name


def feature_cands(seed):
    cands = [(f"logreg_C{c}", make_pipeline(StandardScaler(),
             LogisticRegression(C=c, max_iter=2000))) for c in (0.01, 0.1, 1, 10)]
    cands += [("gbdt", GradientBoostingClassifier(random_state=seed))]
    return cands


def run_method(method, inputs, tr, te, y, groups, seed, flags_tag):
    """Return test-fold probabilities for one method. tr/te are row indices."""
    ytr, gtr = y[tr], groups[tr]
    if method == "beam":
        X = beam_matrix(inputs, point_estimate_only=("a6" in flags_tag))
        return sk_fit_predict(feature_cands(seed), X[tr], ytr, gtr, X[te], seed)
    if method == "b1":
        probs = []
        for eye in ("RE", "LE"):
            F = np.array([list(baselines.features_b1(w).values()) for w in inputs[f"mean_{eye}"]])
            F = np.nan_to_num(F)
            p, _ = sk_fit_predict(baselines.b1_classifiers(seed), F[tr], ytr, gtr, F[te], seed)
            probs.append(p)
        return np.mean(probs, axis=0), "b1_eyemean"
    if method in ("b2", "b2plus"):
        if method == "b2":
            probs = []
            for eye in ("RE", "LE"):
                X = inputs[f"mean_{eye}"][:, None, :]
                pred = baselines.train_torch_classifier(
                    baselines.make_cnn(1, seed), X[tr], ytr, seed)
                probs.append(pred(X[te]))
            return np.mean(probs, axis=0), "b2_eyemean"
        X = inputs["stacked"]
        pred = baselines.train_torch_classifier(
            baselines.make_cnn(X.shape[1], seed), X[tr], ytr, seed)
        return pred(X[te]), "b2plus"
    if method == "b3":
        probs = []
        for eye in ("RE", "LE"):
            X = inputs[f"mean_{eye}"]
            enc, dec = baselines.make_autoencoder(seed)
            embed = baselines.train_autoencoder(enc, dec, X[tr], seed)
            Z_tr, Z_te = embed(X[tr]), embed(X[te])
            p, _ = sk_fit_predict(feature_cands(seed), Z_tr, ytr, gtr, Z_te, seed)
            probs.append(p)
        return np.mean(probs, axis=0), "b3_eyemean"
    if method == "b4":
        probs = []
        for eye in ("RE", "LE"):
            F = np.stack([baselines.fmm_fit(w) for w in inputs[f"mean_{eye}"]])
            F = np.nan_to_num(F)
            p, _ = sk_fit_predict(feature_cands(seed), F[tr], ytr, gtr, F[te], seed)
            probs.append(p)
        return np.mean(probs, axis=0), "b4_eyemean"
    if method == "b5":
        probs = []
        for eye in ("RE", "LE"):
            X = inputs[f"mean_{eye}"][:, None, :]
            pred = baselines.train_torch_classifier(baselines.make_tst(seed), X[tr], ytr, seed)
            probs.append(pred(X[te]))
        return np.mean(probs, axis=0), "b5_eyemean"
    raise SystemExit(f"unknown method {method}")


# ---------------------------------------------------------------- main loop
def main(methods, tag="full", figures=False):
    df = data.load_participants()
    df["patient"] = data.patient_clusters(df)
    pilot = set((config.RESULTS_DIR / "prep" / "pilot_ids.txt").read_text().split())
    pilot_patients = set(df.loc[df["id_record"].isin(pilot), "patient"])
    eligible = ~df["patient"].isin(pilot_patients)          # plan §3.3
    df_e = df.loc[eligible].reset_index(drop=True)
    inputs = build_inputs(df_e, tag)
    tasks = data.task_masks(df_e)
    groups_all = df_e["patient"].to_numpy()

    oof_rows = []
    for seed in config.CV_SEEDS:
        set_seeds(SEED0 + seed)
        for task_name, (mask, y_task) in tasks.items():
            idx = np.flatnonzero(mask)
            y, groups = y_task[idx].astype(int), groups_all[idx]
            gkf = GroupKFold(n_splits=config.N_OUTER_FOLDS)
            for fold, (tr_i, te_i) in enumerate(gkf.split(idx, y, groups)):
                tr, te = idx[tr_i], idx[te_i]
                assert not set(groups_all[tr]) & set(groups_all[te]), "patient leakage!"
                y_full = y_task.astype(int)
                for method in methods:
                    p, chosen = run_method(method, inputs, tr, te, y_full, groups_all, seed, tag)
                    for j, row in enumerate(te):
                        oof_rows.append({"seed": seed, "task": task_name, "method": method,
                                         "fold": fold, "id_record": df_e.loc[row, "id_record"],
                                         "patient": groups_all[row],
                                         "y": int(y_task[row]), "p": float(p[j]),
                                         "chosen": chosen})
    oof = pd.DataFrame(oof_rows)
    out = config.RESULTS_DIR / "cv" / tag
    out.mkdir(parents=True, exist_ok=True)
    oof.to_csv(out / "oof_predictions.csv", index=False)

    # ---- aggregate metrics per (task, method): mean ± sd over seeds
    rows = []
    for (task, method), g in oof.groupby(["task", "method"]):
        per_seed = []
        for s, gs in g.groupby("seed"):
            per_seed.append({"auroc": metrics.auroc(gs["y"].to_numpy(), gs["p"].to_numpy()),
                             "ece": metrics.ece(gs["y"].to_numpy(), gs["p"].to_numpy()),
                             "brier": metrics.brier(gs["y"].to_numpy(), gs["p"].to_numpy()),
                             "nll": metrics.nll(gs["y"].to_numpy(), gs["p"].to_numpy())})
        ps = pd.DataFrame(per_seed)
        rows.append({"task": task, "method": method,
                     **{f"{m}_mean": ps[m].mean() for m in ps.columns},
                     **{f"{m}_sd": ps[m].std() for m in ps.columns}})
    pd.DataFrame(rows).to_csv(out / "cv_metrics.csv", index=False)

    # ---- frozen primary stats: BEAM vs each baseline, two co-primaries, Holm (plan §4)
    stats = {}
    if "beam" in methods:
        pooled = oof.groupby(["task", "method", "id_record", "patient", "y"],
                             as_index=False)["p"].mean()   # mean over seeds -> one p per record
        for base in [m for m in methods if m != "beam"]:
            stats[base] = {}
            for task in ("normal_vs_abnormal", "ovh_macro"):
                if task == "ovh_macro":
                    diffs = []
                    for t in [t for t in tasks if t.startswith("ovh_")]:
                        a = pooled.query("task==@t and method=='beam'").sort_values("id_record")
                        b = pooled.query("task==@t and method==@base").sort_values("id_record")
                        if len(a) and len(a) == len(b):
                            diffs.append(metrics.paired_bootstrap_auc(
                                a["y"].to_numpy(), a["p"].to_numpy(), b["p"].to_numpy(),
                                a["patient"].to_numpy(), seed=SEED0))
                    stats[base][task] = diffs
                else:
                    a = pooled.query("task==@task and method=='beam'").sort_values("id_record")
                    b = pooled.query("task==@task and method==@base").sort_values("id_record")
                    if len(a) and len(a) == len(b):
                        stats[base][task] = metrics.paired_bootstrap_auc(
                            a["y"].to_numpy(), a["p"].to_numpy(), b["p"].to_numpy(),
                            a["patient"].to_numpy(), seed=SEED0)
    save_json({"tag": tag, "methods": methods, "stats_beam_vs_baselines": stats,
               "noninferiority_delta": config.NONINFERIORITY_DELTA,
               "meta": run_metadata(SEED0, {"methods": methods, "tag": tag})},
              out / "stats_comparisons.json")
    print(f"saved CV results -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=["beam", "b1", "b2", "b2plus", "b3", "b4", "b5"])
    ap.add_argument("--tag", default="full", help="posterior/NPE tag (ablation runs use their tag)")
    ap.add_argument("--figures", action="store_true")
    main(**vars(ap.parse_args()))
