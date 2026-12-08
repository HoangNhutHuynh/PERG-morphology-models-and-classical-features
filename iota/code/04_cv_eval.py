# Copyright (c) 2026 Hoang Nhut Huynh
# Author: Hoang Nhut Huynh
# PERG-IOBA morphology models (BEAM-PERG and IOTA). Released under the MIT License.
"""Step 04 — primary + secondary evaluation (plan §5, §6, §7, §9). Frozen protocol:

Primary: AUROC of y = 1[|dVA| >= 0.2 logMAR], record level, out-of-fold, outer
StratifiedGroupKFold(5, shuffle, seed) x 10 seeds grouped by patient, inner 5-fold selection
(<= TUNING_BUDGET configs, identical candidates for every feature method). Pilot patients excluded.
Stats: seed-averaged predictions -> patient-level paired bootstrap (10,000) + sign-flip
permutation, IOTA vs each comparator C1–C6, Holm over the 6 comparisons (H1); non-inferiority vs
the best comparator with margin delta (H1b part a); ablations IOTA vs A1–A7 (CIs, no Holm).
Secondary: S1 direction (balanced accuracy among positives), S2 Spearman(score, |dVA|),
S4 calibration (ECE/Brier/NLL), S5 unilateral eye identification (k/n), S3 OVH incremental value.
S7 (added 2026-11-23 after the pilot gate, before any non-pilot run): SNR-confound check.
  snr = per-eye log(RMS/sigma) summary; c7 = C1 + snr; iota_snr = IOTA + snr.
  Gate: an H1 win counts as asymmetry evidence only if iota_snr beats BOTH snr and c7
  (diff > 0, CI95 lower bound > 0).
S8 (added 2026-11-24, before step 04 ran): primary AUROC by worse-eye SNR stratum
  (>= 2 vs < 2, from 07_snr_census). Descriptive; no refit. Pre-stated expectation: real
  asymmetry information should show a larger IOTA advantage in the high-SNR stratum.

Run:  python 04_cv_eval.py                      # everything
      python 04_cv_eval.py --skip-s3            # primary/ablations/S1/S2/S4/S5 only
Outputs (results/cv/): oof_primary.csv, oof_direction.csv, cv_metrics.csv, stats_primary.json,
                       secondary.json, oof_s3.csv, s3_incremental.json
Verify: assert no patient leakage per fold (enforced); one prediction per (seed, method, record).
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import balanced_accuracy_score

import comparators
import config
import cvlib
import metrics
from utils import run_metadata, save_json, set_seeds

OUT = config.RESULTS_DIR / "cv"
SEED0 = 444
S8_THRESHOLD = 2.0            # worse-eye SNR of the mean waveform (07_snr_census, Chiến lược v2)


def per_seed_metrics(oof, key):
    rows = []
    for (m,), g in oof.groupby([key]):
        ps = []
        for _, gs in g.groupby("seed"):
            y, p = gs["y"].to_numpy(), gs["p"].to_numpy()
            ps.append({"auroc": metrics.auroc(y, p), "ece": metrics.ece(y, p),
                       "brier": metrics.brier(y, p), "nll": metrics.nll(y, p)})
        ps = pd.DataFrame(ps)
        rows.append({key: m, **{f"{c}_mean": ps[c].mean() for c in ps},
                     **{f"{c}_sd": ps[c].std() for c in ps}})
    return pd.DataFrame(rows)


def pooled(oof, keys):
    return oof.groupby(keys + ["id_record", "patient", "y"], as_index=False)["p"].mean()


def compare(pool, a, b, key="method", seed=SEED0):
    A = pool[pool[key] == a].sort_values("id_record")
    Bm = pool[pool[key] == b].sort_values("id_record")
    assert (A["id_record"].to_numpy() == Bm["id_record"].to_numpy()).all()
    return metrics.paired_bootstrap_auc(A["y"].to_numpy(), A["p"].to_numpy(), Bm["p"].to_numpy(),
                                        A["patient"].to_numpy(), seed=seed)


# ---------------------------------------------------------------- primary
def _worker_init(parallel):
    """Avoid CPU oversubscription when seeds run in parallel (results unchanged for sklearn;
    torch CPU float order may differ at ~1e-7 for C3/C4)."""
    if parallel:
        cvlib.RF_N_JOBS = 1
        try:
            import torch
            torch.set_num_threads(1)
        except ImportError:
            pass


def _primary_seed(seed, methods, X, Xdir, y, g, ids, ydir, parallel):
    import time
    _worker_init(parallel)
    set_seeds(SEED0 + seed)
    t0 = time.time()
    rows, drows = [], []
    for fold, (tr, te) in enumerate(cvlib.outer_splits(y, g, seed)):
        if fold:
            print(f"[seed {seed}] fold {fold}/{config.N_OUTER_FOLDS} done "
                  f"({(time.time() - t0) / 60:.1f} min)", flush=True)
        assert not set(g[tr]) & set(g[te]), "patient leakage!"
        for m in methods:
            fn, chosen = cvlib.fit(m, X[m][tr], y[tr], g[tr], seed)
            p = fn(X[m][te])
            rows += [{"seed": seed, "fold": fold, "method": m, "id_record": ids[i],
                      "patient": g[i], "y": int(y[i]), "p": float(pi), "chosen": chosen}
                     for i, pi in zip(te, p)]
        pos_tr = tr[y[tr] == 1]
        for m, Xd in Xdir.items():
            fn = cvlib.fit_direction(Xd[pos_tr], ydir[pos_tr])
            pd_ = fn(Xd[te])
            drows += [{"seed": seed, "method": m, "id_record": ids[i], "p_re_worse": float(q)}
                      for i, q in zip(te, pd_)]
    print(f"[seed {seed}] all {config.N_OUTER_FOLDS} folds done ({(time.time() - t0) / 60:.1f} min)",
          flush=True)
    return rows, drows


def run_primary(methods, n_jobs=1):
    co = cvlib.Cohort("primary")
    df = co.df
    df["unilateral"] = df["unilateral"].fillna("")
    df["worse_eye"] = df["worse_eye"].fillna("")
    y = df["y_asym"].astype(int).to_numpy()
    g = df["patient"].to_numpy()
    ids = df["id_record"].to_numpy()
    X = {m: co.matrix(m) for m in methods}
    Xdir = {m: co.matrix(m, signed=True) for m in ("iota", "c1")}
    ydir = (df["worse_eye"] == "RE").astype(int).to_numpy()
    print(f"primary cohort: n={len(df)}, positives={y.sum()}")

    from joblib import Parallel, delayed
    par = n_jobs != 1
    print(f"features ready; fitting {len(methods)} methods x {len(config.CV_SEEDS)} seeds x "
          f"{config.N_OUTER_FOLDS} folds (n_jobs={n_jobs})", flush=True)
    res = Parallel(n_jobs=n_jobs, verbose=10)(
        delayed(_primary_seed)(s, methods, X, Xdir, y, g, ids, ydir, par) for s in config.CV_SEEDS)
    print("CV done; running bootstrap statistics (sequential, ~15-30 min)...", flush=True)
    rows = [r for a, _ in res for r in a]
    drows = [r for _, b in res for r in b]
    oof = pd.DataFrame(rows)
    odir = pd.DataFrame(drows)
    OUT.mkdir(parents=True, exist_ok=True)
    oof.to_csv(OUT / "oof_primary.csv", index=False)
    odir.to_csv(OUT / "oof_direction.csv", index=False)
    per_seed_metrics(oof, "method").to_csv(OUT / "cv_metrics.csv", index=False)

    pool = pooled(oof, ["method"])
    auc_pooled = {m: metrics.auroc(pool[pool.method == m]["y"], pool[pool.method == m]["p"])
                  for m in methods}
    stats = {"auroc_seed_averaged": auc_pooled}
    if "iota" in methods:
        comps = [c for c in cvlib.COMPARATORS if c in methods]
        tests = {c: compare(pool, "iota", c) for c in comps}
        reject = metrics.holm({c: t["p_perm"] for c, t in tests.items()})
        stats["H1_vs_comparators"] = {c: {**tests[c], "holm_reject": reject[c],
                                          "iota_better": tests[c]["diff"] > 0} for c in comps}
        stats["H1_pass"] = bool(comps) and all(reject[c] and tests[c]["diff"] > 0 for c in comps)
        if comps:
            best = max(comps, key=lambda c: auc_pooled[c])
            stats["H1b_a_noninferiority"] = {
                "best_comparator": best, "ci95_diff": tests[best]["ci95"],
                "pass": tests[best]["ci95"][0] > -config.NONINFERIORITY_DELTA}
        stats["ablations"] = {a: compare(pool, "iota", a) for a in cvlib.ABLATIONS if a in methods}

    # ---------------- S7 SNR-confound check (pre-specified; interpretation gate for H1)
    if all(m in methods for m in cvlib.S7_METHODS):
        s7b = compare(pool, "iota_snr", "snr")
        s7c = compare(pool, "iota_snr", "c7")
        gate = all(t["diff"] > 0 and t["ci95"][0] > 0 for t in (s7b, s7c))
        vn = np.linalg.norm(np.array([co.op_cache("iota", r)[0] for r in ids]), axis=1)
        snr_mean = X["snr"][:, 3]
        rho, pval = spearmanr(vn, snr_mean)
        stats["S7"] = {
            "S7a_auroc_snr_only": auc_pooled["snr"],
            "S7b_iota_snr_vs_snr": s7b,
            "S7c_iota_snr_vs_c7": s7c,
            "gate_pass_(H1_win_counts_as_asymmetry_evidence)": gate,
            "S7d_spearman_norm_v_vs_mean_log_snr": {"rho": float(rho), "p": float(pval)},
        }
        print("S7 gate:", gate, "| SNR-only AUROC:", round(auc_pooled["snr"], 3))

    # ---------------- S8 SNR-stratified primary (pre-specified 2026-11-24, before step 04 ran)
    census_fp = config.RESULTS_DIR / "snr_census" / "snr_per_eye.csv"
    if census_fp.exists():
        cen = pd.read_csv(census_fp, dtype={"id_record": str})
        worse = cen.groupby("id_record")["snr_mean"].min()
        hi_ids = set(worse[worse >= S8_THRESHOLD].index)
        s8 = {"threshold": S8_THRESHOLD}
        for name, keep in (("high_snr", True), ("low_snr", False)):
            sub = pool[pool["id_record"].isin(hi_ids) == keep]
            s8[name] = {"n": int(sub["id_record"].nunique()),
                        "n_pos": int(sub.drop_duplicates("id_record")["y"].sum()),
                        "auroc": {m: metrics.auroc(sub[sub.method == m]["y"], sub[sub.method == m]["p"])
                                  for m in methods
                                  if sub[sub.method == m]["y"].nunique() == 2}}
            if "iota" in methods and s8[name]["auroc"]:
                comps = [c for c in cvlib.COMPARATORS if c in s8[name]["auroc"]]
                if comps:
                    best = max(comps, key=lambda c: s8[name]["auroc"][c])
                    s8[name]["iota_vs_best"] = {"best": best, **compare(sub, "iota", best)}
        stats["S8_snr_strata"] = s8
        print("S8 AUROC iota high/low SNR:", s8["high_snr"]["auroc"].get("iota"),
              s8["low_snr"]["auroc"].get("iota"))
    else:
        print("S8 skipped: run 07_snr_census.py first")

    # ---------------- secondary S1, S2, S4 (S4 = calibration in cv_metrics.csv), S5
    sec = {}
    absdva = df.set_index("id_record")["dva"].abs()
    sec["S2_spearman"] = {}
    for m in methods:
        pm = pool[pool.method == m]
        rho, pval = spearmanr(pm["p"], absdva.loc[pm["id_record"]].to_numpy())
        sec["S2_spearman"][m] = {"rho": float(rho), "p": float(pval)}
    dpool = odir.groupby(["method", "id_record"], as_index=False)["p_re_worse"].mean()
    pos_ids = set(df.loc[(y == 1) & (df["worse_eye"] != ""), "id_record"])
    truth = df.set_index("id_record")["worse_eye"]
    sec["S1_direction_balanced_acc"] = {}
    sec["S5_unilateral"] = {}
    uni = df.loc[df["unilateral"] != "", ["id_record", "unilateral"]]
    for m in Xdir:
        dm = dpool[dpool.method == m].set_index("id_record")["p_re_worse"]
        ids_pos = [i for i in dm.index if i in pos_ids]
        pred = np.where(dm.loc[ids_pos] > 0.5, "RE", "LE")
        sec["S1_direction_balanced_acc"][m] = {
            "n": len(ids_pos), "bal_acc": float(balanced_accuracy_score(truth.loc[ids_pos], pred))}
        hits = [("RE" if dm.loc[r.id_record] > 0.5 else "LE") == r.unilateral
                for r in uni.itertuples() if r.id_record in dm.index]
        sec["S5_unilateral"][m] = {"k": int(sum(hits)), "n": len(hits)}
    save_json({**stats, "meta": run_metadata(SEED0, {"methods": methods, "hp": co.hp})},
              OUT / "stats_primary.json")
    save_json({**sec, "meta": run_metadata(SEED0, {"methods": methods})}, OUT / "secondary.json")
    print("AUROC (seed-averaged):", {m: round(v, 3) for m, v in auc_pooled.items()})
    if "H1_pass" in stats:
        print("H1 pass:", stats["H1_pass"], "| H1b(a):", stats.get("H1b_a_noninferiority"))


# ---------------------------------------------------------------- S3: one-vs-healthy incremental value
def _s3_task_seed(lbl, seed, X, labels, is_normal, g_all, rec_ids, parallel):
    _worker_init(parallel)
    idx = np.flatnonzero((labels == lbl) | is_normal)
    y = (labels[idx] == lbl).astype(int)
    g = g_all[idx]
    rows = []
    for tr, te in cvlib.outer_splits(y, g, seed):
        assert not set(g[tr]) & set(g[te])
        for name, Xm in X.items():
            fn, _ = cvlib.select_and_fit(Xm[idx][tr], y[tr], g[tr], seed)
            rows += [{"task": lbl, "seed": seed, "set": name, "id_record": rec_ids[idx[i]],
                      "patient": g[i], "y": int(y[i]), "p": float(q)}
                     for i, q in zip(te, fn(Xm[idx][te]))]
    print(f"S3 {lbl} seed {seed} done", flush=True)
    return rows


def run_s3(n_jobs=1):
    from joblib import Parallel, delayed
    co = cvlib.Cohort("ovh")
    df = co.df
    b1 = np.array([np.r_[comparators.b1_features(r["mR"]), comparators.b1_features(r["mL"])]
                   for r in co.recs])
    X = {"b1": np.nan_to_num(b1), "b1+iota": np.c_[np.nan_to_num(b1), co.matrix("iota")]}
    args = (X, df["label"].to_numpy(), df["is_normal"].to_numpy(), df["patient"].to_numpy(),
            df["id_record"].to_numpy(), n_jobs != 1)
    res = Parallel(n_jobs=n_jobs, verbose=10)(delayed(_s3_task_seed)(lbl, s, *args)
                                  for lbl in config.OVH_TASKS for s in config.CV_SEEDS)
    oof = pd.DataFrame([r for part in res for r in part])
    oof.to_csv(OUT / "oof_s3.csv", index=False)
    res = {}
    for lbl, gt in oof.groupby("task"):
        pool = pooled(gt, ["set"])
        res[lbl] = compare(pool, "b1+iota", "b1", key="set")
    res["macro_mean_diff"] = float(np.mean([v["diff"] for v in res.values()]))
    save_json({**res, "meta": run_metadata(SEED0, {"tasks": config.OVH_TASKS})},
              OUT / "s3_incremental.json")
    print("S3 macro dAUROC (b1+iota - b1):", round(res["macro_mean_diff"], 4))


def main(methods, skip_s3=False, only_s3=False, figures=False, n_jobs=1):
    OUT.mkdir(parents=True, exist_ok=True)
    if only_s3:                    # never touches the primary outputs
        run_s3(n_jobs)
        return
    run_primary(methods, n_jobs)
    if not skip_s3:
        run_s3(n_jobs)
    if figures:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import roc_curve
        config.FIGS_DIR.mkdir(parents=True, exist_ok=True)
        pool = pooled(pd.read_csv(OUT / "oof_primary.csv", dtype={"id_record": str}), ["method"])
        fig, ax = plt.subplots(figsize=(4, 4))
        for m in ["iota"] + [c for c in cvlib.COMPARATORS if c in methods]:
            pm = pool[pool.method == m]
            fpr, tpr, _ = roc_curve(pm["y"], pm["p"])
            ax.plot(fpr, tpr, lw=1, label=m)
        ax.plot([0, 1], [0, 1], "k:", lw=0.5)
        ax.legend(fontsize=7)
        fig.savefig(config.FIGS_DIR / "roc_primary.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+",
                    default=["iota"] + cvlib.COMPARATORS + cvlib.ABLATIONS + cvlib.S7_METHODS)
    ap.add_argument("--skip-s3", action="store_true")
    ap.add_argument("--only-s3", action="store_true",
                    help="run S3 only; primary outputs (oof_primary.csv, stats_primary.json) untouched")
    ap.add_argument("--n-jobs", type=int, default=1,
                    help="parallel CV seeds (and S3 task x seed); -1 = all cores. Same results.")
    ap.add_argument("--figures", action="store_true", help="also save PNG figures (off by default)")
    ap.add_argument("--gpu", default=None, help=comparators.GPU_HELP)
    args = vars(ap.parse_args())
    comparators.set_gpu(args.pop("gpu"))
    main(**args)
