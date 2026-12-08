# Copyright (c) 2026 Hoang Nhut Huynh
# Author: Hoang Nhut Huynh
# PERG-IOBA morphology models (BEAM-PERG and IOTA). Released under the MIT License.
"""Step 28: classification controls requested in round 2 (R3-22, R3-26, R3-33, R3-34, R3-36, R3-42).
All exploratory, added in revision; same outer and inner splits, tuning budget and seed averaging as 04.

  (a) label versus split control (R3-22). y_old = |dVA| >= 0.2 without rounding (the original rule),
      y_new = corrected label. A: original OOF, y_old; B: original OOF, y_new (no refit);
      C: refit on y_new with outer splits stratified on y_old (original splits); D: current results.
      Original OOF is read from the archived release copy (--old-oof).
  (b) fold-wise pooled sigma (R3-42): eyes without a replicate sigma get the median replicate sigma of the
      same eye side over the outer TRAINING fold, instead of the global median; SNR, noise and
      SNR-dependent models refitted.
  (c) amplitude-controlled baselines (R3-33, R3-34): amp4 (four log RMS summaries), amp2 (mean and
      |difference| of log RMS), norm (per-eye RMS-normalized drift-free mean waveforms, swap-invariant:
      |xR - xL| and (xR + xL)/2 averaged into 25 bins each), amp+norm, c8 (per-eye ISCEV features, as
      in 14), c8+norm.
  (d) elementary SNR baselines (R3-26): worse-eye SNR < 2 as a binary score and worse-eye log SNR as a
      continuous score, the sign of each chosen on the training fold.
  (e) metadata (R3-36): age and sex; primary: meta, amp4, amp4+meta, iota, iota+meta; S3 tasks: meta,
      b1, b1+meta.
Usage: python 28_classification_controls.py --n-seeds 10 --n-jobs 8
Output: results/controls/{oof_controls.csv, controls.json}
"""
import argparse, importlib
import numpy as np, pandas as pd
from joblib import Parallel, delayed
import config, cvlib, comparators, data, metrics

OUT = config.RESULTS_DIR / "controls"
snrdec = importlib.import_module("21_snr_decomposition")
extra = importlib.import_module("14_extra_baselines")
NB = 25


def norm_feats(rec):
    z = []
    for m in (rec["mR"], rec["mL"]):
        z.append(m / (np.sqrt(np.mean(m ** 2)) + 1e-9))
    d, s = np.abs(z[0] - z[1]), 0.5 * (z[0] + z[1])
    cut = np.array_split(np.arange(len(d)), NB)
    return np.r_[[d[c].mean() for c in cut], [s[c].mean() for c in cut]]


def amp2(rec):
    rR = np.log(max(np.sqrt(np.mean(rec["mR"] ** 2)), 1e-6)); rL = np.log(max(np.sqrt(np.mean(rec["mL"] ** 2)), 1e-6))
    return [0.5 * (rR + rL), abs(rR - rL)]


def snr_from(rec, sR, sL):
    lr = np.log(max(np.sqrt(np.mean(rec["mR"] ** 2)), 1e-6) / sR)
    ll = np.log(max(np.sqrt(np.mean(rec["mL"] ** 2)), 1e-6) / sL)
    return np.array([min(lr, ll), max(lr, ll), abs(lr - ll), 0.5 * (lr + ll)])


def run_sets(seed, X, y, g, ids, tag, split_y=None):
    cvlib.RF_N_JOBS = 1
    rows = []
    for tr, te in cvlib.outer_splits(y if split_y is None else split_y, g, seed):
        for v, Xv in X.items():
            Xtr, Xte = (Xv(tr, te) if callable(Xv) else (Xv[tr], Xv[te]))
            fn, _ = cvlib.select_and_fit(Xtr, y[tr], g[tr], seed)
            rows += [{"tag": tag, "seed": seed, "set": v, "id_record": ids[i], "y": int(y[i]), "p": float(p)} for i, p in zip(te, fn(Xte))]
    return rows


def run_direction(seed, S, y, g, ids, tag):
    """Univariate scores whose sign is chosen on the training fold (no fitting otherwise)."""
    rows = []
    for tr, te in cvlib.outer_splits(y, g, seed):
        for v, sc in S.items():
            sign = 1.0 if metrics.auroc(y[tr], sc[tr]) >= 0.5 else -1.0
            rows += [{"tag": tag, "seed": seed, "set": v, "id_record": ids[i], "y": int(y[i]), "p": float(sign * sc[i]), "sign": sign} for i in te]
    return rows


def pooled_auc(oof, tag, ids, y):
    d = oof[oof.tag == tag].groupby(["set", "id_record"])["p"].mean()
    return {v: d.loc[v].loc[ids].to_numpy() for v in d.index.get_level_values(0).unique()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-seeds", type=int, default=10); ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--old-oof", default=str(config.PROJECT_DIR.parent / "github" / "perg-ioba-morphology" / "iota" / "results" / "cv" / "oof_primary.csv"))
    a = ap.parse_args()
    seeds = range(1, a.n_seeds + 1)
    co = cvlib.Cohort("primary"); df = co.df
    g = df["patient"].to_numpy(); ids = df["id_record"].to_numpy()
    y = df["y_asym"].astype(int).to_numpy()
    y_old = (df["dva"].abs() >= config.VA_ASYM_THRESHOLD).astype(int).to_numpy()
    F = [snrdec.feats(r) for r in co.recs]
    amp4 = np.array([f["amp"] for f in F]); noise4 = np.array([f["noise"] for f in F])
    Xiota, Xc1, Xc8 = co.matrix("iota"), co.matrix("c1"), np.array([extra.c8_features(r) for r in co.recs])
    Xnorm = np.array([norm_feats(r) for r in co.recs]); Xamp2 = np.array([amp2(r) for r in co.recs])
    part = data.load_participants().set_index("id_record")
    age = pd.to_numeric(part["age_years"], errors="coerce"); age = age.fillna(age.median())
    meta = np.c_[age.loc[ids].to_numpy(),
                 (part.loc[ids, "sex"].astype(str).str.lower() == "male").astype(float).to_numpy()]

    # (b) fold-wise pooled sigma
    sR, sL = df["sigma_RE"].to_numpy(), df["sigma_LE"].to_numpy()
    repR, repL = (df["sigma_src_RE"] == "replicate").to_numpy(), (df["sigma_src_LE"] == "replicate").to_numpy()

    def fold_sigma(tr):
        pR, pL = np.median(sR[tr][repR[tr]]), np.median(sL[tr][repL[tr]])
        return np.where(repR, sR, pR), np.where(repL, sL, pL)

    def foldwise(block):
        def f(tr, te):
            fR, fL = fold_sigma(tr)
            snr = np.array([snr_from(r, fR[i], fL[i]) for i, r in enumerate(co.recs)])
            noi = np.c_[np.minimum(np.log(fR), np.log(fL)), np.maximum(np.log(fR), np.log(fL)), np.abs(np.log(fR) - np.log(fL)), 0.5 * (np.log(fR) + np.log(fL))]
            M = {"snr": snr, "noise": noi, "amp_noise": np.c_[amp4, noi], "c1+snr": np.c_[Xc1, snr], "iota+snr": np.c_[Xiota, snr]}[block]
            return M[tr], M[te]
        return f

    snr_g = np.array([cvlib.snr_features(r) for r in co.recs])
    sets_b = {"snr_fw": foldwise("snr"), "noise_fw": foldwise("noise"), "amp_noise_fw": foldwise("amp_noise"),
              "c1+snr_fw": foldwise("c1+snr"), "iota+snr_fw": foldwise("iota+snr"),
              "snr_global": snr_g, "noise_global": noise4, "amp_noise_global": np.c_[amp4, noise4],
              "c1+snr_global": np.c_[Xc1, snr_g], "iota+snr_global": np.c_[Xiota, snr_g]}
    sets_c = {"amp4": amp4, "amp2": Xamp2, "norm": Xnorm, "amp4+norm": np.c_[amp4, Xnorm], "c8": Xc8, "c8+norm": np.c_[Xc8, Xnorm],
              "meta": meta, "amp4+meta": np.c_[amp4, meta], "iota": Xiota, "iota+meta": np.c_[Xiota, meta]}
    sets_a = {"iota": Xiota, "c1": Xc1, "c2": co.matrix("c2"), "snr": snr_g, "amp4": amp4}
    cen = pd.read_csv(config.RESULTS_DIR / "snr_census" / "snr_per_eye.csv", dtype={"id_record": str})
    worse = cen.groupby("id_record")["snr_mean"].min().loc[ids].to_numpy()
    S = {"snr_binary_lt2": (worse < 2).astype(float), "snr_worse_log": np.log(worse)}

    jobs = [delayed(run_sets)(s, sets_a, y, g, ids, "C_orig_splits", split_y=y_old) for s in seeds]
    jobs += [delayed(run_sets)(s, sets_b, y, g, ids, "foldwise_sigma") for s in seeds]
    jobs += [delayed(run_sets)(s, sets_c, y, g, ids, "baselines") for s in seeds]
    jobs += [delayed(run_direction)(s, S, y, g, ids, "snr_elementary") for s in seeds]
    # (e) S3 metadata
    ovh = cvlib.Cohort("ovh"); od = ovh.df
    b1 = np.nan_to_num(np.array([np.r_[comparators.b1_features(r["mR"]), comparators.b1_features(r["mL"])] for r in ovh.recs]))
    meta_o = np.c_[age.loc[od.id_record].to_numpy(),
                   (part.loc[od.id_record, "sex"].astype(str).str.lower() == "male").astype(float).to_numpy()]
    s3_rows = []
    for lbl in config.OVH_TASKS:
        idx = np.flatnonzero((od["label"].to_numpy() == lbl) | od["is_normal"].to_numpy())
        yy = (od["label"].to_numpy()[idx] == lbl).astype(int)
        Xs = {"meta": meta_o[idx], "b1": b1[idx], "b1+meta": np.c_[b1[idx], meta_o[idx]]}
        jobs += [delayed(run_sets)(s, Xs, yy, od["patient"].to_numpy()[idx], od["id_record"].to_numpy()[idx], f"s3|{lbl}") for s in seeds]
    oof = pd.DataFrame([r for part_ in Parallel(n_jobs=a.n_jobs)(jobs) for r in part_])
    OUT.mkdir(parents=True, exist_ok=True); oof.to_csv(OUT / "oof_controls.csv", index=False)

    out = {"n_records": int(len(ids)), "n_pos": int(y.sum()), "n_pos_old_rule": int(y_old.sum())}
    old = pd.read_csv(a.old_oof, dtype={"id_record": str})
    od_ = old.groupby(["method", "id_record"])["p"].mean().unstack(0).loc[ids]
    cur = pd.read_csv(config.RESULTS_DIR / "cv" / "oof_primary.csv", dtype={"id_record": str}).groupby(["method", "id_record"])["p"].mean().unstack(0).loc[ids]
    PC = pooled_auc(oof, "C_orig_splits", ids, y)
    out["label_vs_split"] = {m: {"A_old_preds_old_labels": metrics.auroc(y_old, od_[m].to_numpy()),
                                 "B_old_preds_new_labels": metrics.auroc(y, od_[m].to_numpy()),
                                 "C_refit_new_labels_orig_splits": metrics.auroc(y, PC[m]),
                                 "D_current": metrics.auroc(y, cur[m].to_numpy())} for m in ("iota", "c1", "c2", "snr") if m in od_ and m in cur}
    PB = pooled_auc(oof, "foldwise_sigma", ids, y)
    out["foldwise_sigma"] = {v: metrics.auroc(y, p) for v, p in PB.items()}
    r = metrics.paired_bootstrap_auc(y, PB["iota+snr_fw"], PB["snr_fw"], g, n_boot=2000, seed=0)
    out["foldwise_sigma"]["iota+snr - snr (fold-wise)"] = {"diff": r["diff"], "ci95": r["ci95"]}
    P = pooled_auc(oof, "baselines", ids, y)
    out["baselines"] = {v: metrics.auroc(y, p) for v, p in P.items()}
    for ext, base in (("amp4+norm", "amp4"), ("c8+norm", "c8"), ("norm", "amp4"), ("amp4+meta", "amp4"), ("iota+meta", "iota"), ("amp2", "amp4")):
        r = metrics.paired_bootstrap_auc(y, P[ext], P[base], g, n_boot=2000, seed=0)
        out["baselines"][f"{ext} - {base}"] = {"diff": r["diff"], "ci95": r["ci95"]}
    PE = pooled_auc(oof, "snr_elementary", ids, y)
    se = oof[oof.tag == "snr_elementary"]
    out["snr_elementary"] = {}
    for v, p in PE.items():
        out["snr_elementary"][v] = {"auroc_oof": metrics.auroc(y, p), "fold_sign_values": sorted(se[se.set == v].sign.unique().tolist())}
    out["snr_elementary"]["snr_binary_lt2"]["auroc_full_cohort_rule"] = metrics.auroc(y, S["snr_binary_lt2"])
    out["s3_metadata"] = {}
    for lbl in config.OVH_TASKS:
        d = oof[oof.tag == f"s3|{lbl}"].groupby(["set", "id_record", "y"], as_index=False)["p"].mean()
        out["s3_metadata"][lbl] = {v: metrics.auroc(x.y.to_numpy(), x.p.to_numpy()) for v, x in d.groupby("set")}
    out["s3_metadata"]["macro"] = {v: float(np.mean([out["s3_metadata"][t][v] for t in config.OVH_TASKS])) for v in ("meta", "b1", "b1+meta")}
    import json
    json.dump(out, open(OUT / "controls.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
