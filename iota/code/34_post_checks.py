# Copyright (c) 2026 Hoang Nhut Huynh
# Author: Hoang Nhut Huynh
# PERG-IOBA morphology models (BEAM-PERG and IOTA). Released under the MIT License.
"""Step 34: post-hoc summaries of saved outputs (Reviewer 2, round 3: R4-07 to R4-11, R4-18 to R4-20).
No refitting; reads results/phantom_v3, results/cnn_symmetry and results/snr_census.

  phantom: share of v_hat closer to v* than v = 0, gain and warp errors relative to the identity, by
           family x level x SNR, 95% CI by bootstrap over templates (the cluster unit); the operator norm
           ||v_hat|| under v* = 0 against v* != 0, with detection AUROC and the share of null norms above
           the largest injected norm, per SNR; spread of the five multistart solutions; drift effect on
           gain and warp.
  cnn: paired patient bootstrap of AUROC(orig) - AUROC(order) for each test-time ordering and for the
       symmetrized prediction, on the same refitted ensemble.
  census: eye-level versus record-level (worse eye) share below SNR 2.
Usage: python 34_post_checks.py      Output: results/post_checks/summary.json
"""
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import config, cvlib, metrics
from utils import save_json

OUT = config.RESULTS_DIR / "post_checks"
R = config.RESULTS_DIR
rng = np.random.default_rng(3434)


def boot_mean(df, col, nb=1000):
    """Template-cluster bootstrap CI of a mean."""
    g = df.groupby("id_record")[col].agg(["sum", "count"])
    s, c = g["sum"].to_numpy(), g["count"].to_numpy()
    est = s.sum() / c.sum()
    b = [(s[i].sum() / c[i].sum()) for i in (rng.integers(0, len(s), len(s)) for _ in range(nb))]
    return [float(est), *np.percentile(b, [2.5, 97.5]).tolist()]


def main():
    out = {}
    r = pd.read_csv(R / "phantom_v3" / "rows.csv", dtype={"id_record": str})
    r = r[r.estimator == "full"].copy(); r["snr"] = r.snr.astype(float)
    inj = r[~r.family.str.startswith("null")].copy()
    inj["closer_than_zero"] = (inj.rel_err < 1).astype(float)
    inj["gain_better_than_id"] = (inj.gain_rmse < inj.id_gain).astype(float)
    inj["warp_better_than_id"] = (inj.warp_rmse_ms < inj.id_warp_ms).astype(float)
    ph = {}
    for (fam, snr), d in inj.groupby(["family", "snr"]):
        ph[f"{fam}|snr{snr:g}"] = {"closer_than_zero": boot_mean(d, "closer_than_zero"),
                                   "median_gain_rmse": float(d.gain_rmse.median()), "median_id_gain": float(d.id_gain.median()),
                                   "median_warp_ms": float(d.warp_rmse_ms.median()), "median_id_warp_ms": float(d.id_warp_ms.median())}
        if fam in ("gain", "mixed"):
            ph[f"{fam}|snr{snr:g}"]["gain_better_than_id"] = boot_mean(d, "gain_better_than_id")
        if fam in ("warp", "mixed"):
            ph[f"{fam}|snr{snr:g}"]["warp_better_than_id"] = boot_mean(d, "warp_better_than_id")
    out["phantom_by_family_snr"] = ph
    out["phantom_by_level_snr"] = {f"lvl{lv:g}|snr{snr:g}": boot_mean(d, "closer_than_zero") for (lv, snr), d in inj.groupby(["level", "snr"])}
    out["injected_norm_by_level"] = {f"{lv:g}": float(d.norm_true.median()) for lv, d in inj.groupby("level")}
    vmax = float(inj[inj.level == inj.level.max()].norm_true.median())
    nul = r[r.family == "null_rho1"]
    det = {}
    for snr, dn in nul.groupby("snr"):
        di = inj[inj.snr == snr]
        e = {"null_norm_q": [float(x) for x in dn.norm_hat.quantile([0.05, 0.25, 0.5, 0.75, 0.95])],
             "share_null_above_max_injected": float((dn.norm_hat > vmax).mean())}
        for lv, dl in di.groupby("level"):
            yy = np.r_[np.zeros(len(dn)), np.ones(len(dl))]
            e[f"auroc_vs_lvl{lv:g}"] = float(roc_auc_score(yy, np.r_[dn.norm_hat, dl.norm_hat]))
        det[f"snr{snr:g}"] = e
    out["null_operator_detection"] = det
    out["null_rho2_mean_loggain"] = {f"snr{s:g}": [float(x) for x in d.mean_loggain.quantile([0.25, 0.5, 0.75])] for s, d in r[r.family == "null_rho2"].groupby("snr")}

    ms = pd.read_csv(R / "phantom_v3" / "multistart.csv", dtype={"id_record": str})
    sp = ms.groupby("id_record").agg(J_range=("J", lambda x: x.max() - x.min()), J_min=("J", "min"),
                                      gain_spread=("gain_rmse", lambda x: x.max() - x.min()), warp_spread_ms=("warp_rmse_ms", lambda x: x.max() - x.min()),
                                      coef_spread=("coef_rmse", lambda x: x.max() - x.min()))
    out["multistart"] = {"n_templates": int(len(sp)),
                         **{f"{c}_q": [float(x) for x in sp[c].quantile([0.5, 0.95, 1.0])] for c in ("J_range", "gain_spread", "warp_spread_ms", "coef_spread")},
                         "share_distinct_J_rel_1e-6": float((sp.J_range > 1e-6 * sp.J_min.abs().clip(lower=1e-12)).mean()),
                         "note": "spread of error metrics across starts is a lower bound on solution distance (coefficients were not saved)"}
    dr = pd.read_csv(R / "phantom_v3" / "drift.csv", dtype={"id_record": str})
    out["drift"] = {f"{w}|{u:g}uV": {"gain_rmse_q": [float(x) for x in d.vs_true_gain_rmse.quantile([0.5, 0.95])],
                                     "warp_ms_q": [float(x) for x in d.vs_true_warp_rmse_ms.quantile([0.5, 0.95])],
                                     "dv_norm_q": [float(x) for x in d.dv_norm.quantile([0.5, 0.95])]} for (w, u), d in dr.groupby(["where", "drift_uV"])}

    co = cvlib.Cohort("primary"); ids = co.df["id_record"].to_numpy(); g = co.df["patient"].to_numpy(); y = co.df["y_asym"].astype(int).to_numpy()
    cs = pd.read_csv(R / "cnn_symmetry" / "oof_symmetry.csv", dtype={"id_record": str})
    cn = {}
    for m, d in cs.groupby("method"):
        P = d.groupby(["order", "id_record"]).p.mean().unstack(0).loc[ids]
        P["sym"] = P.mean(axis=1)
        if m == "c4":
            P["sym_eyes"] = P[["orig", "swap"]].mean(axis=1)
        e = {"auroc": {o: metrics.auroc(y, P[o].to_numpy()) for o in P.columns}}
        for o in [c for c in P.columns if c != "orig"]:
            rr = metrics.paired_bootstrap_auc(y, P[o].to_numpy(), P["orig"].to_numpy(), g, n_boot=2000, seed=0)
            e[f"{o} - orig"] = {"diff": rr["diff"], "ci95": rr["ci95"]}
        cn[m] = e
    prim = pd.read_csv(R / "cv" / "oof_primary.csv", dtype={"id_record": str})
    cn["primary_v16"] = {m: metrics.auroc(y, prim[prim.method == m].groupby("id_record").p.mean().loc[ids].to_numpy()) for m in ("c3", "c4")}
    cn["note"] = "script 30 refits C3/C4 (no checkpoints were kept); GPU training is not bit-reproducible, so 'orig' differs from v16"
    out["cnn"] = cn

    cen = pd.read_csv(R / "snr_census" / "snr_per_eye.csv", dtype={"id_record": str})
    w = cen.groupby("id_record").snr_mean.min()
    out["census"] = {"eyes_below_2": float((cen.snr_mean < 2).mean()), "n_eyes": int(len(cen)),
                     "records_worse_eye_below_2": float((w < 2).mean()), "n_records": int(len(w)),
                     "primary_records_worse_eye_below_2": float((w.loc[ids] < 2).mean()), "n_primary": int(len(ids)),
                     "definition": "SNR of the replicate mean, RMS(P xbar) / (sigma / sqrt K); phantom 27 uses the same definition"}
    save_json(out, OUT / "summary.json")
    print({k: out[k] for k in ("null_operator_detection", "cnn", "census", "multistart")})


if __name__ == "__main__":
    main()
