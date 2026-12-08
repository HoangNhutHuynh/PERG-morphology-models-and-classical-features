# Copyright (c) 2026 Hoang Nhut Huynh
# Author: Hoang Nhut Huynh
# PERG-IOBA morphology models (BEAM-PERG and IOTA). Released under the MIT License.
"""Step 17 — uncertainty for numbers reported without intervals (panel review R1-W4/W5).

Reads saved results only.
(a) BEAM pilot PPC: Clopper-Pearson 95% interval for 8/20 passes, 2/10 (normal), 6/10 (abnormal).
(b) S8 stratum AUROCs (seed-averaged OOF) with patient bootstrap intervals, every method.
(c) Spearman rho(||v||, mean log per-phase SNR) on the primary cohort, patient bootstrap interval.
(d) G1 phantom: detection AUROC and median relative error per level with bootstrap over source
    records (the recovery correlation needs the per-record vectors, which 03 did not save;
    18_phantom_lambda.py saves them and reports its interval).

Outputs (results/intervals/): intervals.json
Run: python 17_extra_intervals.py          (a few minutes, mostly (b))
"""
import numpy as np
import pandas as pd
from scipy.stats import beta, spearmanr

import config
import metrics
from utils import run_metadata, save_json

BEAM = config.PROJECT_DIR.parent / "Đề xuất 1 — BEAM-PERG" / "results" / "pilot"
OUT = config.RESULTS_DIR / "intervals"
N_BOOT = 2000
SEED = 20261125
METHODS = ["iota", "c1", "c2", "c3", "c4", "c5", "c6", "snr"]


def clopper_pearson(k, n, a=0.05):
    lo = beta.ppf(a / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0
    return [float(lo), float(hi)]


def patient_boot(pats, rng, n_boot):
    uniq = np.unique(pats)
    groups = [np.flatnonzero(pats == u) for u in uniq]
    for _ in range(n_boot):
        yield np.concatenate([groups[j] for j in rng.integers(0, len(uniq), len(uniq))])


def main():
    rng = np.random.default_rng(SEED)
    out = {}
    ppc = pd.read_csv(BEAM / "pilot_ppc_records.csv", dtype={"id_record": str})
    rec = pd.read_csv(config.RESULTS_DIR / "prep" / "records.csv", dtype={"id_record": str}).set_index("id_record")
    norm = rec.loc[ppc["id_record"], "is_normal"].to_numpy()
    passed = ~ppc["rejected"].to_numpy()
    out["beam_pass"] = {g: {"k": int(passed[m].sum()), "n": int(m.sum()), "ci95": clopper_pearson(int(passed[m].sum()), int(m.sum()))}
                        for g, m in (("all", np.ones(len(ppc), bool)), ("normal", norm), ("abnormal", ~norm))}

    oof = pd.read_csv(config.RESULTS_DIR / "cv" / "oof_primary.csv", dtype={"id_record": str})
    pool = oof.groupby(["method", "id_record", "patient", "y"], as_index=False)["p"].mean()
    base = pool[pool.method == "iota"].sort_values("id_record").reset_index(drop=True)
    ids, y, pats = base["id_record"].to_numpy(), base["y"].to_numpy(), base["patient"].to_numpy()
    cen = pd.read_csv(config.RESULTS_DIR / "snr_census" / "snr_per_eye.csv", dtype={"id_record": str})
    worse = cen.groupby("id_record")["snr_mean"].min().loc[ids].to_numpy()
    P = {m: pool[pool.method == m].set_index("id_record").loc[ids, "p"].to_numpy() for m in METHODS}
    s8 = {}
    for name, k in (("high_snr", worse >= 2), ("low_snr", worse < 2)):
        kk = np.flatnonzero(k)
        est = {m: metrics.auroc(y[kk], P[m][kk]) for m in METHODS}
        bs = {m: [] for m in METHODS}
        for idx in patient_boot(pats[kk], rng, N_BOOT):
            sel = kk[idx]
            if y[sel].min() == y[sel].max():
                continue
            for m in METHODS:
                bs[m].append(metrics.auroc(y[sel], P[m][sel]))
        s8[name] = {m: {"auroc": est[m], "ci95": np.percentile(bs[m], [2.5, 97.5]).tolist()} for m in METHODS}
    out["s8_auroc"] = s8

    ops = pd.read_csv(config.RESULTS_DIR / "operators" / "full.csv", dtype={"id_record": str}).set_index("id_record")
    vn = np.linalg.norm(ops.loc[ids, [c for c in ops.columns if c.startswith("v_")]].to_numpy(float), axis=1)
    c2 = cen.set_index(["id_record", "eye"])["snr_phase"]
    ls = np.array([0.5 * (np.log(c2[(i, "RE")]) + np.log(c2[(i, "LE")])) for i in ids])
    rho = float(spearmanr(vn, ls)[0])
    rb = [spearmanr(vn[idx], ls[idx])[0] for idx in patient_boot(pats, rng, N_BOOT)]
    out["rho_normv_snr"] = {"rho": rho, "ci95": np.percentile(rb, [2.5, 97.5]).tolist(),
                            "note": "per-phase SNR from the census; S7d used the CV feature (should agree within ~0.02)"}

    g1 = pd.read_csv(config.RESULTS_DIR / "phantom" / "g1_recovery.csv", dtype={"id_record": str})
    g = {}
    for lev, d in g1.groupby("level"):
        n0, n1, rel = d["norm_v0"].to_numpy(), d["norm_v1"].to_numpy(), d["rel_err"].to_numpy()
        yy = np.r_[np.zeros(len(n0)), np.ones(len(n1))]
        est = metrics.auroc(yy, np.r_[n0, n1])
        ab, mb = [], []
        for _ in range(N_BOOT):
            j = rng.integers(0, len(n0), len(n0))
            ab.append(metrics.auroc(yy, np.r_[n0[j], n1[j]]))
            mb.append(np.median(rel[j]))
        g[str(lev)] = {"detection_auroc": est, "auroc_ci95": np.percentile(ab, [2.5, 97.5]).tolist(),
                       "median_rel_err": float(np.median(rel)), "rel_err_ci95": np.percentile(mb, [2.5, 97.5]).tolist()}
    out["g1"] = g

    OUT.mkdir(parents=True, exist_ok=True)
    out["meta"] = run_metadata(SEED, {"n_boot": N_BOOT})
    save_json(out, OUT / "intervals.json")
    print("BEAM:", out["beam_pass"])
    for st in s8:
        print(st, {m: (round(v["auroc"], 3), np.round(v["ci95"], 3).tolist()) for m, v in s8[st].items() if m in ("iota", "c2", "c4", "snr")})
    print("rho:", round(rho, 3), np.round(out["rho_normv_snr"]["ci95"], 3))
    print("G1:", {k: (round(v["detection_auroc"], 3), np.round(v["auroc_ci95"], 3).tolist()) for k, v in g.items()})


if __name__ == "__main__":
    main()
