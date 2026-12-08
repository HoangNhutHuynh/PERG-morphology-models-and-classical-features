# Copyright (c) 2026 Hoang Nhut Huynh
# Author: Hoang Nhut Huynh
# PERG-IOBA morphology models (BEAM-PERG and IOTA). Released under the MIT License.
"""Step 33: incremental value over demographic baselines (Reviewer 2, round 3: R4-12 to R4-15). Exploratory,
added after review; outer and inner splits, tuning budget and seeds as in 04 and 28.

Age (years at the visit; no missing values in participants_info, checked) and sex (male = 1). Scaling is
fitted inside each training fold by the candidate pipelines of cvlib, so no imputation or scaling uses
held-out records. D = age + sex, A = amp4 (four log RMS summaries, as in 28), I = IOTA, N = normalized
shape (28), S = SNR summaries (S7), C1 = comparator C1.
Primary task: age, sex, D, A, I, D+A, D+I, D+A+I, D+A+N, D+C1, D+C1+I, D+A+S, D+A+S+I, with patient-level
paired bootstrap for the nested contrasts listed in PAIRS.
S3 tasks (each diagnosis vs Normal): age, sex, D, B1, B1+D, B1+D+I, with paired contrasts B1+D vs D and
B1+D+I vs B1+D; plus the age and sex distribution of each group and the age overlap with the Normals.
Usage: python 33_demographic_nested.py --n-jobs 12      Output: results/demographics/{oof.csv, demographics.json}
"""
import argparse, importlib, json
import numpy as np, pandas as pd
from joblib import Parallel, delayed
import config, cvlib, comparators, data, metrics

OUT = config.RESULTS_DIR / "demographics"
ctl = importlib.import_module("28_classification_controls")
snrdec = importlib.import_module("21_snr_decomposition")
PAIRS = [("D+I", "D"), ("D+A", "D"), ("D+A+I", "D+A"), ("D+A+N", "D+A"), ("D+C1+I", "D+C1"), ("D+A+S+I", "D+A+S"),
         ("D", "A"), ("D", "I"), ("A", "I")]
S3_PAIRS = [("B1+D", "D"), ("B1+D+I", "B1+D"), ("B1", "D")]


def demo(part, ids):
    age = pd.to_numeric(part.loc[ids, "age_years"], errors="raise").to_numpy(float)
    assert not np.isnan(age).any(), "missing age"
    sex = (part.loc[ids, "sex"].astype(str).str.lower() == "male").astype(float).to_numpy()
    return age[:, None], sex[:, None]


def pairs_out(y, P, g, pairs):
    o = {}
    for a, b in pairs:
        r = metrics.paired_bootstrap_auc(y, P[a], P[b], g, n_boot=2000, seed=0)
        o[f"{a} - {b}"] = {"diff": r["diff"], "ci95": r["ci95"]}
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-seeds", type=int, default=10); ap.add_argument("--n-jobs", type=int, default=4)
    a = ap.parse_args(); seeds = range(1, a.n_seeds + 1)
    part = data.load_participants().set_index("id_record")

    co = cvlib.Cohort("primary"); df = co.df
    g = df["patient"].to_numpy(); ids = df["id_record"].to_numpy(); y = df["y_asym"].astype(int).to_numpy()
    age, sex = demo(part, ids); D = np.c_[age, sex]
    A = np.array([snrdec.feats(r)["amp"] for r in co.recs]); I = co.matrix("iota"); C1 = co.matrix("c1")
    N = np.array([ctl.norm_feats(r) for r in co.recs]); S = np.array([cvlib.snr_features(r) for r in co.recs])
    sets = {"age": age, "sex": sex, "D": D, "A": A, "I": I, "D+A": np.c_[D, A], "D+I": np.c_[D, I], "D+A+I": np.c_[D, A, I],
            "D+A+N": np.c_[D, A, N], "D+C1": np.c_[D, C1], "D+C1+I": np.c_[D, C1, I], "D+A+S": np.c_[D, A, S], "D+A+S+I": np.c_[D, A, S, I]}
    jobs = [delayed(ctl.run_sets)(s, sets, y, g, ids, "primary") for s in seeds]

    ovh = cvlib.Cohort("ovh"); od = ovh.df
    oid = od["id_record"].to_numpy(); og = od["patient"].to_numpy(); lab = od["label"].to_numpy(); nrm = od["is_normal"].to_numpy().astype(bool)
    oage, osex = demo(part, oid); OD = np.c_[oage, osex]
    b1 = np.nan_to_num(np.array([np.r_[comparators.b1_features(r["mR"]), comparators.b1_features(r["mL"])] for r in ovh.recs]))
    OI = ovh.matrix("iota")
    task_idx = {}
    for lbl in config.OVH_TASKS:
        idx = np.flatnonzero((lab == lbl) | nrm); task_idx[lbl] = idx
        yy = (lab[idx] == lbl).astype(int)
        Xs = {"age": oage[idx], "sex": osex[idx], "D": OD[idx], "B1": b1[idx], "B1+D": np.c_[b1[idx], OD[idx]], "B1+D+I": np.c_[b1[idx], OD[idx], OI[idx]]}
        jobs += [delayed(ctl.run_sets)(s, Xs, yy, og[idx], oid[idx], f"s3|{lbl}") for s in seeds]

    oof = pd.DataFrame([r for p_ in Parallel(n_jobs=a.n_jobs)(jobs) for r in p_])
    OUT.mkdir(parents=True, exist_ok=True); oof.to_csv(OUT / "oof.csv", index=False)

    P = ctl.pooled_auc(oof, "primary", ids, y)
    out = {"primary": {"n": int(len(y)), "n_pos": int(y.sum()), "auroc": {v: metrics.auroc(y, p) for v, p in P.items()},
                       "contrasts": pairs_out(y, P, g, PAIRS),
                       "age_by_y": {int(k): [float(v) for v in np.percentile(age[y == k, 0], [0, 25, 50, 75, 100])] for k in (0, 1)},
                       "male_share_by_y": {int(k): float(sex[y == k, 0].mean()) for k in (0, 1)}}}
    out["s3"] = {}
    for lbl, idx in task_idx.items():
        yy = (lab[idx] == lbl).astype(int); rid = oid[idx]
        d = oof[oof.tag == f"s3|{lbl}"].groupby(["set", "id_record"])["p"].mean()
        Ps = {v: d.loc[v].loc[rid].to_numpy() for v in d.index.get_level_values(0).unique()}
        ap_, an_ = oage[idx][yy == 1, 0], oage[idx][yy == 0, 0]
        out["s3"][lbl] = {"n": int(len(idx)), "n_pos": int(yy.sum()), "auroc": {v: metrics.auroc(yy, p) for v, p in Ps.items()},
                          "contrasts": pairs_out(yy, Ps, og[idx], S3_PAIRS),
                          "age_pos": [float(v) for v in np.percentile(ap_, [0, 25, 50, 75, 100])],
                          "age_normal": [float(v) for v in np.percentile(an_, [0, 25, 50, 75, 100])],
                          "male_pos": int(osex[idx][yy == 1].sum()), "male_normal": int(osex[idx][yy == 0].sum()),
                          "n_patients_pos": int(len(np.unique(og[idx][yy == 1]))),
                          "share_normals_within_pos_age_range": float(np.mean((an_ >= ap_.min()) & (an_ <= ap_.max()))),
                          "age_rank_auroc_full_sample": metrics.auroc(yy, oage[idx][:, 0])}
    out["s3"]["macro"] = {v: float(np.mean([out["s3"][t]["auroc"][v] for t in config.OVH_TASKS])) for v in ("age", "sex", "D", "B1", "B1+D", "B1+D+I")}
    json.dump(out, open(OUT / "demographics.json", "w"), indent=1)
    print(json.dumps({"primary_auroc": out["primary"]["auroc"], "contrasts": out["primary"]["contrasts"], "s3_macro": out["s3"]["macro"]}, indent=1))


if __name__ == "__main__":
    main()
