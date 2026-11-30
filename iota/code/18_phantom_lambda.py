# Copyright (c) 2026 Hoang Nhut Huynh
# Author: Hoang Nhut Huynh
# PERG-IOBA morphology models (BEAM-PERG and IOTA). Released under the MIT License.
"""Step 18 — G1 phantom recovery under alternative penalties, with intervals (panel review R4-W1, R1-W4).

Repeats the G1 injection of step 03 (same sources, same seed, same order of random directions)
for several (lambda_a, lambda_b) settings, and saves the per-record recovered and injected operator
changes so that the recovery correlation gets a bootstrap interval over source records.
Setting 'frozen' must reproduce step 03 (asserted at the end, tolerance 1e-6 on corr).
Exploratory: the frozen hyperparameters remain the pre-specified ones.

Outputs (results/phantom_lambda/): g1_vectors_<setting>.npz, phantom_lambda.json  (no figures)
Run:  python 18_phantom_lambda.py --n-jobs 8          (re-estimates 80 sources x 6 per setting)
"""
import argparse
import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import config
import data
import iota_op
import metrics
from cvlib import load_hparams
from utils import run_metadata, save_json, set_seeds

OUT = config.RESULTS_DIR / "phantom_lambda"
SEED = 333                                    # identical to 03_phantom.py
N_BOOT = 2000


def settings(hp):
    return {"frozen": dict(hp),
            "lam_1e-4": {**hp, "lambda_a": 1e-4, "lambda_b": 1e-4},
            "lam_1e-6": {**hp, "lambda_a": 1e-6, "lambda_b": 1e-6}}


def one_source(ph, hp, vstars, B, M):
    base = iota_op.estimate(ph["RE"], ph["LE"], hp)["v"]
    L = ph["LE"]
    mL = L.mean(0)
    out = []
    for vstar in vstars:
        Lp = iota_op.transform(mL, vstar[:M], vstar[M:], B, 1.0)[0] + (L - mL)
        v1 = iota_op.estimate(ph["RE"], Lp, hp)["v"]
        out.append((v1 - base, np.linalg.norm(base), np.linalg.norm(v1)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=4)
    a = ap.parse_args()
    set_seeds(SEED)
    rng = np.random.default_rng(SEED)
    hp0 = load_hparams()
    M = hp0["M"]
    B = iota_op.spline_basis(M)
    rec = pd.read_csv(config.RESULTS_DIR / "prep" / "records.csv", dtype={"id_record": str})
    src = rec[rec["is_normal"] & ~rec["in_pilot_patient"] & (rec["K_RE"] >= 2) & (rec["K_LE"] >= 2)]
    rids = list(src["id_record"])
    phases = {rid: data.load_record(rid)[0] for rid in rids}
    s = json.loads((config.RESULTS_DIR / "phantom" / "phantom_summary.json").read_text())["standard_scale_s"]
    levels = list(config.G1_LEVELS)
    vst = {lev: {} for lev in levels}                 # same draw order as 03: level outer, record inner
    for lev in levels:
        for rid in rids:
            z = rng.normal(size=2 * M)
            vst[lev][rid] = lev * s * z / np.linalg.norm(z)

    out = {"standard_scale_s": s, "n_source": len(rids), "settings": {}}
    for name, hp in settings(hp0).items():
        res = Parallel(n_jobs=a.n_jobs)(delayed(one_source)(phases[r], hp, [vst[l][r] for l in levels], B, M)
                                         for r in rids)
        summ = {}
        for li, lev in enumerate(levels):
            dv = np.array([res[j][li][0] for j in range(len(rids))])
            vs = np.array([vst[lev][r] for r in rids])
            n0 = np.array([res[j][li][1] for j in range(len(rids))])
            n1 = np.array([res[j][li][2] for j in range(len(rids))])
            corr = float(np.corrcoef(dv.ravel(), vs.ravel())[0, 1])
            bs = []
            for _ in range(N_BOOT):
                k = rng.integers(0, len(rids), len(rids))
                bs.append(np.corrcoef(dv[k].ravel(), vs[k].ravel())[0, 1])
            yy = np.r_[np.zeros(len(n0)), np.ones(len(n1))]
            rel = np.linalg.norm(dv - vs, axis=1) / np.linalg.norm(vs, axis=1)
            summ[str(lev)] = {"corr": corr, "corr_ci95": np.percentile(bs, [2.5, 97.5]).tolist(),
                              "detection_auroc": metrics.auroc(yy, np.r_[n0, n1]),
                              "median_rel_err": float(np.median(rel))}
            OUT.mkdir(parents=True, exist_ok=True)
            np.savez(OUT / f"g1_vectors_{name}_level{lev}.npz", dv=dv, vstar=vs, ids=np.array(rids))
        out["settings"][name] = {"lambda_a": hp["lambda_a"], "lambda_b": hp["lambda_b"], "G1": summ}
        print(name, {k: (round(v["corr"], 3), np.round(v["corr_ci95"], 3).tolist()) for k, v in summ.items()}, flush=True)

    ref = json.loads((config.RESULTS_DIR / "phantom" / "phantom_summary.json").read_text())["G1"]
    out["frozen_reproduces_step03"] = bool(all(abs(out["settings"]["frozen"]["G1"][str(l)]["corr"] - ref[str(l)]["corr"]) < 1e-6
                                               for l in levels))
    out["meta"] = run_metadata(SEED, {"settings": {k: [v["lambda_a"], v["lambda_b"]] for k, v in settings(hp0).items()},
                                      "n_boot": N_BOOT, "exploratory": True})
    save_json(out, OUT / "phantom_lambda.json")
    print("frozen reproduces step 03:", out["frozen_reproduces_step03"])


if __name__ == "__main__":
    main()
