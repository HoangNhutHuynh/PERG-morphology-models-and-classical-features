# Copyright (c) 2026 Hoang Nhut Huynh
# Author: Hoang Nhut Huynh
# PERG-IOBA morphology models (BEAM-PERG and IOTA). Released under the MIT License.
"""Step 02 — estimate the inter-ocular operator for every record and every estimator variant.

Per-record and label-free (plan §9.1): no cross-record information, no labels.
Also runs the eye-swap check on real data (claim C2): estimate(L, R) must equal -estimate(R, L)
for the full estimator; the one-way ablation A2 is reported for contrast.

Outputs (results/operators/): <variant>.csv (id_record, success, n_pairs, r_hat, r0, v_0..),
                              swap_check.json
Verify: success rate ~1 per variant; swap_check full max_abs < 1e-6.
"""
import argparse

import numpy as np
import pandas as pd

import config
import data
import iota_op
from cvlib import load_hparams
from utils import run_metadata, save_json, set_seeds

OUT = config.RESULTS_DIR / "operators"
SEED = 222


def main(variants):
    set_seeds(SEED)
    hp = load_hparams()
    rec = pd.read_csv(config.RESULTS_DIR / "prep" / "records.csv", dtype={"id_record": str})
    rec = rec[(rec["K_RE"] > 0) & (rec["K_LE"] > 0)]
    phases = {rid: data.load_record(rid)[0] for rid in rec["id_record"]}
    OUT.mkdir(parents=True, exist_ok=True)

    summary = {}
    for var in variants:
        rows = []
        for rid, ph in phases.items():
            e = iota_op.estimate(ph["RE"], ph["LE"], hp, var)
            rows.append({"id_record": rid, "success": e["success"], "n_pairs": e["n_pairs"],
                         "r_hat": e["r_hat"], "r0": e["r0"],
                         **{f"v_{i}": x for i, x in enumerate(e["v"])}})
        df = pd.DataFrame(rows)
        df.to_csv(OUT / f"{var}.csv", index=False)
        summary[var] = {"n": int(len(df)), "success_rate": float(df["success"].mean())}
        print(var, summary[var])

    swap = {}
    for var in ("full", "a2_one_way"):
        diffs = []
        for rid, ph in phases.items():
            v1 = iota_op.estimate(ph["RE"], ph["LE"], hp, var)["v"]
            v2 = iota_op.estimate(ph["LE"], ph["RE"], hp, var)["v"]
            diffs.append(np.max(np.abs(v1 + v2)))
        swap[var] = {"max_abs": float(np.max(diffs)), "median_abs": float(np.median(diffs))}
    save_json({"swap_check": swap, "variants": summary, "C2_pass": swap["full"]["max_abs"] < 1e-6,
               "meta": run_metadata(SEED, {"hp": hp})}, OUT / "swap_check.json")
    print("swap check:", swap)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=list(config.ESTIMATOR_VARIANTS))
    main(**vars(ap.parse_args()))
