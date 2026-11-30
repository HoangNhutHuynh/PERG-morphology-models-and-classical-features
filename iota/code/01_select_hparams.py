# Copyright (c) 2026 Hoang Nhut Huynh
# Author: Hoang Nhut Huynh
# PERG-IOBA morphology models (BEAM-PERG and IOTA). Released under the MIT License.
"""Step 01 — label-free hyperparameter selection on the PILOT ONLY, then freeze (plan §4.4).

Criterion: cross-phase prediction. Estimate v from the phase-1 pair, predict LE phase 2 from
RE phase 2 (R2 -> midpoint -> L), error = ||pred - L2||^2 / ||L2||^2 (detrended). Grid:
M x lambda_a x lambda_b. Ties broken toward the simpler model (smaller M, larger lambdas).
No label is read. After this step: commit + `git tag iota-v1.0` (freeze).

Outputs (results/hparams/): hparam_grid.csv, iota_hparams.json
Verify: chosen mean error < error without transform (err_identity); grid has 100 rows;
        report median_reg_share of the chosen config (near 1 = regularization dominates -> shrinkage).
"""
import itertools

import numpy as np
import pandas as pd

import config
import data
import iota_op
from utils import run_metadata, save_json, set_seeds

OUT = config.RESULTS_DIR / "hparams"
SEED = 111


def main():
    set_seeds(SEED)
    pilot = (config.RESULTS_DIR / "prep" / "pilot_ids.txt").read_text(encoding="utf-8").split()
    pairs = []
    for rid in pilot:
        ph, _ = data.load_record(rid)
        if len(ph["RE"]) >= 2 and len(ph["LE"]) >= 2:
            pairs.append((rid, ph["RE"], ph["LE"]))
    print(f"pilot records usable (>=2 phases both eyes): {len(pairs)}")

    # errors measured after profiling drift out of the difference (same convention as estimate)
    err_id = np.mean([np.sum(data.detrend(R[1] - L[1]) ** 2) / np.sum(data.detrend(L[1]) ** 2)
                      for _, R, L in pairs])
    rows = []
    for M, la, lb in itertools.product(config.HPARAM_M_GRID, config.HPARAM_LAMBDA_GRID,
                                       config.HPARAM_LAMBDA_GRID):
        hp = {"M": M, "lambda_a": la, "lambda_b": lb}
        B = iota_op.spline_basis(M)
        errs, reg_share = [], []
        for _, R, L in pairs:
            est = iota_op.estimate(R[:1], L[:1], hp)
            reg_share.append(1 - est["r_hat"] / max(est["J"], 1e-300))   # over-regularization flag
            a, b = est["v"][:M], est["v"][M:]
            mid = iota_op.transform(R[1], a, b, B, 0.5)[0]
            pred = iota_op.inverse_transform(mid, a, b, B, -0.5)
            errs.append(np.sum(data.detrend(pred - L[1]) ** 2) / np.sum(data.detrend(L[1]) ** 2))
        rows.append({**hp, "mean_err": float(np.mean(errs)), "median_err": float(np.median(errs)),
                     "median_reg_share": float(np.median(reg_share))})
        print(rows[-1])
    grid = pd.DataFrame(rows).sort_values(["mean_err", "M", "lambda_a", "lambda_b"],
                                          ascending=[True, True, False, False])
    OUT.mkdir(parents=True, exist_ok=True)
    grid.to_csv(OUT / "hparam_grid.csv", index=False)
    best = grid.iloc[0]
    hp = {"M": int(best["M"]), "lambda_a": float(best["lambda_a"]), "lambda_b": float(best["lambda_b"])}
    save_json({**hp, "mean_err": float(best["mean_err"]), "err_identity": float(err_id),
               "median_reg_share": float(best["median_reg_share"]),
               "n_pilot_records": len(pairs), "criterion": "cross-phase LE2 prediction (label-free)",
               "freeze": "commit + git tag iota-v1.0 after this step",
               "meta": run_metadata(SEED, {"grid_M": config.HPARAM_M_GRID,
                                           "grid_lambda": config.HPARAM_LAMBDA_GRID})},
              OUT / "iota_hparams.json")
    print(f"\nselected {hp}: mean err {best['mean_err']:.3f} vs no-transform {err_id:.3f}")


if __name__ == "__main__":
    main()
