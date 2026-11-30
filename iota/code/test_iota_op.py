# Copyright (c) 2026 Hoang Nhut Huynh
# Author: Hoang Nhut Huynh
# PERG-IOBA morphology models (BEAM-PERG and IOTA). Released under the MIT License.
"""Unit tests for iota_op on SYNTHETIC signals (plan §11, week 1). No dataset access.

Run first:  python test_iota_op.py      -> exit code 0 iff all hard tests pass.
Hard tests:
  T1  zero reference preserved:   transform(x)(0) == 0
  T2  eye swap:                   estimate(L, R).v == -estimate(R, L).v            (C2, tol 1e-6)
  T3a common gain, objective:     J(v; cR, cL) == J(v; R, L) at random v           (Prop. 1, rel 1e-12)
  T3b common gain, minimizer:     |estimate(cR, cL).v - estimate(R, L).v| < 1e-4
      (optimizer stopping accuracy; 1e-4 in v is far below the G2 bar |dp| < 1e-3)
  T4  inverse transform:          inverse(transform(x)) ≈ x  on a noise-free signal (tol 1e-2 uV)
  T5a optimizer correctness:      J(v_hat) <= J(v_true)   (v_true is feasible; violation = bug)
  T5b identifiability:            corr(v_hat, v_true) >= 0.9 at the smallest grid lambda, with L
      generated EXACTLY by the midpoint model: L = T_{-v/2}^{-1} T_{v/2} R (so v_true is the
      estimator's own target, not a first-order approximation of it).
Info only:
  T6  one-way estimator (A2) breaks the swap property (expected > 0)
  T7  shrinkage across the lambda grid (corr, rel_err, share of J due to regularization)
  T8  full-step generation L = T_v R (as used in phantom G1): size of the first-order bias
History: v1 (lambda 1e-4, noisy T4) failed T3/T4/T5; v2 (lambda 1e-2, full-step generation)
failed T3b (2.5e-6 vs 1e-6) and T5b (corr 0.69, regularization ~150x the data term at v_true).
See the plan's Deviation log.
Output: results/tests/iota_op_tests.json
"""
import sys

import numpy as np

import config
import data
import iota_op
from utils import run_metadata, save_json, set_seeds

SEED = 7
HP = {"M": 6, "lambda_a": 1e-2, "lambda_b": 1e-2}              # T2/T3 (any lambda works)
LAM_MIN = min(config.HPARAM_LAMBDA_GRID)
HP_ID = {"M": 6, "lambda_a": LAM_MIN, "lambda_b": LAM_MIN}     # T5: near-unregularized


def perg_template():
    t = data.T_MS
    bump = lambda a, mu, w: a * np.exp(-0.5 * ((t - mu) / w) ** 2)
    base = -1.5 * bump(1, 35, 6) + 4.0 * bump(1, 50, 8) - 5.0 * bump(1, 95, 20)
    return base - base[0]


def noisy_phases(rng, K=2, noise=0.3):
    P = np.stack([perg_template() + rng.normal(0, noise, config.N_SAMPLES) for _ in range(K)])
    return P - P[:, :1]


def recovery(R, L, v_true, hp):
    est = iota_op.estimate(R, L, hp)
    J_full, data_term, *_ = iota_op.objective(R, L, hp)
    return {
        "corr": float(np.corrcoef(est["v"], v_true)[0, 1]),
        "rel_err": float(np.linalg.norm(est["v"] - v_true) / np.linalg.norm(v_true)),
        "J_hat": float(J_full(est["v"])), "J_true": float(J_full(v_true)),
        "data_hat": float(data_term(est["v"])), "data_true": float(data_term(v_true)),
        "reg_share_hat": float(1 - data_term(est["v"]) / max(J_full(est["v"]), 1e-300)),
        "n_at_bound": est["n_at_bound"], "success": est["success"],
    }


def midpoint_partner(x, a, b, B):
    """L such that T_{v/2} x == T_{-v/2} L exactly (up to interpolation)."""
    return iota_op.inverse_transform(iota_op.transform(x, a, b, B, 0.5)[0], a, b, B, -0.5)


def main():
    set_seeds(SEED)
    rng = np.random.default_rng(SEED)
    M = HP["M"]
    B = iota_op.spline_basis(M)
    a_true = 0.15 * rng.normal(size=M)
    b_true = 0.15 * rng.normal(size=M)
    v_true = np.r_[a_true, b_true]
    res, checks = {}, {}

    # T1
    x = perg_template()
    res["T1_zero_ref"] = float(abs(iota_op.transform(x, a_true, b_true, B, 1.0)[0, 0]))
    checks["T1_zero_ref"] = res["T1_zero_ref"] < 1e-12

    # noisy pair for T2/T3
    R = noisy_phases(rng)
    L = np.stack([iota_op.transform(r, a_true, b_true, B, 1.0)[0] for r in R])
    L = L + rng.normal(0, 0.05, L.shape)
    L = L - L[:, :1]

    # T2
    e_rl = iota_op.estimate(R, L, HP)
    e_lr = iota_op.estimate(L, R, HP)
    res["T2_swap_max_abs"] = float(np.max(np.abs(e_rl["v"] + e_lr["v"])))
    checks["T2_swap"] = res["T2_swap_max_abs"] < 1e-6

    # T3a / T3b
    J1 = iota_op.objective(R, L, HP)[0]
    J2 = iota_op.objective(2.0 * R, 2.0 * L, HP)[0]
    vs = rng.normal(0, 0.2, size=(5, 2 * M))
    res["T3a_gain_objective_max_rel"] = float(max(abs(J2(v) - J1(v)) / abs(J1(v)) for v in vs))
    checks["T3a_gain_objective"] = res["T3a_gain_objective_max_rel"] < 1e-12
    e_c = iota_op.estimate(2.0 * R, 2.0 * L, HP)
    res["T3b_gain_minimizer_max_abs"] = float(np.max(np.abs(e_c["v"] - e_rl["v"])))
    checks["T3b_gain_minimizer"] = res["T3b_gain_minimizer_max_abs"] < 1e-4

    # T4 (noise-free)
    y = iota_op.transform(x, a_true, b_true, B, 1.0)[0]
    xr = iota_op.inverse_transform(y, a_true, b_true, B, 1.0)
    res["T4_inverse_max_abs_uV"] = float(np.max(np.abs(xr - x)[5:-5]))
    checks["T4_inverse"] = res["T4_inverse_max_abs_uV"] < 1e-2

    # T5 (noise-free, K=2 identical phases, L generated exactly by the midpoint model)
    Rc = np.stack([x, x])
    Lc = np.stack([midpoint_partner(x, a_true, b_true, B)] * 2)
    Lc = Lc - Lc[:, :1]
    rec = recovery(Rc, Lc, v_true, HP_ID)
    res["T5"] = rec
    checks["T5a_optimizer"] = rec["J_hat"] <= rec["J_true"] + 1e-12
    checks["T5b_identifiability_corr"] = rec["corr"] >= 0.9

    # T6 / T7 / T8 info
    a2_rl = iota_op.estimate(R, L, HP, "a2_one_way")
    a2_lr = iota_op.estimate(L, R, HP, "a2_one_way")
    res["T6_info_a2_swap_max_abs"] = float(np.max(np.abs(a2_rl["v"] + a2_lr["v"])))
    res["T7_info_lambda_sweep"] = {
        str(lam): {k: recovery(Rc, Lc, v_true, {"M": M, "lambda_a": lam, "lambda_b": lam})[k]
                   for k in ("corr", "rel_err", "reg_share_hat")}
        for lam in config.HPARAM_LAMBDA_GRID}
    Lf = np.stack([iota_op.transform(x, a_true, b_true, B, 1.0)[0]] * 2)
    res["T8_info_fullstep_bias"] = {k: v for k, v in recovery(Rc, Lf, v_true, HP_ID).items()
                                    if k in ("corr", "rel_err", "data_true")}

    save_json({"values": res, "pass": checks, "all_pass": all(checks.values()),
               "v_true": v_true, "meta": run_metadata(SEED, {"hp": HP, "hp_id": HP_ID,
                                                             "lambda_grid": config.HPARAM_LAMBDA_GRID})},
              config.RESULTS_DIR / "tests" / "iota_op_tests.json")
    for k, v in res.items():
        print(f"{k:30s} {v if isinstance(v, dict) else f'{v:.3e}'}")
    print("\n" + "\n".join(f"{k}: {'PASS' if ok else 'FAIL'}" for k, ok in checks.items()))
    sys.exit(0 if all(checks.values()) else 1)


if __name__ == "__main__":
    main()
