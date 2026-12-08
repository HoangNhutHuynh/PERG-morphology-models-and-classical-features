# Copyright (c) 2026 Hoang Nhut Huynh
# Author: Hoang Nhut Huynh
# PERG-IOBA morphology models (BEAM-PERG and IOTA). Released under the MIT License.
"""IOTA operator estimation (plan §4.2–4.6).

Operator class: (T_{a,b} x)(t) = exp((B a)(t)) * x(gamma_b(t)),
  B: cubic B-spline basis with M functions on [0, 150 ms];
  gamma_b: monotone diffeomorphism of [0, t_end] with gamma' ∝ exp(B b), gamma(0)=0, gamma(t_end)=t_end.
Coordinates v = (a, b) in R^{2M}.

Midpoint (symmetric) estimation:  T_{v/2} x_R ≈ T_{-v/2} x_L, so swapping the eyes gives v -> -v.
Why exact: J_swap(v) == J(-v) term by term, the regularizer is even, the box is symmetric, the
start is 0, and gradients are central differences ("3-point"), so L-BFGS-B follows the mirror path.
(The midpoint idea is borrowed from symmetric image registration, SyN — a tool, not the contribution.)

Scale invariance (Proposition 1): the data term is divided by the record's own mean-wave energy E,
and replicate weights are relative (mean 1), so multiplying both eyes by c leaves J unchanged.
Drift (plan §4.1): profiled out of the residual by the linear projection data.detrend; being linear
and odd, it preserves both exact properties above.
"""
from functools import lru_cache

import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import minimize

import config
import data

T = data.T_MS
T_END = float(T[-1])


@lru_cache(maxsize=None)
def spline_basis(M: int) -> np.ndarray:
    """(N, M) clamped cubic B-spline design matrix on [0, EPOCH_MS]."""
    k = 3
    brk = np.linspace(0.0, config.EPOCH_MS, M - k + 1)
    knots = np.r_[[brk[0]] * k, brk, [brk[-1]] * k]
    B = BSpline.design_matrix(T, knots, k).toarray()
    assert B.shape == (config.N_SAMPLES, M)
    return B


def gain(a, B):
    return np.exp(B @ a)


def warp(b, B):
    g = np.exp(B @ b)
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (g[1:] + g[:-1]))])
    return T_END * cum / cum[-1]


def transform(x, a, b, B, s=1.0):
    """T_{s v} applied to each row of x ((N,) or (K, N)); returns (K, N). Keeps x(0)=0 -> 0."""
    gam = warp(s * b, B)
    G = gain(s * a, B)
    return np.stack([G * np.interp(gam, T, xi) for xi in np.atleast_2d(x)])


def inverse_transform(y, a, b, B, s=1.0):
    """Inverse of transform for a single (N,) signal: x(u) = y(ginv(u)) / G(ginv(u))."""
    gam = warp(s * b, B)
    ginv = np.interp(T, gam, T)
    return np.interp(ginv, T, y) / np.interp(ginv, T, gain(s * a, B))


def pair_weights(R, L):
    """Relative per-pair weights (mean 1). K <= 2: equal (two residuals are mirror images)."""
    K = len(R)
    if K < 3:
        return np.ones(K)
    s2 = 0.5 * (np.sum((R - R.mean(0)) ** 2, axis=1) + np.sum((L - L.mean(0)) ** 2, axis=1))
    w = 1.0 / np.maximum(s2, 1e-12)
    return w / w.mean()


def objective(R, L, hp, variant="full"):
    """Build the estimation problem. Returns (J_full, data_term, free_mask, bounds, M, K).

    J_full(v) takes the full 2M vector (diagnostics/tests); estimate() optimizes the free part.
    """
    R = np.atleast_2d(np.asarray(R, dtype=float))
    L = np.atleast_2d(np.asarray(L, dtype=float))
    K = min(len(R), len(L))
    R, L = R[:K], L[:K]
    if variant == "a5_mean_phase_only":
        R, L = R.mean(0, keepdims=True), L.mean(0, keepdims=True)
    K = len(R)
    # Drift is profiled out of the RESIDUAL (linear projection, odd in res), not removed from the
    # inputs: detrending does not commute with T, so pre-detrending would bias the fit.
    project = (lambda r: r) if variant == "a6_no_detrend" else data.detrend
    Rd, Ld = data.detrend(R), data.detrend(L)
    w = pair_weights(Rd, Ld) if variant != "a5_mean_phase_only" else np.ones(K)
    E = 0.5 * (np.sum(Rd.mean(0) ** 2) + np.sum(Ld.mean(0) ** 2)) + 1e-12

    M = int(hp["M"])
    B = spline_basis(M)
    D = np.diff(np.eye(M), axis=0)
    la, lb = float(hp["lambda_a"]), float(hp["lambda_b"])

    free = np.ones(2 * M, bool)
    if variant == "a3_warp_only":
        free[:M] = False
    if variant == "a4_gain_only":
        free[M:] = False

    def data_term(v):
        a, b = v[:M], v[M:]
        if variant == "a2_one_way":
            res = transform(R, a, b, B, 1.0) - L
        elif variant == "x_cross":
            # revision: cross-replicate loss, mean over pairs i != j of <res_i, res_j>; with
            # independent replicate noise its expectation has no transformed-noise term (K >= 2)
            res = project(transform(R, a, b, B, 0.5) - transform(L, a, b, B, -0.5))
            G = res @ res.T
            return float((G.sum() - np.trace(G)) / (K * (K - 1) * E))
        else:
            res = transform(R, a, b, B, 0.5) - transform(L, a, b, B, -0.5)
        res = project(res)
        return float(np.sum(w[:, None] * res ** 2) / (K * E))

    def J_full(v):
        a, b = v[:M], v[M:]
        reg = la * (a @ a + np.sum((D @ a) ** 2)) + lb * (b @ b + np.sum((D @ b) ** 2))
        return data_term(v) + reg

    bounds = ([(-config.COEF_BOUND_ALPHA, config.COEF_BOUND_ALPHA)] * M
              + [(-config.COEF_BOUND_BETA, config.COEF_BOUND_BETA)] * M)
    return J_full, data_term, free, bounds, M, K


def estimate(R, L, hp, variant="full"):
    """Estimate v for one record. R, L: (K, N) phases of each eye (QC-passed), paired by phase.

    variant in config.ESTIMATOR_VARIANTS. Returns dict(v, r_hat, r0, J, n_at_bound, success, n_pairs).
    r_hat: normalized data term at the optimum (mismatch signal, plan §4.5); r0: same at v=0.
    Tight tolerances so the reported minimizer does not depend on round-off along flat directions.
    """
    J_full, data_term, free, bounds, M, K = objective(R, L, hp, variant)

    def J(u):
        v = np.zeros(2 * M)
        v[free] = u
        return J_full(v)

    bnd = [bd for bd, f in zip(bounds, free) if f]
    res = minimize(J, np.zeros(int(free.sum())), method="L-BFGS-B", jac="3-point", bounds=bnd,
                   options={"maxiter": config.MAXITER, "ftol": config.FTOL, "gtol": config.GTOL})
    v = np.zeros(2 * M)
    v[free] = res.x
    lo = np.array([b[0] for b in bnd])
    hi = np.array([b[1] for b in bnd])
    at_bound = int(np.sum((np.abs(res.x - lo) < 1e-6) | (np.abs(res.x - hi) < 1e-6)))
    return {"v": v, "r_hat": data_term(v), "r0": data_term(np.zeros(2 * M)), "J": float(res.fun),
            "n_at_bound": at_bound, "success": bool(res.success), "n_pairs": int(K)}


def gauge_basis(M):
    """(M, M-1) orthonormal basis of the zero-sum subspace 1'b = 0 (the warp is invariant to b + c 1)."""
    U = np.linalg.svd(np.eye(M) - 1.0 / M)[0]
    return U[:, :M - 1]


def estimate_gauge(R, L, hp, variant="full", x0=None):
    """Revision (post-review extension): same objective with the warp coefficients constrained to
    1'b = 0 through b = Q eta, so no estimate carries the unidentifiable constant mode. Box on
    a as before and on eta (+-COEF_BOUND_BETA). Returns the same dict as estimate()."""
    J_full, data_term, free, bounds, M, K = objective(R, L, hp, variant)
    Q = gauge_basis(M)
    to_v = lambda u: np.r_[u[:M], Q @ u[M:]]
    bnd = [(-config.COEF_BOUND_ALPHA, config.COEF_BOUND_ALPHA)] * M + [(-config.COEF_BOUND_BETA, config.COEF_BOUND_BETA)] * (M - 1)
    u0 = np.zeros(2 * M - 1) if x0 is None else np.r_[x0[:M], Q.T @ x0[M:]]
    res = minimize(lambda u: J_full(to_v(u)), u0, method="L-BFGS-B", jac="3-point", bounds=bnd,
                   options={"maxiter": config.MAXITER, "ftol": config.FTOL, "gtol": config.GTOL})
    v = to_v(res.x)
    lo = np.array([b[0] for b in bnd]); hi = np.array([b[1] for b in bnd])
    at_bound = int(np.sum((np.abs(res.x - lo) < 1e-6) | (np.abs(res.x - hi) < 1e-6)))
    return {"v": v, "r_hat": data_term(v), "r0": data_term(np.zeros(2 * M)), "J": float(res.fun),
            "n_at_bound": at_bound, "success": bool(res.success), "n_pairs": int(K)}


def feature_vector(v, r_hat, hp, variant="full", signed=False, use_norm=True, use_resid=True):
    """Classifier features from one estimate (plan §4.5).

    Primary (signed=False): |coords|, ||coords||, r_hat  -> invariant to eye swap (v -> -v).
    Direction (signed=True, use_norm=False, use_resid=False): signed coords only (antisymmetric).
    variant 'a1_raw_coords': coords = raw samples of a(t)-1 and gamma(t)-t (ablation A1).
    """
    M = int(hp["M"])
    v = np.asarray(v, dtype=float)
    if variant == "a1_raw_coords":
        B = spline_basis(M)
        grid = np.linspace(0, config.N_SAMPLES - 1, M).astype(int)
        coords = np.r_[(gain(v[:M], B) - 1.0)[grid], (warp(v[M:], B) - T)[grid]]
    else:
        coords = v
    out = coords if signed else np.abs(coords)
    if use_norm:
        out = np.r_[out, np.linalg.norm(coords)]
    if use_resid:
        out = np.r_[out, r_hat]
    return out
