# Copyright (c) 2026 Hoang Nhut Huynh
# Author: Hoang Nhut Huynh
# PERG-IOBA morphology models (BEAM-PERG and IOTA). Released under the MIT License.
"""Step 27: phantoms with independent noise and estimator controls (Reviewer 2, round 2: R3-01 to R3-07).

Replaces the noise model of 26 (centered replicate deviations keep the replicate mean fixed):
every replicate of every eye receives an independent noise draw from a bank of drift-free replicate
residuals of OTHER patients (scaled by sqrt(K/(K-1)), unit sd, random sign and circular shift,
re-zero-referenced), so the mean waveform carries noise of variance sigma^2/K.
Templates: Normal non-pilot records with K >= 2 in both eyes; s = mean RE waveform, K = min(K_RE, K_LE).
Noise is set by a target SNR of the replicate mean, SNR = RMS(P s) / (sigma / sqrt K).
Families: mixed (random gain and warp), gain only (b* = 0), warp only (a* = 0), null (v* = 0,
also with the RE noise doubled). b* is centered (1'b* = 0).
Estimators (frozen M and lambdas): full (pre-specified IOTA), mean (a5: mean waveforms only),
cross (x_cross: cross-replicate loss), gauge (full with explicit 1'b = 0).
Metrics: relative coefficient error, gain-field RMSE (log gain), warp RMSE (ms), identity errors
(no transform), shrinkage slope <v_hat, v*>/<v*, v*> for gain and warp, cross-talk (warp error under
gain-only injection and vice versa), operator norm under the null, noise energy of the realized mean.
Also, noise free: projected Jacobian SVD of the midpoint residual at v = 0 and at v* (A2), five
random starts (A7), and common or one-eye additive drift (A6).
Usage: python 27_phantom_v3.py --n-jobs 16 [--snr inf 10 5 3 2 1 0.5] [--reps 2] [--dirs 1]
Output: results/phantom_v3/{rows.csv, jacobian.csv, multistart.csv, drift.csv, summary.json}
"""
import argparse
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import minimize
import config, data, iota_op
from cvlib import load_hparams
from utils import run_metadata, save_json

OUT = config.RESULTS_DIR / "phantom_v3"
SEED = 2727
LEVELS = (0.1, 0.2, 0.3, 0.5, 0.8)
EST = ("full", "mean", "cross", "gauge")
T = data.T_MS


def W(x, v, B, M):
    mid = iota_op.transform(x, v[:M], v[M:], B, 0.5)[0]
    return iota_op.inverse_transform(mid, v[:M], v[M:], B, -0.5)


def fit(est, R, L, hp):
    if est == "gauge":
        return iota_op.estimate_gauge(R, L, hp)["v"]
    return iota_op.estimate(R, L, hp, {"full": "full", "mean": "a5_mean_phase_only", "cross": "x_cross"}[est])["v"]


def center(v, M):
    v = v.copy(); v[M:] -= v[M:].mean(); return v


def metrics_row(vh, vt, B, M):
    vh, vt = center(vh, M), center(vt, M)
    ga = lambda v: B @ v[:M]
    wp = lambda v: iota_op.warp(v[M:], B)
    rms = lambda x: float(np.sqrt(np.mean(x ** 2)))
    out = {"gain_rmse": rms(ga(vh) - ga(vt)), "warp_rmse_ms": rms(wp(vh) - wp(vt)),
           "id_gain": rms(ga(vt)), "id_warp_ms": rms(wp(vt) - T), "norm_hat": float(np.linalg.norm(vh)),
           "norm_true": float(np.linalg.norm(vt)), "coef_rmse": rms(vh - vt)}
    out["rel_err"] = float(np.linalg.norm(vh - vt) / np.linalg.norm(vt)) if np.linalg.norm(vt) > 0 else np.nan
    for part, sl in (("gain", slice(0, M)), ("warp", slice(M, 2 * M))):
        den = float(vt[sl] @ vt[sl])
        out[f"shrink_{part}"] = float(vh[sl] @ vt[sl]) / den if den > 1e-12 else np.nan
    out["mean_loggain"] = float(np.mean(ga(vh)))
    return out


def noise_draw(rng, bank, n, sigma):
    e = sigma * rng.choice([-1.0, 1.0]) * np.roll(bank[rng.integers(len(bank))], rng.integers(n))
    return e - e[0]


def residual_vec(R, L, v, B, M):
    return data.detrend(iota_op.transform(R, v[:M], v[M:], B, 0.5) - iota_op.transform(L, v[:M], v[M:], B, -0.5)).ravel()


def jacobian_stats(s, vt, B, M, h=1e-4):
    Q = iota_op.gauge_basis(M)
    out = {}
    for tag, v0 in (("v0", np.zeros(2 * M)), ("vstar", vt)):
        R, L = s[None], W(s, vt, B, M)[None]
        cols = []
        for i in range(2 * M - 1):        # gauge-fixed coordinates: a (M) and eta (M-1)
            d = np.zeros(2 * M)
            if i < M:
                d[i] = h
            else:
                d[M:] = h * Q[:, i - M]
            cols.append((residual_vec(R, L, v0 + d, B, M) - residual_vec(R, L, v0 - d, B, M)) / (2 * h))
        sv = np.linalg.svd(np.array(cols).T, compute_uv=False)
        out.update({f"{tag}_smin": float(sv[-1]), f"{tag}_smax": float(sv[0]), f"{tag}_cond": float(sv[0] / max(sv[-1], 1e-300)),
                    f"{tag}_rank": int(np.sum(sv > 1e-6 * sv[0]))})
    return out


def one_template(i, rid, hp, s_scale, bank, owner_pat, pat, snrs, reps, dirs):
    M = hp["M"]; B = iota_op.spline_basis(M)
    rng = np.random.default_rng([SEED, i])
    ph = data.load_record(rid)[0]
    K = min(len(ph["RE"]), len(ph["LE"]))
    s = ph["RE"].mean(0)
    allowed = bank[owner_pat != pat]
    rows, jac, ms, dr = [], [], [], []
    for level in LEVELS:
        for d in range(dirs):
            z = rng.normal(size=2 * M)
            for fam in ("mixed", "gain", "warp"):
                zz = z.copy()
                if fam == "gain":
                    zz[M:] = 0
                if fam == "warp":
                    zz[:M] = 0
                vt = center(level * s_scale * zz / np.linalg.norm(zz), M)
                sL = W(s, vt, B, M)
                rmsR, rmsL = [np.sqrt(np.mean(data.detrend(x) ** 2)) for x in (s, sL)]
                for snr in snrs:
                    for rep in range(1 if np.isinf(snr) else reps):
                        sgR, sgL = (0.0, 0.0) if np.isinf(snr) else (rmsR * np.sqrt(K) / snr, rmsL * np.sqrt(K) / snr)
                        R = np.stack([s + noise_draw(rng, allowed, len(s), sgR) for _ in range(K)])
                        L = np.stack([sL + noise_draw(rng, allowed, len(s), sgL) for _ in range(K)])
                        mean_noise = float(np.sqrt(np.mean(data.detrend(R.mean(0) - s) ** 2)))
                        for est in EST:
                            vh = fit(est, R, L, hp)
                            rows.append({"id_record": rid, "family": fam, "level": level, "dir": d, "snr": snr, "rep": rep,
                                         "estimator": est, "mean_noise_rms": mean_noise, "sigma_target": sgR,
                                         **metrics_row(vh, vt, B, M)})
                if fam == "mixed" and d == 0:
                    jac.append({"id_record": rid, "level": level, **jacobian_stats(s, vt, B, M)})
                    if level == 0.3:
                        J_full = iota_op.objective(s[None].repeat(K, 0), sL[None].repeat(K, 0), hp)[0]
                        bnd = [(-config.COEF_BOUND_ALPHA, config.COEF_BOUND_ALPHA)] * M + [(-config.COEF_BOUND_BETA, config.COEF_BOUND_BETA)] * M
                        for st in range(5):
                            x0 = np.zeros(2 * M) if st == 0 else rng.uniform(-0.5, 0.5, 2 * M)
                            r = minimize(J_full, x0, method="L-BFGS-B", jac="3-point", bounds=bnd,
                                         options={"maxiter": config.MAXITER, "ftol": config.FTOL, "gtol": config.GTOL})
                            ms.append({"id_record": rid, "start": st, "J": float(r.fun), **metrics_row(r.x, vt, B, M)})
                        tt = T / T[-1]
                        for amp in (2.0, 5.0):
                            drift = amp * (0.5 * tt + 0.5 * tt ** 2)      # zero at t = 0, amp uV at 150 ms
                            base = iota_op.estimate(s[None].repeat(K, 0), sL[None].repeat(K, 0), hp)["v"]
                            for where in ("common", "one_eye"):
                                Rd = s + drift
                                Ld = sL + drift if where == "common" else sL
                                vh = iota_op.estimate(Rd[None].repeat(K, 0), Ld[None].repeat(K, 0), hp)["v"]
                                dr.append({"id_record": rid, "drift_uV": amp, "where": where,
                                           "dv_norm": float(np.linalg.norm(center(vh, M) - center(base, M))),
                                           **{f"vs_true_{k}": x for k, x in metrics_row(vh, vt, B, M).items() if k in ("gain_rmse", "warp_rmse_ms", "rel_err")}})
    # null: no asymmetry, equal noise and RE noise doubled
    for snr in [x for x in snrs if not np.isinf(x)]:
        for rho in (1.0, 2.0):
            for rep in range(reps):
                sg = np.sqrt(np.mean(data.detrend(s) ** 2)) * np.sqrt(K) / snr
                R = np.stack([s + noise_draw(rng, allowed, len(s), rho * sg) for _ in range(K)])
                L = np.stack([s + noise_draw(rng, allowed, len(s), sg) for _ in range(K)])
                for est in EST:
                    vh = center(fit(est, R, L, hp), M)
                    rows.append({"id_record": rid, "family": f"null_rho{rho:g}", "level": 0.0, "dir": 0, "snr": snr, "rep": rep,
                                 "estimator": est, "norm_hat": float(np.linalg.norm(vh)), "mean_loggain": float(np.mean(B @ vh[:M])),
                                 "warp_rmse_ms": float(np.sqrt(np.mean((iota_op.warp(vh[M:], B) - T) ** 2)))})
    return rows, jac, ms, dr


def summarize(df):
    out = {}
    keys = ["rel_err", "gain_rmse", "warp_rmse_ms", "id_gain", "id_warp_ms", "shrink_gain", "shrink_warp", "mean_noise_rms"]
    for (fam, est, lv, snr), d in df[~df.family.str.startswith("null")].groupby(["family", "estimator", "level", "snr"]):
        out[f"{fam}|{est}|{lv}|{snr}"] = {k: float(d[k].median()) for k in keys if k in d}
    for (fam, est, snr), d in df[df.family.str.startswith("null")].groupby(["family", "estimator", "snr"]):
        out[f"{fam}|{est}|0|{snr}"] = {"median_norm": float(d.norm_hat.median()), "mean_loggain": float(d.mean_loggain.mean()),
                                       "median_warp_ms": float(d.warp_rmse_ms.median())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=8)
    ap.add_argument("--snr", type=float, nargs="*", default=[np.inf, 10, 5, 3, 2, 1, 0.5])
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--dirs", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N templates")
    a = ap.parse_args()
    hp = load_hparams(); M = hp["M"]; B = iota_op.spline_basis(M)
    b0 = np.linspace(-0.3, 0.4, M)
    assert np.allclose(iota_op.warp(b0, B), iota_op.warp(b0 + 0.7, B))
    rec = pd.read_csv(config.RESULTS_DIR / "prep" / "records.csv", dtype={"id_record": str})
    src = rec[rec["is_normal"] & ~rec["in_pilot_patient"] & (rec["K_RE"] >= 2) & (rec["K_LE"] >= 2)]
    if a.limit:
        src = src.head(a.limit)
    s_scale = float(np.median([np.linalg.norm(iota_op.estimate(*[data.load_record(r)[0][e] for e in ("RE", "LE")], hp)["v"]) for r in src.id_record]))
    bank, owner = [], []
    for r in rec[~rec["in_pilot_patient"]].itertuples():
        ph = data.load_record(r.id_record)[0]
        for eye in ("RE", "LE"):
            X = ph[eye]; K = len(X)
            if K < 2:
                continue
            res = data.drift_free_residuals(X) * np.sqrt(K / (K - 1))
            if res.std() <= 0:
                continue
            for k in range(K):
                bank.append(res[k] / res.std()); owner.append(r.patient)
    bank, owner = np.array(bank), np.array(owner)
    res = Parallel(n_jobs=a.n_jobs)(delayed(one_template)(i, r.id_record, hp, s_scale, bank, owner, r.patient, a.snr, a.reps, a.dirs)
                                    for i, r in enumerate(src.itertuples()))
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([x for r in res for x in r[0]]); df.to_csv(OUT / "rows.csv", index=False)
    jac = pd.DataFrame([x for r in res for x in r[1]]); jac.to_csv(OUT / "jacobian.csv", index=False)
    ms = pd.DataFrame([x for r in res for x in r[2]]); ms.to_csv(OUT / "multistart.csv", index=False)
    dr = pd.DataFrame([x for r in res for x in r[3]]); dr.to_csv(OUT / "drift.csv", index=False)
    g = ms.groupby("id_record")
    summ = {"n_templates": int(len(src)), "standard_scale_s": s_scale, "noise_bank": int(len(bank)),
            "by_condition": summarize(df),
            "jacobian": {c: float(jac[c].median()) for c in jac.columns if c not in ("id_record", "level")},
            "jacobian_cond_p90": {c: float(jac[c].quantile(0.9)) for c in ("v0_cond", "vstar_cond")},
            "multistart": {"median_J_range": float((g.J.max() - g.J.min()).median()),
                           "max_J_range": float((g.J.max() - g.J.min()).max()),
                           "median_rel_err_range": float((g.rel_err.max() - g.rel_err.min()).median())},
            "drift": {f"{w}|{amp}": {"median_dv_norm": float(d.dv_norm.median()), "median_warp_err_ms": float(d.vs_true_warp_rmse_ms.median()),
                                    "median_gain_err": float(d.vs_true_gain_rmse.median())} for (w, amp), d in dr.groupby(["where", "drift_uV"])},
            "meta": run_metadata(SEED, {"levels": list(LEVELS), "snr": [str(x) for x in a.snr], "reps": a.reps, "dirs": a.dirs,
                                        **{k: hp[k] for k in ("M", "lambda_a", "lambda_b")}})}
    save_json(summ, OUT / "summary.json")
    print({k: v for k, v in summ.items() if k not in ("by_condition", "meta")})


if __name__ == "__main__":
    main()
