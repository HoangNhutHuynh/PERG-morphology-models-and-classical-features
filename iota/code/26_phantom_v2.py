# Copyright (c) 2026 Hoang Nhut Huynh
# Author: Hoang Nhut Huynh
# PERG-IOBA morphology models (BEAM-PERG and IOTA). Released under the MIT License.
"""Step 26: revised phantoms for the frozen IOTA estimator (Reviewer 2, R2-08, R2-10, R2-11, R2-12).

Changes from step 03 (03 is kept unchanged as the pre-specified result):
  * Gauge: gamma_b depends on b only up to b + c*1 (the spline basis sums to one). The ridge term
    already makes every estimate satisfy 1'b = 0, so injected b* is projected onto 1'b = 0 too;
    otherwise part of v* cannot be recovered by construction.
  * Injection uses the exact map the midpoint model fits between eyes,
    W_v = T_{-v/2}^{-1} T_{v/2}, instead of the full-step T_v.
  * Recovery is also reported in physical units: RMS of gamma_hat - gamma_true in ms and RMS of
    log gain difference.
Designs (frozen M, lambdas from step 01; every Normal non-pilot record with K >= 2 in both eyes is
a template; one random unit direction per template, level and noise scale):
  relative  as 03: L'_k = W_{v*}(mean L) + (L_k - mean L); target v_hat(R, L') - v_hat(R, L)
  shared    R_k = s + c e_Rk, L_k = W_{v*}(s) + c e_Lk, with s the template (mean of RE),
            e the real drift-free replicate residuals of each eye and c the noise scale
            (0 = noise free, 0.5, 1, 2). The true operator is exactly v*.
  null_bias shared design with v* = 0 and the RE residuals scaled by rho in {0.5, 1, 2}, LE by 1:
            the fitted log gain should be 0; a non-zero mean shows noise-induced bias (R2-12).
Usage: python 26_phantom_v2.py --n-jobs 8
Output: results/phantom_v2/{phantom_v2_rows.csv, phantom_v2_summary.json}
"""
import argparse
import numpy as np, pandas as pd
from joblib import Parallel, delayed
import config, data, iota_op
from cvlib import load_hparams
from utils import run_metadata, save_json

OUT = config.RESULTS_DIR / "phantom_v2"
SEED = 2626
NOISE_SCALES = (0.0, 0.5, 1.0, 2.0)
RHOS = (0.5, 1.0, 2.0)


def gauge(v, M):
    v = v.copy(); v[M:] -= v[M:].mean(); return v


def W(x, v, B, M):
    """Exact inter-eye map of the midpoint model: x -> T_{-v/2}^{-1}(T_{v/2} x)."""
    mid = iota_op.transform(x, v[:M], v[M:], B, 0.5)[0]
    return iota_op.inverse_transform(mid, v[:M], v[M:], B, -0.5)


def phys_err(vh, vt, B, M):
    g = iota_op.warp(vh[M:], B) - iota_op.warp(vt[M:], B)
    la = B @ (vh[:M] - vt[:M])
    return float(np.sqrt(np.mean(g ** 2))), float(np.sqrt(np.mean(la ** 2)))


def one_template(rid, hp, s_scale, seed):
    M = hp["M"]; B = iota_op.spline_basis(M)
    rng = np.random.default_rng(seed)
    ph = data.load_record(rid)[0]
    R, L = ph["RE"], ph["LE"]
    K = min(len(R), len(L)); R, L = R[:K], L[:K]
    eR, eL = R - R.mean(0), L - L.mean(0)
    tmpl = R.mean(0)
    rows = []
    v0 = iota_op.estimate(R, L, hp)["v"]
    for level in config.G1_LEVELS:
        z = rng.normal(size=2 * M)
        vs = gauge(level * s_scale * z / np.linalg.norm(z), M)
        # relative design (fixed 03)
        Lp = W(L.mean(0), vs, B, M) + eL
        dv = iota_op.estimate(R, Lp, hp)["v"] - v0
        rows.append({"design": "relative", "id_record": rid, "level": level, "c": 1.0,
                     "v_true": vs.tolist(), "v_hat": dv.tolist(), **dict(zip(("warp_rms_ms", "loggain_rms"), phys_err(dv, vs, B, M)))})
        for c in NOISE_SCALES:
            Rs = tmpl + c * eR
            Ls = W(tmpl, vs, B, M) + c * eL
            vh = iota_op.estimate(Rs, Ls, hp)["v"]
            rows.append({"design": "shared", "id_record": rid, "level": level, "c": c,
                         "snr_template": float(np.sqrt(np.mean(data.detrend(tmpl) ** 2)) / max(c * np.std(data.detrend(eR)), 1e-12)) if c > 0 else np.inf,
                         "v_true": vs.tolist(), "v_hat": vh.tolist(), **dict(zip(("warp_rms_ms", "loggain_rms"), phys_err(vh, vs, B, M)))})
    for rho in RHOS:
        vh = iota_op.estimate(tmpl + rho * eR, tmpl + eL, hp)["v"]
        rows.append({"design": "null_bias", "id_record": rid, "level": 0.0, "c": rho,
                     "v_true": [0.0] * (2 * M), "v_hat": vh.tolist(),
                     "mean_loggain": float(np.mean(B @ vh[:M])),
                     **dict(zip(("warp_rms_ms", "loggain_rms"), phys_err(vh, np.zeros(2 * M), B, M)))})
    return rows, np.linalg.norm(v0)


def corr_parts(df, M):
    vt = np.vstack(df.v_true.to_numpy()); vh = np.vstack(df.v_hat.to_numpy())
    cc = lambda a, b: float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
    return {"corr_all": cc(vh, vt), "corr_gain": cc(vh[:, :M], vt[:, :M]), "corr_warp": cc(vh[:, M:], vt[:, M:]),
            "median_warp_rms_ms": float(df.warp_rms_ms.median()), "median_loggain_rms": float(df.loggain_rms.median()),
            "median_rel_err": float(np.median(np.linalg.norm(vh - vt, axis=1) / np.linalg.norm(vt, axis=1)))}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n-jobs", type=int, default=4); a = ap.parse_args()
    hp = load_hparams(); M = hp["M"]
    B = iota_op.spline_basis(M); b = np.linspace(-0.3, 0.4, M)
    assert np.allclose(iota_op.warp(b, B), iota_op.warp(b + 0.7, B)), "gauge invariance of the warp"
    rec = pd.read_csv(config.RESULTS_DIR / "prep" / "records.csv", dtype={"id_record": str})
    src = rec[rec["is_normal"] & ~rec["in_pilot_patient"] & (rec["K_RE"] >= 2) & (rec["K_LE"] >= 2)]["id_record"].tolist()
    norms = [np.linalg.norm(iota_op.estimate(*[data.load_record(r)[0][e] for e in ("RE", "LE")], hp)["v"]) for r in src]
    s_scale = float(np.median(norms))
    res = Parallel(n_jobs=a.n_jobs)(delayed(one_template)(r, hp, s_scale, SEED + i) for i, r in enumerate(src))
    df = pd.DataFrame([row for rows, _ in res for row in rows])
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "phantom_v2_rows.csv", index=False)
    summ = {"n_templates": len(src), "standard_scale_s": s_scale, "relative": {}, "shared": {}, "null_bias": {}}
    for lv, d in df[df.design == "relative"].groupby("level"):
        summ["relative"][str(lv)] = corr_parts(d, M)
    for (lv, c), d in df[df.design == "shared"].groupby(["level", "c"]):
        summ["shared"][f"level{lv}_c{c}"] = corr_parts(d, M)
    for rho, d in df[df.design == "null_bias"].groupby("c"):
        summ["null_bias"][f"rho{rho}"] = {"mean_loggain": float(d.mean_loggain.mean()),
                                          "median_abs_loggain": float(d.mean_loggain.abs().median()),
                                          "median_warp_rms_ms": float(d.warp_rms_ms.median())}
    summ["meta"] = run_metadata(SEED, {"levels": list(config.G1_LEVELS), "noise_scales": list(NOISE_SCALES), "rhos": list(RHOS),
                                       **{k: hp[k] for k in ("M", "lambda_a", "lambda_b")}})
    save_json(summ, OUT / "phantom_v2_summary.json")
    print({k: v for k, v in summ.items() if k != "meta"})


if __name__ == "__main__":
    main()
