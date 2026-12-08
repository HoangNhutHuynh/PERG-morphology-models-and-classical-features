# Copyright (c) 2026 Hoang Nhut Huynh
# Author: Hoang Nhut Huynh
# PERG-IOBA morphology models (BEAM-PERG and IOTA). Released under the MIT License.
"""Step 09: audit of the matched goodness-of-fit procedure G4 (Reviewer 2, round 4: R5-01 to R5-07).
Reads outputs of 01, 07 and 08; refits only for the noise-free bump-absorption check (iii).

(i)  Per-record table for the 20 pilot records: K per eye, worse-eye SNR (census), null trials n_i and
     false rejections r_i under G4, raw rate r_i/n_i, smoothed rate (r_i+0.5)/(n_i+1), R_obs, p and
     decisions of the original check and of G4. Expected rejection counts under the raw rates, the
     smoothed rates and the pooled rate, with Poisson-binomial / binomial tails.
(ii) Uncertainty of the null rates: (a) parametric resampling, r_i* ~ Bin(n_i, raw rate), tail recomputed;
     (b) Jeffreys posterior q_i ~ Beta(r_i+0.5, n_i-r_i+0.5), posterior predictive of the null count S
     and the posterior distribution of P(S >= observed).
(iii) Bump absorption: for every pilot eye, local absorption eta = ||H P h||^2 / ||P h||^2 with H the
     projector onto the drift-projected Jacobian of f at theta_hat (central differences); and noise-free
     refits of f(theta_hat) + drift + delta h (delta = 2 and 4 times sigma/sqrt K) with the G4 start
     policy (16 starts), reporting the fraction of bump energy left in the residual and the noise-free
     discrepancy R.
(iv) Power trials: denominators and Wilson intervals; sigma_hat is unaffected by the bump (common to all
     replicates), checked on the trials' generator.
Usage: python 09_g4_audit.py --n-jobs 8      Output: results/gof_factorial/audit.json, audit_records.csv
"""
import argparse, importlib, json
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy.stats import binomtest
import config, data, simulator

ppc = importlib.import_module("01_pilot_ppc")
fac = importlib.import_module("08_gof_factorial")
OUT = config.RESULTS_DIR / "gof_factorial"
IOTA_R = config.PROJECT_DIR.parent / "Đề xuất 2 — IOTA" / "results"
N = config.N_SAMPLES
T = np.arange(N) * (config.EPOCH_MS / N)
H_BUMP = np.exp(-0.5 * ((T - 55) / 5) ** 2)


def pb_tail(q, s):
    d = np.array([1.0])
    for x in q:
        d = np.convolve(d, [1 - x, x])
    return float(d[s:].sum())


def f(th):
    return simulator.zero_ref(simulator.perg_waveform(th))


def absorption(th, sigma, k, seed):
    lo, hi = simulator.PARAM_LO, simulator.PARAM_HI
    J = np.empty((N, len(th)))
    for j in range(len(th)):
        e = np.zeros(len(th)); e[j] = 1e-4 * (hi[j] - lo[j])
        J[:, j] = (f(np.clip(th + e, lo, hi)) - f(np.clip(th - e, lo, hi))) / (2 * e[j])
    A = ppc._PROJ @ J; h = ppc._PROJ @ H_BUMP
    Hh = A @ np.linalg.lstsq(A, h, rcond=None)[0]
    out = {"eta_local": float(Hh @ Hh / (h @ h))}
    rng = np.random.default_rng(seed)
    base = f(th)
    for m in (2.0, 4.0):
        d = m * sigma / np.sqrt(k)
        w = base + d * H_BUMP
        r, _ = fac.fit(w, sigma / np.sqrt(k), fac.starts(rng, 16))
        res = ppc.model_resid(r.x, w)[0]
        out[f"resid_frac_{m:g}"] = float(res @ res / (d * d * (h @ h)))
        out[f"R_noisefree_{m:g}"] = float(np.sqrt(res @ res / (N * sigma ** 2 / k)))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n-jobs", type=int, default=8); a = ap.parse_args()
    fits = pd.read_csv(config.RESULTS_DIR / "pilot" / "pilot_fits.csv", dtype={"id_record": str})
    orig = pd.read_csv(config.RESULTS_DIR / "pilot" / "pilot_ppc_records.csv", dtype={"id_record": str}).set_index("id_record")
    nu = pd.read_csv(OUT / "trials_G4_null.csv", dtype={"id_record": str}); nu["kind"] = nu["kind"].fillna("null")
    pil = pd.read_csv(OUT / "trials_G4_pilot.csv", dtype={"id_record": str}).set_index("id_record")
    bu = pd.read_csv(OUT / "trials_G4_bump.csv", dtype={"id_record": str})
    cen = pd.read_csv(IOTA_R / "snr_census" / "snr_per_eye.csv", dtype={"id_record": str})
    rec = pd.read_csv(IOTA_R / "prep" / "records.csv", dtype={"id_record": str}).set_index("id_record")
    q = nu.groupby("id_record").rejected.agg(r="sum", n="count")
    ids = list(pil.index)
    tab = pd.DataFrame({"K_RE": fits[fits.eye == "RE"].set_index("id_record").K.reindex(ids),
                        "K_LE": fits[fits.eye == "LE"].set_index("id_record").K.reindex(ids),
                        "worse_eye_snr": cen.groupby("id_record").snr_mean.min().reindex(ids),
                        "normal": rec.is_normal.reindex(ids).astype(bool),
                        "patient": rec.patient.reindex(ids),
                        "n_null": q.n.reindex(ids), "r_null": q.r.reindex(ids)})
    tab["q_raw"] = tab.r_null / tab.n_null
    tab["q_smoothed"] = (tab.r_null + 0.5) / (tab.n_null + 1)
    tab["R_obs_original"] = orig.R_obs.reindex(ids); tab["p_original"] = orig.ppc_p.reindex(ids); tab["reject_original"] = orig.rejected.reindex(ids)
    tab["R_obs_G4"] = pil.R_obs; tab["p_G4"] = pil.p; tab["reject_G4"] = pil.rejected
    tab.index.name = "id_record"; tab.to_csv(OUT / "audit_records.csv")
    s = int(tab.reject_G4.sum()); n_all = int(tab.n_null.sum()); r_all = int(tab.r_null.sum())
    out = {"n_records": len(ids), "n_patients": int(tab.patient.nunique()), "observed_G4": s,
           "null_trials_total": n_all, "null_rejections_total": r_all,
           "expected": {"raw_rates": float(tab.q_raw.sum()), "smoothed_rates": float(tab.q_smoothed.sum()), "pooled_rate": len(ids) * r_all / n_all},
           "tail": {"raw_rates_poisson_binomial": pb_tail(tab.q_raw, s), "smoothed_rates_poisson_binomial": pb_tail(tab.q_smoothed, s),
                    "pooled_rate_binomial": float(binomtest(s, len(ids), r_all / n_all, alternative="greater").pvalue),
                    "nominal_0.05_binomial": float(binomtest(s, len(ids), 0.05, alternative="greater").pvalue)},
           "reject_by_group": {"G4_normal": int(tab[tab.normal].reject_G4.sum()), "G4_abnormal": int(tab[~tab.normal].reject_G4.sum()),
                               "orig_normal": int(tab[tab.normal].reject_original.sum()), "orig_abnormal": int(tab[~tab.normal].reject_original.sum())}}
    from scipy.stats import fisher_exact
    out["reject_by_group"]["fisher_p_G4"] = float(fisher_exact([[out["reject_by_group"]["G4_normal"], 10 - out["reject_by_group"]["G4_normal"]],
                                                                [out["reject_by_group"]["G4_abnormal"], 10 - out["reject_by_group"]["G4_abnormal"]]])[1])
    rng = np.random.default_rng(909)
    nn, rr = tab.n_null.to_numpy(), tab.r_null.to_numpy()
    tails_resamp = [pb_tail(rng.binomial(nn, rr / nn) / nn, s) for _ in range(5000)]
    post_tail, post_S = [], []
    for _ in range(5000):
        qq = rng.beta(rr + 0.5, nn - rr + 0.5)
        post_tail.append(pb_tail(qq, s)); post_S.append(int(rng.binomial(1, qq).sum()))
    out["q_uncertainty"] = {"resampled_raw_tail_q": [float(x) for x in np.percentile(tails_resamp, [2.5, 50, 97.5])],
                            "jeffreys_tail_q": [float(x) for x in np.percentile(post_tail, [2.5, 50, 97.5])],
                            "jeffreys_share_tail_below_0.05": float(np.mean(np.array(post_tail) < 0.05)),
                            "jeffreys_predictive_P_S_ge_obs": float(np.mean(np.array(post_S) >= s)),
                            "jeffreys_predictive_mean_S": float(np.mean(post_S))}
    out["B50_resolution"] = {"p_values_G4": sorted(set(np.round(pil.p, 4))), "n_at_r0": int((pil.p < 0.02).sum()), "n_at_r1": int(((pil.p > 0.03) & (pil.p < 0.04)).sum()),
                             "n_at_r2": int(((pil.p > 0.05) & (pil.p < 0.06)).sum())}
    pw = {}
    thr = float(nu.p.quantile(0.05))
    for b, x in bu.groupby("bump"):
        k1, k2 = int(x.rejected.sum()), int((x.p <= thr).sum())
        pw[f"{b:g}"] = {"n": int(len(x)), "nominal_rejected": k1, "nominal_wilson": list(binomtest(k1, len(x)).proportion_ci(method="wilson")),
                        "matched_rejected": k2, "matched_wilson": list(binomtest(k2, len(x)).proportion_ci(method="wilson")),
                        "median_R_obs": float(x.R_obs.median())}
    pw["null_median_R_obs"] = float(nu.R_obs.median()); pw["matched_threshold_p"] = thr
    out["power"] = pw
    jobs = [delayed(absorption)(np.array([getattr(r, n) for n in config.PARAM_NAMES]), r.sigma, int(r.K), i) for i, r in enumerate(fits.itertuples())]
    ab = pd.DataFrame(Parallel(n_jobs=a.n_jobs)(jobs)); ab.insert(0, "id_record", fits.id_record.values); ab.insert(1, "eye", fits.eye.values)
    ab.to_csv(OUT / "audit_absorption.csv", index=False)
    out["absorption"] = {c: [float(x) for x in ab[c].quantile([0.25, 0.5, 0.75])] for c in ab.columns[2:]}
    json.dump(out, open(OUT / "audit.json", "w"), indent=1)
    print(json.dumps(out, indent=1)); print(tab.round(3).to_string())


if __name__ == "__main__":
    main()
