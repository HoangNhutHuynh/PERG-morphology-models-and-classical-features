# Copyright (c) 2026 Hoang Nhut Huynh
# Author: Hoang Nhut Huynh
# PERG-IOBA morphology models (BEAM-PERG and IOTA). Released under the MIT License.
"""Step 08: matched-procedure calibration of the goodness-of-fit check (Reviewer 2, round 3: R4-01 to R4-06).
Exploratory; the frozen forward model, the prior and the original outputs of 01 and 07 are unchanged.

07 showed a type-I error of 0.355 at nominal 0.05 for the procedure of 01 (G0). In 01 the observed fit
is a cold multistart while every bootstrap refit starts at theta_hat, and sigma is estimated once. Here
the observed and the bootstrap fits use the same policy: the prior mean plus (n_starts - 1) random prior
draws, L-BFGS-B with the same bounds, objective and default stopping rule; theta_hat is never a start.
  G1: 8 starts for both fits, sigma estimated from the replicates (fixed in the bootstrap)
  G2: 16 starts for both fits, sigma estimated
  G3: as G2 with the generating sigma (synthetic data only)
  G4: as G2, and every bootstrap draw regenerates all K replicates and re-estimates sigma (K >= 2 eyes)
Synthetic data come from the pilot MAP fits as in 07 (cal.gen_reps). Oracle diagnostic (null trials):
the observed fit is compared with a fit started at the generating theta on the same data, on RSS,
negative log-likelihood, negative log-prior, total MAP objective and projected-gradient norm.
--pilot applies each listed configuration to the 20 pilot records with the same B as the calibration.
Usage:
  python 08_gof_factorial.py --configs G1 G2 G3 G4 --reps 5 --n-boot 50 --n-jobs 12     (calibration)
  python 08_gof_factorial.py --configs G2 --bumps 2 4 --reps 5 --n-boot 50 --n-jobs 12   (power)
  python 08_gof_factorial.py --configs G2 --pilot --n-boot 50 --n-jobs 12                (pilot)
  python 08_gof_factorial.py --summarize                                                 (summary only)
Output: results/gof_factorial/{trials_<cfg>_<kind>.csv, summary.json}
"""
import argparse, importlib, time
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import minimize
from scipy.stats import binomtest
import config, data, simulator
from utils import run_metadata, save_json

ppc = importlib.import_module("01_pilot_ppc")
cal = importlib.import_module("07_gof_calibration")
OUT = config.RESULTS_DIR / "gof_factorial"
SEED = 808
CONFIGS = {"G1": dict(starts=8, sigma="est", resig=False), "G2": dict(starts=16, sigma="est", resig=False),
           "G3": dict(starts=16, sigma="true", resig=False), "G4": dict(starts=16, sigma="est", resig=True)}


def starts(rng, n):
    d = rng.normal(simulator.DEFAULT_PRIOR_MEAN, simulator.DEFAULT_PRIOR_STD, size=(n - 1, config.PARAM_DIM))
    return [simulator.DEFAULT_PRIOR_MEAN.copy()] + list(d)


def fit(wave, sd, st):
    best, nfev = None, 0
    for th0 in st:
        r = minimize(ppc._negloss, np.clip(th0, simulator.PARAM_LO, simulator.PARAM_HI), args=(wave, sd), method="L-BFGS-B", bounds=ppc.BOUNDS)
        nfev += r.nfev
        if best is None or r.fun < best.fun:
            best = r
    return best, nfev


def pgrad(r):
    g = np.array(r.jac, float); x = r.x
    g[(x <= simulator.PARAM_LO + 1e-9) & (g > 0)] = 0.0
    g[(x >= simulator.PARAM_HI - 1e-9) & (g < 0)] = 0.0
    return float(np.linalg.norm(g))


def parts(th, wave, sd):
    rss = float(np.sum(ppc.model_resid(th, wave)[0] ** 2)); nll = rss / (2 * sd ** 2)
    return rss, nll, float(ppc._negloss(th, wave, sd) - nll)


def check(eyes, cfg, rng, n_boot):
    fits = []
    for e in eyes:
        X = e["X"]; k = len(X)
        if cfg["sigma"] == "true" and e.get("sig_true") is not None:
            s = e["sig_true"]
        else:
            s = data.replicate_sigma(X) if e["pooled"] is None else e["pooled"]
        w = X.mean(0)
        r, nf = fit(w, s / np.sqrt(k), starts(rng, cfg["starts"]))
        res, coef = ppc.model_resid(r.x, w)
        fits.append(dict(th=r.x, coef=coef, s=s, k=k, rss=float(np.sum(res ** 2)), J=float(r.fun), pg=pgrad(r), nfev=nf,
                         resid=data.drift_free_residuals(X) if (k >= 2 and e["pooled"] is None) else None))
    ks = [f["k"] for f in fits]
    r_obs = ppc.r_stat([f["rss"] for f in fits], [f["s"] for f in fits], ks)
    rn = np.empty(n_boot)
    for b in range(n_boot):
        rss, sb = [], []
        for f in fits:
            if cfg["resig"] and f["resid"] is not None:
                Xb = cal.gen_reps(f["th"], f["coef"], f["s"], f["k"], rng, f["resid"])
                s_b, wb = data.replicate_sigma(Xb), Xb.mean(0)
            else:
                wb, s_b = ppc.simulate_mean(f["th"], f["coef"], f["s"], f["k"], rng, f["resid"]), f["s"]
            rb, _ = fit(wb, s_b / np.sqrt(f["k"]), starts(rng, cfg["starts"]))
            rss.append(float(np.sum(ppc.model_resid(rb.x, wb)[0] ** 2))); sb.append(s_b)
        rn[b] = ppc.r_stat(rss, sb, ks)
    ge = int(np.sum(rn >= r_obs))
    return r_obs, (1 + ge) / (n_boot + 1), float(np.quantile(rn, 0.95)), fits


def trial(cname, rid, rep, truth, n_boot, bump):
    cfg = CONFIGS[cname]
    rng = np.random.default_rng([SEED, int(rid), rep, int(bump * 100), int(cname[1])])
    eyes = [dict(X=cal.gen_reps(th, coef, s, k, rng, resid, bump), pooled=pooled, sig_true=s, th_true=th)
            for th, coef, s, k, resid, pooled in truth]
    t0 = time.time()
    r_obs, p, q95, fits = check(eyes, cfg, rng, n_boot)
    row = dict(config=cname, kind="bump" if bump else "null", id_record=rid, rep=rep, bump=bump, K="+".join(str(f["k"]) for f in fits),
               R_obs=r_obs, p=p, R_null_q95=q95, rejected=p < ppc.ALPHA_PPC, sec=time.time() - t0,
               nfev_obs=sum(f["nfev"] for f in fits), pgrad_obs_max=max(f["pg"] for f in fits))
    if not bump:
        for j, (e, f) in enumerate(zip(eyes, fits)):
            w = e["X"].mean(0); sd = f["s"] / np.sqrt(f["k"])
            ro, _ = fit(w, sd, [e["th_true"]])
            c, o = parts(f["th"], w, sd), parts(ro.x, w, sd)
            row.update({f"e{j}_rss_obs": c[0], f"e{j}_rss_oracle": o[0], f"e{j}_nll_obs": c[1], f"e{j}_nll_oracle": o[1],
                        f"e{j}_nlp_obs": c[2], f"e{j}_nlp_oracle": o[2], f"e{j}_J_obs": f["J"], f"e{j}_J_oracle": float(ro.fun),
                        f"e{j}_pg_obs": f["pg"], f"e{j}_pg_oracle": pgrad(ro)})
    return row


def pilot(cname, rid, d, n_boot, offset=0):
    rng = np.random.default_rng([SEED, int(rid), 99, int(cname[1])] + ([offset] if offset else []))
    phases, _ = data.load_record(rid)
    eyes = [dict(X=phases[r.eye], pooled=None if (len(phases[r.eye]) >= 2 and r.sigma_src == "replicate") else r.sigma) for r in d.itertuples()]
    r_obs, p, q95, fits = check(eyes, {**CONFIGS[cname], "sigma": "est"}, rng, n_boot)
    return dict(config=cname, kind="pilot", id_record=rid, K="+".join(str(f["k"]) for f in fits), R_obs=r_obs, p=p, R_null_q95=q95,
                rejected=p < ppc.ALPHA_PPC, pgrad_obs_max=max(f["pg"] for f in fits))


def poisson_binomial_tail(q, s):
    d = np.array([1.0])
    for x in q:
        d = np.convolve(d, [1 - x, x])
    return float(d[s:].sum())


def summarize():
    files = sorted(OUT.glob("trials_*.csv"))
    if not files:
        return {}
    df = pd.concat([pd.read_csv(f, dtype={"id_record": str}) for f in files], ignore_index=True)
    df["kind"] = df["kind"].fillna("null")   # read_csv parses the string "null" as NaN
    summ = {}
    for c, d in df.groupby("config"):
        o = {}
        nu = d[d.kind == "null"]
        if len(nu):
            k = int(nu.rejected.sum()); n = len(nu); ci = binomtest(k, n).proportion_ci(method="wilson")
            q = nu.groupby("id_record").rejected.agg(["sum", "count"])
            o["type1"] = {"n": n, "rejected": k, "rate": k / n, "wilson95": [ci.low, ci.high],
                          "by_K": {kk: float(x.rejected.mean()) for kk, x in nu.groupby("K")},
                          "per_record": {r: [int(x["sum"]), int(x["count"])] for r, x in q.iterrows()}}
            orc = {}
            for j in (0, 1):
                if f"e{j}_J_obs" in nu:
                    orc[j] = nu[[f"e{j}_{m}_{w}" for m in ("rss", "nll", "nlp", "J", "pg") for w in ("obs", "oracle")]].dropna()
            allr = pd.concat([x.set_axis([c_.split("_", 1)[1] for c_ in x.columns], axis=1) for x in orc.values()], ignore_index=True)
            if len(allr):
                dJ = allr.J_obs - allr.J_oracle
                o["oracle"] = {"n_eyes": int(len(allr)), "share_J_obs_worse_1e-3": float((dJ > 1e-3).mean()),
                               "share_J_obs_worse_and_rss_worse": float(((dJ > 1e-3) & (allr.rss_obs > allr.rss_oracle)).mean()),
                               "median_dJ": float(dJ.median()), "p90_dJ": float(dJ.quantile(0.9)),
                               "median_rss_ratio": float((allr.rss_obs / allr.rss_oracle).median()),
                               "median_nlp_obs_minus_oracle": float((allr.nlp_obs - allr.nlp_oracle).median()),
                               "median_pgrad_obs": float(allr.pg_obs.median()), "median_pgrad_oracle": float(allr.pg_oracle.median())}
            o["median_sec_per_trial"] = float(nu.sec.median())
        bu = d[d.kind == "bump"]
        if len(bu) and len(nu):
            thr = float(nu.p.quantile(0.05))  # p threshold giving an empirical false-positive rate of about 0.05
            o["power"] = {}
            for b, x in bu.groupby("bump"):
                yy = np.r_[np.zeros(len(nu)), np.ones(len(x))]; sc = -np.r_[nu.p.to_numpy(), x.p.to_numpy()]
                from sklearn.metrics import roc_auc_score
                o["power"][str(b)] = {"n": int(len(x)), "nominal": float(x.rejected.mean()), "matched_threshold_p": thr,
                                      "matched_power": float((x.p <= thr).mean()), "roc_auc_null_vs_bump": float(roc_auc_score(yy, sc))}
        pi = d[d.kind == "pilot"]
        if len(pi):
            o["pilot"] = {"n": int(len(pi)), "rejected": int(pi.rejected.sum()), "ids_rejected": sorted(pi[pi.rejected].id_record.tolist())}
            if len(nu):
                q = nu.groupby("id_record").rejected.agg(["sum", "count"]).reindex(pi.id_record)
                qs = ((q["sum"] + 0.5) / (q["count"] + 1)).to_numpy()   # Jeffreys-type smoothing, no zero rates
                s = int(pi.rejected.sum()); qc = o["type1"]["rate"]
                o["pilot"]["expected_under_null_record_rates"] = float(qs.sum())
                o["pilot"]["tail_record_rates_smoothed"] = poisson_binomial_tail(qs, s)
                o["pilot"]["tail_common_rate"] = float(binomtest(s, len(pi), qc, alternative="greater").pvalue)
        summ[c] = o
    save_json(summ, OUT / "summary.json")
    return summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="*", default=["G1", "G2", "G3", "G4"], choices=list(CONFIGS))
    ap.add_argument("--reps", type=int, default=5); ap.add_argument("--n-boot", type=int, default=50)
    ap.add_argument("--bumps", type=float, nargs="*", default=[]); ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--summarize", action="store_true"); ap.add_argument("--n-jobs", type=int, default=8)
    ap.add_argument("--seed-offset", type=int, default=0, help="pilot only: independent bootstrap draws (R5-04); written to rerun_<cfg>_pilot_s<k>.csv, outside the summary")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not a.summarize:
        fits = pd.read_csv(config.RESULTS_DIR / "pilot" / "pilot_fits.csv", dtype={"id_record": str})
        truth = {}
        for rid, d in fits.groupby("id_record"):
            phases, _ = data.load_record(rid); ev = []
            for r in d.itertuples():
                th = np.array([getattr(r, n) for n in config.PARAM_NAMES])
                coef = np.array([getattr(r, f"drift_c{j + 1}") for j in range(simulator.DRIFT_DEGREE)])
                X = phases[r.eye]; rep = r.sigma_src == "replicate" and len(X) >= 2
                ev.append((th, coef, r.sigma, int(r.K), data.drift_free_residuals(X) if rep else None, None if rep else r.sigma))
            truth[rid] = ev
        for c in a.configs:
            if a.pilot:
                rows = Parallel(n_jobs=a.n_jobs)(delayed(pilot)(c, rid, fits[fits.id_record == rid], a.n_boot, a.seed_offset) for rid in truth)
                pd.DataFrame(rows).to_csv(OUT / (f"rerun_{c}_pilot_s{a.seed_offset}.csv" if a.seed_offset else f"trials_{c}_pilot.csv"), index=False)
            elif a.bumps:
                rows = Parallel(n_jobs=a.n_jobs)(delayed(trial)(c, rid, rep, ev, a.n_boot, b) for b in a.bumps for rid, ev in truth.items() for rep in range(a.reps))
                pd.DataFrame(rows).to_csv(OUT / f"trials_{c}_bump.csv", index=False)
            else:
                rows = Parallel(n_jobs=a.n_jobs)(delayed(trial)(c, rid, rep, ev, a.n_boot, 0.0) for rid, ev in truth.items() for rep in range(a.reps))
                pd.DataFrame(rows).to_csv(OUT / f"trials_{c}_null.csv", index=False)
    summ = summarize()
    meta = run_metadata(SEED, vars(a)); save_json({**summ, "meta": meta}, OUT / "summary.json")
    print({c: {k: v for k, v in o.items() if k in ("type1", "oracle", "power", "pilot")} for c, o in summ.items()})


if __name__ == "__main__":
    main()
