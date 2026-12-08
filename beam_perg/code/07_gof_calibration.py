# Copyright (c) 2026 Hoang Nhut Huynh
# Author: Hoang Nhut Huynh
# PERG-IOBA morphology models (BEAM-PERG and IOTA). Released under the MIT License.
"""Step 07 (revision): calibration and power of the pilot goodness-of-fit check (Reviewer 2, round 2:
R3-15 to R3-19). Exploratory; the pre-specified gate result of 01 is unchanged.

(a) Type-I error. Data are simulated from the model itself: for every pilot record and eye, replicates
    zero_ref(PERG(theta_hat)) + drift(c_hat) + noise, with theta_hat and c_hat the pilot MAP fit, K and
    sigma of that eye. Noise per replicate: the eye's own drift-free residuals (K >= 2; independent draw
    per replicate, scaled by sqrt(K/(K-1)), random sign and circular shift) or AR(1) (K = 1, pooled sigma),
    the same generator as the bootstrap null. The full pipeline of 01 is then rerun on each synthetic
    record: sigma re-estimated, MAP from N_STARTS starts, R_obs, B bootstrap refits,
    p = (1 + #{R_b >= R_obs}) / (B + 1). Rejection rate at alpha = 0.05 with its binomial SE.
(b) Power. As (a) with a known misspecification added to the true waveform: a Gaussian bump at 55 ms
    (sd 5 ms) whose amplitude is a multiple of the noise of the replicate mean.
(c) Pilot records again with B_pilot bootstrap draws, p with the (1 + .)/(B + 1) correction, its Monte
    Carlo SE, and the normalized error ||P(xbar - f)|| / ||P xbar|| per eye.
Usage: python 07_gof_calibration.py --reps 10 --n-boot 100 --pilot-boot 1000 --n-jobs 16
Output: results/gof_calibration/{trials.csv, pilot_recheck.csv, summary.json}
"""
import argparse, importlib
import numpy as np, pandas as pd
from joblib import Parallel, delayed
import config, data, simulator
from utils import run_metadata, save_json

ppc = importlib.import_module("01_pilot_ppc")
OUT = config.RESULTS_DIR / "gof_calibration"
SEED = 707
N = config.N_SAMPLES
T = np.arange(N) * (config.EPOCH_MS / N)


def gen_reps(theta, coef, sigma, k, rng, resid, bump=0.0):
    f = simulator.zero_ref(simulator.perg_waveform(theta)) + ppc._B @ coef
    if bump:
        f = f + bump * (sigma / np.sqrt(k)) * np.exp(-0.5 * ((T - 55) / 5) ** 2)
    if resid is None:
        return np.stack([f + simulator.zero_ref(simulator._ar1(rng, N, sigma))])
    sc = np.sqrt(k / (k - 1))
    return np.stack([f + sc * rng.choice([-1.0, 1.0]) * np.roll(resid[rng.integers(len(resid))], rng.integers(N)) for _ in range(k)])


def run_check(eyes, rng, n_boot):
    """eyes: list of (replicates (K, N), pooled sigma or None). Returns R_obs, p, p_raw."""
    fits = []
    for X, pooled in eyes:
        k = len(X)
        s = data.replicate_sigma(X) if k >= 2 and pooled is None else pooled
        wave = X.mean(0)
        th = ppc.map_fit(wave, s / np.sqrt(k), ppc.make_starts(rng))
        r, coef = ppc.model_resid(th, wave)
        fits.append((th, coef, s, k, float(np.sum(r ** 2)), data.drift_free_residuals(X) if k >= 2 else None))
    sig = [f[2] for f in fits]; ks = [f[3] for f in fits]
    r_obs = ppc.r_stat([f[4] for f in fits], sig, ks)
    rn = np.empty(n_boot)
    for b in range(n_boot):
        rss = []
        for th, coef, s, k, _, res in fits:
            wb = ppc.simulate_mean(th, coef, s, k, rng, res)
            th_b = ppc.map_fit(wb, s / np.sqrt(k), [th])
            rss.append(float(np.sum(ppc.model_resid(th_b, wb)[0] ** 2)))
        rn[b] = ppc.r_stat(rss, sig, ks)
    ge = int(np.sum(rn >= r_obs))
    return r_obs, (1 + ge) / (n_boot + 1), ge / n_boot


def trial(rid, rep, eyes_true, n_boot, bump):
    rng = np.random.default_rng([SEED, int(rid), rep, int(bump * 100)])
    eyes = []
    for th, coef, s, k, resid, pooled in eyes_true:
        eyes.append((gen_reps(th, coef, s, k, rng, resid, bump), pooled))
    r, p, praw = run_check(eyes, rng, n_boot)
    return {"id_record": rid, "rep": rep, "bump": bump, "K": "+".join(str(e[3]) for e in eyes_true), "R_obs": r, "p": p, "p_raw": praw, "rejected": p < ppc.ALPHA_PPC}


def pilot_recheck(rid, fits_r, n_boot):
    rng = np.random.default_rng([SEED, int(rid), 99])
    phases, _ = data.load_record(rid)
    eyes, nrmse = [], {}
    for r in fits_r.itertuples():
        X = phases[r.eye]
        eyes.append((X, None if (len(X) >= 2 and r.sigma_src == "replicate") else r.sigma))
        th = r._asdict(); th = np.array([th[n] for n in config.PARAM_NAMES])
        res, _ = ppc.model_resid(th, X.mean(0))
        nrmse[r.eye] = float(np.linalg.norm(res) / np.linalg.norm(ppc._PROJ @ X.mean(0)))
    r_obs, p, praw = run_check(eyes, rng, n_boot)
    se = np.sqrt(max(p * (1 - p), 1e-12) / n_boot)
    return {"id_record": rid, "R_obs": r_obs, "p": p, "p_raw": praw, "p_mc_se": se, "rejected": p < ppc.ALPHA_PPC,
            **{f"nrmse_{e}": v for e, v in nrmse.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=10); ap.add_argument("--n-boot", type=int, default=100)
    ap.add_argument("--pilot-boot", type=int, default=1000); ap.add_argument("--bumps", type=float, nargs="*", default=[2.0, 4.0])
    ap.add_argument("--n-jobs", type=int, default=8)
    a = ap.parse_args()
    fits = pd.read_csv(config.RESULTS_DIR / "pilot" / "pilot_fits.csv", dtype={"id_record": str})
    old = pd.read_csv(config.RESULTS_DIR / "pilot" / "pilot_ppc_records.csv", dtype={"id_record": str}).set_index("id_record")
    truth = {}
    for rid, d in fits.groupby("id_record"):
        phases, _ = data.load_record(rid)
        ev = []
        for r in d.itertuples():
            th = np.array([getattr(r, n) for n in config.PARAM_NAMES])
            coef = np.array([getattr(r, f"drift_c{j + 1}") for j in range(simulator.DRIFT_DEGREE)])
            X = phases[r.eye]
            rep = r.sigma_src == "replicate" and len(X) >= 2
            ev.append((th, coef, r.sigma, int(r.K), data.drift_free_residuals(X) if rep else None, None if rep else r.sigma))
        truth[rid] = ev
    jobs = [delayed(trial)(rid, rep, ev, a.n_boot, 0.0) for rid, ev in truth.items() for rep in range(a.reps)]
    jobs += [delayed(trial)(rid, rep, ev, a.n_boot, b) for b in a.bumps for rid, ev in truth.items() for rep in range(max(2, a.reps // 2))]
    tr = pd.DataFrame(Parallel(n_jobs=a.n_jobs)(jobs))
    pr = pd.DataFrame(Parallel(n_jobs=a.n_jobs)(delayed(pilot_recheck)(rid, fits[fits.id_record == rid], a.pilot_boot) for rid in truth))
    OUT.mkdir(parents=True, exist_ok=True)
    tr.to_csv(OUT / "trials.csv", index=False); pr.to_csv(OUT / "pilot_recheck.csv", index=False)
    null = tr[tr.bump == 0]
    rate = float(null.rejected.mean()); n = len(null)
    summ = {"type1": {"n_trials": n, "rejection_rate": rate, "se": float(np.sqrt(rate * (1 - rate) / n)),
                      "by_K": {k: float(d.rejected.mean()) for k, d in null.groupby("K")},
                      "by_record_max": float(null.groupby("id_record").rejected.mean().max())},
            "power": {str(b): {"n_trials": int(len(d)), "rejection_rate": float(d.rejected.mean())} for b, d in tr[tr.bump > 0].groupby("bump")},
            "pilot_recheck": {"n_boot": a.pilot_boot, "n_rejected": int(pr.rejected.sum()),
                              "n_rejected_original": int(old.loc[pr.id_record, "rejected"].sum()),
                              "n_within_2se_of_alpha": int(((pr.p - ppc.ALPHA_PPC).abs() < 2 * pr.p_mc_se).sum())},
            "meta": run_metadata(SEED, vars(a))}
    save_json(summ, OUT / "summary.json")
    print({k: v for k, v in summ.items() if k != "meta"})


if __name__ == "__main__":
    main()
