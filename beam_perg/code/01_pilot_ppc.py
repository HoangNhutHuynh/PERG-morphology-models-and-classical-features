# Copyright (c) 2026 Hoang Nhut Huynh
# Author: Hoang Nhut Huynh
# PERG-IOBA morphology models (BEAM-PERG and IOTA). Released under the MIT License.
"""Step 01 — pilot posterior-predictive checks + prior calibration (plan §3.3, C1, §11).

v1.2: fitted model = zero_ref(PERG(theta)) + Legendre-2 drift; drift profiled out by linear
least squares in every loss evaluation (and in every bootstrap refit). v1.1 result kept in
results/pilot_v1.1_rejected (1/20 records passed).
D5: bootstrap uses drift-free replicate residuals (data.drift_free_residuals). The v1.2 run
before D5 (16/20, 7/20 records with p>0.85 => inflated null) is kept in results/pilot_v1.2_preD5.

v1.1 (Deviation D2/D3, after the v1 run gave reject 0.80 with a defective test):
  * Fit: multistart MAP (N_STARTS seeded starts) under the DEFAULT prior widened x PRIOR_SCALE,
    so the check tests the model family's expressiveness, not the prior.
  * Statistic, record level (matches C1 "18/20 records"):
        R = sqrt( sum_eyes ||xbar_e - f(theta_e)||^2 / sum_eyes N * sigma_e^2 / K_e )
    i.e. fit residual relative to the noise of the *replicate mean* (sigma/sqrt K).
  * Null: bootstrap of K_e replicates f(theta_hat_e) + noise, averaged, refit from
    theta_hat_e (includes fit optimism), R recomputed. p = P(R_null >= R_obs); record
    rejected iff p < 0.05. Noise: for K>=2 the record's own replicate residuals
    (x_k - xbar), rescaled by sqrt(K/(K-1)), random sign + random circular shift, which
    keeps the real band-limited autocorrelation; for K=1 (pooled sigma) AR(1) noise.
    The threshold comes from this resampling, not from observed outcomes. (v1 compared white-noise energy to the mean wave:
    p was almost always exactly 0 or 1 and ignored the 1/sqrt K scaling.)
  * Prior calibration (empirical Bayes on the pilot only, permitted by plan §3.3/§5.2):
    mean = median of pilot MAP fits; std = max(1.4826*MAD, 0.5*default std).
    Written to results/pilot/prior_calibrated.json; simulator.py loads it for steps 02+.

Decision rules (plan): C1 passes iff >= 18/20 records not rejected.
  §11: if record reject rate >= 0.5 after two simulator revisions -> stop/narrow scope.
Simulator may be revised based on THIS script only; when it passes, tag `simulator-v1.0`.

Outputs (results/pilot/): pilot_fits.csv (eye level), pilot_ppc_records.csv (record level),
                          pilot_ppc.json, prior_calibrated.json
Verify: 20 rows in pilot_ppc_records.csv; p-values spread over (0,1) rather than only {0,1};
        prior_calibrated.json param_names == config.PARAM_NAMES.
"""
import argparse

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import config
import data
import simulator
from utils import run_metadata, save_json, set_seeds

OUT = config.RESULTS_DIR / "pilot"
SEED = 101
N_STARTS = 8          # frozen
PRIOR_SCALE = 3.0     # weak prior for pilot fits (x default std)
ALPHA_PPC = 0.05
C1_MIN_PASS = 18      # of 20 records (plan §9, C1)


# v1.2: drift nuisance profiled out by linear least squares (projection), model zero-referenced.
_B = simulator.DRIFT_BASIS_ZR
_PROJ = np.eye(config.N_SAMPLES) - _B @ np.linalg.pinv(_B)     # residual-maker matrix


def model_resid(th, wave):
    """Residual after the physiological fit and the best drift; returns (resid, drift_coef)."""
    res = wave - simulator.zero_ref(simulator.perg_waveform(th))
    coef = np.linalg.pinv(_B) @ res
    return _PROJ @ res, coef


def _negloss(th, wave, noise_sd):
    resid, _ = model_resid(th, wave)
    like = np.sum(resid ** 2) / (2 * noise_sd ** 2)
    prior = np.sum(((th - simulator.DEFAULT_PRIOR_MEAN)
                    / (PRIOR_SCALE * simulator.DEFAULT_PRIOR_STD)) ** 2) / 2
    val = like + prior
    return val if np.isfinite(val) else 1e12


BOUNDS = list(zip(simulator.PARAM_LO, simulator.PARAM_HI))   # Deviation D4


def map_fit(wave, noise_sd, starts):
    """Best MAP over the given start points, box-constrained to the physiological bounds."""
    best = None
    for th0 in starts:
        th0 = np.clip(th0, simulator.PARAM_LO, simulator.PARAM_HI)
        res = minimize(_negloss, th0, args=(wave, noise_sd), method="L-BFGS-B", bounds=BOUNDS)
        if best is None or res.fun < best.fun:
            best = res
    return best.x


def make_starts(rng):
    draws = rng.normal(simulator.DEFAULT_PRIOR_MEAN, simulator.DEFAULT_PRIOR_STD,
                       size=(N_STARTS - 1, config.PARAM_DIM))
    return [simulator.DEFAULT_PRIOR_MEAN.copy()] + list(draws)


def r_stat(resid_sq_sums, sigmas, ks):
    denom = sum(config.N_SAMPLES * s ** 2 / k for s, k in zip(sigmas, ks))
    return float(np.sqrt(sum(resid_sq_sums) / denom))


def simulate_mean(theta, drift_coef, sigma, k, rng, resid=None):
    """Replicate mean under H0. resid (K, N): the record's replicate residuals, or None (K=1)."""
    f = simulator.zero_ref(simulator.perg_waveform(theta)) + _B @ drift_coef
    if resid is None:
        noise = [simulator.zero_ref(simulator._ar1(rng, config.N_SAMPLES, sigma)) for _ in range(k)]
    else:
        scale = np.sqrt(k / (k - 1))
        noise = [scale * rng.choice([-1.0, 1.0]) * np.roll(resid[j], rng.integers(config.N_SAMPLES))
                 for j in range(k)]
    return f + np.mean(noise, axis=0)


def main(n_boot=100, figures=False):
    set_seeds(SEED)
    rng = np.random.default_rng(SEED)
    pilot_ids = (config.RESULTS_DIR / "prep" / "pilot_ids.txt").read_text().split()
    sig = pd.read_csv(config.RESULTS_DIR / "prep" / "sigma_records.csv",
                      dtype={"id_record": str}).set_index("id_record")

    eye_rows, rec_rows = [], []
    for rid in pilot_ids:
        phases, _ = data.load_record(rid)
        eyes = [e for e in ("RE", "LE") if phases[e].shape[0] > 0]
        fits = {}
        for eye in eyes:
            k = phases[eye].shape[0]
            s = float(sig.loc[rid, f"sigma_{eye}"])
            wave = phases[eye].mean(axis=0)
            th = map_fit(wave, s / np.sqrt(k), make_starts(rng))
            fit_resid, coef = model_resid(th, wave)
            rss = float(np.sum(fit_resid ** 2))
            # D5: drift-free replicate residuals, so circular shifts do not turn between-phase
            # drift differences into unremovable sawtooth energy in the null.
            resid = data.drift_free_residuals(phases[eye]) if k >= 2 else None
            fits[eye] = (th, coef, s, k, rss, resid)
            eye_rows.append({"id_record": rid, "eye": eye, "K": k, "sigma": s,
                             "sigma_src": sig.loc[rid, f"sigma_src_{eye}"],
                             "rmse_uV": np.sqrt(rss / config.N_SAMPLES),
                             "noise_sd_of_mean": s / np.sqrt(k),
                             **{f"drift_c{j + 1}": c for j, c in enumerate(coef)},
                             **{n: v for n, v in zip(config.PARAM_NAMES, th)}})

        sigmas = [f[2] for f in fits.values()]
        ks = [f[3] for f in fits.values()]
        r_obs = r_stat([f[4] for f in fits.values()], sigmas, ks)
        r_null = np.empty(n_boot)
        for b in range(n_boot):
            rss_b = []
            for th, coef, s, k, _, resid in fits.values():
                wb = simulate_mean(th, coef, s, k, rng, resid)
                th_b = map_fit(wb, s / np.sqrt(k), [th])          # refit -> includes fit optimism
                rss_b.append(float(np.sum(model_resid(th_b, wb)[0] ** 2)))
            r_null[b] = r_stat(rss_b, sigmas, ks)
        p = float(np.mean(r_null >= r_obs))
        rec_rows.append({"id_record": rid, "R_obs": r_obs,
                         "R_null_q95": float(np.quantile(r_null, 0.95)), "ppc_p": p,
                         "rejected": p < ALPHA_PPC,
                         "any_sigma_pooled": any(sig.loc[rid, f"sigma_src_{e}"] == "pooled"
                                                 for e in eyes)})
        print(f"{rid}: R_obs={r_obs:.2f}  q95_null={rec_rows[-1]['R_null_q95']:.2f}  p={p:.2f}")

    OUT.mkdir(parents=True, exist_ok=True)
    fits_df = pd.DataFrame(eye_rows)
    rec_df = pd.DataFrame(rec_rows)
    fits_df.to_csv(OUT / "pilot_fits.csv", index=False)
    rec_df.to_csv(OUT / "pilot_ppc_records.csv", index=False)

    # ---- empirical-Bayes prior from pilot fits (pilot only)
    P = fits_df[config.PARAM_NAMES].to_numpy()
    med = np.median(P, axis=0)
    mad_sd = 1.4826 * np.median(np.abs(P - med), axis=0)
    std = np.maximum(mad_sd, 0.5 * simulator.DEFAULT_PRIOR_STD)
    # drift nuisance scale: robust sd of fitted coefficients (centred at 0), floor 1 uV
    C = fits_df[[f"drift_c{j + 1}" for j in range(simulator.DRIFT_DEGREE)]].to_numpy()
    drift_std = np.maximum(1.4826 * np.median(np.abs(C), axis=0), 1.0)
    save_json({"param_names": config.PARAM_NAMES, "mean": med, "std": std,
               "drift_std": drift_std,
               "n_eye_fits": int(len(P)),
               "rule": "median; max(1.4826*MAD, 0.5*default std); drift: max(1.4826*median|c|, 1 uV)",
               "simulator_version": simulator.SIMULATOR_VERSION}, OUT / "prior_calibrated.json")

    n_pass = int((~rec_df["rejected"]).sum())
    reject_rate = float(rec_df["rejected"].mean())
    save_json({
        "simulator_version": simulator.SIMULATOR_VERSION,
        "n_pilot_records": len(pilot_ids),
        "record_reject_rate": reject_rate,
        "n_records_pass": n_pass,
        "C1_pass_(>=18/20)": n_pass >= C1_MIN_PASS,
        "stop_rule_triggered_(reject>=0.5)": reject_rate >= 0.5,
        "R_obs_median": float(rec_df["R_obs"].median()),
        "rmse_median_uV": float(fits_df["rmse_uV"].median()),
        "noise_sd_of_mean_median_uV": float(fits_df["noise_sd_of_mean"].median()),
        "n_boot": n_boot, "n_starts": N_STARTS, "prior_scale": PRIOR_SCALE,
        "meta": run_metadata(SEED, {"n_boot": n_boot, "n_starts": N_STARTS,
                                    "prior_scale": PRIOR_SCALE}),
    }, OUT / "pilot_ppc.json")
    print(f"\nrecords passing: {n_pass}/20  (reject rate {reject_rate:.2f}); "
          f"median R_obs {rec_df['R_obs'].median():.2f}; "
          f"median rmse {fits_df['rmse_uV'].median():.2f} uV vs noise-of-mean "
          f"{fits_df['noise_sd_of_mean'].median():.2f} uV")

    if figures:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        config.FIGS_DIR.mkdir(parents=True, exist_ok=True)
        worst = fits_df.nlargest(4, "rmse_uV")
        fig, axes = plt.subplots(2, 2, figsize=(8, 5))
        for ax, (_, r) in zip(axes.ravel(), worst.iterrows()):
            phases, _ = data.load_record(r["id_record"])
            th = np.array([r[n] for n in config.PARAM_NAMES])
            coef = np.array([r[f"drift_c{j + 1}"] for j in range(simulator.DRIFT_DEGREE)])
            ax.plot(simulator.T, phases[r["eye"]].mean(axis=0), lw=0.8, label="data")
            ax.plot(simulator.T, simulator.zero_ref(simulator.perg_waveform(th)) + _B @ coef,
                    lw=0.8, label="fit (PERG + drift)")
            ax.set_title(f"{r['id_record']} {r['eye']} rmse={r['rmse_uV']:.2f}", fontsize=8)
        axes[0, 0].legend(fontsize=7)
        fig.savefig(config.FIGS_DIR / "pilot_worst_fits.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=100)
    ap.add_argument("--figures", action="store_true")
    main(**vars(ap.parse_args()))
