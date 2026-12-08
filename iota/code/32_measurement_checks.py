# Copyright (c) 2026 Hoang Nhut Huynh
# Author: Hoang Nhut Huynh
# PERG-IOBA morphology models (BEAM-PERG and IOTA). Released under the MIT License.
"""Step 32: label-free measurement checks (round 2: R3-11, R3-12, R3-35, R3-38). Exploratory.

  (i)  coverage of the SNR interval on synthetic eyes: template s = drift-free mean waveform of a Normal
       eye (K = 2, own sigma), two replicates s + sigma_true * e_k with e_k independent draws from the
       residual bank of other patients (unit sd, random sign and circular shift); sigma_true set so
       that the latent SNR RMS(P s) / (sigma_true / sqrt 2) takes 1, 1.5, 2, 3 and 5. The 95% interval
       of sigma (chi-square, nu from (a) the truncated autocorrelation of 07 or (b) the Toeplitz trace
       formula of 25) is checked for coverage of sigma_true, and the SNR interval built from it for
       coverage of the latent SNR (observed ratio and noise-floor corrected ratio).
  (ii) ISCEV component measures on Normal mean waveforms with zero reference only, degree-1 and
       degree-2 drift projection: changes in P50 and N95 amplitude and peak time and in N95/P50.
  (iii) S6 descriptor under known gain fields: the M = 4 spline closest (least squares) to a constant
       field, a P50-window bump and an N95-window bump, and the resulting N95/P50 energy ratio
       (sum of alpha^2 over each window, as in 06).
Usage: python 32_measurement_checks.py      Output: results/measurement_checks/summary.json
"""
import importlib
import numpy as np, pandas as pd
from scipy.stats import chi2
import comparators, config, data, iota_op
from utils import run_metadata, save_json

OUT = config.RESULTS_DIR / "measurement_checks"
census = importlib.import_module("07_snr_census")
snrest = importlib.import_module("25_snr_estimators")
T = data.T_MS
SEED = 3232


def deg1(x):
    b = data.DRIFT_BASIS_ZR[:, :1]
    return x - b @ np.linalg.lstsq(b, x, rcond=None)[0]


def main():
    rng = np.random.default_rng(SEED)
    rec = pd.read_csv(config.RESULTS_DIR / "prep" / "records.csv", dtype={"id_record": str})
    bank, owner = [], []
    for r in rec.itertuples():
        ph = data.load_record(r.id_record)[0]
        for e in ("RE", "LE"):
            X = ph[e]; K = len(X)
            if K >= 2:
                res = data.drift_free_residuals(X) * np.sqrt(K / (K - 1))
                if res.std() > 0:
                    for k in range(K):
                        bank.append(res[k] / res.std()); owner.append(r.patient)
    bank, owner = np.array(bank), np.array(owner)
    out = {}

    # (i) coverage
    rows = []
    normals = rec[rec.is_normal]
    for r in normals.itertuples():
        ph = data.load_record(r.id_record)[0]
        for e in ("RE", "LE"):
            if len(ph[e]) != 2:
                continue
            s = data.detrend(ph[e].mean(0)); rms_s = np.sqrt(np.mean(s ** 2))
            allowed = bank[owner != r.patient]
            for snr_true in (1.0, 1.5, 2.0, 3.0, 5.0):
                sig = rms_s * np.sqrt(2) / snr_true
                for rep in range(4):
                    X = np.stack([s + sig * (lambda z: z - z[0])(rng.choice([-1, 1]) * np.roll(allowed[rng.integers(len(allowed))], rng.integers(len(s))))
                                  for _ in range(2)])
                    sh = data.replicate_sigma(X)
                    obs = np.sqrt(np.mean(data.detrend(X.mean(0)) ** 2)) / (sh / np.sqrt(2))
                    res = data.drift_free_residuals(X)
                    for tag, nu in (("autocorr", census.n_eff(res)), ("toeplitz", snrest.toeplitz_nu(res))):
                        lo_s, hi_s = sh * np.sqrt(nu / chi2.ppf(0.975, nu)), sh * np.sqrt(nu / chi2.ppf(0.025, nu))
                        snr_lo, snr_hi = obs * np.sqrt(chi2.ppf(0.025, nu) / nu), obs * np.sqrt(chi2.ppf(0.975, nu) / nu)
                        fl = lambda x: np.sqrt(max(x * x - 1, 0))
                        rows.append({"snr_true": snr_true, "nu_method": tag, "nu": nu,
                                     "cover_sigma": lo_s <= sig <= hi_s, "cover_snr_obs": snr_lo <= snr_true <= snr_hi,
                                     "cover_snr_floor": fl(snr_lo) <= snr_true <= fl(snr_hi), "obs_minus_true": obs - snr_true})
    cv = pd.DataFrame(rows)
    out["ci_coverage"] = {f"{m}|{st}": {"n": int(len(d)), "nu_median": float(d.nu.median()), "cover_sigma": float(d.cover_sigma.mean()),
                                         "cover_snr_obs": float(d.cover_snr_obs.mean()), "cover_snr_floor": float(d.cover_snr_floor.mean()),
                                         "median_obs_minus_true": float(d.obs_minus_true.median())}
                          for (m, st), d in cv.groupby(["nu_method", "snr_true"])}

    # (ii) detrending sensitivity of ISCEV measures
    rows = []
    for r in normals.itertuples():
        ph = data.load_record(r.id_record)[0]
        for e in ("RE", "LE"):
            if len(ph[e]) == 0:
                continue
            m = ph[e].mean(0)
            c = {k: comparators.components(f(m)) for k, f in (("raw", lambda x: x), ("deg1", deg1), ("deg2", data.detrend))}
            for k in ("deg1", "deg2"):
                rows.append({"proc": k, "d_p50_amp": c[k]["p50_n35"] - c["raw"]["p50_n35"], "d_n95_amp": c[k]["p50_n95"] - c["raw"]["p50_n95"],
                             "d_p50_lat": c[k]["p50_lat"] - c["raw"]["p50_lat"], "d_n95_lat": c[k]["n95_lat"] - c["raw"]["n95_lat"],
                             "raw_p50_amp": c["raw"]["p50_n35"], "raw_n95_amp": c["raw"]["p50_n95"],
                             "d_ratio": c[k]["p50_n95"] / max(c[k]["p50_n35"], 1e-6) - c["raw"]["p50_n95"] / max(c["raw"]["p50_n35"], 1e-6)})
    dt = pd.DataFrame(rows)
    out["detrend_sensitivity"] = {k: {**{c: [float(d[c].quantile(q)) for q in (0.25, 0.5, 0.75)] for c in ("d_p50_amp", "d_n95_amp", "d_p50_lat", "d_n95_lat", "d_ratio")},
                                      "median_raw_p50_n35_uV": float(d.raw_p50_amp.median()), "median_raw_p50_n95_uV": float(d.raw_n95_amp.median()), "n_eyes": int(len(d))}
                                  for k, d in dt.groupby("proc")}

    # (iii) S6 descriptor under known gain fields
    B = iota_op.spline_basis(4)
    w95 = (T >= config.WIN_N95_MS[0]) & (T <= config.WIN_N95_MS[1]); w50 = (T >= config.WIN_P50_MS[0]) & (T <= config.WIN_P50_MS[1])
    shapes = {"constant": np.ones_like(T), "p50_bump": np.exp(-0.5 * ((T - 50) / 8) ** 2), "n95_bump": np.exp(-0.5 * ((T - 100) / 15) ** 2)}
    out["s6_null"] = {"window_samples": {"p50": int(w50.sum()), "n95": int(w95.sum())}}
    for k, f in shapes.items():
        a = np.linalg.lstsq(B, 0.2 * f, rcond=None)[0]; al = B @ a
        out["s6_null"][k] = {"ratio_spline": float(np.sum(al[w95] ** 2) / np.sum(al[w50] ** 2)),
                             "ratio_target": float(np.sum((0.2 * f)[w95] ** 2) / np.sum((0.2 * f)[w50] ** 2)),
                             "spline_fit_r2": float(1 - np.sum((al - 0.2 * f) ** 2) / np.sum((0.2 * f - 0.2 * f.mean()) ** 2)) if f.std() > 0 else 1.0}
    out["meta"] = run_metadata(SEED, {})
    save_json(out, OUT / "summary.json")
    print({k: v for k, v in out.items() if k != "meta"})


if __name__ == "__main__":
    main()
