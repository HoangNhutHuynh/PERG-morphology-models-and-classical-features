# Copyright (c) 2026 Hoang Nhut Huynh
# Author: Hoang Nhut Huynh
# PERG-IOBA morphology models (BEAM-PERG and IOTA). Released under the MIT License.
"""Step 25: alternative SNR estimators and uncertainty of the SNR census (Reviewer 2, R2-04, R2-06).
STRICTLY LABEL-FREE (signal files only).

Per eye, from drift-detrended phases x_k (k = 1..K) and sigma from 07 (same definition):
  snr_obs    observed waveform-to-noise ratio, RMS(P xbar) / (sigma / sqrt K)  (07's snr_mean)
  snr_floor  noise-floor corrected, sqrt(max(snr_obs^2 - 1, 0)): E||P xbar||^2 contains the
             noise energy of the mean, about N sigma^2 / K under independent replicates
  snr_cross  cross-replicate signal energy, mean over i != j of <P x_i, P x_j> / N, which removes
             the noise energy in expectation (K >= 2 only; negative values are kept as 0 and counted)
  nu_eff     degrees of freedom of sigma^2 for a Gaussian residual with Toeplitz covariance S:
             (K - 1) tr(S)^2 / tr(S^2), S from the residual autocovariance truncated at the
             first non-positive lag (same truncation as 07)
  snr_lo/hi  95% interval of snr_obs from the chi-square interval of sigma^2 with nu_eff
K = 1 eyes and eyes with identical replicates use the pooled sigma of 07; they have no cross
estimate and no interval (flagged). Record level: worse eye = lower SNR.
Usage: python 25_snr_estimators.py      Output: results/snr_estimators/{snr_estimators_per_eye.csv, snr_estimators.json}
"""
import numpy as np, pandas as pd
from scipy.stats import chi2
import config, data
from utils import run_metadata, save_json

OUT = config.RESULTS_DIR / "snr_estimators"
MAX_LAG = 100
THR = 2.0


def toeplitz_nu(resid):
    r = resid - resid.mean(axis=1, keepdims=True)
    K, N = r.shape
    c = [np.sum(r * r) / (K * N)]
    for lag in range(1, MAX_LAG):
        v = np.sum(r[:, lag:] * r[:, :-lag]) / (K * N)
        if v <= 0:
            break
        c.append(v)
    c = np.array(c)
    i = np.arange(N)
    S = np.zeros((N, N))
    for lag, v in enumerate(c):
        S[np.abs(i[:, None] - i[None, :]) == lag] = v
    return float((K - 1) * np.trace(S) ** 2 / np.trace(S @ S))


def main():
    cen = pd.read_csv(config.RESULTS_DIR / "snr_census" / "snr_per_eye.csv", dtype={"id_record": str})
    rows = []
    for r in cen.itertuples():
        P = data.load_record(r.id_record)[0][r.eye]
        K, sig = len(P), float(r.sigma)
        xd = data.detrend(P)
        snr_obs = float(np.sqrt(np.mean(data.detrend(P.mean(0)) ** 2)) / (sig / np.sqrt(K)))
        row = {"id_record": r.id_record, "eye": r.eye, "K": K, "pooled": bool(r.sigma_pooled_used),
               "snr_obs": snr_obs, "snr_floor": float(np.sqrt(max(snr_obs ** 2 - 1, 0.0))),
               "snr_cross": np.nan, "cross_negative": False, "nu_eff": np.nan, "snr_lo": np.nan, "snr_hi": np.nan}
        if K >= 2 and not r.sigma_pooled_used:
            G = xd @ xd.T / xd.shape[1]
            Es = (G.sum() - np.trace(G)) / (K * (K - 1))
            row["cross_negative"] = bool(Es < 0)
            row["snr_cross"] = float(np.sqrt(max(Es, 0.0)) / (sig / np.sqrt(K)))
            nu = toeplitz_nu(data.drift_free_residuals(P))
            row["nu_eff"] = nu
            # sigma^2 CI: nu s^2 / chi2_{0.975} .. nu s^2 / chi2_{0.025}; SNR is inverse in sigma
            row["snr_lo"] = snr_obs * np.sqrt(chi2.ppf(0.025, nu) / nu)
            row["snr_hi"] = snr_obs * np.sqrt(chi2.ppf(0.975, nu) / nu)
        rows.append(row)
    df = pd.DataFrame(rows)
    assert np.allclose(df.snr_obs.to_numpy(), cen.snr_mean.to_numpy(), rtol=1e-6), "snr_obs must reproduce 07"
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "snr_estimators_per_eye.csv", index=False)

    w = df.groupby("id_record")
    worse = pd.DataFrame({
        "obs": w.snr_obs.min(), "floor": w.snr_floor.min(),
        # cross where both eyes have it, else the floor-corrected value
        "cross_or_floor": w.apply(lambda d: d.snr_cross.fillna(d.snr_floor).min()),
        "lo": w.apply(lambda d: d.snr_lo.fillna(d.snr_obs).min()),
        "hi": w.apply(lambda d: d.snr_hi.fillna(d.snr_obs).min()),
        "all_eyes_replicate": w.apply(lambda d: (~d.pooled).all() and (d.K >= 2).all())})
    n = len(worse)
    frac = lambda s: [int((s < THR).sum()), n, float((s < THR).mean())]
    rep = worse[worse.all_eyes_replicate]
    out = {
        "worse_eye_below_2": {"observed": frac(worse.obs), "floor_corrected": frac(worse.floor),
                              "cross_replicate_or_floor": frac(worse.cross_or_floor)},
        "replicate_sigma_records_only": {"n": int(len(rep)), "observed": float((rep.obs < THR).mean()),
                                         "cross_replicate": float((rep.cross_or_floor < THR).mean())},
        "stratum_uncertain": {"ci_straddles_2": int(((worse.lo < THR) & (worse.hi >= THR)).sum()), "n": n,
                              "note": "worse-eye 95% interval from the chi-square interval of sigma^2; pooled eyes have none"},
        "nu_eff_K2_median_toeplitz": float(df.loc[df.K == 2, "nu_eff"].median()),
        "relative_se_sigma_at_median_nu": float(np.sqrt(1 / (2 * df.loc[df.K == 2, "nu_eff"].median()))),
        "cross_negative_eyes": int(df.cross_negative.sum()),
        "meta": run_metadata(0, {"threshold": THR, "max_lag": MAX_LAG}),
    }
    save_json(out, OUT / "snr_estimators.json")
    print({k: v for k, v in out.items() if k != "meta"})


if __name__ == "__main__":
    main()
