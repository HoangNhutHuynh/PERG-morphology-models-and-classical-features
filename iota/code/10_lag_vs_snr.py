# Copyright (c) 2026 Hoang Nhut Huynh
# Author: Hoang Nhut Huynh
# PERG-IOBA morphology models (BEAM-PERG and IOTA). Released under the MIT License.
"""Step 10 — inter-phase latency jitter vs SNR (saves the ad-hoc check behind 'Phản biện Signed-WFR.md' §1).

STRICTLY LABEL-FREE: reads only the signal files and the label-free SNR census (07).
For every eye with K >= 2 QC-passed phases:
  lag_ms       integer-sample lag (|lag| <= MAX_LAG_MS) maximising the raw cross-correlation
               sum_t a[t] b[t+lag] of drift-detrended phase 1 (a) and phase 2 (b); positive = phase 2 later
  lag_ms_pearson   sensitivity: lag maximising the Pearson correlation of the overlapping parts
  corr0, corr_best   Pearson overlap correlation at lag 0 and at the Pearson-best lag
Note: the numbers first quoted in 'Phản biện Signed-WFR.md' came from an unsaved ad-hoc run;
this script is the saved definition and its outputs supersede them.
  p2p_gain     p2p(mean of phase 1 and lag-aligned phase 2) / p2p(unaligned mean) - 1
Strata use the per-phase SNR (snr_phase) from 07_snr_census: <1, 1-2, 2-3, >=3.

Outputs (results/lag_vs_snr/): lag_per_eye.csv, lag_summary.json
Run: python 10_lag_vs_snr.py      (needs 07_snr_census.py first; a few seconds)
"""
import glob
import os

import numpy as np
import pandas as pd

import config
import data
from utils import run_metadata, save_json

OUT = config.RESULTS_DIR / "lag_vs_snr"
DT_MS = config.EPOCH_MS / config.N_SAMPLES
MAX_LAG_MS = 15.0
MAX_LAG = int(round(MAX_LAG_MS / DT_MS))
STRATA = [(-np.inf, 1.0, "<1"), (1.0, 2.0, "1-2"), (2.0, 3.0, "2-3"), (3.0, np.inf, ">=3")]


def overlap_corr(a, b, lag):
    """Pearson correlation of a[t] with b[t + lag] over the overlap."""
    n = len(a)
    if lag >= 0:
        x, y = a[:n - lag], b[lag:]
    else:
        x, y = a[-lag:], b[:n + lag]
    x, y = x - x.mean(), y - y.mean()
    d = np.sqrt((x @ x) * (y @ y))
    return float(x @ y / d) if d > 0 else np.nan


def shift_hold(b, lag):
    """b shifted so that out[t] = b[t + lag]; edges held at the boundary value (no wrap)."""
    idx = np.clip(np.arange(len(b)) + lag, 0, len(b) - 1)
    return b[idx]


def main():
    cen = pd.read_csv(config.RESULTS_DIR / "snr_census" / "snr_per_eye.csv", dtype={"id_record": str})
    snr = cen.set_index(["id_record", "eye"])["snr_phase"]
    rows = []
    for fp in sorted(glob.glob(str(config.CSV_DIR / "[0-9][0-9][0-9][0-9].csv"))):
        rid = os.path.basename(fp)[:4]
        phases, _ = data.load_record(rid)
        for eye in ("RE", "LE"):
            P = phases[eye]
            if P.shape[0] < 2:
                continue
            a, b = data.detrend(P[0]), data.detrend(P[1])
            lags = np.arange(-MAX_LAG, MAX_LAG + 1)
            cs = np.array([overlap_corr(a, b, L) for L in lags])
            if np.all(np.isnan(cs)):
                continue
            xc = np.array([np.dot(a[:len(a) - l], b[l:]) if l >= 0 else np.dot(a[-l:], b[:len(b) + l])
                           for l in lags])
            L = int(lags[np.argmax(xc)])
            Lp = int(lags[np.nanargmax(cs)])
            p2p0 = np.ptp(0.5 * (a + b))
            p2p1 = np.ptp(0.5 * (a + shift_hold(b, L)))
            rows.append({"id_record": rid, "eye": eye, "K": int(P.shape[0]),
                         "snr_phase": float(snr.get((rid, eye), np.nan)),
                         "lag_samples": L, "lag_ms": L * DT_MS, "lag_ms_pearson": Lp * DT_MS,
                         "corr0": cs[MAX_LAG], "corr_best": float(np.nanmax(cs)),
                         "p2p_gain": float(p2p1 / p2p0 - 1) if p2p0 > 0 else np.nan})
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "lag_per_eye.csv", index=False)

    absl = df["lag_ms"].abs()
    strata = {}
    for lo, hi, name in STRATA:
        m = (df["snr_phase"] >= lo) & (df["snr_phase"] < hi)
        s = absl[m]
        strata[name] = {"n": int(m.sum()), "median_abs_lag_ms": float(s.median()),
                        "frac_ge_3ms": float((s >= 3).mean()), "frac_ge_10ms": float((s >= 10).mean())}
    summary = {
        "n_eyes": int(len(df)), "dt_ms": DT_MS, "max_lag_ms": MAX_LAG_MS,
        "strata_by_snr_phase": strata,
        "frac_abs_lag_le_1_sample": float((df["lag_samples"].abs() <= 1).mean()),
        "sensitivity_pearson_median_abs_lag_ms_by_stratum": {
            name: float(df.loc[(df["snr_phase"] >= lo) & (df["snr_phase"] < hi), "lag_ms_pearson"].abs().median())
            for lo, hi, name in STRATA},
        "p2p_gain_median": float(df["p2p_gain"].median()),
        "p2p_gain_p90": float(df["p2p_gain"].quantile(0.9)),
        "n_eyes_snr_missing": int(df["snr_phase"].isna().sum()),
        "meta": run_metadata(seed=None, config_dict={"MAX_LAG_MS": MAX_LAG_MS, "strata": [s[2] for s in STRATA]}),
    }
    save_json(summary, OUT / "lag_summary.json")
    print(f"n eyes K>=2: {len(df)}")
    for k, v in strata.items():
        print(f"  SNR {k:>4}: n={v['n']:3d}  median|lag|={v['median_abs_lag_ms']:.2f} ms  "
              f">=3ms {v['frac_ge_3ms']:.0%}  >=10ms {v['frac_ge_10ms']:.0%}")
    print(f"|lag|<=1 sample: {summary['frac_abs_lag_le_1_sample']:.1%}; "
          f"p2p gain median {summary['p2p_gain_median']:.1%}, P90 {summary['p2p_gain_p90']:.1%}")


if __name__ == "__main__":
    main()
