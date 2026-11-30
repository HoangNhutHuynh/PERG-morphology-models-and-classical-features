# Copyright (c) 2026 Hoang Nhut Huynh
# Author: Hoang Nhut Huynh
# PERG-IOBA morphology models (BEAM-PERG and IOTA). Released under the MIT License.
"""Step 15 — sensitivity of the SNR census to the noise and drift definitions (panel review R2-W1/W2, DA).

LABEL-FREE. Reads only the signal files and the saved census.
(a) sigma scaling: replicate residuals of repeated tests may contain physiological variability, so
    sigma_hat may overestimate electrical noise. Report the census when sigma is scaled by
    s in {0.5, 0.75, 1.0} (SNR scales by 1/s).
(b) drift model: recompute the replicate-mean SNR with drift degree 0 (zero reference only),
    1 (linear) and 2 (the frozen model) — both the signal RMS and sigma use the same projection.
(c) template attenuation: fraction of the energy of a normal PERG template removed by the
    degree-1 and degree-2 drift projections (does the projection remove part of N95?).
    Template = mean of the zero-referenced replicate means of normal eyes with K >= 2
    (drift of individual eyes averages towards zero; reported as an approximation).

Outputs (results/snr_sensitivity/): snr_by_drift_degree.csv, snr_sensitivity.json
Run: python 15_snr_sensitivity.py          (about a minute)
"""
import glob
import os

import numpy as np
import pandas as pd

import config
import data
from utils import run_metadata, save_json

OUT = config.RESULTS_DIR / "snr_sensitivity"
N = config.N_SAMPLES


def projector(deg):
    """Projection onto the orthogonal complement of zero-referenced Legendre drift of degree deg."""
    if deg == 0:
        return np.eye(N)
    x = 2.0 * np.arange(N) / (N - 1) - 1.0
    cols = [x, 0.5 * (3 * x ** 2 - 1)][:deg]
    Bz = np.stack(cols, 1)
    Bz = Bz - Bz[0]
    return np.eye(N) - Bz @ np.linalg.pinv(Bz)


def frac_below(worse, thr):
    return float(np.mean(worse < thr))


def main():
    cen = pd.read_csv(config.RESULTS_DIR / "snr_census" / "snr_per_eye.csv", dtype={"id_record": str})
    rec = pd.read_csv(config.RESULTS_DIR / "prep" / "records.csv", dtype={"id_record": str}).set_index("id_record")
    res = {"sigma_scaling": {}, "drift_degree": {}, "template_attenuation": {}}

    worse = cen.groupby("id_record")["snr_mean"].min()
    for s in (0.5, 0.75, 1.0):
        w = worse / s
        res["sigma_scaling"][str(s)] = {"frac_records_worse_eye_below_2": frac_below(w, 2),
                                         "frac_records_worse_eye_below_1": frac_below(w, 1),
                                         "median_eye_snr": float(np.median(cen["snr_mean"] / s))}

    P = {d: projector(d) for d in (0, 1, 2)}
    dof = {0: N, 1: N - 1, 2: N - 2}
    rows, templ = [], []
    for fp in sorted(glob.glob(str(config.CSV_DIR / "[0-9][0-9][0-9][0-9].csv"))):
        rid = os.path.basename(fp)[:4]
        ph, _ = data.load_record(rid)
        for eye in ("RE", "LE"):
            X = ph[eye]
            K = len(X)
            if K == 0:
                continue
            m = X.mean(0)
            row = {"id_record": rid, "eye": eye, "K": K}
            for d in (0, 1, 2):
                rms = float(np.sqrt(np.mean((P[d] @ m) ** 2)))
                if K >= 2:
                    r = (X - m) @ P[d].T
                    sig = float(np.sqrt(np.sum(r ** 2) / ((K - 1) * dof[d])))
                else:
                    sig = np.nan
                row[f"rms_d{d}"], row[f"sigma_d{d}"] = rms, sig
            rows.append(row)
            if K >= 2 and bool(rec.loc[rid, "is_normal"]):
                templ.append(m)
    df = pd.DataFrame(rows)
    for d in (0, 1, 2):
        ok = (df["sigma_d" + str(d)] > 0)
        pooled = {e: float(df.loc[ok & (df.eye == e), f"sigma_d{d}"].median()) for e in ("RE", "LE")}
        sig = df[f"sigma_d{d}"].where(ok, df["eye"].map(pooled))
        df[f"snr_d{d}"] = df[f"rms_d{d}"] / (sig / np.sqrt(df["K"]))
        w = df.groupby("id_record")[f"snr_d{d}"].min()
        res["drift_degree"][str(d)] = {"median_eye_snr": float(df[f"snr_d{d}"].median()),
                                       "frac_eyes_below_2": float(np.mean(df[f"snr_d{d}"] < 2)),
                                       "frac_records_worse_eye_below_2": frac_below(w, 2),
                                       "frac_records_worse_eye_below_1": frac_below(w, 1)}
    t = np.mean(templ, 0)
    e0 = float(np.sum(t ** 2))
    for d in (1, 2):
        res["template_attenuation"][str(d)] = {"energy_removed_frac": float(1 - np.sum((P[d] @ t) ** 2) / e0)}
    res["template_attenuation"]["n_normal_eyes"] = len(templ)

    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "snr_by_drift_degree.csv", index=False)
    res["meta"] = run_metadata(None, {"sigma_scales": [0.5, 0.75, 1.0], "drift_degrees": [0, 1, 2]})
    save_json(res, OUT / "snr_sensitivity.json")
    for k in ("sigma_scaling", "drift_degree", "template_attenuation"):
        print(k, {a: b for a, b in res[k].items()})


if __name__ == "__main__":
    main()
