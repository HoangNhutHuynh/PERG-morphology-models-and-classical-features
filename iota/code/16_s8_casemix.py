# Copyright (c) 2026 Hoang Nhut Huynh
# Author: Hoang Nhut Huynh
# PERG-IOBA morphology models (BEAM-PERG and IOTA). Released under the MIT License.
"""Step 16 — case mix of the S8 SNR strata and a method x SNR interaction test (panel review R1-W3, DA).

Reads saved results only (no refitting): records.csv, the label-free census, seed-averaged OOF
probabilities (oof_primary.csv).
(a) Case mix per stratum (worse-eye SNR < 2 vs >= 2): n, positives, diagnosis family, normal share.
(b) Interaction: for each method m, logistic model  y ~ z_m + s + z_m*s, where z_m = logit of the
    seed-averaged OOF probability (standardized) and s = standardized log worse-eye SNR.
    A positive z_m*s coefficient means the method discriminates better at high SNR.
    Difference of interaction coefficients IOTA - c (c = C2, C4) with a patient-level bootstrap
    (2000 resamples) tests whether IOTA depends on SNR differently from the comparators,
    without dichotomizing SNR.

Outputs (results/s8_casemix/): casemix.csv, interaction.json
Run: python 16_s8_casemix.py               (about a minute)
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import config
from utils import run_metadata, save_json

OUT = config.RESULTS_DIR / "s8_casemix"
METHODS = ["iota", "c1", "c2", "c3", "c4", "c5", "c6", "snr"]
N_BOOT = 2000
SEED = 20261124


def interaction_coef(z, s, y):
    X = np.c_[z, s, z * s]
    m = LogisticRegression(penalty=None, max_iter=5000).fit(X, y)
    return float(m.coef_[0][2])


def main():
    rec = pd.read_csv(config.RESULTS_DIR / "prep" / "records.csv", dtype={"id_record": str})
    cen = pd.read_csv(config.RESULTS_DIR / "snr_census" / "snr_per_eye.csv", dtype={"id_record": str})
    worse = cen.groupby("id_record")["snr_mean"].min()
    oof = pd.read_csv(config.RESULTS_DIR / "cv" / "oof_primary.csv", dtype={"id_record": str})
    pool = oof.groupby(["method", "id_record", "patient", "y"], as_index=False)["p"].mean()
    base = pool[pool.method == "iota"].sort_values("id_record").reset_index(drop=True)
    ids = base["id_record"].to_numpy()
    y = base["y"].to_numpy()
    pats = base["patient"].to_numpy()
    r = rec.set_index("id_record").loc[ids]
    snr = worse.loc[ids].to_numpy()
    hi = snr >= 2.0

    rows = []
    for name, k in (("low_snr", ~hi), ("high_snr", hi)):
        sub = r[k]
        row = {"stratum": name, "n": int(k.sum()), "n_pos": int(y[k].sum()),
               "normal_frac": float(sub["is_normal"].mean())}
        for fam, c in sub["family"].value_counts().items():
            row[f"family_{fam}"] = int(c)
        pos = sub[y[k] == 1]
        for fam, c in pos["family"].value_counts().items():
            row[f"pos_family_{fam}"] = int(c)
        rows.append(row)

    s = np.log(snr)
    s = (s - s.mean()) / s.std()
    Z = {}
    for m in METHODS:
        d = pool[pool.method == m].set_index("id_record").loc[ids]
        p = np.clip(d["p"].to_numpy(), 1e-6, 1 - 1e-6)
        z = np.log(p / (1 - p))
        Z[m] = (z - z.mean()) / z.std()
    coef = {m: interaction_coef(Z[m], s, y) for m in METHODS}

    rng = np.random.default_rng(SEED)
    uniq = np.unique(pats)
    groups = [np.flatnonzero(pats == u) for u in uniq]
    boots = {m: [] for m in METHODS}
    for _ in range(N_BOOT):
        idx = np.concatenate([groups[j] for j in rng.integers(0, len(uniq), len(uniq))])
        if y[idx].min() == y[idx].max():
            continue
        for m in METHODS:
            boots[m].append(interaction_coef(Z[m][idx], s[idx], y[idx]))
    boots = {m: np.array(v) for m, v in boots.items()}
    out = {"interaction_coef": {m: {"coef": coef[m], "ci95": np.percentile(boots[m], [2.5, 97.5]).tolist()}
                                for m in METHODS},
           "iota_minus": {c: {"diff": coef["iota"] - coef[c],
                              "ci95": np.percentile(boots["iota"] - boots[c], [2.5, 97.5]).tolist()}
                          for c in ("c2", "c4", "c1", "snr")},
           "n_boot_effective": int(len(boots["iota"]))}
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "casemix.csv", index=False)
    out["meta"] = run_metadata(SEED, {"n_boot": N_BOOT, "threshold": 2.0, "methods": METHODS})
    save_json(out, OUT / "interaction.json")
    print(pd.DataFrame(rows).T)
    for m in METHODS:
        print(m, round(coef[m], 3), np.round(out["interaction_coef"][m]["ci95"], 3))
    print("IOTA minus:", {c: (round(v["diff"], 3), np.round(v["ci95"], 3).tolist()) for c, v in out["iota_minus"].items()})


if __name__ == "__main__":
    main()
