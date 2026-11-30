# Copyright (c) 2026 Hoang Nhut Huynh
# Author: Hoang Nhut Huynh
# PERG-IOBA morphology models (BEAM-PERG and IOTA). Released under the MIT License.
"""Step 08 — G2 invariance normalized by prediction spread (negative-results plan, step 4b).

Raw mean |dp| favours methods whose predictions barely vary across records (IOTA sd(p0) ~0.05).
Normalized sensitivity per method and condition:
    NS = mean_records |p1 - p0| / sd_records(p0)
i.e. prediction change under a COMMON nuisance, in units of the method's own between-record spread.
CI: patient-level bootstrap (N_BOOTSTRAP) of NS_iota - NS_c, recomputing both numerator and sd.
Descriptive (not a pre-specified test). Reads results/invariance/g2_predictions.csv only.

Outputs (results/invariance/): g2_normalized.csv, g2_normalized.json
"""
import json

import numpy as np
import pandas as pd

import config
from utils import run_metadata, save_json

IN = config.RESULTS_DIR / "invariance" / "g2_predictions.csv"
SEED = 808


def ns(df):
    p0 = df.drop_duplicates("id_record")["p0"]
    return float(df["abs_dp"].mean() / max(p0.std(), 1e-12))


def main():
    g = pd.read_csv(IN, dtype={"id_record": str})
    g["cond"] = g["kind"] + "_" + g["value"].astype(str)
    rows = []
    for (cond, m), d in g.groupby(["cond", "method"]):
        p0 = d.drop_duplicates("id_record")["p0"]
        rows.append({"condition": cond, "method": m, "mean_abs_dp": d["abs_dp"].mean(),
                     "sd_p0": p0.std(), "NS": ns(d)})
    tab = pd.DataFrame(rows)
    tab.to_csv(config.RESULTS_DIR / "invariance" / "g2_normalized.csv", index=False)

    # vectorized patient bootstrap: per-patient sufficient statistics, multinomial weights
    rng = np.random.default_rng(SEED)
    pats = np.sort(g["patient"].unique())
    W = rng.multinomial(len(pats), np.full(len(pats), 1 / len(pats)), size=config.N_BOOTSTRAP)

    def suff(d):
        """per patient: sum|dp|, n_rows, sum p0, sum p0^2, n_records (aligned to pats)."""
        a = d.groupby("patient")["abs_dp"].agg(["sum", "count"]).reindex(pats, fill_value=0)
        r = d.drop_duplicates("id_record").assign(p02=lambda x: x.p0 ** 2)
        b = r.groupby("patient")[["p0", "p02"]].sum().reindex(pats, fill_value=0)
        n = r.groupby("patient")["p0"].count().reindex(pats, fill_value=0)
        return a["sum"].to_numpy(), a["count"].to_numpy(), b["p0"].to_numpy(), b["p02"].to_numpy(), n.to_numpy()

    def ns_boot(s):
        sdp, cnt, s1, s2, n = (W @ x for x in s)
        mean = s1 / n
        var = (s2 - n * mean ** 2) / np.maximum(n - 1, 1)
        return (sdp / cnt) / np.sqrt(np.maximum(var, 1e-24))

    comp = {}
    for cond, gc in g.groupby("cond"):
        si = ns_boot(suff(gc[gc.method == "iota"]))
        comp[cond] = {}
        for c in sorted(set(gc.method) - {"iota"}):
            obs = ns(gc[gc.method == "iota"]) - ns(gc[gc.method == c])
            d = si - ns_boot(suff(gc[gc.method == c]))
            comp[cond][c] = {"diff": obs, "ci95": np.percentile(d, [2.5, 97.5]).tolist()}
    save_json({"NS_table": tab.to_dict(orient="records"), "iota_minus_c": comp,
               "note": "NS = mean|dp| / sd(p0); negative diff = IOTA less sensitive",
               "meta": run_metadata(SEED, {"n_boot": config.N_BOOTSTRAP})},
              config.RESULTS_DIR / "invariance" / "g2_normalized.json")
    piv = tab.pivot(index="condition", columns="method", values="NS").round(3)
    print(piv.to_string())
    print("\nIOTA - c (NS), CI95:")
    for cond, v in comp.items():
        print(cond, {c: (round(d["diff"], 3), [round(x, 3) for x in d["ci95"]]) for c, d in v.items()})


if __name__ == "__main__":
    main()
