# Copyright (c) 2026 Hoang Nhut Huynh
# Author: Hoang Nhut Huynh
# PERG-IOBA morphology models (BEAM-PERG and IOTA). Released under the MIT License.
"""Step 06 — S6 temporal localization (plan §5, claim C5). Secondary, descriptive.

Among eligible positives (|dVA| >= 0.2) of the pre-specified families 'optic' and 'macular'
(data.diagnosis_family keyword rule), compute from the full-estimator gain field alpha(t) = B a:
    ratio = sum_{N95 window} alpha^2 / sum_{P50 window} alpha^2
Pre-specified direction: optic > macular (N95 ~ RGC / optic nerve, P50 ~ macula; ISCEV 2024).
Test: one-sided Mann-Whitney U. No model fitting; labels used for grouping only.

Outputs (results/localization/): s6_ratios.csv, s6_summary.json
"""
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

import config
import data
import iota_op
from cvlib import load_hparams
from utils import run_metadata, save_json

OUT = config.RESULTS_DIR / "localization"


def main():
    hp = load_hparams()
    M = hp["M"]
    B = iota_op.spline_basis(M)
    rec = pd.read_csv(config.RESULTS_DIR / "prep" / "records.csv", dtype={"id_record": str})
    ops = pd.read_csv(config.RESULTS_DIR / "operators" / "full.csv",
                      dtype={"id_record": str}).set_index("id_record")
    sel = rec[rec["eligible_primary"] & (rec["y_asym"] == 1) & rec["family"].isin(["optic", "macular"])]
    t = data.T_MS
    w95 = (t >= config.WIN_N95_MS[0]) & (t <= config.WIN_N95_MS[1])
    w50 = (t >= config.WIN_P50_MS[0]) & (t <= config.WIN_P50_MS[1])
    rows = []
    for r in sel.itertuples():
        a = ops.loc[r.id_record, [f"v_{i}" for i in range(M)]].to_numpy(dtype=float)
        alpha = B @ a
        rows.append({"id_record": r.id_record, "family": r.family,
                     "ratio": float(np.sum(alpha[w95] ** 2) / (np.sum(alpha[w50] ** 2) + 1e-12))})
    res = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT / "s6_ratios.csv", index=False)
    opt = res.loc[res.family == "optic", "ratio"]
    mac = res.loc[res.family == "macular", "ratio"]
    out = {"n_optic": int(len(opt)), "n_macular": int(len(mac)),
           "median_optic": float(opt.median()) if len(opt) else None,
           "median_macular": float(mac.median()) if len(mac) else None}
    if len(opt) and len(mac):
        u = mannwhitneyu(opt, mac, alternative="greater")
        out.update({"U": float(u.statistic), "p_one_sided": float(u.pvalue),
                    "direction_as_expected": bool(opt.median() > mac.median())})
    save_json({**out, "meta": run_metadata(None, {"hp": hp, "windows": [config.WIN_P50_MS,
                                                                        config.WIN_N95_MS]})},
              OUT / "s6_summary.json")
    print(out)


if __name__ == "__main__":
    main()
