# Copyright (c) 2026 Hoang Nhut Huynh
# Author: Hoang Nhut Huynh
# PERG-IOBA morphology models (BEAM-PERG and IOTA). Released under the MIT License.
"""Aggregate 13_snr_dose_response.py over noise realizations.

Reads results/dose_response/oof_dose_<subset>[_nsK].csv, averages each record's
probability over CV seeds within a realization, computes AUROC per realization,
then averages AUROC over realizations. Patient bootstrap (same resample for all
realizations/levels/methods) gives CIs for AUROC and for the drop difference
(IOTA drop - comparator drop) relative to level 0.

Usage: python 19_dose_aggregate.py --subset all
"""
import argparse, glob, json, re
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

OUT = Path(__file__).resolve().parent.parent / "results" / "dose_response"
N_BOOT, SEED = 1000, 20261126

ap = argparse.ArgumentParser(); ap.add_argument("--subset", default="all"); a = ap.parse_args()
files = [f for f in glob.glob(str(OUT / f"oof_dose_{a.subset}*.csv"))
         if re.fullmatch(rf"oof_dose_{a.subset}(_ns\d+)?\.csv", Path(f).name)]
P = {}  # (real, level, method) -> Series indexed by record
for f in sorted(files):
    m = re.search(r"_ns(\d+)", Path(f).name); real = int(m.group(1)) if m else 0
    df = pd.read_csv(f, dtype={"id_record": str})
    pool = df.groupby(["level", "method", "id_record", "patient", "y"], as_index=False)["p"].mean()
    for (l, meth), d in pool.groupby(["level", "method"]):
        P[(real, l, meth)] = d.set_index("id_record")
reals = sorted({k[0] for k in P}); levels = sorted({k[1] for k in P}); methods = sorted({k[2] for k in P})
ref = P[(reals[0], levels[0], methods[0])]
ids, y, g = ref.index.to_numpy(), ref["y"].to_numpy(), ref["patient"].to_numpy()
# level 0 has no noise: reuse realization 0's level 0 for every realization lacking it
arr = {}
for r in reals:
    for l in levels:
        for m in methods:
            src = P.get((r, l, m), P[(reals[0], l, m)] if l == 0 else None)
            arr[(r, l, m)] = src.loc[ids, "p"].to_numpy()
def auc_all(idx):
    return {(l, m): np.mean([roc_auc_score(y[idx], arr[(r, l, m)][idx]) for r in reals]) for l in levels for m in methods}
point = auc_all(np.arange(len(y)))
per_real = {(l, m): [roc_auc_score(y, arr[(r, l, m)]) for r in reals] for l in levels for m in methods}
rng = np.random.default_rng(SEED); uniq = np.unique(g); groups = [np.flatnonzero(g == u) for u in uniq]
boot = []
for _ in range(N_BOOT):
    idx = np.concatenate([groups[j] for j in rng.integers(0, len(uniq), len(uniq))])
    if y[idx].min() != y[idx].max():
        boot.append(auc_all(idx))
B = {k: np.array([b[k] for b in boot]) for k in point}
l0 = levels[0]
res = {"subset": a.subset, "n_realizations": len(reals), "realizations": reals, "levels": levels,
       "auroc_mean": {str(l): {m: point[(l, m)] for m in methods} for l in levels},
       "auroc_sd_over_realizations": {str(l): {m: float(np.std(per_real[(l, m)], ddof=1)) if len(reals) > 1 else None for m in methods} for l in levels},
       "auroc_ci95": {str(l): {m: np.percentile(B[(l, m)], [2.5, 97.5]).tolist() for m in methods} for l in levels},
       "drop_diff_iota_minus_comp": {}}
for l in levels[1:]:
    res["drop_diff_iota_minus_comp"][str(l)] = {}
    for c in [m for m in methods if m != "iota"]:
        d = (B[(l0, "iota")] - B[(l, "iota")]) - (B[(l0, c)] - B[(l, c)])
        res["drop_diff_iota_minus_comp"][str(l)][c] = {
            "point": (point[(l0, "iota")] - point[(l, "iota")]) - (point[(l0, c)] - point[(l, c)]),
            "ci95": np.percentile(d, [2.5, 97.5]).tolist()}
json.dump(res, open(OUT / f"dose_aggregate_{a.subset}.json", "w"), indent=1)
print("realizations", reals)
for l in levels:
    print(l, {m: f"{point[(l, m)]:.3f}" + (f"±{np.std(per_real[(l, m)], ddof=1):.3f}" if len(reals) > 1 else "") for m in methods})
