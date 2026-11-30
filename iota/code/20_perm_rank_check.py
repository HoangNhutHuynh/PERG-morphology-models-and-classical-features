# Copyright (c) 2026 Hoang Nhut Huynh
# Author: Hoang Nhut Huynh
# PERG-IOBA morphology models (BEAM-PERG and IOTA). Released under the MIT License.
"""Check of the sign-flip permutation p-values (H1) against scale differences between methods.

AUROC is invariant to monotone transforms, so each method's seed-averaged probabilities are
replaced by their within-method ranks (scaled to [0,1]) before the within-patient swap. This keeps
the observed difference unchanged and makes swapped predictions commensurate. Compares raw-scale
and rank-scale p-values, then Holm across C1-C6.
Usage: python 20_perm_rank_check.py
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import rankdata
import metrics

R = Path(__file__).resolve().parent.parent / "results"
oof = pd.read_csv(R / "cv" / "oof_primary.csv", dtype={"id_record": str})
pool = oof.groupby(["method", "id_record", "patient", "y"], as_index=False)["p"].mean()
ids = pool[pool.method == "iota"].sort_values("id_record")["id_record"].to_numpy()
get = lambda m: pool[pool.method == m].set_index("id_record").loc[ids]
ref = get("iota"); y = ref["y"].to_numpy(); g = ref["patient"].to_numpy()
rk = lambda p: (rankdata(p) - 1) / (len(p) - 1)
N_PERM = 10000
rng = np.random.default_rng(0)
uniq, inv = np.unique(g, return_inverse=True)
SWAP = (rng.random((N_PERM, len(uniq))) < 0.5)[:, inv]          # same swaps for all comparisons
pos = y == 1
def auc_rows(M):                                                  # AUROC of each row (Mann-Whitney)
    R = rankdata(M, axis=1)
    n1, n0 = pos.sum(), (~pos).sum()
    return (R[:, pos].sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)
def perm_p(pa, pb):
    obs = auc_rows(pa[None]) [0] - auc_rows(pb[None])[0]
    A = np.where(SWAP, pb, pa); B = np.where(SWAP, pa, pb)
    d = auc_rows(A) - auc_rows(B)
    return float(obs), float(np.mean(np.abs(d) >= abs(obs) - 1e-12))
out = {}
for c in ["c1", "c2", "c3", "c4", "c5", "c6"]:
    pa, pb = ref["p"].to_numpy(), get(c)["p"].to_numpy()
    d, p_raw = perm_p(pa, pb)
    _, p_rank = perm_p(rk(pa), rk(pb))
    out[c] = {"diff": d, "p_raw": p_raw, "p_rank": p_rank, "sd_iota": float(pa.std()), "sd_comp": float(pb.std())}
for key in ("p_raw", "p_rank"):
    rej = metrics.holm({c: v[key] for c, v in out.items()})
    for c in out: out[c]["holm_reject_" + key] = bool(rej[c])
(R / "perm_check").mkdir(exist_ok=True)
json.dump(out, open(R / "perm_check" / "perm_rank_check.json", "w"), indent=1)
for c, v in out.items():
    print(c, {k: (round(x, 4) if isinstance(x, float) else x) for k, x in v.items()})
