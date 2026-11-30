# Copyright (c) 2026 Hoang Nhut Huynh
# Author: Hoang Nhut Huynh
# PERG-IOBA morphology models (BEAM-PERG and IOTA). Released under the MIT License.
"""Step 11 — calibration display data for Fig. S4 (reads saved OOF only; no refitting).

Uses the SAME probability definition as H1/S7/S8: out-of-fold p averaged over the 10 CV seeds
per record (04_cv_eval.pooled). Reports, per method:
  ece_seed_avg, brier_seed_avg   on seed-averaged p (ECE: pre-specified 15 equal-width bins)
  ci95 of both                   patient-level bootstrap (304 clusters as in 04)
  ece_per_seed_mean / _sd        the pre-specified S4 value copied from cv_metrics.csv
and a reliability table with 10 equal-count bins of seed-averaged p (bins fixed on the full
cohort): mean p, observed fraction, n, patient-bootstrap 95% CI of the observed fraction.

Outputs (results/calibration/): reliability_bins.csv, calibration_summary.json
Run: python 11_calibration.py      (needs 04 outputs; ~1 min)
"""
import numpy as np
import pandas as pd

import config
import metrics
from utils import run_metadata, save_json

CV = config.RESULTS_DIR / "cv"
OUT = config.RESULTS_DIR / "calibration"
METHODS = ["iota", "c1", "c2", "c3", "c4", "c5", "c6", "snr"]
N_REL_BINS = 10
SEED = 20261124


def main():
    oof = pd.read_csv(CV / "oof_primary.csv", dtype={"id_record": str})
    pool = oof.groupby(["method", "id_record", "patient", "y"], as_index=False)["p"].mean()
    per_seed = pd.read_csv(CV / "cv_metrics.csv").set_index("method")
    rng = np.random.default_rng(SEED)

    base = pool[pool.method == METHODS[0]].sort_values("id_record")
    pats = base["patient"].to_numpy()
    uniq = np.unique(pats)
    groups = [np.flatnonzero(pats == u) for u in uniq]
    boot_idx = [np.concatenate([groups[j] for j in rng.integers(0, len(uniq), len(uniq))])
                for _ in range(config.N_BOOTSTRAP)]

    summary, rel_rows = {}, []
    for m in METHODS:
        d = pool[pool.method == m].sort_values("id_record")
        assert (d["id_record"].to_numpy() == base["id_record"].to_numpy()).all()
        y, p = d["y"].to_numpy(), d["p"].to_numpy()
        e_b = np.array([metrics.ece(y[i], p[i]) for i in boot_idx])
        b_b = np.array([np.mean((p[i] - y[i]) ** 2) for i in boot_idx])
        summary[m] = {
            "ece_seed_avg": metrics.ece(y, p), "ece_seed_avg_ci95": np.percentile(e_b, [2.5, 97.5]).tolist(),
            "brier_seed_avg": metrics.brier(y, p), "brier_seed_avg_ci95": np.percentile(b_b, [2.5, 97.5]).tolist(),
            "ece_per_seed_mean": float(per_seed.loc[m, "ece_mean"]),
            "ece_per_seed_sd": float(per_seed.loc[m, "ece_sd"]),
            "p_range": [float(p.min()), float(p.max())],
        }
        edges = np.quantile(p, np.linspace(0, 1, N_REL_BINS + 1))
        b = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, N_REL_BINS - 1)
        for k in range(N_REL_BINS):
            mk = b == k
            if not mk.any():
                continue
            obs_b = []
            for i in boot_idx:
                sel = i[mk[i]]
                if len(sel):
                    obs_b.append(y[sel].mean())
            lo, hi = np.percentile(obs_b, [2.5, 97.5])
            rel_rows.append({"method": m, "bin": k, "n": int(mk.sum()), "mean_p": float(p[mk].mean()),
                             "obs_frac": float(y[mk].mean()), "obs_ci_lo": float(lo), "obs_ci_hi": float(hi)})

    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rel_rows).to_csv(OUT / "reliability_bins.csv", index=False)
    summary["meta"] = run_metadata(SEED, {"methods": METHODS, "ece_bins": config.ECE_BINS,
                                          "reliability_bins": N_REL_BINS, "n_boot": config.N_BOOTSTRAP,
                                          "probability": "OOF p averaged over CV seeds (as H1)"})
    save_json(summary, OUT / "calibration_summary.json")
    for m in METHODS:
        s = summary[m]
        print(f"{m:5s} ECE(seed-avg) {s['ece_seed_avg']:.3f} [{s['ece_seed_avg_ci95'][0]:.3f}, "
              f"{s['ece_seed_avg_ci95'][1]:.3f}]  ECE(per-seed mean) {s['ece_per_seed_mean']:.3f}  "
              f"Brier {s['brier_seed_avg']:.3f}")


if __name__ == "__main__":
    main()
