# Copyright (c) 2026 Hoang Nhut Huynh
# Author: Hoang Nhut Huynh
# PERG-IOBA morphology models (BEAM-PERG and IOTA). Released under the MIT License.
"""Step 03 — ground truth on semi-synthetic phantoms from real Normal records (plan §8: G1, G3).

Source: Normal, non-pilot records with >=2 phases in both eyes. Injection keeps the real noise:
  L' = T*(mean L) + (L_k - mean L)     (same construction as BEAM's G2 phantom)
G1 (recovery, H2): T* = full-step operator with coords v* = level * s * z, z ~ unit random
   direction (seeded), s = median ||v_hat|| of the source records (the "standard scale").
   Metrics per level: corr(v_hat(L') - v_hat(L), v*), median relative error, detection AUROC
   of ||v|| (original vs injected) -> power curve.
G3 (mismatch outside the operator class, one eye): (a) sharp local notch, (b) additive
   oscillation, (c) doubled replicate noise. Metric: AUROC of r_hat (original vs perturbed),
   median ||v shift||.
Pass rules (frozen): H2 corr >= 0.8 at level 3/5; C6 AUROC(r_hat) >= 0.8 for (a) and (b).

Outputs (results/phantom/): g1_recovery.csv, g3_mismatch.csv, phantom_summary.json
"""
import argparse

import numpy as np
import pandas as pd

import config
import data
import iota_op
import metrics
from cvlib import load_hparams
from utils import run_metadata, save_json, set_seeds

OUT = config.RESULTS_DIR / "phantom"
SEED = 333


def main(figures=False):
    set_seeds(SEED)
    rng = np.random.default_rng(SEED)
    hp = load_hparams()
    M = hp["M"]
    B = iota_op.spline_basis(M)
    rec = pd.read_csv(config.RESULTS_DIR / "prep" / "records.csv", dtype={"id_record": str})
    src = rec[rec["is_normal"] & ~rec["in_pilot_patient"] & (rec["K_RE"] >= 2) & (rec["K_LE"] >= 2)]
    phases = {rid: data.load_record(rid)[0] for rid in src["id_record"]}
    base = {rid: iota_op.estimate(ph["RE"], ph["LE"], hp) for rid, ph in phases.items()}
    s = float(np.median([np.linalg.norm(e["v"]) for e in base.values()]))
    print(f"phantom source records: {len(phases)}; standard scale s = {s:.3f}")

    # ---------------- G1
    g1_rows, g1_sum = [], {}
    for li, level in enumerate(config.G1_LEVELS):
        d_hat, d_true, n0, n1, rel = [], [], [], [], []
        for rid, ph in phases.items():
            z = rng.normal(size=2 * M)
            vstar = level * s * z / np.linalg.norm(z)
            L = ph["LE"]
            mL = L.mean(0)
            Lp = iota_op.transform(mL, vstar[:M], vstar[M:], B, 1.0)[0] + (L - mL)
            e1 = iota_op.estimate(ph["RE"], Lp, hp)
            dv = e1["v"] - base[rid]["v"]
            d_hat.append(dv)
            d_true.append(vstar)
            n0.append(np.linalg.norm(base[rid]["v"]))
            n1.append(np.linalg.norm(e1["v"]))
            rel.append(np.linalg.norm(dv - vstar) / np.linalg.norm(vstar))
            g1_rows.append({"level": level, "id_record": rid, "rel_err": rel[-1],
                            "norm_v0": n0[-1], "norm_v1": n1[-1]})
        corr = float(np.corrcoef(np.concatenate(d_hat), np.concatenate(d_true))[0, 1])
        y = np.r_[np.zeros(len(n0)), np.ones(len(n1))]
        g1_sum[str(level)] = {"corr": corr, "median_rel_err": float(np.median(rel)),
                              "detection_auroc": metrics.auroc(y, np.r_[n0, n1])}
        print(f"G1 level {level}: {g1_sum[str(level)]}")
    h2_level = str(config.G1_LEVELS[config.G1_H2_LEVEL_INDEX])
    h2_pass = g1_sum[h2_level]["corr"] >= config.G1_H2_MIN_CORR

    # ---------------- G3
    t = data.T_MS
    g3_rows, g3_sum = [], {}
    for kind in ("notch", "oscillation", "noise"):
        r_orig, r_pert, shift = [], [], []
        for rid, ph in phases.items():
            L = ph["LE"]
            mL = L.mean(0)
            if kind == "notch":
                c = rng.uniform(*config.G3_NOTCH_CENTER_RANGE_MS)
                w = np.clip(1 - np.abs(t - c) / (config.G3_NOTCH_WIDTH_MS / 2), 0, 1)
                Lp = mL * (1 - w) + (L - mL)
            elif kind == "oscillation":
                Lp = L + config.G3_OSC_AMP_UV * np.sin(2 * np.pi * config.G3_OSC_FREQ_PER_MS * t)
            else:
                Lp = mL + config.G3_NOISE_FACTOR * (L - mL)
            Lp = Lp - Lp[:, :1]                       # keep recording zero reference
            e1 = iota_op.estimate(ph["RE"], Lp, hp)
            r_orig.append(base[rid]["r_hat"])
            r_pert.append(e1["r_hat"])
            shift.append(np.linalg.norm(e1["v"] - base[rid]["v"]))
            g3_rows.append({"kind": kind, "id_record": rid, "r_orig": r_orig[-1],
                            "r_pert": r_pert[-1], "v_shift": shift[-1]})
        y = np.r_[np.zeros(len(r_orig)), np.ones(len(r_pert))]
        g3_sum[kind] = {"r_hat_auroc": metrics.auroc(y, np.r_[r_orig, r_pert]),
                        "median_v_shift": float(np.median(shift))}
        print(f"G3 {kind}: {g3_sum[kind]}")
    c6_pass = all(g3_sum[k]["r_hat_auroc"] >= config.G3_MIN_AUROC for k in ("notch", "oscillation"))

    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(g1_rows).to_csv(OUT / "g1_recovery.csv", index=False)
    pd.DataFrame(g3_rows).to_csv(OUT / "g3_mismatch.csv", index=False)
    save_json({"n_source": len(phases), "standard_scale_s": s, "G1": g1_sum, "G3": g3_sum,
               "H2_pass": h2_pass, "C6_pass": c6_pass,
               "meta": run_metadata(SEED, {"hp": hp, "levels": config.G1_LEVELS})},
              OUT / "phantom_summary.json")
    print(f"\nH2 (corr>=0.8 at level {h2_level}): {h2_pass}   C6 (r_hat AUROC>=0.8): {c6_pass}")

    if figures:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        config.FIGS_DIR.mkdir(parents=True, exist_ok=True)
        lv = list(config.G1_LEVELS)
        fig, ax = plt.subplots(figsize=(4.5, 3))
        ax.plot(lv, [g1_sum[str(l)]["detection_auroc"] for l in lv], marker="o", label="detection AUROC")
        ax.plot(lv, [g1_sum[str(l)]["corr"] for l in lv], marker="s", label="recovery corr")
        ax.set_xlabel("injected level (x s)")
        ax.legend(fontsize=7)
        fig.savefig(config.FIGS_DIR / "phantom_g1.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--figures", action="store_true", help="also save PNG figures (off by default)")
    main(**vars(ap.parse_args()))
