# Copyright (c) 2026 Hoang Nhut Huynh
# Author: Hoang Nhut Huynh
# PERG-IOBA morphology models (BEAM-PERG and IOTA). Released under the MIT License.
"""Step 00 — data preparation (plan §2-§3). Read-only on the dataset.

Outputs (results/prep/):
  label_mapping.csv   raw diagnosis1 -> normalized label (frozen artifact)
  clusters.csv        id_record -> patient cluster
  pilot_ids.txt       20 frozen pilot record ids (seed 20261123)
  sigma_records.csv   per-record per-eye replicate sigma + phase QC counts
  prep_summary.json   dataset invariants + run metadata

Verify: 51 normalized classes, 304 patient clusters, 20 pilot ids, 336 rows in sigma_records.
"""
import argparse
from collections import Counter

import numpy as np
import pandas as pd

import config
import data
from utils import run_metadata, save_json, set_seeds

OUT = config.RESULTS_DIR / "prep"


def main(figures=False):
    set_seeds(config.SEED_PILOT)
    df = data.load_participants()
    df["patient"] = data.patient_clusters(df)

    mapping = (df[["diagnosis1", "label"]].drop_duplicates()
               .sort_values(["label", "diagnosis1"]))
    OUT.mkdir(parents=True, exist_ok=True)
    mapping.to_csv(OUT / "label_mapping.csv", index=False)
    df[["id_record", "patient"]].to_csv(OUT / "clusters.csv", index=False)

    pilot = data.pilot_record_ids(df)
    (OUT / "pilot_ids.txt").write_text("\n".join(pilot), encoding="utf-8")

    rows, qc_counter = [], Counter()
    for rid in df["id_record"]:
        phases, qc = data.load_record(rid)
        row = {"id_record": rid}
        for eye in ("RE", "LE"):
            row[f"sigma_{eye}"] = data.replicate_sigma(phases[eye])
            row[f"k_{eye}"] = phases[eye].shape[0]
            qc_counter["flatline"] += qc[eye]["flatline"]
            qc_counter["saturation"] += qc[eye]["saturation"]
        rows.append(row)
    sig = pd.DataFrame(rows)
    # Deviation D1: single-phase eyes get the pooled (median) replicate sigma of the same eye
    # across records with >=2 phases. Label-free, so no outcome leakage.
    pooled_sigma = {}
    for eye in ("RE", "LE"):
        has_rep = sig[f"k_{eye}"] >= 2
        pooled_sigma[eye] = float(sig.loc[has_rep, f"sigma_{eye}"].median())
        sig[f"sigma_src_{eye}"] = np.where(has_rep, "replicate", "pooled")
        sig[f"sigma_{eye}"] = sig[f"sigma_{eye}"].where(has_rep, pooled_sigma[eye])
    sig.to_csv(OUT / "sigma_records.csv", index=False)

    classes = df["label"].value_counts()
    summary = {
        "n_records": int(len(df)),
        "n_patients": int(df["patient"].nunique()),
        "n_classes_normalized": int(classes.size),
        "n_singleton_classes": int((classes == 1).sum()),
        "n_va_missing": int(df["va_missing"].sum()),
        "n_pilot": len(pilot),
        "phases_excluded": dict(qc_counter),
        "sigma_pooled_uV": pooled_sigma,
        "n_eyes_sigma_pooled": int((sig[["sigma_src_RE", "sigma_src_LE"]] == "pooled").sum().sum()),
        "class_counts_top": classes.head(10).to_dict(),
        "checks": {
            "expect_304_patients": int(df["patient"].nunique()) == 304,
            "expect_51_classes": int(classes.size) == 51,
            "expect_20_pilot": len(pilot) == 20,
            "sigma_all_finite_where_phases": bool(
                np.isfinite(sig.loc[sig["k_RE"] > 0, "sigma_RE"]).all()
                and np.isfinite(sig.loc[sig["k_LE"] > 0, "sigma_LE"]).all()),
        },
        "meta": run_metadata(config.SEED_PILOT),
    }
    save_json(summary, OUT / "prep_summary.json")
    print("prep_summary:", {k: v for k, v in summary.items() if k not in ("meta",)})

    if figures:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        config.FIGS_DIR.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.hist(sig["sigma_RE"].dropna(), bins=40)
        ax.set_xlabel("replicate sigma RE (uV)")
        fig.savefig(config.FIGS_DIR / "prep_sigma_hist.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--figures", action="store_true", help="also save PNG figures (off by default)")
    main(**vars(ap.parse_args()))
