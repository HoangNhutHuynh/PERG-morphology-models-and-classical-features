# Copyright (c) 2026 Hoang Nhut Huynh
# Author: Hoang Nhut Huynh
# PERG-IOBA morphology models (BEAM-PERG and IOTA). Released under the MIT License.
"""Step 00 — cohort preparation (plan §0, §2, §3). Read-only on the dataset.

Outputs (results/prep/):
  records.csv         one row per record: patient, pilot flag, K/sigma per eye, labels, eligibility
  family_mapping.csv  normalized diagnosis -> S6 family (auditable, pre-specified keyword rule)
  pilot_ids.txt       20 pilot ids (identical to BEAM's — asserted)
  prep_summary.json   counts + checks + run metadata
Verify: checks all true; n_eligible_primary ~300; n_positive ~70-77.
"""
import numpy as np
import pandas as pd

import config
import data
from utils import run_metadata, save_json

OUT = config.RESULTS_DIR / "prep"


def main():
    df = data.load_participants()
    df["patient"] = data.patient_clusters(df)
    pilot = data.pilot_record_ids(df)
    beam_same = None
    if config.BEAM_PILOT_IDS.exists():
        beam = config.BEAM_PILOT_IDS.read_text(encoding="utf-8").split()
        beam_same = sorted(beam) == sorted(pilot)
        if not beam_same:
            raise SystemExit("pilot ids differ from BEAM's pilot_ids.txt — plan §3.4 requires identity")
    pilot_patients = set(df.loc[df["id_record"].isin(pilot), "patient"])
    df["in_pilot_patient"] = df["patient"].isin(pilot_patients)

    rows = []
    for rid in df["id_record"]:
        phases, qc = data.load_record(rid)
        row = {"id_record": rid}
        for eye in ("RE", "LE"):
            row[f"K_{eye}"] = int(phases[eye].shape[0])
            row[f"sigma_{eye}"] = data.replicate_sigma(phases[eye])
            row[f"excl_{eye}"] = qc[eye]["flatline"] + qc[eye]["saturation"]
        rows.append(row)
    rec = df.merge(pd.DataFrame(rows), on="id_record")

    pooled = {}
    n_sigma_zero = {}
    for eye in ("RE", "LE"):                       # BEAM D1: pooled, label-free
        # sigma == 0 means identical replicate phases -> noise not identifiable, treat like K=1
        n_sigma_zero[eye] = int(((rec[f"K_{eye}"] >= 2) & ~(rec[f"sigma_{eye}"] > 0)).sum())
        has = (rec[f"K_{eye}"] >= 2) & (rec[f"sigma_{eye}"] > 0)
        pooled[eye] = float(rec.loc[has, f"sigma_{eye}"].median())
        rec[f"sigma_src_{eye}"] = np.where(has, "replicate", "pooled")
        rec[f"sigma_{eye}"] = rec[f"sigma_{eye}"].where(has, pooled[eye])

    both_eyes = (rec["K_RE"] > 0) & (rec["K_LE"] > 0)
    rec["y_asym"] = np.where(rec["va_missing"], np.nan,
                             (rec["dva"].abs().round(6) >= config.VA_ASYM_THRESHOLD).astype(float))
    # round(6): VA is stored to 0.01 logMAR; 1.00 - 0.80 = 0.19999999999999996 must count as 0.2 (R2-03)
    rec["worse_eye"] = np.where(rec["dva"] > 0, "RE", np.where(rec["dva"] < 0, "LE", ""))
    rec["family"] = rec["label"].map(data.diagnosis_family)
    rec["eligible_primary"] = ~rec["in_pilot_patient"] & ~rec["va_missing"] & both_eyes
    rec["eligible_ovh"] = ~rec["in_pilot_patient"] & both_eyes

    keep = ["id_record", "patient", "in_pilot_patient", "label", "is_normal", "family",
            "va_re_logMar_f", "va_le_logMar_f", "va_missing", "dva", "y_asym", "worse_eye",
            "unilateral", "K_RE", "K_LE", "sigma_RE", "sigma_LE", "sigma_src_RE", "sigma_src_LE",
            "excl_RE", "excl_LE", "eligible_primary", "eligible_ovh"]
    OUT.mkdir(parents=True, exist_ok=True)
    rec[keep].to_csv(OUT / "records.csv", index=False)
    (rec.groupby(["label", "family"]).size().rename("n").reset_index()
        .to_csv(OUT / "family_mapping.csv", index=False))
    (OUT / "pilot_ids.txt").write_text("\n".join(pilot), encoding="utf-8")

    ep = rec[rec["eligible_primary"]]
    summary = {
        "n_records": int(len(rec)),
        "n_patients": int(rec["patient"].nunique()),
        "n_pilot_records": len(pilot),
        "n_records_in_pilot_patients": int(rec["in_pilot_patient"].sum()),
        "n_eligible_primary": int(len(ep)),
        "n_positive": int((ep["y_asym"] == 1).sum()),
        "n_negative": int((ep["y_asym"] == 0).sum()),
        "n_eligible_ovh": int(rec["eligible_ovh"].sum()),
        "n_unilateral_eligible": int((ep["unilateral"] != "").sum()),
        "positives_by_family": ep.loc[ep["y_asym"] == 1, "family"].value_counts().to_dict(),
        "excluded_phases_total": int(rec[["excl_RE", "excl_LE"]].sum().sum()),
        "sigma_pooled_uV": pooled,
        "n_eyes_identical_replicates_sigma0": n_sigma_zero,
        "checks": {
            "pilot_equals_beam": beam_same,
            "expect_304_patients": int(rec["patient"].nunique()) == 304,
            "expect_20_pilot": len(pilot) == 20,
            "no_pilot_in_eligible": not bool(ep["in_pilot_patient"].any()),
        },
        "meta": run_metadata(config.SEED_PILOT, {"va_threshold": config.VA_ASYM_THRESHOLD}),
    }
    save_json(summary, OUT / "prep_summary.json")
    print({k: v for k, v in summary.items() if k != "meta"})


if __name__ == "__main__":
    main()
