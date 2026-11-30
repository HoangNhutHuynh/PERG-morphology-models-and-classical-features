# Copyright (c) 2026 Hoang Nhut Huynh
# Author: Hoang Nhut Huynh
# PERG-IOBA morphology models (BEAM-PERG and IOTA). Released under the MIT License.
"""Step 04 — amortized inference on all 336 real records (plan §5: real data = inference + eval only).

Outputs (results/posteriors/<tag>/):
  posteriors.npz   per-record posterior samples (n_records, S, theta_dim) + record ids
  features.csv     classifier-ready posterior features per record (plan: C4/C6; A6 variant too)
  infer_meta.json

Verify: posteriors.npz contains every id in participants_info; features.csv has no NaN rows
except records with zero valid phases in one eye (reported in meta).
"""
import argparse

import numpy as np
import pandas as pd
import torch

import config
import data
import npe
from utils import run_metadata, save_json, set_seeds

SEED = 404


def posterior_features(samples):
    """samples (S, D) -> feature dict: mean, sd, q10/q90 per dim + asymmetry norms."""
    f = {}
    mean, sd = samples.mean(0), samples.std(0)
    q10, q90 = np.percentile(samples, 10, axis=0), np.percentile(samples, 90, axis=0)
    names = config.PARAM_NAMES + [f"d_{p}" for p in config.PARAM_NAMES]
    for i, n in enumerate(names):
        f[f"{n}_mean"] = mean[i]
        f[f"{n}_sd"] = sd[i]
        f[f"{n}_q10"] = q10[i]
        f[f"{n}_q90"] = q90[i]
    delta = samples[:, config.PARAM_DIM:]
    f["asym_l2_mean"] = float(np.linalg.norm(delta, axis=1).mean())
    return f


def main(tag="full", figures=False):
    set_seeds(SEED)
    posterior = torch.load(config.RESULTS_DIR / "npe" / tag / "posterior.pt",
                           weights_only=False)
    df = data.load_participants()
    sig = pd.read_csv(config.RESULTS_DIR / "prep" / "sigma_records.csv",
                      dtype={"id_record": str}).set_index("id_record")
    out = config.RESULTS_DIR / "posteriors" / tag
    out.mkdir(parents=True, exist_ok=True)

    ids, samp_all, feat_rows, skipped = [], [], [], []
    for rid in df["id_record"]:
        phases, _ = data.load_record(rid)
        if phases["RE"].shape[0] == 0 and phases["LE"].shape[0] == 0:
            skipped.append(rid)
            continue
        s_re = float(sig.loc[rid, "sigma_RE"]) if np.isfinite(sig.loc[rid, "sigma_RE"]) else 1.5
        s_le = float(sig.loc[rid, "sigma_LE"]) if np.isfinite(sig.loc[rid, "sigma_LE"]) else 1.5
        x = torch.as_tensor(npe.pack_real(phases, s_re, s_le))[None, :]
        samples = posterior.sample((config.N_POSTERIOR_SAMPLES,), x=x,
                                   show_progress_bars=False).numpy()
        ids.append(rid)
        samp_all.append(samples.astype(np.float32))
        feat_rows.append({"id_record": rid, **posterior_features(samples)})

    np.savez_compressed(out / "posteriors.npz",
                        ids=np.array(ids), samples=np.stack(samp_all))
    pd.DataFrame(feat_rows).to_csv(out / "features.csv", index=False)
    save_json({"tag": tag, "n_inferred": len(ids), "skipped_records": skipped,
               "n_posterior_samples": config.N_POSTERIOR_SAMPLES,
               "meta": run_metadata(SEED, {"tag": tag})}, out / "infer_meta.json")
    print(f"inferred {len(ids)} records; skipped {skipped}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="full")
    ap.add_argument("--figures", action="store_true")
    main(**vars(ap.parse_args()))
