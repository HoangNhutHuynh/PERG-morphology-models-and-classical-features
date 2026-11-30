# Copyright (c) 2026 Hoang Nhut Huynh
# Author: Hoang Nhut Huynh
# PERG-IOBA morphology models (BEAM-PERG and IOTA). Released under the MIT License.
"""Step 03 — ground-truth validation on simulations: SBC + coverage, G0 and G1 mismatch (plan §8, H2).

For each generator in {g0, g1_low, g1_medium, g1_high}:
  draw theta* ~ prior, simulate data, draw posterior samples, record SBC ranks,
  parameter recovery error, and credible-interval coverage.

Pass criteria (frozen): H2 — 90% CI coverage in [0.85, 0.95] under g0; >= 0.75 under g1_medium.

Outputs (results/sbc/<tag>/): sbc_ranks.csv, coverage.json
Verify: coverage.json has all four generators; ranks file has SBC_N_DATASETS rows per generator.
"""
import argparse

import numpy as np
import pandas as pd
import torch

import config
import metrics
import npe
import simulator
from utils import run_metadata, save_json, set_seeds

SEED = 303


def main(tag="full", figures=False):
    set_seeds(SEED)
    rng = np.random.default_rng(SEED)
    posterior = torch.load(config.RESULTS_DIR / "npe" / tag / "posterior.pt",
                           weights_only=False)
    flags = config.AblationFlags(**{k: True for k in [tag] if hasattr(config.AblationFlags(), k)})
    out = config.RESULTS_DIR / "sbc" / tag
    out.mkdir(parents=True, exist_ok=True)

    all_rows, cov_report = [], {}
    for gen in ("g0", "g1_low", "g1_medium", "g1_high"):
        trues, samp_stack = [], []
        for i in range(config.SBC_N_DATASETS):
            theta = simulator.sample_theta(rng, 1, flags)[0]
            sim = simulator.simulate(theta, rng, flags, generator=gen)
            x = torch.as_tensor(npe.pack_x(sim))[None, :]
            samples = posterior.sample((config.SBC_N_POSTERIOR,), x=x,
                                       show_progress_bars=False).numpy()
            ranks = metrics.sbc_ranks(theta, samples)
            all_rows.append({"generator": gen, "dataset": i,
                             **{f"rank_{n}": int(r) for n, r in
                                zip(config.PARAM_NAMES + [f"d_{p}" for p in config.PARAM_NAMES],
                                    ranks)}})
            trues.append(theta)
            samp_stack.append(samples)
        trues = np.stack(trues)
        samp_stack = np.stack(samp_stack)
        cov = metrics.coverage(trues, samp_stack)
        err = np.mean(np.abs(samp_stack.mean(axis=1) - trues), axis=0)
        ranks_arr = np.array([[r[f"rank_{n}"] for n in config.PARAM_NAMES]
                              for r in all_rows if r["generator"] == gen])
        cov_report[gen] = {
            **cov,
            "mean_abs_error_z": err[: config.PARAM_DIM].tolist(),
            "sbc_chi2_p_z": metrics.sbc_chi2_pvalue(ranks_arr, config.SBC_N_POSTERIOR),
        }
    pd.DataFrame(all_rows).to_csv(out / "sbc_ranks.csv", index=False)

    h2 = {
        "g0_cov90_in_[0.85,0.95]": 0.85 <= cov_report["g0"]["cov_90"] <= 0.95,
        "g1_medium_cov90_ge_0.75": cov_report["g1_medium"]["cov_90"] >= 0.75,
    }
    save_json({"tag": tag, "coverage": cov_report, "H2_pass": h2,
               "meta": run_metadata(SEED, {"tag": tag,
                                           "simulator_version": simulator.SIMULATOR_VERSION,
                                           "prior_source": simulator.PRIOR_SOURCE})},
              out / "coverage.json")
    print("H2:", h2)

    if figures:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        config.FIGS_DIR.mkdir(parents=True, exist_ok=True)
        ranks0 = pd.DataFrame([r for r in all_rows if r["generator"] == "g0"])
        fig, axes = plt.subplots(3, 3, figsize=(9, 7))
        for ax, n in zip(axes.ravel(), config.PARAM_NAMES):
            ax.hist(ranks0[f"rank_{n}"], bins=20)
            ax.set_title(n, fontsize=8)
        fig.savefig(config.FIGS_DIR / f"sbc_ranks_{tag}.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="full", help="NPE tag from 02_train_npe (results/npe/<tag>)")
    ap.add_argument("--figures", action="store_true")
    main(**vars(ap.parse_args()))
