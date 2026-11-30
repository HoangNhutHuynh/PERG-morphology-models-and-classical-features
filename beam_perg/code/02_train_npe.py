# Copyright (c) 2026 Hoang Nhut Huynh
# Author: Hoang Nhut Huynh
# PERG-IOBA morphology models (BEAM-PERG and IOTA). Released under the MIT License.
"""Step 02 — simulate training set and train the equivariant NPE (plan §5.1, C2/C3/C7).

NPE is trained on simulations ONLY (real data never enters the gradient — plan §5.1).
Run once per ablation flag set, e.g.:
    python 02_train_npe.py                          # full BEAM-PERG
    python 02_train_npe.py --ablation a2_no_equivariance
    python 02_train_npe.py --n-sims 10000           # learning-curve point (C7)

Outputs (results/npe/<tag>/): posterior.pt, train_meta.json
Verify: train_meta.json reports best_validation_log_prob and n_sims; file posterior.pt exists.
"""
import argparse
import dataclasses

import numpy as np
import torch

import config
import npe
import simulator
from utils import run_metadata, save_json, set_seeds

SEED = 202


def make_flags(ablation: str) -> config.AblationFlags:
    flags = config.AblationFlags()
    if ablation:
        if not hasattr(flags, ablation):
            raise SystemExit(f"unknown ablation: {ablation}")
        setattr(flags, ablation, True)
    return flags


def main(ablation="", n_sims=config.N_TRAIN_SIMS, figures=False):
    set_seeds(SEED)
    rng = np.random.default_rng(SEED)
    flags = make_flags(ablation)
    tag = flags.tag() if n_sims == config.N_TRAIN_SIMS else f"{flags.tag()}_n{n_sims}"
    out = config.RESULTS_DIR / "npe" / tag
    out.mkdir(parents=True, exist_ok=True)

    theta = simulator.sample_theta(rng, n_sims, flags)
    X = np.empty((n_sims, 2 * config.MAX_PHASES * config.N_SAMPLES
                  + 2 * config.MAX_PHASES + 2), np.float32)
    for i in range(n_sims):
        X[i] = npe.pack_x(simulator.simulate(theta[i], rng, flags))
    posterior, inference = npe.train_npe(theta, X, flags=flags,
                                         device="cuda" if torch.cuda.is_available() else "cpu")
    torch.save(posterior, out / "posterior.pt")

    best_val = None
    try:
        best_val = float(inference.summary["best_validation_log_prob"][-1])
    except Exception:
        pass
    save_json({
        "tag": tag,
        "n_sims": int(n_sims),
        "theta_dim": int(theta.shape[1]),
        "best_validation_log_prob": best_val,
        "flags": dataclasses.asdict(flags),
        "meta": run_metadata(SEED, {"n_sims": n_sims, "ablation": ablation,
                                    "simulator_version": simulator.SIMULATOR_VERSION,
                                    "prior_source": simulator.PRIOR_SOURCE,
                                    "prior_mean": simulator.PRIOR_MEAN,
                                    "prior_std": simulator.PRIOR_STD}),
    }, out / "train_meta.json")
    print(f"saved NPE -> {out} (best val log prob: {best_val})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ablation", default="", help="one AblationFlags field name, or empty for full model")
    ap.add_argument("--n-sims", type=int, default=config.N_TRAIN_SIMS)
    ap.add_argument("--figures", action="store_true")
    main(**vars(ap.parse_args()))
