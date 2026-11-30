# Copyright (c) 2026 Hoang Nhut Huynh
# Author: Hoang Nhut Huynh
# PERG-IOBA morphology models (BEAM-PERG and IOTA). Released under the MIT License.
"""Step 06 — G2 semi-synthetic phantom + power curve (plan §8, C5 specificity).

Takes the 89 Normal records with >=2 phases, injects known parameter effects at 5 fixed
levels (10/20/30/40/50% reduction) in two mechanisms ('optic' ~ a_S/N95, 'macular' ~ a_B/P50),
runs BEAM inference on injected vs original, and reports:
  - detection AUROC per (effect, level)  -> power curve
  - posterior specificity: did only the targeted parameter move?

Outputs (results/phantom/<tag>/): power_curve.csv, specificity.json
Verify: power_curve.csv has 2 effects x 5 levels rows; AUROC monotone trend expected (not enforced).
"""
import argparse

import numpy as np
import pandas as pd
import torch

import config
import data
import metrics
import npe
import simulator
from utils import run_metadata, save_json, set_seeds

SEED = 606
LEVELS = (0.1, 0.2, 0.3, 0.4, 0.5)   # frozen
EFFECTS = ("optic", "macular")
TARGET_PARAM = {"optic": "log_aS", "macular": "log_aB"}


def infer(posterior, phases, sigma_re, sigma_le):
    x = torch.as_tensor(npe.pack_real(phases, sigma_re, sigma_le))[None, :]
    return posterior.sample((config.N_POSTERIOR_SAMPLES,), x=x,
                            show_progress_bars=False).numpy()


def main(tag="full", figures=False):
    set_seeds(SEED)
    rng = np.random.default_rng(SEED)
    posterior = torch.load(config.RESULTS_DIR / "npe" / tag / "posterior.pt",
                           weights_only=False)
    df = data.load_participants()
    sig = pd.read_csv(config.RESULTS_DIR / "prep" / "sigma_records.csv",
                      dtype={"id_record": str}).set_index("id_record")

    normals = []
    for rid in df.loc[df["is_normal"], "id_record"]:
        phases, _ = data.load_record(rid)
        if phases["RE"].shape[0] >= 2 and phases["LE"].shape[0] >= 2:
            normals.append((rid, phases))
    print(f"usable Normal records with >=2 phases both eyes: {len(normals)}")

    pidx = {n: i for i, n in enumerate(config.PARAM_NAMES)}
    rows, spec = [], {}
    base_post = {}
    for rid, phases in normals:
        s = sig.loc[rid]
        base_post[rid] = infer(posterior, phases, float(s["sigma_RE"]), float(s["sigma_LE"]))

    for effect in EFFECTS:
        for level in LEVELS:
            scores_orig, scores_inj, shifts = [], [], []
            for rid, phases in normals:
                s = sig.loc[rid]
                inj = {eye: simulator.phantom_inject(phases[eye], effect, level, rng)
                       for eye in ("RE", "LE")}
                post_inj = infer(posterior, inj, float(s["sigma_RE"]), float(s["sigma_LE"]))
                tcol = pidx[TARGET_PARAM[effect]]
                # detection score: drop of the targeted gain parameter (posterior mean)
                scores_orig.append(base_post[rid][:, tcol].mean())
                scores_inj.append(post_inj[:, tcol].mean())
                shifts.append(np.abs(post_inj[:, : config.PARAM_DIM].mean(0)
                                     - base_post[rid][:, : config.PARAM_DIM].mean(0)))
            y = np.r_[np.zeros(len(scores_orig)), np.ones(len(scores_inj))]
            p = -np.r_[scores_orig, scores_inj]          # lower gain -> more "diseased"
            au = metrics.auroc(y, p)
            rows.append({"effect": effect, "level": level, "n": len(normals),
                         "detection_auroc": au})
            shifts = np.stack(shifts).mean(0)
            spec[f"{effect}_{level}"] = {
                "mean_abs_shift_per_param": {n: float(shifts[pidx[n]]) for n in config.PARAM_NAMES},
                "targeted_param": TARGET_PARAM[effect],
                "targeted_is_max_shift": bool(np.argmax(shifts) == pidx[TARGET_PARAM[effect]]),
            }
    out = config.RESULTS_DIR / "phantom" / tag
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "power_curve.csv", index=False)
    save_json({"tag": tag, "specificity": spec, "levels": LEVELS, "effects": EFFECTS,
               "meta": run_metadata(SEED, {"tag": tag})}, out / "specificity.json")
    print(pd.DataFrame(rows))

    if figures:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        config.FIGS_DIR.mkdir(parents=True, exist_ok=True)
        pc = pd.DataFrame(rows)
        fig, ax = plt.subplots(figsize=(5, 3.2))
        for eff, g in pc.groupby("effect"):
            ax.plot(g["level"], g["detection_auroc"], marker="o", label=eff)
        ax.set_xlabel("injected effect level")
        ax.set_ylabel("detection AUROC")
        ax.legend()
        fig.savefig(config.FIGS_DIR / f"phantom_power_{tag}.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="full")
    ap.add_argument("--figures", action="store_true")
    main(**vars(ap.parse_args()))
