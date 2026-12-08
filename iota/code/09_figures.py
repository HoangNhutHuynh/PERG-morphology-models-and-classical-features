# Copyright (c) 2026 Hoang Nhut Huynh
# Author: Hoang Nhut Huynh
# PERG-IOBA morphology models (BEAM-PERG and IOTA). Released under the MIT License.
"""Step 09 — figures for the negative-results paper. READS SAVED RESULTS ONLY (no recomputation).

Figures (PDF + PNG, results/figs/paper/):
  F1_snr_census        distribution of worse-eye / per-eye SNR of the mean waveform (07)
  F2_beam_ppc          BEAM pilot PPC: R_obs vs null q95 per record, Normal vs abnormal (BEAM 01)
  F3_primary_auroc     seed-averaged AUROC per method + IOTA-minus-comparator diffs with CI (04)
  F4_snr_strata        S8: AUROC by worse-eye SNR stratum (04)
  F5_g2_normalized     G2 normalized sensitivity NS heatmap, methods x common nuisances (08)
  F6_phantom           G1 phantom: recovery corr and detection AUROC vs injected level (03)
Run: python 09_figures.py
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config

R = config.RESULTS_DIR
BEAM = config.PROJECT_DIR.parent / "Đề xuất 1 — BEAM-PERG" / "results" / "pilot"
OUT = config.FIGS_DIR / "paper"
WONG = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7"]
NAMES = {"iota": "IOTA", "c1": "C1 diff", "c2": "C2 ratio", "c3": "C3 Siamese", "c4": "C4 CNN",
         "c5": "C5 DTW", "c6": "C6 SRVF", "snr": "SNR only", "c7": "C1+SNR", "iota_snr": "IOTA+SNR"}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 300, "font.family": "sans-serif"})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


def f1():
    cen = pd.read_csv(R / "snr_census" / "snr_per_eye.csv", dtype={"id_record": str})
    worse = cen.groupby("id_record")["snr_mean"].min()
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    bins = np.linspace(-1.5, 1.5, 41)
    ax.hist(np.log10(cen["snr_mean"].clip(lower=10 ** -1.5)), bins=bins, color=WONG[2], alpha=.7, label="all eyes")
    ax.hist(np.log10(worse.clip(lower=10 ** -1.5)), bins=bins, histtype="step", color=WONG[6], lw=1.2,
            label="worse eye per record")
    ax.axvline(np.log10(2), color="k", ls=":", lw=.8)
    ax.text(np.log10(2) + .03, ax.get_ylim()[1] * .9, f"SNR = 2\n{(worse < 2).mean():.1%} of records below",
            fontsize=7, va="top")
    ax.set_xlabel("log$_{10}$ SNR of mean waveform")
    ax.set_ylabel("count")
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    save(fig, "F1_snr_census")


def f2():
    ppc = pd.read_csv(BEAM / "pilot_ppc_records.csv", dtype={"id_record": str})
    lab = pd.read_csv(R / "prep" / "records.csv", dtype={"id_record": str}).set_index("id_record")["is_normal"]
    ppc["normal"] = ppc["id_record"].map(lab)
    ppc = ppc.sort_values(["normal", "R_obs"], ascending=[False, True]).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    x = np.arange(len(ppc))
    col = np.where(ppc["normal"], WONG[5], WONG[1])
    ax.scatter(x, ppc["R_obs"], c=col, s=18, zorder=3)
    ax.scatter(x, ppc["R_null_q95"], marker="_", c="k", s=60, zorder=2, label="null 95th pct.")
    ax.set_xticks(x)
    ax.set_xticklabels(ppc["id_record"], rotation=90, fontsize=6)
    ax.set_ylabel("R (fit residual / noise of mean)")
    ax.scatter([], [], c=WONG[5], s=18, label="Normal")
    ax.scatter([], [], c=WONG[1], s=18, label="Abnormal")
    ax.legend(frameon=False, fontsize=7)
    ax.set_title(f"BEAM pilot PPC: {int((~ppc['rejected']).sum())}/20 records pass", fontsize=8)
    save(fig, "F2_beam_ppc")


def f3():
    s = json.loads((R / "cv" / "stats_primary.json").read_text(encoding="utf-8"))
    auc = s["auroc_seed_averaged"]
    order = ["iota", "c1", "c2", "c3", "c4", "c5", "c6", "snr", "c7", "iota_snr"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw={"width_ratios": [1.2, 1]})
    y = np.arange(len(order))[::-1]
    a1.scatter([auc[m] for m in order], y, c=[WONG[6] if m == "iota" else WONG[0] for m in order], s=20)
    a1.set_yticks(y)
    a1.set_yticklabels([NAMES[m] for m in order])
    a1.axvline(.5, color="grey", lw=.5, ls=":")
    a1.set_xlabel("AUROC (seed-averaged), |ΔVA| ≥ 0.2")
    comps = ["c1", "c2", "c3", "c4", "c5", "c6"]
    h1 = s["H1_vs_comparators"]
    yy = np.arange(len(comps))[::-1]
    for yi, c in zip(yy, comps):
        lo, hi = h1[c]["ci95"]
        a2.plot([lo, hi], [yi, yi], color=WONG[0], lw=1)
        a2.scatter(h1[c]["diff"], yi, color=WONG[0], s=14, zorder=3)
    a2.axvline(0, color="grey", lw=.5)
    a2.axvline(-config.NONINFERIORITY_DELTA, color=WONG[6], lw=.6, ls="--")
    a2.set_yticks(yy)
    a2.set_yticklabels([NAMES[c] for c in comps])
    a2.set_xlabel("ΔAUROC (IOTA − comparator), 95% CI")
    a2.set_title("H1 (Holm): no comparison significant", fontsize=8)
    save(fig, "F3_primary_auroc")


def f4():
    s8 = json.loads((R / "cv" / "stats_primary.json").read_text(encoding="utf-8"))["S8_snr_strata"]
    ms = ["iota", "c1", "c2", "c4", "snr"]
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    w = .38
    x = np.arange(len(ms))
    for k, (st, col) in enumerate((("high_snr", WONG[5]), ("low_snr", WONG[1]))):
        ax.bar(x + (k - .5) * w, [s8[st]["auroc"].get(m, np.nan) for m in ms], w, color=col,
               label=f"{'high' if k == 0 else 'low'} SNR (n={s8[st]['n']}, pos={s8[st]['n_pos']})")
    ax.axhline(.5, color="grey", lw=.5, ls=":")
    ax.set_xticks(x)
    ax.set_xticklabels([NAMES[m] for m in ms], rotation=20)
    ax.set_ylim(.35, .75)
    ax.set_ylabel("AUROC")
    ax.legend(frameon=False, fontsize=6.5)
    save(fig, "F4_snr_strata")


def f5():
    t = pd.read_csv(R / "invariance" / "g2_normalized.csv")
    piv = t.pivot(index="condition", columns="method", values="NS")
    cols = ["iota", "c1", "c2", "c3", "c4", "c5", "c6"]
    rows = sorted(piv.index, key=lambda r: (r.split("_")[0], float(r.split("_")[1])))
    M = piv.loc[rows, cols].to_numpy()
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    im = ax.imshow(np.log10(np.clip(M, 1e-3, None)), cmap="viridis", aspect="auto", vmin=-3, vmax=0)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=5.5,
                    color="w" if np.log10(max(M[i, j], 1e-3)) < -1.5 else "k")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([NAMES[c] for c in cols], rotation=35, ha="right")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows)
    cb = fig.colorbar(im, ax=ax, shrink=.8)
    cb.set_label("log$_{10}$ NS  (mean|Δp| / sd(p$_0$))")
    ax.set_title("Sensitivity to common (bilateral) nuisances", fontsize=8)
    save(fig, "F5_g2_normalized")


def f6():
    p = json.loads((R / "phantom" / "phantom_summary.json").read_text(encoding="utf-8"))
    lv = sorted(p["G1"], key=float)
    x = [float(l) for l in lv]
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    ax.plot(x, [p["G1"][l]["corr"] for l in lv], "o-", color=WONG[5], label="recovery corr")
    ax.plot(x, [p["G1"][l]["detection_auroc"] for l in lv], "s-", color=WONG[1], label="detection AUROC")
    ax.axhline(config.G1_H2_MIN_CORR, color=WONG[5], ls="--", lw=.6)
    ax.axhline(.5, color="grey", ls=":", lw=.5)
    ax.set_xlabel(f"injected operator magnitude (× s = {p['standard_scale_s']:.2f})")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=7)
    ax.set_title(f"Phantom on {p['n_source']} Normal records (real noise)", fontsize=8)
    save(fig, "F6_phantom")


if __name__ == "__main__":
    for f in (f1, f2, f3, f4, f5, f6):
        f()
