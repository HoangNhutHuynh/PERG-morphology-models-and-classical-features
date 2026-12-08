# Copyright (c) 2026 Hoang Nhut Huynh
# Author: Hoang Nhut Huynh
# PERG-IOBA morphology models (BEAM-PERG and IOTA). Released under the MIT License.
"""Step 35: figures for revision 3 (reads saved results only; style and palette of 12).
Fig2_gof_calibration: (A) false-rejection rate of the goodness-of-fit check under correctly specified
  synthetic data, original procedure (G0, from 07) and matched procedures G1 to G4 (08), Wilson 95% CI;
  (B) pilot p-values per record, original check (01, B = 100) and matched procedure G4 (08, B = 50).
Fig3_phantom_v3: (A) share of phantoms in which v_hat is closer to v* than v = 0, by family, with
  template-cluster 95% CI (34); (B) ||v_hat|| with no true operator (equal noise) against SNR, with the
  injected norms; (C) AUROC for detecting an injected operator from ||v_hat||, by injection level.
Usage: python 35_rev3_figures.py      Output: results/figs/paper/{Fig2_gof_calibration,Fig3_phantom_v3}.{pdf,svg,png}
"""
import importlib, json
import numpy as np, pandas as pd
from scipy.stats import binomtest
import config

F = importlib.import_module("12_paper_figures")
plt = F.plt
R = config.RESULTS_DIR
BEAMR = config.PROJECT_DIR.parent / "Đề xuất 1 — BEAM-PERG" / "results"
SNRS = [0.5, 1, 2, 3, 5, 10]


def save(fig, name):
    F.OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(F.OUT / f"{name}.{ext}")
    plt.close(fig)


def fig_gof():
    g0 = json.load(open(BEAMR / "gof_calibration" / "summary.json"))["type1"]
    rows = [("G0\noriginal", round(g0["rejection_rate"] * g0["n_trials"]), g0["n_trials"])]
    summ = json.load(open(BEAMR / "gof_factorial" / "summary.json"))
    lab = {"G1": "G1\n8 starts", "G2": "G2\n16 starts", "G3": "G3\nknown σ", "G4": "G4\nσ re-est."}
    for c in ("G1", "G2", "G3", "G4"):
        t = summ[c]["type1"]; rows.append((lab[c], t["rejected"], t["n"]))
    fig, ax = plt.subplots(1, 2, figsize=(F.TWO, 2.4), gridspec_kw={"width_ratios": [1, 1.3]})
    for i, (nm, k, n) in enumerate(rows):
        ci = binomtest(k, n).proportion_ci(method="wilson")
        c = F.VERM if i == 0 else (F.BLUE if nm.startswith("G4") else F.GREY)
        ax[0].errorbar(i, k / n, yerr=[[k / n - ci.low], [ci.high - k / n]], fmt="o", color=c, ms=4, capsize=2)
    ax[0].axhline(0.05, ls="--", color="k", lw=0.6); ax[0].text(-0.4, 0.055, "nominal 0.05", ha="left", va="bottom", fontsize=7)
    ax[0].set_xticks(range(len(rows))); ax[0].set_xticklabels([r[0] for r in rows]); ax[0].set_xlim(-0.5, len(rows) - 0.5)
    ax[0].set_ylabel("False-rejection rate"); ax[0].set_ylim(0, 0.45); F.plabel(ax[0], "A")
    o = pd.read_csv(BEAMR / "pilot" / "pilot_ppc_records.csv", dtype={"id_record": str}).set_index("id_record")
    g = pd.read_csv(BEAMR / "gof_factorial" / "trials_G4_pilot.csv", dtype={"id_record": str}).set_index("id_record")
    rec = pd.read_csv(R / "prep" / "records.csv", dtype={"id_record": str}).set_index("id_record")
    ids = g.sort_values("p").index
    p0 = (o.loc[ids, "ppc_p"] * 100 + 1) / 101          # same (1 + #)/(B + 1) convention as G4
    x = np.arange(len(ids))
    for xi, rid in zip(x, ids):
        ax[1].plot([xi, xi], [p0[rid], g.loc[rid, "p"]], color=F.GREY, lw=0.5)
    nrm = rec.loc[ids, "is_normal"].astype(bool).to_numpy()
    for m, fill in ((nrm, "full"), (~nrm, "none")):
        ax[1].scatter(x[m], p0[ids][m], marker="o", s=12, color=F.VERM, facecolors=F.VERM if fill == "full" else "none", lw=0.7)
        ax[1].scatter(x[m], g.loc[ids, "p"][m], marker="s", s=12, color=F.BLUE, facecolors=F.BLUE if fill == "full" else "none", lw=0.7)
    ax[1].axhline(0.05, ls="--", color="k", lw=0.6); ax[1].set_yscale("log"); ax[1].set_ylim(0.005, 1.2)
    ax[1].set_xticks(x); ax[1].set_xticklabels(ids, rotation=90, fontsize=7); ax[1].set_ylabel("Goodness-of-fit $p$")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="", color=F.VERM, ms=4, label="G0 original (B = 100)"),
         Line2D([], [], marker="s", ls="", color=F.BLUE, ms=4, label="G4 matched (B = 50)"),
         Line2D([], [], marker="o", ls="", mfc="none", color="k", ms=4, label="abnormal (filled: normal)")]
    ax[1].legend(handles=h, loc="upper left", fontsize=7); F.plabel(ax[1], "B")
    save(fig, "Fig2_gof_calibration")


def fig_phantom():
    s = json.load(open(R / "post_checks" / "summary.json"))
    fig, ax = plt.subplots(1, 3, figsize=(F.TWO, 2.3))
    for fam, c, m in (("mixed", F.VERM, "o"), ("gain", F.BLUE, "s"), ("warp", F.GREEN, "^")):
        v = np.array([s["phantom_by_family_snr"][f"{fam}|snr{x:g}"]["closer_than_zero"] for x in SNRS])
        ax[0].errorbar(SNRS, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt=m + "-", color=c, ms=3, capsize=1.5, label=fam)
    ax[0].axhline(0.5, ls=":", color=F.GREY, lw=0.6)
    ax[0].set_ylabel(r"Share with $\|\hat v-v^*\|<\|v^*\|$"); ax[0].legend(loc="upper left"); ax[0].set_ylim(0, 1); F.plabel(ax[0], "A")
    q = np.array([s["null_operator_detection"][f"snr{x:g}"]["null_norm_q"] for x in SNRS])
    ax[1].fill_between(SNRS, q[:, 0], q[:, 4], color=F.GREY, alpha=0.25, lw=0, label="5–95%")
    ax[1].fill_between(SNRS, q[:, 1], q[:, 3], color=F.GREY, alpha=0.5, lw=0, label="25–75%")
    ax[1].plot(SNRS, q[:, 2], color="k", lw=1, label="median")
    inj = s["injected_norm_by_level"]
    for lv, ls_ in (("0.3", "--"), ("0.8", "-.")):
        ax[1].axhline(inj[lv], color=F.VERM, ls=ls_, lw=0.8); ax[1].text(0.52, inj[lv], f"injected ℓ = {lv}", color=F.VERM, fontsize=7, va="bottom", ha="left")
    ax[1].set_yscale("log"); ax[1].set_ylabel(r"$\|\hat v\|$ with $v^*=0$"); ax[1].legend(loc="upper right"); F.plabel(ax[1], "B")
    for lv, c in (("0.3", F.SKY), ("0.5", F.BLUE), ("0.8", F.VERM)):
        ax[2].plot(SNRS, [s["null_operator_detection"][f"snr{x:g}"][f"auroc_vs_lvl{lv}"] for x in SNRS], "o-", ms=3, color=c, label=f"ℓ = {lv}")
    ax[2].axhline(0.5, ls=":", color=F.GREY, lw=0.6); ax[2].set_ylim(0.4, 1); ax[2].set_ylabel(r"AUROC, $\|\hat v\|$: $v^*\neq0$ vs $0$")
    ax[2].legend(loc="upper left"); F.plabel(ax[2], "C")
    for a in ax:
        a.set_xscale("log"); a.set_xticks(SNRS); a.set_xticklabels([f"{x:g}" for x in SNRS]); a.minorticks_off()
        a.axvline(2, color=F.ORANGE, lw=0.6, ls="--"); a.set_xlabel("Target SNR of replicate mean")
    save(fig, "Fig3_phantom_v3")


if __name__ == "__main__":
    fig_gof(); fig_phantom(); print("ok")
