# Copyright (c) 2026 Hoang Nhut Huynh
# Author: Hoang Nhut Huynh
# PERG-IOBA morphology models (BEAM-PERG and IOTA). Released under the MIT License.
"""Step 12 — publication figures for the negative-results paper (figure story, 2026-11-24).

READS SAVED RESULTS ONLY. No model is fitted and no pre-specified statistic is recomputed; the only
derived quantities are display regroupings of saved per-record outputs (per-seed AUROC from
oof_primary.csv, ROC curves of seed-averaged OOF p, ||v|| from operators/full.csv, record SNR from
the census), each asserted against the saved summary where one exists.

Main:  Fig1 design + SNR ceiling (2 col) | Fig2 BEAM PPC (1 col) | Fig3 IOTA identifiability (2 col)
       Fig4 primary comparison, hero (2 col) | Fig5 SNR confounding (2 col) | Fig6 invariance (2 col)
Supp:  FigS1 ablations | FigS2 ROC | FigS3 S3 per task | FigS4 calibration | FigS5 synthetic lambda
       sweep | FigS6 S6 localisation | FigS7 noise structure + inter-phase lag   (all 1 col)
       FigW recorded waveforms: replicates at high/low SNR, drift removal, BEAM-PERG fit (2 col; added 2026-11-28)

Outputs: results/figs/paper/<name>.{pdf,svg,png(600 dpi)} at exact IEEE width (no bbox cropping),
         results/figs/paper/legibility_qa.json (min font size, text-outside-canvas, sizes).
Run:     python 12_paper_figures.py            [--only Fig4 FigS2 ...]
"""
import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, roc_curve

import config

R = config.RESULTS_DIR
BEAM = config.PROJECT_DIR.parent / "Đề xuất 1 — BEAM-PERG" / "results" / "pilot"
OUT = config.FIGS_DIR / "paper"
COL, TWO = 3.5, 7.16                      # IEEE column widths (in)
MIN_PT = 7.0                              # legibility floor at print size

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.minor.size": 1.5, "ytick.minor.size": 1.5, "lines.linewidth": 1.0,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 600,
    "figure.constrained_layout.use": True,
})

# fixed semantic encoding across all figures (Wong palette)
VERM, BLUE, SKY, ORANGE, GREEN, PURPLE, GREY = "#D55E00", "#0072B2", "#56B4E9", "#E69F00", "#009E73", "#CC79A7", "#8C8C8C"
NAMES = {"iota": "IOTA", "c1": "C1 Diff", "c2": "C2 Ratio", "c3": "C3 Siamese", "c4": "C4 CNN",
         "c5": "C5 DTW", "c6": "C6 SRVF", "snr": "SNR only", "c7": "C1+SNR", "iota_snr": "IOTA+SNR"}
COLOR = {"iota": VERM, "c2": BLUE, "c4": SKY, "snr": "#000000"}
MARK = {"iota": "o", "c1": "v", "c2": "s", "c3": "^", "c4": "D", "c5": "<", "c6": ">", "snr": "X"}
ABL = {"iota_a1": "A1 raw coordinates", "iota_a2": "A2 one-way R→L", "iota_a3": "A3 warp only",
       "iota_a4": "A4 gain only", "iota_a5": "A5 mean phase only", "iota_a6": "A6 no drift model",
       "iota_a7": r"A7 no residual $\hat{r}$"}
QA = {}


def mn(txt):
    """Typographic minus for numbers written into the artwork."""
    return txt.replace("-", "\u2212")


def col(m):
    return COLOR.get(m, GREY)


def load_json(p):
    return json.load(open(p, encoding="utf-8"))


def plabel(ax, s, x=-0.02, y=1.0):
    """Bold panel letter at the top-left corner of the axes (figure-fraction offset in points)."""
    ax.annotate(s, xy=(0, 1), xycoords="axes fraction", xytext=(-14, 4), textcoords="offset points",
                fontsize=9, fontweight="bold", va="bottom", ha="left")


def log_ticks(ax, axis, ticks):
    a = getattr(ax, f"{axis}axis")
    a.set_major_locator(FixedLocator(ticks))
    a.set_major_formatter(matplotlib.ticker.FixedFormatter([f"{t:g}" for t in ticks]))
    a.set_minor_formatter(NullFormatter())


def save(fig, name, width):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    fb = fig.bbox
    sizes, outside = [], []
    hidden = set()                         # tick labels whose tick lies outside the view (not drawn)
    for ax in fig.axes:
        for axis, lim in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
            lo, hi = min(lim), max(lim)
            for tk in axis.get_major_ticks() + axis.get_minor_ticks():
                loc = tk.get_loc()
                if not (lo - 1e-12 * max(1, abs(lo)) <= loc <= hi + 1e-12 * max(1, abs(hi))):
                    hidden.update({id(tk.label1), id(tk.label2)})
    for t in fig.findobj(matplotlib.text.Text):
        if not t.get_visible() or not t.get_text().strip() or id(t) in hidden:
            continue
        sizes.append(t.get_fontsize())
        bb = t.get_window_extent(rend)
        if bb.x0 < fb.x0 - 1 or bb.x1 > fb.x1 + 1 or bb.y0 < fb.y0 - 1 or bb.y1 > fb.y1 + 1:
            outside.append(t.get_text()[:30])
    w, h = fig.get_size_inches()
    assert abs(w - width) < 1e-6, (name, w)
    QA[name] = {"width_in": round(w, 3), "height_in": round(h, 3), "min_font_pt": min(sizes),
                "n_text": len(sizes), "text_below_7pt": int(sum(s < MIN_PT for s in sizes)),
                "text_outside_canvas": outside}
    for ext in ("pdf", "svg", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=600 if ext == "png" else None)
    plt.close(fig)
    print(f"{name}: {w:.2f} x {h:.2f} in, min font {min(sizes)} pt, outside={outside}")


# ------------------------------------------------------------------ shared data
def census():
    return pd.read_csv(R / "snr_census" / "snr_per_eye.csv", dtype={"id_record": str})


def primary_pool():
    oof = pd.read_csv(R / "cv" / "oof_primary.csv", dtype={"id_record": str})
    pool = oof.groupby(["method", "id_record", "patient", "y"], as_index=False)["p"].mean()
    return oof, pool


def stats():
    return load_json(R / "cv" / "stats_primary.json")


# ------------------------------------------------------------------ Fig 1
def fig1():
    cen = census()
    summ = load_json(R / "snr_census" / "snr_summary.json")
    fig = plt.figure(figsize=(TWO, 3.0))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.55, 1.0])
    axA = fig.add_subplot(gs[:, 0])
    axB = fig.add_subplot(gs[0, 1])
    axC = fig.add_subplot(gs[1, 1])

    # A: gated study flow (schematic; numbers in Table 1)
    axA.set_xlim(0, 10)
    axA.set_ylim(0, 10)
    axA.axis("off")

    def box(x, y, w, h, text, ec="#4D4D4D", lw=0.8, fc="white", bold=False):
        axA.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15",
                                     ec=ec, fc=fc, lw=lw))
        axA.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7,
                 fontweight="bold" if bold else "normal", linespacing=1.15)

    def arrow(x0, y0, x1, y1):
        axA.annotate("", xy=(x1, y1), xytext=(x0, y0),
                     arrowprops=dict(arrowstyle="-|>", lw=0.7, color="#4D4D4D", shrinkA=0, shrinkB=0,
                                     mutation_scale=7))

    fail = dict(ec=VERM, lw=1.4)
    box(2.4, 8.75, 5.2, 1.05, "PERG-IOBA: 336 records, 672 eyes\n304 patient clusters (union-find)")
    box(2.4, 7.05, 5.2, 1.05, "Pilot: 20 records (seed 20261123)\nused for gates only, excluded from evaluation")
    arrow(5.0, 8.75, 5.0, 8.1)
    # two model branches
    box(0.1, 5.25, 4.6, 1.15, "Model 1: BEAM-PERG\nmechanistic simulator + NPE")
    box(5.3, 5.25, 4.6, 1.15, "Model 2: IOTA\ninter-ocular operator")
    arrow(3.6, 7.05, 2.4, 6.4)
    arrow(6.4, 7.05, 7.6, 6.4)
    box(0.1, 3.5, 4.6, 1.1, "Pilot gate: posterior\npredictive check: failed", **fail)
    box(5.3, 3.5, 4.6, 1.1, "Pilot gate: cross-phase\nprediction (r < 1): failed", **fail)
    arrow(2.4, 5.25, 2.4, 4.6)
    arrow(7.6, 5.25, 7.6, 4.6)
    box(0.1, 1.75, 4.6, 1.1, "Pre-specified stop rule\n(no primary analysis)")
    box(5.3, 1.75, 4.6, 1.1, "Primary H1 / H1b (run on\nauthor decision): failed", **fail)
    arrow(2.4, 3.5, 2.4, 2.85)
    arrow(7.6, 3.5, 7.6, 2.85)
    box(5.3, 0.0, 4.6, 1.1, "Diagnostics: S7, S8 (SNR),\nG1 to G3 (ground truth), S3, S6")
    arrow(7.6, 1.75, 7.6, 1.1)
    axA.text(0.1, 0.55, "Evaluation: patient-grouped\nnested CV, 10 seeds; paired\npatient bootstrap + sign-flip\npermutation, Holm",
             fontsize=7, va="center", ha="left", color="#4D4D4D", linespacing=1.15)
    plabel(axA, "A")

    # B: per-eye SNR of the mean waveform
    s = cen["snr_mean"].to_numpy()
    bins = np.logspace(np.log10(0.1), np.log10(40), 41)
    axB.hist(s, bins=bins, color=GREY, ec="white", lw=0.3)
    axB.set_xscale("log")
    for v in (1, 2):
        axB.axvline(v, color=VERM if v == 2 else "#000000", ls="--", lw=0.8)
    med = np.median(s)
    axB.axvline(med, color=BLUE, lw=0.8)
    frac2 = np.mean(s < 2)
    assert abs(frac2 - summ["fraction_eyes_snr_mean_below"]["2.0"]) < 1e-9
    axB.text(0.03, 0.95, f"n = {len(s)} eyes\n{frac2:.1%} below 2\nmedian {med:.1f} (blue)",
             transform=axB.transAxes, va="top", ha="left", fontsize=7)
    log_ticks(axB, "x", [0.1, 0.3, 1, 2, 3, 10, 30])
    axB.set_xlabel("SNR of mean waveform (per eye)")
    axB.set_ylabel("Eyes")
    plabel(axB, "B")

    # C: ECDF of worse-eye SNR per record
    w = np.sort(cen.groupby("id_record")["snr_mean"].min().to_numpy())
    axC.step(w, np.arange(1, len(w) + 1) / len(w), where="post", color="#000000", lw=1.0)
    axC.set_xscale("log")
    for v, key in ((1, "1.0"), (2, "2.0")):
        f = np.mean(w < v)
        assert abs(f - summ["fraction_records_worse_eye_below"][key]) < 1e-9
        axC.axvline(v, color=VERM if v == 2 else "#000000", ls="--", lw=0.8)
        axC.plot([v], [f], "o", ms=3.5, color=VERM if v == 2 else "#000000")
        right = v == 2
        axC.annotate(f"{f:.1%}", (v, f), xytext=(5, -3) if right else (-4, 3), textcoords="offset points",
                     fontsize=7, ha="left" if right else "right", va="top" if right else "bottom")
    log_ticks(axC, "x", [0.1, 0.3, 1, 2, 3, 10, 30])
    axC.set_xlim(bins[0], bins[-1])
    axB.set_xlim(bins[0], bins[-1])
    axC.set_ylim(0, 1.02)
    axC.set_xlabel("Worse-eye SNR (per record)")
    axC.set_ylabel("Cumulative fraction")
    axC.text(0.97, 0.06, f"n = {len(w)} records", transform=axC.transAxes, ha="right", fontsize=7)
    plabel(axC, "C")
    save(fig, "Fig1_design_snr", TWO)


# ------------------------------------------------------------------ Fig 2
def fig2():
    ppc = pd.read_csv(BEAM / "pilot_ppc_records.csv", dtype={"id_record": str})
    rec = pd.read_csv(R / "prep" / "records.csv", dtype={"id_record": str}).set_index("id_record")
    ppc["normal"] = rec.loc[ppc["id_record"], "is_normal"].to_numpy()
    summ = load_json(BEAM / "pilot_ppc.json")
    assert int((~ppc["rejected"]).sum()) == summ["n_records_pass"]

    fig, (axA, axB) = plt.subplots(2, 1, figsize=(COL, 3.4), height_ratios=[2.2, 1.0])
    xlo, xhi = 0.95 * ppc["R_null_q95"].min(), 1.16 * ppc["R_null_q95"].max()
    ylo, yhi = 0.8 * ppc["R_obs"].min(), 1.25 * ppc["R_obs"].max()
    xx = np.linspace(xlo, xhi, 50)
    axA.fill_between(xx, xx, yhi, color="#F2F2F2", lw=0)
    axA.plot(xx, xx, color="#4D4D4D", lw=0.8)
    axA.text(0.05, 0.93, r"rejected ($R_{\mathrm{obs}} > q_{95}$)", transform=axA.transAxes, fontsize=7, color="#4D4D4D", va="top")
    for normal, c, m, lab in ((True, BLUE, "o", "Normal"), (False, ORANGE, "^", "Abnormal")):
        d = ppc[ppc["normal"] == normal]
        for pooled in (False, True):
            dd = d[d["any_sigma_pooled"] == pooled]
            axA.scatter(dd["R_null_q95"], dd["R_obs"], s=18, marker=m, lw=0.9,
                        facecolor="none" if pooled else c, edgecolor=c,
                        label=f"{lab}: {int((~d['rejected']).sum())}/{len(d)} pass" if not pooled else None)
    axA.set_yscale("log")
    axA.set_xlim(xlo, xhi)
    axA.set_ylim(ylo, yhi)
    log_ticks(axA, "y", [0.5, 0.7, 1, 1.5, 2, 3, 4])
    axA.set_xlabel(r"Null 95th percentile, $R_{\mathrm{null},q95}$")
    axA.set_ylabel(r"Observed discrepancy, $R_{\mathrm{obs}}$")
    axA.scatter([], [], s=18, marker="o", facecolor="none", edgecolor="#4D4D4D", lw=0.9, label="pooled σ")
    axA.legend(loc="lower right", handletextpad=0.2, borderaxespad=0.1, labelspacing=0.3)
    plabel(axA, "A")

    rng = np.random.default_rng(0)          # jitter only (display)
    for k, (normal, c, m) in enumerate(((True, BLUE, "o"), (False, ORANGE, "^"))):
        d = ppc[ppc["normal"] == normal]
        x = k + rng.uniform(-0.18, 0.18, len(d))
        axB.scatter(d["ppc_p"], x, s=14, marker=m, color=c, lw=0)
    axB.axvline(0.05, color=VERM, ls="--", lw=0.8)
    axB.set_yticks([0, 1], ["Normal", "Abnormal"])
    axB.set_ylim(-0.5, 1.5)
    axB.set_xlim(-0.02, 1.0)
    axB.set_xlabel("PPC p-value per record")
    plabel(axB, "B")
    save(fig, "Fig2_beam_ppc", COL)


# ------------------------------------------------------------------ Fig 3
def fig3():
    grid = pd.read_csv(R / "hparams" / "hparam_grid.csv")
    hp = load_json(R / "hparams" / "iota_hparams.json")
    ph = load_json(R / "phantom" / "phantom_summary.json")
    g1 = pd.read_csv(R / "phantom" / "g1_recovery.csv")
    grid["r"] = grid["mean_err"] / hp["err_identity"]
    grid = grid.sort_values("r").reset_index(drop=True)
    sel = (grid["M"] == hp["M"]) & np.isclose(grid["lambda_a"], hp["lambda_a"]) & np.isclose(grid["lambda_b"], hp["lambda_b"])
    assert abs(grid.loc[sel, "r"].iloc[0] - hp["mean_err"] / hp["err_identity"]) < 1e-12

    fig = plt.figure(figsize=(TWO, 2.55))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.15, 1.0, 0.9], height_ratios=[1, 1])
    axA = fig.add_subplot(gs[:, 0])
    axB1 = fig.add_subplot(gs[0, 1])
    axB2 = fig.add_subplot(gs[1, 1], sharex=axB1)
    axC = fig.add_subplot(gs[:, 2])

    Ms = sorted(grid["M"].unique())
    palette = [BLUE, GREEN, ORANGE, PURPLE, SKY, GREY][:len(Ms)]
    marks = ["o", "s", "^", "D", "v", "<"]
    for M, c, mk in zip(Ms, palette, marks):
        d = grid[grid["M"] == M]
        axA.scatter(d.index + 1, d["r"], s=9, color=c, marker=mk, lw=0, label=f"M = {M}")
    axA.scatter(grid.index[sel] + 1, grid.loc[sel, "r"], s=55, facecolor="none", edgecolor=VERM, lw=1.1,
                label=f"selected (r = {grid.loc[sel, 'r'].iloc[0]:.2f})")
    axA.axhline(1, color="#000000", ls="--", lw=0.8)
    axA.text(len(grid), 1.0, "no transform (r = 1)", ha="right", va="bottom", fontsize=7)
    if grid["r"].max() / grid["r"].min() > 8:
        axA.set_yscale("log")
    axA.set_ylim(min(0.8, grid["r"].min() * 0.9), None)
    axA.set_xlabel("Hyperparameter configuration (ranked)")
    axA.set_ylabel("Cross-phase error ratio r")
    axA.legend(loc="upper left", handletextpad=0.2, borderaxespad=0.1, ncol=1)
    plabel(axA, "A")

    levels = sorted(float(k) for k in ph["G1"])
    corr = [ph["G1"][f"{l:g}"]["corr"] for l in levels]
    auc = [ph["G1"][f"{l:g}"]["detection_auroc"] for l in levels]
    axB1.plot(levels, corr, "o-", color=VERM, ms=3.5, label="recovery corr")
    axB1.plot(levels, auc, "s--", color="#000000", ms=3.5, label="detection AUROC")
    axB1.axhline(0.8, color=VERM, lw=0.6, ls=":")
    axB1.axhline(0.5, color=GREY, lw=0.6, ls=":")
    axB1.text(levels[-1], 0.78, "H2 target 0.8", fontsize=7, color=VERM, va="top", ha="right")
    axB1.set_ylim(0, 1.12)
    axB1.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    axB1.set_ylabel("corr / AUROC")
    axB1.legend(loc="upper left", ncol=2, handletextpad=0.3, borderaxespad=0.0, columnspacing=0.8,
                handlelength=1.6)
    plt.setp(axB1.get_xticklabels(), visible=False)
    plabel(axB1, "B")
    data_b = [g1.loc[np.isclose(g1["level"], l), "rel_err"].to_numpy() for l in levels]
    axB2.boxplot(data_b, positions=levels, widths=0.06, showfliers=False, patch_artist=True,
                 boxprops=dict(facecolor="#F2F2F2", lw=0.6), medianprops=dict(color=VERM, lw=1.0),
                 whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6))
    axB2.axhline(1, color=GREY, lw=0.6, ls=":")
    axB2.set_xticks(levels, [f"{l:g}" for l in levels])
    axB2.set_xlim(levels[0] - 0.08, levels[-1] + 0.08)
    axB2.set_xlabel("Injected operator level (× s)")
    axB2.set_ylabel("Relative error")
    n_src = ph["n_source"]

    kinds = ["notch", "oscillation", "noise"]
    lab = {"notch": "Local\nnotch", "oscillation": "Additive\noscillation", "noise": "Doubled\nnoise"}
    vals = [ph["G3"][k]["r_hat_auroc"] for k in kinds]
    shifts = [ph["G3"][k]["median_v_shift"] for k in kinds]
    x = np.arange(len(kinds))
    axC.bar(x, vals, width=0.55, color=["#4D4D4D", "#4D4D4D", "#BDBDBD"])
    for xi, v, sh in zip(x, vals, shifts):
        axC.text(xi, v + 0.015, f"{v:.2f}\n" + r"$\|\Delta v\|$" + f" {sh:.2f}", ha="center", va="bottom", fontsize=7)
    axC.axhline(0.8, color=VERM, lw=0.8, ls="--")
    axC.text(-0.45, 0.81, "G3 target 0.8", fontsize=7, color=VERM, va="bottom")
    axC.axhline(0.5, color=GREY, lw=0.6, ls=":")
    axC.set_xticks(x, [lab[k] for k in kinds])
    axC.set_ylim(0, 1.0)
    axC.set_ylabel(r"AUROC of residual $\hat r$")
    plabel(axC, "C")
    save(fig, "Fig3_iota_identifiability", TWO)
    return n_src


# ------------------------------------------------------------------ Fig 4 (hero)
def per_seed_auc(oof, methods):
    out = {}
    for m in methods:
        g = oof[oof.method == m]
        out[m] = np.array([roc_auc_score(gs["y"], gs["p"]) for _, gs in g.groupby("seed")])
    return out


def fig4():
    st = stats()
    oof, pool = primary_pool()
    auc = st["auroc_seed_averaged"]
    methods = ["iota", "c1", "c2", "c3", "c4", "c5", "c6", "snr"]
    for m in methods:                                           # display regroup == saved statistic
        d = pool[pool.method == m]
        assert abs(roc_auc_score(d["y"], d["p"]) - auc[m]) < 1e-12
    ps = per_seed_auc(oof, methods)
    cvm = pd.read_csv(R / "cv" / "cv_metrics.csv").set_index("method")
    for m in methods:
        assert abs(ps[m].mean() - cvm.loc[m, "auroc_mean"]) < 1e-9
    n = pool[pool.method == "iota"]
    n_rec, n_pos = len(n), int(n["y"].sum())

    fig = plt.figure(figsize=(TWO, 2.9))
    gs = fig.add_gridspec(1, 2, width_ratios=[0.85, 1.25])
    axA = fig.add_subplot(gs[0])
    axB = fig.add_subplot(gs[1])

    order = sorted(methods, key=lambda m: auc[m])
    for i, m in enumerate(order):
        axA.scatter(ps[m], np.full(len(ps[m]), i) + np.linspace(-0.18, 0.18, len(ps[m])), s=5,
                    color=col(m), alpha=0.55, lw=0, marker=MARK[m])
        axA.scatter([auc[m]], [i], s=34, color=col(m), marker=MARK[m], edgecolor="white", lw=0.5, zorder=3)
        axA.text(0.735, i, f"{auc[m]:.3f}", va="center", ha="right", fontsize=7)
    axA.axvline(0.5, color=GREY, lw=0.6, ls=":")
    axA.set_yticks(range(len(order)), [NAMES[m] for m in order])
    for t, m in zip(axA.get_yticklabels(), order):
        t.set_color(col(m) if m in COLOR else "#000000")
        if m == "iota":
            t.set_fontweight("bold")
    axA.set_xlim(0.45, 0.74)
    axA.set_xlabel("AUROC (large: seed-averaged; small: per seed)")
    plabel(axA, "A")

    h1 = st["H1_vs_comparators"]
    comps = sorted(h1, key=lambda c: h1[c]["diff"])
    ni = st["H1b_a_noninferiority"]
    for i, c in enumerate(comps):
        t = h1[c]
        lo, hi = t["ci95"]
        lw = 1.6 if c == ni["best_comparator"] else 1.0
        axB.plot([lo, hi], [i, i], color=col(c) if c in COLOR else "#4D4D4D", lw=lw, solid_capstyle="butt")
        axB.scatter([t["diff"]], [i], s=26, marker=MARK[c], color=col(c) if c in COLOR else "#4D4D4D", zorder=3)
        axB.text(0.205, i, mn(f"{t['diff']:+.3f}  [{lo:+.3f}, {hi:+.3f}]  p = {t['p_perm']:.3f}"),
                 va="center", ha="left", fontsize=7)
        if c == ni["best_comparator"]:
            axB.plot([-config.NONINFERIORITY_DELTA] * 2, [i - 0.38, i + 0.38], color=VERM, ls="--", lw=1.0)
            axB.annotate("NI margin −0.02", (-config.NONINFERIORITY_DELTA, i - 0.38), xytext=(0, -2),
                         textcoords="offset points", fontsize=7, color=VERM, ha="center", va="top")
    axB.axvline(0, color="#000000", lw=0.7)
    axB.set_yticks(range(len(comps)), [f"IOTA − {NAMES[c]}" for c in comps])
    axB.set_ylim(-0.95, len(comps) - 0.2)
    axB.set_xlim(-0.16, 0.2)
    axB.set_xticks([-0.15, -0.1, -0.05, 0, 0.05, 0.1, 0.15])
    axB.set_xlabel("Paired ΔAUROC (95% patient-bootstrap CI)")
    axB.text(0.205, len(comps) - 0.45, "Δ  [95% CI]  permutation p", fontsize=7, ha="left", va="center",
             fontweight="bold")
    axB.spines["left"].set_visible(False)
    axB.tick_params(axis="y", length=0)
    plabel(axB, "B")
    fig.get_layout_engine().set(w_pad=0.06)
    save(fig, "Fig4_primary_comparison", TWO)
    return n_rec, n_pos


# ------------------------------------------------------------------ Fig 5
def fig5():
    st = stats()
    _, pool = primary_pool()
    ids = sorted(pool[pool.method == "iota"]["id_record"])
    y = pool[pool.method == "iota"].set_index("id_record").loc[ids, "y"].to_numpy()
    ops = pd.read_csv(R / "operators" / "full.csv", dtype={"id_record": str}).set_index("id_record")
    vcols = [c for c in ops.columns if c.startswith("v_")]
    vn = np.linalg.norm(ops.loc[ids, vcols].to_numpy(dtype=float), axis=1)
    cen = census().set_index(["id_record", "eye"])
    snr = np.exp(np.array([0.5 * (np.log(cen.loc[(i, "RE"), "snr_phase"]) + np.log(cen.loc[(i, "LE"), "snr_phase"]))
                           for i in ids]))
    rho, _ = spearmanr(vn, np.log(snr))
    rho_saved = st["S7"]["S7d_spearman_norm_v_vs_mean_log_snr"]["rho"]
    assert abs(rho - rho_saved) < 0.02, (rho, rho_saved)

    fig = plt.figure(figsize=(TWO, 2.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 0.95, 1.15])
    axA, axB, axC = (fig.add_subplot(gs[i]) for i in range(3))

    for yy, c, m, lab in ((0, GREY, "o", "VA asymmetry < 0.2 logMAR"), (1, VERM, "^", "VA asymmetry ≥ 0.2 logMAR")):
        k = y == yy
        axA.scatter(snr[k], vn[k], s=8, color=c, marker=m, lw=0, alpha=0.8, label=f"{lab} (n = {k.sum()})")
    axA.set_xscale("log")
    axA.set_yscale("log")
    log_ticks(axA, "x", [0.3, 1, 3, 10])
    axA.set_ylim(vn.min() * 0.8, vn.max() * 4.5)
    log_ticks(axA, "y", [t for t in (0.03, 0.1, 0.3, 1, 3) if vn.min() * 0.8 <= t <= vn.max() * 1.25])
    axA.set_xlabel("Record SNR (geometric mean of eyes)")
    axA.set_ylabel(r"Operator magnitude $\|v\|$")
    axA.text(0.98, 0.80, mn(f"Spearman ρ = {rho_saved:.2f}"), transform=axA.transAxes, ha="right", va="top", fontsize=7)
    lg = axA.legend(loc="upper left", handletextpad=0.1, borderaxespad=0.1, markerscale=1.3, labelspacing=0.2,
                    labels=["VA asym. < 0.2 logMAR (n = %d)" % (y == 0).sum(),
                    "VA asym. ≥ 0.2 logMAR (n = %d)" % (y == 1).sum()])
    plabel(axA, "A")

    s7 = st["S7"]
    rows = [("IOTA+SNR − SNR only", s7["S7b_iota_snr_vs_snr"]), ("IOTA+SNR − C1+SNR", s7["S7c_iota_snr_vs_c7"])]
    for i, (lab, t) in enumerate(rows):
        axB.plot(t["ci95"], [i, i], color="#4D4D4D", lw=1.2)
        axB.scatter([t["diff"]], [i], s=26, color=VERM, zorder=3)
        axB.annotate(mn(f"{t['diff']:+.3f} [{t['ci95'][0]:+.3f}, {t['ci95'][1]:+.3f}]\np = {t['p_perm']:.2f}"),
                     (t["diff"], i), xytext=(0, 6), textcoords="offset points", ha="center", va="bottom", fontsize=7,
                     bbox=dict(fc="white", ec="none", pad=0.5))
    axB.axvline(0, color="#000000", lw=0.7)
    axB.set_yticks([0, 1], [r[0] for r in rows])
    axB.set_ylim(-0.5, 1.9)
    axB.set_xlim(-0.08, 0.12)
    axB.set_xlabel("Paired ΔAUROC (95% CI)")
    axB.tick_params(axis="y", length=0)
    axB.spines["left"].set_visible(False)
    plabel(axB, "B")

    s8 = st["S8_snr_strata"]
    ms = ["iota", "c1", "c2", "c3", "c4", "c5", "c6", "snr"]
    for m in ms:
        a = [s8["low_snr"]["auroc"][m], s8["high_snr"]["auroc"][m]]
        hl = m in COLOR
        axC.plot([0, 1], a, marker=MARK[m], color=col(m), lw=1.4 if hl else 0.7, ms=4 if hl else 3,
                 alpha=1 if hl else 0.8, zorder=3 if hl else 2)
        if hl:
            axC.text(1.06, a[1], NAMES[m], va="center", fontsize=7, color=col(m))
    axC.axhline(0.5, color=GREY, lw=0.6, ls=":")
    lo_, hi_ = s8["low_snr"], s8["high_snr"]
    axC.set_xticks([0, 1], [f"Low SNR (< {s8['threshold']:g})\nn = {lo_['n']}, {lo_['n_pos']} pos.",
                            f"High SNR (≥ {s8['threshold']:g})\nn = {hi_['n']}, {hi_['n_pos']} pos."])
    axC.set_xlim(-0.25, 1.45)
    axC.set_ylabel("Seed-averaged AUROC")
    axC.text(0.02, 0.98, "gray: C1, C3, C5, C6", transform=axC.transAxes, fontsize=7, color=GREY, va="top")
    plabel(axC, "C")
    save(fig, "Fig5_snr_confounding", TWO)


# ------------------------------------------------------------------ Fig 6
def fig6():
    ns = pd.read_csv(R / "invariance" / "g2_normalized.csv")
    auc = stats()["auroc_seed_averaged"]
    conds = ["gain_0.5", "gain_0.7", "gain_1.4", "gain_2.0", "shift_-3.0", "shift_3.0",
             "stretch_0.95", "stretch_1.05", "field_-0.2", "field_0.2"]
    clab = ["×0.5", "×0.7", "×1.4", "×2.0", "−3", "+3", "0.95", "1.05", "−0.2", "+0.2"]
    groups = [("Common gain", 0, 4), ("Shift (ms)", 4, 6), ("Stretch", 6, 8), ("Gain field", 8, 10)]
    ms = ["iota", "c1", "c2", "c3", "c4", "c5", "c6"]
    T = ns.pivot(index="method", columns="condition", values="NS").loc[ms, conds]

    fig = plt.figure(figsize=(TWO, 2.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.75, 1.0])
    axA, axB = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    V = T.to_numpy()
    L = np.log10(np.where(V > 0, V, np.nan))
    cmap = plt.get_cmap("Greys").copy()
    cmap.set_bad("white")
    axA.imshow(L, aspect="auto", cmap=cmap, vmin=-2.6, vmax=0.6)
    for i in range(V.shape[0]):
        for j in range(V.shape[1]):
            v = V[i, j]
            txt = "0" if v == 0 else (f"{v:.2f}" if v >= 0.095 else f"{v:.3f}")
            dark = (not np.isnan(L[i, j])) and L[i, j] > -0.55
            axA.text(j, i, txt, ha="center", va="center", fontsize=7, color="white" if dark else "black",
                     fontweight="bold" if ms[i] == "iota" else "normal")
    axA.add_patch(plt.Rectangle((-0.5, -0.5), len(conds), 1, fill=False, ec=VERM, lw=1.2))
    axA.set_xticks(range(len(conds)), clab)
    axA.set_yticks(range(len(ms)), [NAMES[m] for m in ms])
    axA.get_yticklabels()[0].set_fontweight("bold")
    axA.get_yticklabels()[0].set_color(VERM)
    axA.tick_params(length=0)
    for sp in axA.spines.values():
        sp.set_visible(False)
    top = axA.secondary_xaxis("top")
    top.set_xticks([(a + b - 1) / 2 for _, a, b in groups], [g[0] for g in groups])
    top.tick_params(length=0)
    top.spines["top"].set_visible(False)
    for _, a, b in groups[1:]:
        axA.axvline(a - 0.5, color="white", lw=2.0)
    axA.set_xlabel("Perturbation applied to both eyes")
    plabel(axA, "A")

    gain = [c for c in conds if c.startswith("gain")]
    floor = 3e-3
    offs = {"iota": (5, 0), "c1": (5, -9), "c2": (-6, 0), "c3": (-2, 9), "c4": (5, 2),
            "c5": (5, 0), "c6": (-6, 0)}
    for m in ms:
        g = T.loc[m, gain].mean()
        yv = g if g > 0 else floor
        c = col(m) if m in COLOR else "#4D4D4D"
        axB.scatter([auc[m]], [yv], s=28, marker=MARK[m] if g > 0 else "v", color=c, zorder=3)
        lab = NAMES[m] + ("\n(NS = 0 by construction)" if g == 0 else "")
        dx, dy = offs[m]
        axB.annotate(lab, (auc[m], yv), xytext=(dx, dy), textcoords="offset points", fontsize=7,
                     color=c if m in COLOR else "#000000", ha="left" if dx > 0 else ("right" if dx < -3 else "center"),
                     va="center")
    axB.set_yscale("log")
    log_ticks(axB, "y", [floor, 0.01, 0.03, 0.1, 0.3, 1])
    axB.yaxis.set_major_formatter(matplotlib.ticker.FixedFormatter(["0", "0.01", "0.03", "0.1", "0.3", "1"]))
    axB.set_ylim(floor * 0.7, 1.5)
    yb = np.sqrt(floor * 0.01)                 # axis break between the zero row and the log scale
    axB.plot([0, 0], [yb / 1.15, yb * 1.15], transform=axB.get_yaxis_transform(), color="white", lw=3, clip_on=False, zorder=4)
    for d in (1 / 1.15, 1.15):
        axB.plot([-0.025, 0.025], [yb * d / 1.1, yb * d * 1.1], transform=axB.get_yaxis_transform(), color="#000000",
                 lw=0.6, clip_on=False, zorder=5)
    axB.set_xlim(0.49, 0.71)
    axB.set_xlabel("Seed-averaged AUROC (Fig. 5A)")
    axB.set_ylabel("Mean NS, common gain")
    plabel(axB, "B")
    save(fig, "Fig6_invariance_tradeoff", TWO)


# ------------------------------------------------------------------ supplementary
def forest(ax, rows, xlabel, xlim=None):
    for i, (lab, t, c) in enumerate(rows):
        ax.plot(t["ci95"], [i, i], color=c, lw=1.1)
        ax.scatter([t["diff"]], [i], s=20, color=c, zorder=3)
    ax.axvline(0, color="#000000", lw=0.7)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel(xlabel)
    if xlim:
        ax.set_xlim(*xlim)
    ax.set_ylim(-0.6, len(rows) - 0.4)


def figS1():
    ab = stats()["ablations"]
    keys = sorted(ab, key=lambda a: ab[a]["diff"])
    fig, ax = plt.subplots(figsize=(COL, 2.3))
    forest(ax, [(ABL[a], ab[a], VERM if ab[a]["ci95"][0] > 0 else "#4D4D4D") for a in keys],
           "ΔAUROC, IOTA − ablation (95% CI)")
    for i, a in enumerate(keys):
        ax.text(1.02, i, f"p = {ab[a]['p_perm']:.3f}", transform=ax.get_yaxis_transform(), va="center", fontsize=7)
    save(fig, "FigS1_ablations", COL)


def figS2():
    _, pool = primary_pool()
    auc = stats()["auroc_seed_averaged"]
    fig, ax = plt.subplots(figsize=(COL, 3.0))
    ls = {"iota": "-", "c2": "--", "c4": "-.", "snr": ":"}
    for m in ["iota", "c2", "c4", "snr"]:
        d = pool[pool.method == m]
        fpr, tpr, _ = roc_curve(d["y"], d["p"])
        ax.plot(fpr, tpr, ls[m], color=col(m), lw=1.2, label=f"{NAMES[m]} ({auc[m]:.3f})")
    ax.plot([0, 1], [0, 1], color=GREY, lw=0.6, ls=":")
    ax.set_aspect("equal")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("False-positive rate")
    ax.set_ylabel("True-positive rate")
    ax.legend(loc="lower right", title="Seed-averaged AUROC", title_fontsize=7)
    save(fig, "FigS2_roc", COL)


def figS3():
    s3 = load_json(R / "cv" / "s3_incremental.json")
    tasks = sorted([k for k in s3 if isinstance(s3[k], dict) and "diff" in s3[k]], key=lambda k: s3[k]["diff"])
    fig, ax = plt.subplots(figsize=(COL, 2.3))
    forest(ax, [(k.capitalize(), s3[k], "#4D4D4D") for k in tasks],
           "ΔAUROC, B1+IOTA − B1 (95% CI)", xlim=(-0.6, 0.35))
    ax.axvline(s3["macro_mean_diff"], color=VERM, ls="--", lw=0.8)
    ax.text(s3["macro_mean_diff"], len(tasks) - 0.45, mn(f" macro {s3['macro_mean_diff']:+.3f}"), color=VERM,
            fontsize=7, va="center", ha="left")
    for i, k in enumerate(tasks):
        ax.text(1.02, i, f"p = {s3[k]['p_perm']:.3f}", transform=ax.get_yaxis_transform(), va="center", fontsize=7)
    save(fig, "FigS3_s3_per_task", COL)


def figS4():
    rel = pd.read_csv(R / "calibration" / "reliability_bins.csv")
    cal = load_json(R / "calibration" / "calibration_summary.json")
    fig = plt.figure(figsize=(COL, 5.0))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1.05])
    lim = max(0.85, float(rel["mean_p"].max()) + 0.05)
    first = None
    for k, m in enumerate(["iota", "c2", "c4", "snr"]):
        ax = fig.add_subplot(gs[k // 2, k % 2], sharex=first, sharey=first)
        first = first or ax
        d = rel[rel.method == m]
        ax.plot([0, lim], [0, lim], color=GREY, lw=0.6, ls=":")
        ax.errorbar(d["mean_p"], d["obs_frac"], yerr=[d["obs_frac"] - d["obs_ci_lo"], d["obs_ci_hi"] - d["obs_frac"]],
                    fmt=MARK[m] + "-", color=col(m), ms=3, lw=0.8, elinewidth=0.5, capsize=0)
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        ax.text(0.04, 0.96, f"{NAMES[m]}\nECE {cal[m]['ece_seed_avg']:.3f}", transform=ax.transAxes,
                va="top", fontsize=7, color=col(m))
        if k % 2 == 0:
            ax.set_ylabel("Observed fraction")
        else:
            plt.setp(ax.get_yticklabels(), visible=False)
        if k >= 2:
            ax.set_xlabel("Mean predicted p (bin)")
        else:
            plt.setp(ax.get_xticklabels(), visible=False)
        if k == 0:
            plabel(ax, "A")
    axB = fig.add_subplot(gs[2, :])
    ms = ["iota", "c1", "c2", "c3", "c4", "c5", "c6", "snr"]
    x = np.arange(len(ms))
    a = [cal[m]["ece_seed_avg"] for m in ms]
    b = [cal[m]["ece_per_seed_mean"] for m in ms]
    axB.bar(x - 0.19, a, 0.36, color=[col(m) for m in ms], label="seed-averaged p")
    axB.bar(x + 0.19, b, 0.36, color="white", edgecolor=[col(m) for m in ms], lw=0.9, hatch="////",
            label="mean of per-seed ECE (S4)")
    axB.set_xticks(x, [NAMES[m].split()[0] for m in ms])
    axB.set_ylabel("ECE")
    axB.set_ylim(0, 0.46)
    axB.legend(loc="upper left", borderaxespad=0.1)
    plabel(axB, "B")
    save(fig, "FigS4_calibration", COL)


def figS5():
    t7 = load_json(R / "tests" / "iota_op_tests.json")["values"]["T7_info_lambda_sweep"]
    lam = sorted(t7, key=float)
    x = [float(l) for l in lam]
    fig, ax = plt.subplots(figsize=(COL, 2.3))
    ax.plot(x, [t7[l]["corr"] for l in lam], "o-", color=VERM, ms=3.5, label="recovery corr")
    ax.plot(x, [t7[l]["rel_err"] for l in lam], "s--", color="#000000", ms=3.5, label="relative error")
    ax.axhline(0.8, color=VERM, lw=0.6, ls=":")
    ax.set_xscale("log")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel(r"Regularisation $\lambda$ ($\lambda_a = \lambda_b$)")
    ax.set_ylabel("corr / relative error")
    ax.legend(loc="lower left")
    save(fig, "FigS5_synthetic_lambda", COL)


def figS6():
    s6 = pd.read_csv(R / "localization" / "s6_ratios.csv")
    sm = load_json(R / "localization" / "s6_summary.json")
    fig, ax = plt.subplots(figsize=(COL, 2.3))
    rng = np.random.default_rng(0)
    for k, fam in enumerate(["optic", "macular"]):
        d = s6[s6.family == fam]["ratio"].to_numpy()
        ax.scatter(d, k + rng.uniform(-0.15, 0.15, len(d)), s=12, color="#4D4D4D", lw=0)
        ax.plot([np.median(d)] * 2, [k - 0.3, k + 0.3], color=VERM, lw=1.4)
    ax.set_xscale("log")
    log_ticks(ax, "x", [0.3, 1, 3, 10, 30, 100])
    ax.set_yticks([0, 1], [f"Optic (n = {sm['n_optic']})", f"Macular (n = {sm['n_macular']})"])
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlabel("Gain-field energy ratio, N95 / P50 window")
    ax.text(0.98, 0.97, f"one-sided Mann-Whitney p = {sm['p_one_sided']:.2f}\n(expected optic > macular)",
            transform=ax.transAxes, ha="right", va="top", fontsize=7)
    save(fig, "FigS6_localization", COL)


def figS7():
    cen = census()
    lag = pd.read_csv(R / "lag_vs_snr" / "lag_per_eye.csv")
    ls = load_json(R / "lag_vs_snr" / "lag_summary.json")
    fig, (axA, axB) = plt.subplots(2, 1, figsize=(COL, 4.0))
    d = cen.loc[cen["K"] == 2, "df_eff_sigma2"].dropna()
    axA.hist(d, bins=30, color=GREY, ec="white", lw=0.3)
    axA.axvline(np.median(d), color=VERM, lw=1.0)
    axA.axvline(1, color="#000000", ls="--", lw=0.8)
    axA.text(np.median(d), axA.get_ylim()[1] * 0.95, f" median {np.median(d):.1f}", color=VERM, fontsize=7, va="top")
    axA.text(0.3, axA.get_ylim()[1] * 0.97, "naive df = 1", fontsize=7, va="top", ha="right", rotation=90)
    axA.set_xlabel(r"Effective df of $\hat\sigma^2$ (eyes with K = 2)")
    axA.set_ylabel("Eyes")
    plabel(axA, "A")
    strata = list(ls["strata_by_snr_phase"])
    edges = {"<1": (-np.inf, 1), "1-2": (1, 2), "2-3": (2, 3), ">=3": (3, np.inf)}
    data_ = [lag.loc[(lag.snr_phase >= edges[s][0]) & (lag.snr_phase < edges[s][1]), "lag_ms"].abs() for s in strata]
    axB.boxplot(data_, positions=range(len(strata)), widths=0.5, showfliers=True, patch_artist=True,
                boxprops=dict(facecolor="#F2F2F2", lw=0.6), medianprops=dict(color=VERM, lw=1.1),
                whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6),
                flierprops=dict(marker="o", ms=2, mfc=GREY, mec="none"))
    for y_, t in ((3, "3 ms"), (10, "10 ms")):
        axB.axhline(y_, color=GREY, lw=0.6, ls=":")
    lab = {"<1": "< 1", "1-2": "1 to 2", "2-3": "2 to 3", ">=3": "≥ 3"}
    axB.set_xticks(range(len(strata)), [f"{lab[s]}\nn = {ls['strata_by_snr_phase'][s]['n']}" for s in strata])
    axB.set_xlabel("Per-phase SNR")
    axB.set_ylabel("|Inter-phase lag| (ms)")
    plabel(axB, "B")
    save(fig, "FigS7_noise_structure", COL)


# ------------------------------------------------------------------ Fig W (recorded waveforms)
def _beam_simulator():
    """Import the BEAM-PERG simulator without clashing with this project's config/data modules."""
    import sys
    code = config.PROJECT_DIR.parent / "Đề xuất 1 — BEAM-PERG" / "code"
    saved = {k: sys.modules.pop(k) for k in ("config", "data", "utils", "simulator") if k in sys.modules}
    sys.path.insert(0, str(code))
    try:
        import simulator as bsim
    finally:
        sys.path.remove(str(code))
        for k in ("config", "data", "utils", "simulator"):
            sys.modules.pop(k, None)
        sys.modules.update(saved)
    return bsim


def figW():
    """Recorded PERGs. Eyes chosen by label-free rules from the census (K = 2, own sigma):
    (A) SNR nearest the 90th percentile, (B) SNR nearest 1.5, (C) drift amplitude nearest the
    90th percentile; (D) the pilot normal record with the largest R_obs among those with own sigma."""
    import data
    c = census()
    k2 = c[(c["K"] == 2) & (~c["sigma_pooled_used"].astype(bool))].copy()
    t = np.arange(config.N_SAMPLES) * config.EPOCH_MS / config.N_SAMPLES
    B = data.DRIFT_BASIS_ZR
    pinv = np.linalg.pinv(B)

    def eye_phases(rid, eye):
        ph, _ = data.load_record(rid)
        return ph[eye]

    def drift_amp(row):
        X = eye_phases(row.id_record, row.eye)
        return float(np.max(np.abs(B @ (pinv @ X.mean(0)))))

    hi = k2.iloc[(k2["snr_mean"] - k2["snr_mean"].quantile(0.9)).abs().argsort().iloc[0]]
    lo = k2.iloc[(k2["snr_mean"] - 1.5).abs().argsort().iloc[0]]
    k2["drift_amp"] = [drift_amp(rw) for rw in k2.itertuples()]
    dr = k2.iloc[(k2["drift_amp"] - k2["drift_amp"].quantile(0.9)).abs().argsort().iloc[0]]

    ppc = pd.read_csv(BEAM / "pilot_ppc_records.csv", dtype={"id_record": str})
    fits = pd.read_csv(BEAM / "pilot_fits.csv", dtype={"id_record": str})
    rec = pd.read_csv(R / "prep" / "records.csv", dtype={"id_record": str}).set_index("id_record")
    ppc["normal"] = rec.loc[ppc["id_record"], "is_normal"].to_numpy()
    cand = ppc[ppc["normal"] & ppc["rejected"] & ~ppc["any_sigma_pooled"].astype(bool)]
    bid = cand.sort_values("R_obs").iloc[-1]["id_record"]
    fe = fits[fits["id_record"] == bid].sort_values("rmse_uV").iloc[-1]
    bsim = _beam_simulator()
    pnames = ["log_aN", "log_aB", "log_aS", "log_tauN", "log_tauB", "log_tauS", "dS_ms", "gamma", "kappa", "d0_ms"]
    th = fe[pnames].to_numpy(dtype=float)
    coef = fe[[f"drift_c{j + 1}" for j in range(B.shape[1])]].to_numpy(dtype=float)
    model = bsim.zero_ref(bsim.perg_waveform(th)) + bsim.DRIFT_BASIS_ZR @ coef
    xb = eye_phases(bid, fe["eye"]).mean(0)

    fig, axs = plt.subplots(2, 2, figsize=(TWO, 3.9), sharex=True)
    (aA, aB), (aC, aD) = axs

    def windows(ax):
        for (a, b) in (config.WIN_P50_MS, config.WIN_N95_MS):
            ax.axvspan(a, b, color="#F2F2F2", lw=0, zorder=0)

    for ax, row, lab in ((aA, hi, "A"), (aB, lo, "B")):
        X = eye_phases(row.id_record, row.eye)
        windows(ax)
        for k, x in enumerate(X):
            ax.plot(t, data.detrend(x), color=[BLUE, SKY][k], lw=0.8, label=f"replicate {k + 1}")
        ax.plot(t, data.detrend(X.mean(0)), color="#000000", lw=1.2, label="mean")
        ax.axhline(0, color=GREY, lw=0.4)
        ax.set_title(mn(f"SNR {row.snr_mean:.1f} (record {row.id_record}, {row.eye})"), loc="left")
        ax.set_ylabel(r"Amplitude ($\mu$V)")
        plabel(ax, lab)
    aA.text(50, aA.get_ylim()[1], "P50", ha="center", va="top", fontsize=7, color="#4D4D4D")
    aA.text(100, aA.get_ylim()[1], "N95", ha="center", va="top", fontsize=7, color="#4D4D4D")
    aA.legend(loc="upper left", handlelength=1.2)

    Xd = eye_phases(dr.id_record, dr.eye)
    xm = Xd.mean(0)
    aC.plot(t, xm, color=GREY, lw=1.0, label="recorded mean")
    aC.plot(t, B @ (pinv @ xm), color=ORANGE, lw=1.0, ls="--", label="fitted drift")
    aC.plot(t, data.detrend(xm), color="#000000", lw=1.2, label="after drift removal")
    aC.axhline(0, color=GREY, lw=0.4)
    aC.set_title(mn(f"Drift removal (record {dr.id_record}, {dr.eye})"), loc="left")
    aC.set_ylabel(r"Amplitude ($\mu$V)"); aC.set_xlabel("Time (ms)")
    aC.legend(loc="best", handlelength=1.4)
    plabel(aC, "C")

    aD.plot(t, xb, color="#000000", lw=1.2, label="recorded mean")
    aD.plot(t, model, color=VERM, lw=1.0, label="BEAM-PERG fit + drift")
    aD.axhline(0, color=GREY, lw=0.4)
    r_obs = float(ppc.set_index("id_record").loc[bid, "R_obs"])
    aD.set_title(mn(f"Normal pilot record {bid} ({fe['eye']}), " + r"$R_{\mathrm{obs}}$" + f" = {r_obs:.2f}"), loc="left")
    aD.set_xlabel("Time (ms)")
    aD.legend(loc="best", handlelength=1.4)
    plabel(aD, "D")
    for ax in axs.flat:
        ax.set_xlim(0, config.EPOCH_MS)
    QA_SEL = {"A": [hi.id_record, hi.eye, float(hi.snr_mean)], "B": [lo.id_record, lo.eye, float(lo.snr_mean)],
              "C": [dr.id_record, dr.eye, float(dr.drift_amp)], "D": [bid, fe["eye"], r_obs]}
    json.dump(QA_SEL, open(OUT / "FigW_selection.json", "w"), indent=1)
    save(fig, "FigW_waveforms", TWO)


FIGS = {"FigW": figW, "Fig1": fig1, "Fig2": fig2, "Fig3": fig3, "Fig4": fig4, "Fig5": fig5, "Fig6": fig6,
        "FigS1": figS1, "FigS2": figS2, "FigS3": figS3, "FigS4": figS4, "FigS5": figS5,
        "FigS6": figS6, "FigS7": figS7}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    for k, f in FIGS.items():
        if a.only is None or k in a.only:
            f()
    qa_fp = OUT / "legibility_qa.json"
    old = json.load(open(qa_fp)) if qa_fp.exists() else {}
    old.update(QA)
    json.dump(old, open(qa_fp, "w"), indent=1, ensure_ascii=False)
    bad = {k: v for k, v in QA.items() if v["text_below_7pt"] or v["text_outside_canvas"]}
    print("legibility: all text >= 7 pt and inside canvas" if not bad else f"legibility issues: {bad}")
