# Copyright (c) 2026 Hoang Nhut Huynh
# Author: Hoang Nhut Huynh
# PERG-IOBA morphology models (BEAM-PERG and IOTA). Released under the MIT License.
"""Step 29: evaluation-estimand and inference checks on saved OOF predictions (round 2). No refitting.

  R3-21  AUROC as pre-specified (pooled, seed-averaged) against mean per-seed pooled AUROC, mean
         within-fold AUROC and pair-weighted within-fold AUROC (outer folds as saved by 04)
  R3-29  the same for the amplitude and noise-only summaries (21)
  R3-27  share of the AUROC above chance contributed by cross-stratum pairs, patient bootstrap CI
  R3-30  Brier skill against a fold-wise prevalence predictor (training-fold prevalence)
  R3-31  H1b with comparator selection inside the bootstrap: IOTA - max_j AUROC(C_j)
  R3-13  observed worse-eye SNR after noise injection, sqrt((R^2 + a^2) / (1 + a^2)) per eye, against
         the nominal latent scaling 1 / sqrt(1 + a^2)
Usage: python 29_estimand_checks.py      Output: results/estimands/estimands.json
"""
import json
import numpy as np, pandas as pd
import config, cvlib, metrics

RES = config.RESULTS_DIR
OUT = RES / "estimands"
METHODS = ["iota", "c1", "c2", "c3", "c4", "c5", "c6", "snr"]
NB = 2000


def fold_ids(oof):
    """Outer folds as saved by 04. Rebuilding them is not portable: StratifiedGroupKFold shuffles
    differently across scikit-learn versions, which made the first version of this table wrong."""
    f = oof.groupby(["seed", "id_record"]).fold.agg(["first", "nunique"])
    assert (f["nunique"] == 1).all()
    return f["first"].to_dict()


def estimands(oof, y_of, folds):
    """oof: seed, id_record, p for one method."""
    ids = oof.id_record.unique()
    pooled = oof.groupby("id_record").p.mean()
    yy = np.array([y_of[i] for i in pooled.index])
    per_seed = [metrics.auroc(np.array([y_of[i] for i in d.id_record]), d.p.to_numpy()) for _, d in oof.groupby("seed")]
    wf, conc, npairs = [], 0.0, 0
    for (s, k), d in oof.assign(fold=[folds[(s, i)] for s, i in zip(oof.seed, oof.id_record)]).groupby(["seed", "fold"]):
        yv = np.array([y_of[i] for i in d.id_record]); p = d.p.to_numpy()
        if yv.min() == yv.max():
            continue
        wf.append(metrics.auroc(yv, p))
        dd = p[yv == 1][:, None] - p[yv == 0][None, :]
        conc += float(np.sum((dd > 0) + 0.5 * (dd == 0))); npairs += dd.size
    return {"pooled_seed_averaged": metrics.auroc(yy, pooled.to_numpy()), "mean_per_seed_pooled": float(np.mean(per_seed)),
            "mean_within_fold": float(np.mean(wf)), "pair_weighted_within_fold": conc / npairs}


def cross_share(y, p, low):
    pos, neg = y == 1, y == 0
    tot, cross = 0.0, 0.0
    n = pos.sum() * neg.sum()
    for pl in (True, False):
        for nl in (True, False):
            a, b = p[pos & (low == pl)], p[neg & (low == nl)]
            if len(a) and len(b):
                d = a[:, None] - b[None, :]
                c = float(np.sum((d > 0) + 0.5 * (d == 0)) - 0.5 * d.size) / n
                tot += c
                if pl != nl:
                    cross += c
    return cross / tot if tot != 0 else np.nan


def main():
    rec = pd.read_csv(RES / "prep" / "records.csv", dtype={"id_record": str}).set_index("id_record")
    prim = rec[rec.eligible_primary]
    ids = prim.index.to_numpy(); y = prim.y_asym.astype(int).to_numpy(); g = prim.patient.to_numpy()
    y_of = dict(zip(ids, y))
    o = pd.read_csv(RES / "cv" / "oof_primary.csv", dtype={"id_record": str}); folds = fold_ids(o)
    sd = pd.read_csv(RES / "snr_decomposition" / "oof_snr_decomposition.csv", dtype={"id_record": str})
    out = {"estimands": {m: estimands(o[o.method == m], y_of, folds) for m in METHODS}}
    for v in ("amp", "noise", "amp_noise"):
        out["estimands"][v] = estimands(sd[sd.variant == v], y_of, folds)
    P = o.groupby(["method", "id_record"]).p.mean().unstack(0).loc[ids]
    P["amp"] = sd[sd.variant == "amp"].groupby("id_record").p.mean().loc[ids]

    cen = pd.read_csv(RES / "snr_census" / "snr_per_eye.csv", dtype={"id_record": str})
    worse = cen.groupby("id_record").snr_mean.min().loc[ids].to_numpy(); low = worse < 2
    rng = np.random.default_rng(0)
    up = np.unique(g); gi = {u: np.flatnonzero(g == u) for u in up}
    boots = [np.concatenate([gi[u] for u in rng.choice(up, len(up))]) for _ in range(NB)]
    out["cross_stratum_share"] = {}
    for m in ("iota", "amp", "c2", "c4", "snr"):
        p = P[m].to_numpy()
        bs = [cross_share(y[b], p[b], low[b]) for b in boots[:1000]]
        out["cross_stratum_share"][m] = {"share": cross_share(y, p, low), "ci95": np.nanpercentile(bs, [2.5, 97.5]).tolist()}

    # Brier skill with a fold-wise prevalence reference (seed-averaged)
    ref = {}
    n1, n = y.sum(), len(y)
    for (s, k), d in o[o.method == "iota"].groupby(["seed", "fold"]):
        prev = (n1 - d.y.sum()) / (n - len(d))          # prevalence of the training part of the saved fold
        for i in d.id_record:
            ref.setdefault(i, []).append(prev)
    r = np.array([np.mean(ref[i]) for i in ids])
    bs_ref = metrics.brier(y, r)
    out["brier"] = {"reference_foldwise_prevalence": bs_ref,
                    **{m: {"brier": metrics.brier(y, P[m].to_numpy()), "skill": 1 - metrics.brier(y, P[m].to_numpy()) / bs_ref} for m in METHODS + ["amp"]}}

    # H1b with selection of the best comparator inside each resample
    comps = ["c1", "c2", "c3", "c4", "c5", "c6"]
    obs = metrics.auroc(y, P["iota"].to_numpy()) - max(metrics.auroc(y, P[c].to_numpy()) for c in comps)
    dd = []
    for b in boots:
        if y[b].min() == y[b].max():
            continue
        dd.append(metrics.auroc(y[b], P["iota"].to_numpy()[b]) - max(metrics.auroc(y[b], P[c].to_numpy()[b]) for c in comps))
    out["h1b_best_comparator_in_bootstrap"] = {"diff": obs, "ci95": np.percentile(dd, [2.5, 97.5]).tolist()}

    # observed SNR after noise injection
    out["observed_snr_after_injection"] = {}
    for a in (0.5, 1.0, 2.0):
        Rn = np.sqrt((cen.snr_mean ** 2 + a * a) / (1 + a * a))
        w = cen.assign(r=Rn).groupby("id_record").r.min()
        out["observed_snr_after_injection"][str(a)] = {"nominal_latent_factor": 1 / np.sqrt(1 + a * a),
                                                      "median_worse_eye_observed_ratio": float((w / cen.groupby("id_record").snr_mean.min()).median()),
                                                      "share_worse_eye_below_2": float((w < 2).mean())}
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT / "estimands.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
