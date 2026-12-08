# Copyright (c) 2026 Hoang Nhut Huynh
# Author: Hoang Nhut Huynh
# PERG-IOBA morphology models (BEAM-PERG and IOTA). Released under the MIT License.
"""Step 31: pilot cross-phase prediction diagnostics (round 2, R3-08). Label-free, pilot only, exploratory.
The pre-specified gate (01, r = 1.51) is unchanged.

For the 17 pilot records with K >= 2 in both eyes: estimate a transformation from phase i of the source
and target eyes, apply it to phase j of the source eye, and compare with phase j of the target eye
(error ||P(pred - x)||^2 / ||P x||^2, as in 01). Both directions (RE -> LE, LE -> RE) and both phase
orders (1 -> 2, 2 -> 1). Models: identity; scalar gain; latency shift (grid +-10 ms, 0.1 ms);
gain + shift; IOTA gain only (a4); IOTA warp only (a3); full IOTA. IOTA uses the frozen
hyperparameters and the midpoint map T_{-v/2}^{-1} T_{v/2}.
Usage: python 31_pilot_diagnostics.py      Output: results/pilot_diagnostics/{per_record.csv, summary.json}
"""
import numpy as np, pandas as pd
import config, data, iota_op
from cvlib import load_hparams
from utils import run_metadata, save_json

OUT = config.RESULTS_DIR / "pilot_diagnostics"
T = data.T_MS
SHIFTS = np.arange(-10, 10.0001, 0.1)


def err(pred, x):
    return float(np.sum(data.detrend(pred - x) ** 2) / np.sum(data.detrend(x) ** 2))


def shift(x, d):
    return np.interp(T - d, T, x, left=0.0, right=x[-1])


def predict(model, src_i, tgt_i, src_j, hp, B):
    M = hp["M"]
    if model == "identity":
        return src_j
    if model in ("gain", "shift", "gain_shift"):
        best = (np.inf, 1.0, 0.0)
        for d in (SHIFTS if model != "gain" else [0.0]):
            s = data.detrend(shift(src_i, d)); t = data.detrend(tgt_i)
            gsc = float(s @ t / max(s @ s, 1e-12)) if model != "shift" else 1.0
            e = float(np.sum((t - gsc * s) ** 2))
            if e < best[0]:
                best = (e, gsc, d)
        return best[1] * shift(src_j, best[2])
    var = {"iota_gain": "a4_gain_only", "iota_warp": "a3_warp_only", "iota_full": "full"}[model]
    v = iota_op.estimate(src_i[None], tgt_i[None], hp, var)["v"]
    mid = iota_op.transform(src_j, v[:M], v[M:], B, 0.5)[0]
    return iota_op.inverse_transform(mid, v[:M], v[M:], B, -0.5)


def main():
    hp = load_hparams(); B = iota_op.spline_basis(hp["M"])
    pilot = (config.RESULTS_DIR / "prep" / "pilot_ids.txt").read_text(encoding="utf-8").split()
    models = ["identity", "gain", "shift", "gain_shift", "iota_gain", "iota_warp", "iota_full"]
    rows = []
    for rid in pilot:
        ph, _ = data.load_record(rid)
        if len(ph["RE"]) < 2 or len(ph["LE"]) < 2:
            continue
        for src, tgt in (("RE", "LE"), ("LE", "RE")):
            for i, j in ((0, 1), (1, 0)):
                for m in models:
                    p = predict(m, ph[src][i], ph[tgt][i], ph[src][j], hp, B)
                    rows.append({"id_record": rid, "direction": f"{src}->{tgt}", "phases": f"{i + 1}->{j + 1}", "model": m, "err": err(p, ph[tgt][j])})
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True); df.to_csv(OUT / "per_record.csv", index=False)
    w = df.pivot_table(index=["id_record", "direction", "phases"], columns="model", values="err")
    rng = np.random.default_rng(0)
    recs = w.index.get_level_values(0).unique().to_numpy()
    summ = {"n_records": int(len(recs)), "models": {}}
    for m in models:
        ratio_rec = (w[m] / w["identity"]).groupby(level=0).median()
        boots = []
        for _ in range(2000):
            take = rng.choice(recs, len(recs))
            ww = pd.concat([w.loc[r] for r in take])
            boots.append(ww[m].mean() / ww["identity"].mean())
        summ["models"][m] = {"mean_err": float(w[m].mean()), "ratio_of_means_vs_identity": float(w[m].mean() / w["identity"].mean()),
                             "ratio_ci95": np.percentile(boots, [2.5, 97.5]).tolist(),
                             "median_per_record_ratio": float(ratio_rec.median()), "share_records_ratio_below_1": float((ratio_rec < 1).mean()),
                             "by_direction_phase": {f"{d}|{p}": float(x[m].mean() / x["identity"].mean()) for (d, p), x in w.groupby(level=[1, 2])}}
    summ["meta"] = run_metadata(0, {**{k: hp[k] for k in ("M", "lambda_a", "lambda_b")}, "shift_grid_ms": [-10, 10, 0.1]})
    save_json(summ, OUT / "summary.json")
    print({m: (round(v["ratio_of_means_vs_identity"], 3), round(v["median_per_record_ratio"], 3)) for m, v in summ["models"].items()})


if __name__ == "__main__":
    main()
