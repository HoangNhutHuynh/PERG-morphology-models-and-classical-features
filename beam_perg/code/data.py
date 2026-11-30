# Copyright (c) 2026 Hoang Nhut Huynh
# Author: Hoang Nhut Huynh
# PERG-IOBA morphology models (BEAM-PERG and IOTA). Released under the MIT License.
"""PERG-IOBA loading, label normalization, phase QC, patient clusters, replicate noise.

Implements plan §2 (units/labels) and §3 (fixed exclusion rules). Read-only on the dataset.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

import config
import simulator
from utils import UnionFind


def normalize_label(s: str) -> str:
    return re.sub(r"\s+", " ", str(s).strip()).lower()


def load_participants() -> pd.DataFrame:
    df = pd.read_csv(config.CSV_DIR / "participants_info.csv", dtype=str).fillna("")
    df["label"] = df["diagnosis1"].map(normalize_label)
    df["is_normal"] = df["label"] == config.HEALTHY_LABEL
    for c in ("va_re_logMar", "va_le_logMar"):
        df[c + "_f"] = pd.to_numeric(df[c].replace({"NA": np.nan, "": np.nan}), errors="coerce")
    df["va_missing"] = df["va_re_logMar_f"].isna() | df["va_le_logMar_f"].isna()
    return df


def patient_clusters(df: pd.DataFrame) -> pd.Series:
    """Map id_record -> patient cluster id via rep_record union-find."""
    uf = UnionFind()
    for _, r in df.iterrows():
        uf.find(r["id_record"])
        for linked in re.findall(r"Id:(\d+)", r["rep_record"]):
            uf.union(r["id_record"], linked)
    return df["id_record"].map(uf.find).rename("patient")


def load_record(record_id: str):
    """Return (phases, qc) for one record.

    phases: dict eye('RE'|'LE') -> float32 array (K_kept, 255), QC-excluded phases dropped.
    qc:     dict with n_phases_raw, n_excluded_flatline, n_excluded_saturation per eye.
    Exclusion rule is the frozen plan §3.2 rule — do not edit without a deviation-log entry.
    """
    fp = config.CSV_DIR / f"{record_id}.csv"
    raw = pd.read_csv(fp)
    n_phases = len(raw.columns) // 3
    phases = {"RE": [], "LE": []}
    qc = {e: {"n_raw": n_phases, "flatline": 0, "saturation": 0} for e in phases}
    for k in range(1, n_phases + 1):
        for eye in phases:
            col = f"{eye}_{k}"
            if col not in raw.columns:
                continue
            x = pd.to_numeric(raw[col], errors="coerce").to_numpy(dtype=np.float32)
            x = x[~np.isnan(x)]
            if len(x) != config.N_SAMPLES:
                qc[eye]["flatline"] += 1          # malformed phase: treat as excluded, count it
                continue
            if np.std(x) < config.PHASE_FLATLINE_SD_UV:
                qc[eye]["flatline"] += 1
                continue
            if np.max(np.abs(x)) > config.PHASE_SATURATION_UV:
                qc[eye]["saturation"] += 1
                continue
            phases[eye].append(x)
    return {e: np.stack(v) if v else np.zeros((0, config.N_SAMPLES), np.float32)
            for e, v in phases.items()}, qc


def replicate_sigma(phases_eye: np.ndarray) -> float:
    """Per-record measurement-noise scale (per phase) from within-session replicates (plan §5.3).

    sigma^2 from replicate residuals (phase - mean phase) AFTER projecting out the per-phase
    drift subspace (Deviation D5): simulator v1.2 models drift separately from noise, so
    between-phase drift differences must not inflate sigma. Denominator (K-1)(N-deg).
    k == 1 -> NaN: noise is not identifiable from a single phase. 00_prep_data fills these
    with a pooled, label-free value (Deviation D1).
    """
    k = phases_eye.shape[0]
    if k >= 2:
        resid = drift_free_residuals(phases_eye)
        dof = (k - 1) * (config.N_SAMPLES - simulator.DRIFT_DEGREE)
        return float(np.sqrt(np.sum(resid ** 2) / dof))
    return float("nan")


def drift_free_residuals(phases_eye: np.ndarray) -> np.ndarray:
    """(K, N) replicate residuals x_k - xbar with the zero-referenced drift basis projected out."""
    B = simulator.DRIFT_BASIS_ZR
    proj = np.eye(config.N_SAMPLES) - B @ np.linalg.pinv(B)
    return (phases_eye - phases_eye.mean(axis=0, keepdims=True)) @ proj.T


def pilot_record_ids(df: pd.DataFrame) -> list:
    """20 pilot records (10 Normal / 10 Abnormal), frozen by SEED_PILOT (plan §3.3)."""
    rng = np.random.default_rng(config.SEED_PILOT)
    normals = sorted(df.loc[df["is_normal"], "id_record"])
    abnormals = sorted(df.loc[~df["is_normal"], "id_record"])
    pick = lambda pool, n: sorted(rng.choice(pool, size=n, replace=False).tolist())
    return pick(normals, config.N_PILOT // 2) + pick(abnormals, config.N_PILOT // 2)


def task_masks(df: pd.DataFrame):
    """Binary task + six one-vs-healthy tasks (plan §2). Returns dict name -> (mask, y)."""
    tasks = {"normal_vs_abnormal": (np.ones(len(df), bool), (~df["is_normal"]).to_numpy())}
    for lbl in config.OVH_TASKS:
        m = (df["label"] == lbl) | df["is_normal"]
        tasks[f"ovh_{lbl.replace(' ', '_')}"] = (m.to_numpy(), (df["label"] == lbl).to_numpy())
    return tasks
