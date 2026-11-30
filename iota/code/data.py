# Copyright (c) 2026 Hoang Nhut Huynh
# Author: Hoang Nhut Huynh
# PERG-IOBA morphology models (BEAM-PERG and IOTA). Released under the MIT License.
"""PERG-IOBA loading for IOTA (plan §2–§4.1). Read-only on the dataset.

Measurement model carried over from the BEAM-PERG pilot, decided before any IOTA outcome:
zero reference at t=0 (every recorded phase starts at exactly 0), Legendre-2 drift nuisance,
sigma from drift-free replicate residuals (BEAM D5), pooled sigma for single-phase eyes (BEAM D1).
"""
import re

import numpy as np
import pandas as pd

import config
from utils import UnionFind

T_MS = np.arange(config.N_SAMPLES) * (config.EPOCH_MS / config.N_SAMPLES)
X_UNIT = 2.0 * np.arange(config.N_SAMPLES) / (config.N_SAMPLES - 1) - 1.0     # [-1, 1]
DRIFT_BASIS = np.stack([X_UNIT, 0.5 * (3 * X_UNIT ** 2 - 1)], axis=1)[:, :config.DRIFT_DEGREE]
DRIFT_BASIS_ZR = DRIFT_BASIS - DRIFT_BASIS[0]                               # zero-referenced
_DETREND = np.eye(config.N_SAMPLES) - DRIFT_BASIS_ZR @ np.linalg.pinv(DRIFT_BASIS_ZR)


def detrend(x):
    """Project out the zero-referenced drift subspace (works on (N,) or (K, N)); keeps x[...,0]=0."""
    return np.asarray(x, dtype=float) @ _DETREND.T


def normalize_label(s: str) -> str:
    return re.sub(r"\s+", " ", str(s).strip()).lower()


def load_participants() -> pd.DataFrame:
    df = pd.read_csv(config.CSV_DIR / "participants_info.csv", dtype=str).fillna("")
    df["label"] = df["diagnosis1"].map(normalize_label)
    df["is_normal"] = df["label"] == config.HEALTHY_LABEL
    for c in ("va_re_logMar", "va_le_logMar"):
        df[c + "_f"] = pd.to_numeric(df[c].replace({"NA": np.nan, "": np.nan}), errors="coerce")
    df["va_missing"] = df["va_re_logMar_f"].isna() | df["va_le_logMar_f"].isna()
    df["dva"] = df["va_re_logMar_f"] - df["va_le_logMar_f"]        # > 0: right eye worse
    df["unilateral"] = df["unilateral"].str.strip()
    return df


def patient_clusters(df: pd.DataFrame) -> pd.Series:
    """id_record -> patient cluster via rep_record union-find (verified: 304 clusters)."""
    uf = UnionFind()
    for _, r in df.iterrows():
        uf.find(r["id_record"])
        for linked in re.findall(r"Id:(\d+)", r["rep_record"]):
            uf.union(r["id_record"], linked)
    return df["id_record"].map(uf.find).rename("patient")


def load_record(record_id: str):
    """Return (phases, qc): phases[eye] float array (K_kept, 255); QC rule = BEAM plan §3.2."""
    raw = pd.read_csv(config.CSV_DIR / f"{record_id}.csv")
    n_phases = len(raw.columns) // 3
    phases = {"RE": [], "LE": []}
    qc = {e: {"n_raw": n_phases, "flatline": 0, "saturation": 0} for e in phases}
    for k in range(1, n_phases + 1):
        for eye in phases:
            col = f"{eye}_{k}"
            if col not in raw.columns:
                continue
            x = pd.to_numeric(raw[col], errors="coerce").to_numpy(dtype=float)
            x = x[~np.isnan(x)]
            if len(x) != config.N_SAMPLES or np.std(x) < config.PHASE_FLATLINE_SD_UV:
                qc[eye]["flatline"] += 1
                continue
            if np.max(np.abs(x)) > config.PHASE_SATURATION_UV:
                qc[eye]["saturation"] += 1
                continue
            phases[eye].append(x)
    return {e: np.stack(v) if v else np.zeros((0, config.N_SAMPLES)) for e, v in phases.items()}, qc


def drift_free_residuals(phases_eye: np.ndarray) -> np.ndarray:
    """(K, N) replicate residuals x_k - xbar with the drift subspace projected out (BEAM D5)."""
    return detrend(phases_eye - phases_eye.mean(axis=0, keepdims=True))


def replicate_sigma(phases_eye: np.ndarray) -> float:
    """Per-phase noise sd from drift-free replicate residuals; NaN for K < 2 (BEAM D1/D5)."""
    k = phases_eye.shape[0]
    if k < 2:
        return float("nan")
    dof = (k - 1) * (config.N_SAMPLES - config.DRIFT_DEGREE)
    return float(np.sqrt(np.sum(drift_free_residuals(phases_eye) ** 2) / dof))


def pilot_record_ids(df: pd.DataFrame) -> list:
    """Same draw as BEAM (seed 20261123, 10 Normal / 10 Abnormal); asserted equal in 00_prep."""
    rng = np.random.default_rng(config.SEED_PILOT)
    normals = sorted(df.loc[df["is_normal"], "id_record"])
    abnormals = sorted(df.loc[~df["is_normal"], "id_record"])
    pick = lambda pool, n: sorted(rng.choice(pool, size=n, replace=False).tolist())
    return pick(normals, config.N_PILOT // 2) + pick(abnormals, config.N_PILOT // 2)


def diagnosis_family(label: str) -> str:
    """Pre-specified S6 grouping (plan §5): 'macular' | 'optic' | 'other'. Macular checked first."""
    if any(k in label for k in config.MACULAR_KEYWORDS):
        return "macular"
    if any(k in label for k in config.OPTIC_KEYWORDS):
        return "optic"
    return "other"
