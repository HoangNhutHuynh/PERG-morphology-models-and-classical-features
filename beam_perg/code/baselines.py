# Copyright (c) 2026 Hoang Nhut Huynh
# Author: Hoang Nhut Huynh
# PERG-IOBA morphology models (BEAM-PERG and IOTA). Released under the MIT License.
"""Comparators B1-B5 (plan §6). Same splits / tuning budget as BEAM; enforced in 05_cv_eval.

All take per-record inputs prepared by 05_cv_eval and return probability of the positive class.
Per-eye baselines (B1-B5 except B2+) average the two eyes' probabilities (fixed in the plan).
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import welch

import config

T_MS = np.arange(config.N_SAMPLES) * (config.EPOCH_MS / config.N_SAMPLES)


# ---------------------------------------------------------------- B1: Aygün-style features
def features_b1(wave):
    """~30 time/spectral features for one averaged-eye waveform (255,)."""
    f = {}
    # component windows (ISCEV): N35 in 20-45, P50 in 40-65, N95 in 70-130 ms
    for name, (lo, hi), sign in (("n35", (20, 45), -1), ("p50", (40, 65), +1), ("n95", (70, 130), -1)):
        idx = (T_MS >= lo) & (T_MS <= hi)
        seg = sign * wave[idx]
        k = int(np.argmax(seg))
        f[f"{name}_amp"] = float(sign * seg[k])
        f[f"{name}_lat"] = float(T_MS[idx][k])
    f["p50_n95_pp"] = f["p50_amp"] - f["n95_amp"]
    f["rms"] = float(np.sqrt(np.mean(wave ** 2)))
    f["line_len"] = float(np.sum(np.abs(np.diff(wave))))
    f["skew"] = float(((wave - wave.mean()) ** 3).mean() / (wave.std() ** 3 + 1e-9))
    f["kurt"] = float(((wave - wave.mean()) ** 4).mean() / (wave.std() ** 4 + 1e-9))
    freqs, pxx = welch(wave, fs=config.FS_HZ, nperseg=128)
    for lo, hi in ((1, 10), (10, 20), (20, 40), (40, 100)):
        m = (freqs >= lo) & (freqs < hi)
        f[f"bp_{lo}_{hi}"] = float(np.trapz(pxx[m], freqs[m]))
    tot = sum(f[k] for k in f if k.startswith("bp_")) + 1e-12
    for lo, hi in ((1, 10), (10, 20), (20, 40), (40, 100)):
        f[f"rbp_{lo}_{hi}"] = f[f"bp_{lo}_{hi}"] / tot
    return f


def b1_classifiers(seed):
    """Candidate models for the inner loop; total configs capped by TUNING_BUDGET in 05."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    cands = []
    for c in (0.1, 1, 10):
        for g in ("scale", 0.01, 0.1):
            cands.append((f"svm_C{c}_g{g}", make_pipeline(
                StandardScaler(), SVC(C=c, gamma=g, probability=True, random_state=seed))))
    for n in (200, 500):
        for d in (None, 5, 10):
            cands.append((f"rf_n{n}_d{d}", RandomForestClassifier(
                n_estimators=n, max_depth=d, random_state=seed, n_jobs=-1)))
    try:
        from xgboost import XGBClassifier
        for lr in (0.05, 0.1):
            for d in (3, 5):
                cands.append((f"xgb_lr{lr}_d{d}", XGBClassifier(
                    n_estimators=300, learning_rate=lr, max_depth=d,
                    random_state=seed, eval_metric="logloss")))
    except ImportError:
        from sklearn.ensemble import GradientBoostingClassifier
        cands.append(("gb_fallback", GradientBoostingClassifier(random_state=seed)))
    return cands[: config.TUNING_BUDGET]


# ---------------------------------------------------------------- B2 / B2+: 1D-CNN
def make_cnn(in_channels, seed):
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    return nn.Sequential(
        nn.Conv1d(in_channels, 16, 9, stride=2, padding=4), nn.ReLU(), nn.BatchNorm1d(16),
        nn.Conv1d(16, 32, 9, stride=2, padding=4), nn.ReLU(), nn.BatchNorm1d(32),
        nn.Conv1d(32, 32, 9, stride=2, padding=4), nn.ReLU(),
        nn.AdaptiveAvgPool1d(4), nn.Flatten(),
        nn.Linear(32 * 4, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 1),
    )


def train_torch_classifier(model, X, y, seed, epochs=60, lr=1e-3):
    """Shared trainer for B2/B2+/B5. X: (n, C, 255) float32; returns predict_proba(fn)."""
    import torch
    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(dev)
    Xt = torch.as_tensor(X, dtype=torch.float32, device=dev)
    yt = torch.as_tensor(y, dtype=torch.float32, device=dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    pos_w = torch.tensor([(len(y) - y.sum()) / max(y.sum(), 1)], device=dev)
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=pos_w)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(Xt), device=dev)
        for i in range(0, len(Xt), 32):
            ix = perm[i:i + 32]
            opt.zero_grad()
            loss = lossf(model(Xt[ix]).squeeze(-1), yt[ix])
            loss.backward()
            opt.step()
    model.eval()

    def predict(Xnew):
        with torch.no_grad():
            z = model(torch.as_tensor(Xnew, dtype=torch.float32, device=dev)).squeeze(-1)
            return torch.sigmoid(z).cpu().numpy()
    return predict


# ---------------------------------------------------------------- B3: autoencoder (Porter-style)
def make_autoencoder(seed, latent=16):
    import torch.nn as nn
    import torch
    torch.manual_seed(seed)
    enc = nn.Sequential(nn.Linear(config.N_SAMPLES, 128), nn.ReLU(),
                        nn.Linear(128, latent))
    dec = nn.Sequential(nn.Linear(latent, 128), nn.ReLU(),
                        nn.Linear(128, config.N_SAMPLES))
    return enc, dec


def train_autoencoder(enc, dec, X, seed, epochs=100, lr=1e-3):
    import torch
    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    enc, dec = enc.to(dev), dec.to(dev)
    Xt = torch.as_tensor(X, dtype=torch.float32, device=dev)
    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=lr)
    for _ in range(epochs):
        perm = torch.randperm(len(Xt), device=dev)
        for i in range(0, len(Xt), 64):
            ix = perm[i:i + 64]
            opt.zero_grad()
            loss = torch.mean((dec(enc(Xt[ix])) - Xt[ix]) ** 2)
            loss.backward()
            opt.step()
    enc.eval()

    def embed(Xnew):
        with torch.no_grad():
            return enc(torch.as_tensor(Xnew, dtype=torch.float32, device=dev)).cpu().numpy()
    return embed


# ---------------------------------------------------------------- B4: FMM-lite fit
def fmm_fit(wave, n_waves=3):
    """Least-squares fit of sum of Mobius waves; returns parameter vector (features).

    Deliberately lightweight (comparator, not the contribution). alpha in radians over epoch.
    """
    t = 2 * np.pi * np.arange(config.N_SAMPLES) / config.N_SAMPLES - np.pi

    def model(p):
        out = np.zeros_like(t)
        for j in range(n_waves):
            A, al, be, om = p[4 * j: 4 * j + 4]
            phi = be + 2 * np.arctan(np.clip(om, 0.01, 1.0) * np.tan((t - al) / 2))
            out = out + A * np.cos(phi)
        return out

    p0 = []
    for mu in (-1.5, -0.9, 0.5):   # rough N35/P50/N95 positions in mapped phase
        p0 += [2.0, mu, 0.0, 0.2]
    try:
        res = least_squares(lambda p: model(p) - wave, p0, max_nfev=2000)
        return np.concatenate([res.x, [np.sqrt(np.mean(res.fun ** 2))]])
    except Exception:
        return np.full(4 * n_waves + 1, np.nan)


# ---------------------------------------------------------------- B5: small transformer
def make_tst(seed, d_model=32):
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)

    class TST(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Conv1d(1, d_model, 5, stride=5)      # 255 -> 51 tokens
            layer = nn.TransformerEncoderLayer(d_model, nhead=4, dim_feedforward=64,
                                               batch_first=True, dropout=0.2)
            self.enc = nn.TransformerEncoder(layer, num_layers=2)
            self.head = nn.Linear(d_model, 1)

        def forward(self, x):                                    # x: (B, 1, 255)
            h = self.proj(x).transpose(1, 2)
            h = self.enc(h).mean(dim=1)
            return self.head(h)

    return TST()
