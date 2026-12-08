# Copyright (c) 2026 Hoang Nhut Huynh
# Author: Hoang Nhut Huynh
# PERG-IOBA morphology models (BEAM-PERG and IOTA). Released under the MIT License.
"""Comparators C1–C6 (plan §6), BEAM B1 features for S3, and the shared neural trainer.

All feature comparators receive the same input as IOTA: zero-referenced, drift-detrended
mean waveforms of each eye. Primary features are swap-invariant (|differences|), like IOTA's.
"""
import os

import numpy as np
from scipy.signal import welch

import config
import data

T = data.T_MS
EPS = 1e-9
_WIN = {"n35": ((20.0, 45.0), -1), "p50": ((40.0, 65.0), +1), "n95": ((70.0, 130.0), -1)}
_AMP_KEYS = ["n35_amp", "p50_amp", "n95_amp", "p50_n95", "p50_n35"]
_LAT_KEYS = ["n35_lat", "p50_lat", "n95_lat"]


def components(w):
    """ISCEV-window peak amplitudes/latencies of one waveform."""
    c = {}
    for name, ((lo, hi), sign) in _WIN.items():
        idx = (T >= lo) & (T <= hi)
        k = int(np.argmax(sign * w[idx]))
        c[f"{name}_amp"] = float(w[idx][k])
        c[f"{name}_lat"] = float(T[idx][k])
    c["p50_n95"] = c["p50_amp"] - c["n95_amp"]
    c["p50_n35"] = c["p50_amp"] - c["n35_amp"]
    return c


def _corr(a, b):
    sa, sb = np.std(a), np.std(b)
    return float(np.corrcoef(a, b)[0, 1]) if sa > 0 and sb > 0 else 0.0


# ---------------------------------------------------------------- C1: classical differences
def c1_features(mR, mL, signed=False):
    cR, cL = components(mR), components(mL)
    d = np.array([cR[k] - cL[k] for k in _AMP_KEYS + _LAT_KEYS])
    if signed:
        return d                                     # antisymmetric, for direction (S1)
    return np.r_[np.abs(d), np.sqrt(np.mean((mR - mL) ** 2)), _corr(mR, mL)]


# ---------------------------------------------------------------- C2: gain-invariant ratios
def c2_features(mR, mL):
    cR, cL = components(mR), components(mL)
    lr = [np.log((abs(cL[k]) + EPS) / (abs(cR[k]) + EPS)) for k in ("p50_n95", "p50_n35", "n95_amp")]
    dl = [cL[k] - cR[k] for k in _LAT_KEYS]
    return np.r_[np.abs(lr), np.abs(dl), _corr(mR, mL)]


# ---------------------------------------------------------------- C5: DTW
def c5_dtw(mR, mL, band=config.DTW_BAND):
    """Banded DTW: [normalized distance, mean |offset| ms, max |offset| ms]."""
    n = len(mR)
    Dm = np.full((n + 1, n + 1), np.inf)
    Dm[0, 0] = 0.0
    for i in range(1, n + 1):
        lo, hi = max(1, i - band), min(n, i + band)
        cost = (mR[i - 1] - mL[lo - 1:hi]) ** 2
        for jj, j in enumerate(range(lo, hi + 1)):
            Dm[i, j] = cost[jj] + min(Dm[i - 1, j], Dm[i, j - 1], Dm[i - 1, j - 1])
    i, j, offs = n, n, []
    while i > 0 and j > 0:
        offs.append(abs(i - j))
        step = np.argmin([Dm[i - 1, j - 1], Dm[i - 1, j], Dm[i, j - 1]])
        i, j = (i - 1, j - 1) if step == 0 else ((i - 1, j) if step == 1 else (i, j - 1))
    dt = config.EPOCH_MS / config.N_SAMPLES
    return np.array([np.sqrt(Dm[n, n] / len(offs)), np.mean(offs) * dt, np.max(offs) * dt])


# ---------------------------------------------------------------- C6: elastic SRVF (closest prior art)
def c6_srvf(mR, mL):
    """[amplitude distance Dy, phase distance Dx] from elastic (SRVF) registration of the two eyes."""
    try:
        from fdasrsf.utility_functions import elastic_distance
    except ImportError as e:
        raise SystemExit("C6 is a mandatory comparator (plan §6): pip install fdasrsf") from e
    t = np.linspace(0.0, 1.0, len(mR))
    dy, dx = elastic_distance(np.asarray(mR, float), np.asarray(mL, float), t)
    return np.array([float(dy), float(dx)])


# ---------------------------------------------------------------- BEAM B1 features (S3 only)
def b1_features(w):
    c = components(w)
    f = [c[k] for k in _AMP_KEYS + _LAT_KEYS]
    f += [np.sqrt(np.mean(w ** 2)), np.sum(np.abs(np.diff(w)))]
    freqs, pxx = welch(w, fs=config.FS_HZ, nperseg=128)
    bands = [np.trapezoid(pxx[(freqs >= lo) & (freqs < hi)], freqs[(freqs >= lo) & (freqs < hi)])
             for lo, hi in ((1, 10), (10, 20), (20, 40), (40, 100))]
    tot = sum(bands) + 1e-12
    return np.array(f + bands + [b / tot for b in bands])


# ---------------------------------------------------------------- neural comparators C3 / C4
def _encoder(in_ch, emb):
    import torch.nn as nn
    return nn.Sequential(
        nn.Conv1d(in_ch, 16, 9, stride=2, padding=4), nn.ReLU(), nn.BatchNorm1d(16),
        nn.Conv1d(16, 32, 9, stride=2, padding=4), nn.ReLU(), nn.BatchNorm1d(32),
        nn.Conv1d(32, 32, 9, stride=2, padding=4), nn.ReLU(),
        nn.AdaptiveAvgPool1d(4), nn.Flatten(), nn.Linear(32 * 4, emb))


def make_siamese(seed, emb=32):
    """C3: shared encoder per eye, head on [e_R - e_L, |e_R - e_L|] (plan §6). Input (B, 2, N)."""
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)

    class Siamese(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = _encoder(1, emb)
            self.head = nn.Sequential(nn.Linear(2 * emb, 32), nn.ReLU(), nn.Dropout(0.3),
                                      nn.Linear(32, 1))

        def forward(self, x):
            d = self.enc(x[:, :1]) - self.enc(x[:, 1:2])
            return self.head(torch.cat([d, d.abs()], dim=1))

    return Siamese()


def make_stacked_cnn(seed, in_ch=2 * config.K_MAX):
    """C4 (= BEAM B2+): CNN over all phases of both eyes stacked as channels."""
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    return nn.Sequential(_encoder(in_ch, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 1))


GPU_HELP = "GPU for C3/C4: 0, 1, ..., a list such as 0,1 (seeds alternate over the list), or cpu; default: first GPU"


def set_gpu(sel):
    """Store the --gpu choice in the environment so joblib worker processes inherit it."""
    if sel is not None:
        os.environ["PERG_GPU"] = str(sel)


def torch_device(seed):
    """Device from PERG_GPU (see GPU_HELP). Unset -> 'cuda' if available, else 'cpu'."""
    import torch
    sel = os.environ.get("PERG_GPU", "").strip().lower()
    if sel == "cpu" or not torch.cuda.is_available():
        return "cpu"
    if not sel:
        return "cuda"
    ids = [int(s) for s in sel.split(",")]
    bad = [i for i in ids if i >= torch.cuda.device_count()]
    if bad:
        raise SystemExit(f"--gpu {sel}: GPU {bad} not found ({torch.cuda.device_count()} visible)")
    return f"cuda:{ids[seed % len(ids)]}"


def train_torch_classifier(model, X, y, seed, epochs=60, lr=1e-3):
    """X: (n, C, N); returns predict(Xnew) -> probabilities. Fixed recipe (no inner tuning)."""
    import torch
    torch.manual_seed(seed)
    dev = torch_device(seed)
    model = model.to(dev)
    Xt = torch.as_tensor(X, dtype=torch.float32, device=dev)
    yt = torch.as_tensor(y, dtype=torch.float32, device=dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    pos_w = torch.tensor([(len(y) - y.sum()) / max(y.sum(), 1)], device=dev, dtype=torch.float32)
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=pos_w)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(Xt), device=dev)
        for i in range(0, len(Xt), 32):
            ix = perm[i:i + 32]
            if len(ix) < 2:                       # BatchNorm needs >1 sample
                continue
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
