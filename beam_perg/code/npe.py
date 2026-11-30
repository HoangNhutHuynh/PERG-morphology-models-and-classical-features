# Copyright (c) 2026 Hoang Nhut Huynh
# Author: Hoang Nhut Huynh
# PERG-IOBA morphology models (BEAM-PERG and IOTA). Released under the MIT License.
"""Equivariant hierarchical NPE for BEAM-PERG (plan: C2/C3; ablations A2/A3/A5 via flags).

Encoder: per-phase 1D-CNN -> masked DeepSets mean over phases (S_K exchangeability)
         -> eye embeddings (shared weights) -> symmetric/antisymmetric combination
         [e_RE + e_LE, e_RE - e_LE] (+ per-eye sigma_hat unless A5).
Z2 equivariance: eye swap maps (z, Delta) -> (z, -Delta) and flips the antisymmetric
features; enforced by weight sharing + eye-swap augmentation during training.
Density estimator: MAF via the `sbi` package (SNPE-C). The flow is a tool, not a claim.
"""
import numpy as np
import torch
import torch.nn as nn

import config


class PhaseSetEncoder(nn.Module):
    def __init__(self, emb_dim=64, flags=config.DEFAULT_FLAGS):
        super().__init__()
        self.flags = flags
        self.conv = nn.Sequential(
            nn.Conv1d(1, 16, 9, stride=2, padding=4), nn.GELU(),
            nn.Conv1d(16, 32, 9, stride=2, padding=4), nn.GELU(),
            nn.Conv1d(32, 32, 9, stride=2, padding=4), nn.GELU(),
            nn.AdaptiveAvgPool1d(8), nn.Flatten(),
            nn.Linear(32 * 8, emb_dim),
        )
        in_dim = 2 * emb_dim + (0 if flags.a5_homoscedastic_noise else 2)
        self.head = nn.Sequential(nn.Linear(in_dim, 128), nn.GELU(), nn.Linear(128, 128))
        self.out_dim = 128

    def _encode_eye(self, x_eye, mask_eye):
        # x_eye: (B, K, 255), mask_eye: (B, K)
        B, K, N = x_eye.shape
        if self.flags.a3_mean_phase_only:
            m = mask_eye.unsqueeze(-1)
            x_eye = (x_eye * m).sum(1, keepdim=True) / m.sum(1, keepdim=True).clamp(min=1)
            mask_eye = torch.ones(B, 1, device=x_eye.device)
            K = 1
        e = self.conv(x_eye.reshape(B * K, 1, N)).reshape(B, K, -1)
        m = mask_eye.unsqueeze(-1)
        return (e * m).sum(1) / m.sum(1).clamp(min=1)            # masked DeepSets mean

    def forward(self, x_flat):
        """x_flat packs (x, mask, sigma): shape (B, 2*Kmax*255 + 2*Kmax + 2). See pack_x."""
        B = x_flat.shape[0]
        Km, N = config.MAX_PHASES, config.N_SAMPLES
        x = x_flat[:, : 2 * Km * N].reshape(B, 2, Km, N)
        mask = x_flat[:, 2 * Km * N: 2 * Km * N + 2 * Km].reshape(B, 2, Km)
        sigma = x_flat[:, -2:]
        eR = self._encode_eye(x[:, 0], mask[:, 0])
        eL = self._encode_eye(x[:, 1], mask[:, 1])
        if self.flags.a2_no_equivariance:
            feat = torch.cat([eR, eL], dim=1)                    # plain concat (ablation)
        else:
            feat = torch.cat([eR + eL, eR - eL], dim=1)          # sym + antisym
        if not self.flags.a5_homoscedastic_noise:
            feat = torch.cat([feat, torch.log(sigma.clamp(min=1e-3))], dim=1)
        return self.head(feat)


def pack_x(sim_out):
    """simulator.simulate output -> flat float32 vector consumed by PhaseSetEncoder."""
    x = sim_out["x"].reshape(-1)
    mask = sim_out["mask"].reshape(-1)
    sig = np.array([sim_out["sigma"], sim_out["sigma"]], np.float32)
    return np.concatenate([x, mask, sig]).astype(np.float32)


def pack_real(phases, sigma_re, sigma_le):
    """Real record (data.load_record output) -> same flat layout. Uses first MAX_PHASES phases."""
    Km, N = config.MAX_PHASES, config.N_SAMPLES
    x = np.zeros((2, Km, N), np.float32)
    mask = np.zeros((2, Km), np.float32)
    for e, eye in enumerate(("RE", "LE")):
        k = min(phases[eye].shape[0], Km)
        if k:
            x[e, :k] = phases[eye][:k]
            mask[e, :k] = 1.0
    sig = np.array([sigma_re, sigma_le], np.float32)
    return np.concatenate([x.reshape(-1), mask.reshape(-1), sig]).astype(np.float32)


def eye_swap(x_flat, theta):
    """Augmentation enforcing Z2 equivariance: swap eyes in x, negate Delta in theta."""
    Km, N = config.MAX_PHASES, config.N_SAMPLES
    x = x_flat[:, : 2 * Km * N].reshape(-1, 2, Km, N).flip(1).reshape(-1, 2 * Km * N)
    mask = x_flat[:, 2 * Km * N: 2 * Km * N + 2 * Km].reshape(-1, 2, Km).flip(1).reshape(-1, 2 * Km)
    sig = x_flat[:, -2:].flip(1)
    th = theta.clone()
    th[:, config.PARAM_DIM:] = -th[:, config.PARAM_DIM:]
    return torch.cat([x, mask, sig], dim=1), th


def build_prior():
    from simulator import PRIOR_MEAN, PRIOR_STD, DELTA_STD
    loc = torch.tensor(np.concatenate([PRIOR_MEAN, np.zeros(config.PARAM_DIM)]), dtype=torch.float32)
    scale = torch.tensor(np.concatenate([PRIOR_STD, DELTA_STD]), dtype=torch.float32)
    return torch.distributions.Independent(torch.distributions.Normal(loc, scale), 1)


def train_npe(theta_np, x_np, flags=config.DEFAULT_FLAGS, device="cpu", max_epochs=200):
    """Train SNPE-C with the equivariant embedding net. Returns (posterior, inference)."""
    from sbi.inference import SNPE
    from sbi.utils import posterior_nn

    theta = torch.as_tensor(theta_np, dtype=torch.float32)
    x = torch.as_tensor(x_np, dtype=torch.float32)
    if not flags.a2_no_equivariance:                 # equivariance augmentation
        x_sw, th_sw = eye_swap(x, theta)
        x = torch.cat([x, x_sw])
        theta = torch.cat([theta, th_sw])
    net = posterior_nn(model="maf", embedding_net=PhaseSetEncoder(flags=flags),
                       hidden_features=64, num_transforms=5)
    inference = SNPE(prior=build_prior(), density_estimator=net, device=device)
    inference.append_simulations(theta, x)
    inference.train(max_num_epochs=max_epochs, show_train_summary=True)
    return inference.build_posterior(), inference
