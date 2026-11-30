# Copyright (c) 2026 Hoang Nhut Huynh
# Author: Hoang Nhut Huynh
# PERG-IOBA morphology models (BEAM-PERG and IOTA). Released under the MIT License.
"""BEAM-PERG forward model v1.2 (pilot revision 2/2 — last allowed; freeze as git tag simulator-v1.0).

v1.1 (revision 1): continuous interpolated delays (dS was np.roll-rounded, zero gradient);
global latency d0_ms; prior from results/pilot/prior_calibrated.json (pilot-only empirical Bayes).
v1.2 (revision 2): measurement model matched to the recordings —
  (a) zero reference at t=0: every recorded phase has first sample exactly 0, so y <- y - y[0];
  (b) per-phase baseline drift: Legendre degree-2 nuisance (not part of theta; the NPE
      marginalizes it). Pilot raw data show sustained offsets of -14 to +20 uV at 150 ms
      (e.g. 0283 RE, 0035 LE) that a 1-100 Hz band-limited PERG cannot produce.

Mechanistic 3-compartment cascade (plan: C1):
  stimulus contrast transient s(t)
    -> rectification phi_gamma(x) = max(x,0)^gamma            (frequency-doubling source)
    -> bipolar/distal pathway   u_B = h(tauB) * phi(s)        (+, -> P50)
    -> RGC spiking pathway      u_S = h(tauS) * u_B, delay dS (-, -> N95; TTX-abolished)
    -> early inner-retina       u_N = h(tauN) * phi(s)        (-, -> N35)
  r(t) = aB*u_B - aS*u_S - aN*u_N, attenuated by exp(-kappa) (optical blur / logMAR link)
  y    = bandpass_{1-100Hz}(r) + AR(1) noise, per-phase i.i.d. given the record.

Hierarchy (plan: C2/C3): theta = (z, Delta); eye params theta_RE = z + Delta/2, theta_LE = z - Delta/2.
Also provides: phenomenological alternative (ablation A1), mismatch generators G1 (plan §8),
and phantom injection G2.
"""
import json

import numpy as np
from scipy.signal import butter, filtfilt

import config

SIMULATOR_VERSION = "v1.2"
T = np.arange(config.N_SAMPLES) * (config.EPOCH_MS / config.N_SAMPLES)  # ms
_B, _A = butter(2, [f / (config.FS_HZ / 2) for f in config.BANDPASS_HZ], btype="band")

# Default (literature-anchored) prior over per-eye params z, order = config.PARAM_NAMES.
# Used directly by 01_pilot_ppc (widened) to fit the pilot; never overwritten in code.
DEFAULT_PRIOR_MEAN = np.array([0.3, 1.1, 0.9, np.log(8.0), np.log(14.0), np.log(30.0),
                               25.0, 1.5, 0.3, 10.0])
DEFAULT_PRIOR_STD = np.array([0.5, 0.5, 0.5, 0.3, 0.3, 0.3, 8.0, 0.4, 0.3, 8.0])
# Physiological box (Deviation D4, numerical guard): gains 0.05-55 uV scale, kernel taus
# 1-80 ms, delays within the 150 ms epoch, rectification exponent 0.3-4, blur 0-3.
# Inside the box the model is unchanged; outside it parameters are clipped (no overflow).
PARAM_LO = np.array([-3.0, -3.0, -3.0, np.log(1.0), np.log(1.0), np.log(1.0), 0.0, 0.3, 0.0, 0.0])
PARAM_HI = np.array([4.0, 4.0, 4.0, np.log(80.0), np.log(80.0), np.log(80.0), 60.0, 4.0, 3.0, 40.0])
PRIOR_FILE = config.RESULTS_DIR / "pilot" / "prior_calibrated.json"


DRIFT_DEGREE = 2                                   # frozen (v1.2)
DEFAULT_DRIFT_STD = np.array([5.0, 5.0])           # uV per Legendre coefficient (P1, P2)


def _load_prior():
    """Calibrated prior if 01_pilot_ppc produced one for this version, else defaults.
    Returns (mean, std, drift_std, source)."""
    if PRIOR_FILE.exists():
        p = json.loads(PRIOR_FILE.read_text(encoding="utf-8"))
        if p.get("param_names") == config.PARAM_NAMES and "drift_std" in p:
            return (np.array(p["mean"]), np.array(p["std"]), np.array(p["drift_std"]),
                    str(PRIOR_FILE))
    return (DEFAULT_PRIOR_MEAN.copy(), DEFAULT_PRIOR_STD.copy(), DEFAULT_DRIFT_STD.copy(),
            "default")


PRIOR_MEAN, PRIOR_STD, DRIFT_STD, PRIOR_SOURCE = _load_prior()
DELTA_STD = 0.25 * PRIOR_STD   # inter-eye asymmetry scale

_X = 2.0 * np.arange(config.N_SAMPLES) / (config.N_SAMPLES - 1) - 1.0
DRIFT_BASIS = np.stack([_X, 0.5 * (3 * _X ** 2 - 1)], axis=1)[:, :DRIFT_DEGREE]   # (N, deg)
DRIFT_BASIS_ZR = DRIFT_BASIS - DRIFT_BASIS[0]       # zero-referenced at t=0


def zero_ref(y):
    """Recording convention: each phase is referenced to its first sample (y[0] == 0)."""
    return y - y[..., :1]
SIGMA_LOGNORM = (np.log(1.5), 0.6)  # per-record noise sd prior (uV), lognormal


def _gamma_kernel(tau_ms, n=3):
    t = T
    h = (t / tau_ms) ** (n - 1) * np.exp(-t / tau_ms)
    s = h.sum()
    return h / s if s > 0 else h


def _stimulus():
    """Contrast transient of one pattern reversal: biphasic unit pulse."""
    tau = 5.0
    s = (T / tau) * np.exp(1 - T / tau)
    return s / np.max(s)


_S = _stimulus()


def _delay(x, d_ms):
    """Causal delay by d_ms with linear interpolation (differentiable in d); zeros before onset."""
    return np.interp(T - float(d_ms), T, x, left=0.0)


def perg_waveform(theta_eye):
    """Noise-free r(t) for one eye. theta_eye follows config.PARAM_NAMES."""
    log_aN, log_aB, log_aS, log_tN, log_tB, log_tS, dS, gamma, kappa, d0 = np.clip(
        theta_eye, PARAM_LO, PARAM_HI)
    drive = np.maximum(_S, 0.0) ** gamma * np.exp(-max(float(kappa), 0.0))
    drive = _delay(drive, d0)                                  # global (phototransduction) latency
    uB = np.convolve(drive, _gamma_kernel(np.exp(log_tB)))[: config.N_SAMPLES]
    uN = np.convolve(drive, _gamma_kernel(np.exp(log_tN)))[: config.N_SAMPLES]
    uS = _delay(np.convolve(uB, _gamma_kernel(np.exp(log_tS)))[: config.N_SAMPLES], dS)
    r = np.exp(log_aB) * uB - np.exp(log_aS) * uS - np.exp(log_aN) * uN
    return filtfilt(_B, _A, r).astype(np.float32)


def phenomenological_waveform(theta_eye):
    """Ablation A1: 3 Gaussian bumps, same parameter count/meaning of slots."""
    log_aN, log_aB, log_aS, log_w1, log_w2, log_w3, dS, _gamma, kappa, d0 = np.clip(
        theta_eye, PARAM_LO, PARAM_HI)
    att = np.exp(-max(float(kappa), 0.0))
    bump = lambda a, mu, w: a * np.exp(-0.5 * ((T - mu) / w) ** 2)
    r = (-bump(np.exp(log_aN), 25.0 + float(d0), np.exp(log_w1))
         + bump(np.exp(log_aB), 40.0 + float(d0), np.exp(log_w2))
         - bump(np.exp(log_aS), 60.0 + float(d0) + float(dS), np.exp(log_w3))) * att
    return filtfilt(_B, _A, r).astype(np.float32)


def _ar1(rng, n, sigma, phi=0.6):
    e = rng.normal(0, sigma * np.sqrt(1 - phi ** 2), n)
    out = np.empty(n, np.float32)
    acc = 0.0
    for i in range(n):
        acc = phi * acc + e[i]
        out[i] = acc
    return out


def sample_theta(rng, n, flags=config.DEFAULT_FLAGS):
    """Sample (z, Delta) -> theta array (n, 2*PARAM_DIM)."""
    z = rng.normal(PRIOR_MEAN, PRIOR_STD, size=(n, config.PARAM_DIM))
    d = rng.normal(0.0, DELTA_STD, size=(n, config.PARAM_DIM))
    if flags.a7_fixed_kappa:
        z[:, 8] = 0.0
        d[:, 8] = 0.0
    if flags.a4_no_hierarchy:
        d[:] = 0.0
    return np.concatenate([z, d], axis=1).astype(np.float32)


def simulate(theta, rng, flags=config.DEFAULT_FLAGS, n_phases=None, generator="g0"):
    """theta (2*PARAM_DIM,) -> dict with x (2, K, 255), mask, sigma per eye.

    generator: g0 | g1_low | g1_medium | g1_high  (plan §8 mismatch levels, fixed).
    """
    z, delta = theta[: config.PARAM_DIM], theta[config.PARAM_DIM:]
    wave_fn = phenomenological_waveform if flags.a1_phenomenological_simulator else perg_waveform
    K = int(n_phases) if n_phases else int(rng.integers(1, config.MAX_PHASES + 1))
    sigma = float(np.exp(rng.normal(*config_sigma())))
    x = np.zeros((2, config.MAX_PHASES, config.N_SAMPLES), np.float32)
    mask = np.zeros((2, config.MAX_PHASES), np.float32)
    sig_eff = {"g0": sigma, "g1_low": sigma, "g1_medium": sigma, "g1_high": sigma}[generator]
    for e in range(2):                               # e=0: RE = z + D/2, e=1: LE = z - D/2
        th = z + (delta / 2 if e == 0 else -delta / 2)
        r = _apply_mismatch_waveform(th, wave_fn, generator, rng)
        for k in range(K):
            gain = 1.0
            if generator in ("g1_medium", "g1_high"):
                gain = 1.0 + rng.uniform(-0.2, 0.2)   # within-session electrode gain drift
            noise = _mismatch_noise(rng, sig_eff, generator)
            drift = DRIFT_BASIS @ rng.normal(0.0, DRIFT_STD)   # per-phase nuisance (v1.2)
            xx = gain * r + drift + noise
            if generator == "g1_high":
                jit = int(rng.integers(-3, 4))        # trigger jitter +-3 samples
                xx = np.roll(xx, jit)
            x[e, k] = zero_ref(xx)                    # recording zero reference (v1.2)
            mask[e, k] = 1.0
    return {"x": x, "mask": mask, "sigma": sigma, "theta": theta}


def config_sigma():
    return SIGMA_LOGNORM


def _apply_mismatch_waveform(th, wave_fn, generator, rng):
    r = wave_fn(th)
    if generator in ("g1_low", "g1_medium", "g1_high"):
        # softplus rectification family instead of power law (shape perturbation)
        r = r * (1.0 + 0.05 * np.tanh(T / 50.0))
    if generator in ("g1_medium", "g1_high"):
        # oscillatory-potential component absent from the simulator
        r = r + 0.4 * np.sin(2 * np.pi * 0.12 * T) * np.exp(-T / 60.0)
    return r.astype(np.float32)


def _mismatch_noise(rng, sigma, generator):
    if generator == "g0":
        return _ar1(rng, config.N_SAMPLES, sigma, phi=0.6)
    if generator == "g1_low":          # AR(2) instead of AR(1)
        e = rng.normal(0, sigma, config.N_SAMPLES + 2)
        out = np.copy(e)
        for i in range(2, len(out)):
            out[i] = 0.5 * out[i - 1] + 0.2 * out[i - 2] + e[i]
        return (out[2:] * 0.8).astype(np.float32)
    # medium/high: 1/f coloured noise
    f = np.fft.rfftfreq(config.N_SAMPLES, d=1 / config.FS_HZ)
    spec = (rng.normal(size=f.shape) + 1j * rng.normal(size=f.shape)) / np.maximum(f, 1.0) ** 0.5
    n = np.fft.irfft(spec, n=config.N_SAMPLES)
    return (sigma * n / (np.std(n) + 1e-9)).astype(np.float32)


def phantom_inject(phases_eye: np.ndarray, effect: str, level: float, rng):
    """G2 semi-synthetic phantom (plan §8): real Normal replicates + known parameter effect.

    effect: 'optic' (scale late negative window, ~N95/aS) or 'macular' (scale P50 window, ~aB).
    level in (0,1]: fractional reduction. Residual (real noise) is preserved.
    """
    mean = phases_eye.mean(axis=0)
    resid = phases_eye - mean
    w = np.zeros(config.N_SAMPLES)
    lo, hi = (70, 130) if effect == "optic" else (35, 65)   # ms windows, fixed
    idx = (T >= lo) & (T <= hi)
    w[idx] = np.hanning(idx.sum())
    injected_mean = mean * (1.0 - level * w)
    return (injected_mean[None, :] + resid).astype(np.float32)
