# Copyright (c) 2026 Hoang Nhut Huynh
# Author: Hoang Nhut Huynh
# PERG-IOBA morphology models (BEAM-PERG and IOTA). Released under the MIT License.
"""BEAM-PERG frozen configuration.

Every constant here mirrors the pre-specified study plan
(v1.0, 2026-11-23).
Changing any value after the plan freeze is a protocol deviation.
"""
from dataclasses import dataclass, field, asdict
import os
from pathlib import Path

# ---------------------------------------------------------------- paths
CODE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = CODE_DIR.parent                       # beam_perg/
# PERG-IOBA v1.0.0 from PhysioNet; override the location with the PERG_IOBA_DIR environment variable.
DATASET_DIR = Path(os.environ.get("PERG_IOBA_DIR", PROJECT_DIR.parent / "data" / (
    "a-comprehensive-dataset-of-pattern-electroretinograms-for-ocular-"
    "electrophysiology-research-the-perg-ioba-dataset-1.0.0")))
CSV_DIR = DATASET_DIR / "csv"
RESULTS_DIR = PROJECT_DIR / "results"               # all numeric outputs (JSON/CSV/NPZ)
FIGS_DIR = RESULTS_DIR / "figs"                     # only written when --figures is passed

# ---------------------------------------------------------------- signal constants (plan §2)
FS_HZ = 1000.0 / 0.6          # ~1666.7 Hz
N_SAMPLES = 255               # 150 ms epoch
EPOCH_MS = 150.0
BANDPASS_HZ = (1.0, 100.0)    # ISCEV recording band, applied inside the simulator

# ---------------------------------------------------------------- exclusion rules (plan §3, fixed)
PHASE_FLATLINE_SD_UV = 0.05   # phase excluded iff SD < this
PHASE_SATURATION_UV = 100.0   # phase excluded iff any |value| > this

# ---------------------------------------------------------------- splits / evaluation (plan §4–5)
SEED_PILOT = 20261123         # pilot-set draw
N_PILOT = 20                  # 10 Normal / 10 Abnormal, patients excluded from primary eval
CV_SEEDS = list(range(1, 11)) # 10 repetitions
N_OUTER_FOLDS = 5
N_INNER_FOLDS = 5
TUNING_BUDGET = 50            # max hyperparameter configs per inner loop (all methods)
N_BOOTSTRAP = 10_000          # paired patient-level bootstrap
ALPHA = 0.05
NONINFERIORITY_DELTA = 0.02   # H1b margin
ECE_BINS = 15

# six one-vs-healthy tasks (normalized labels), per Aygün 2026 (plan §2)
HEALTHY_LABEL = "normal"
OVH_TASKS = [
    "retinitis pigmentosa",
    "macular dystrophy",
    "stargardt disease",
    "cone-rod dystrophy",
    "chorioretinopathy birdshot type",
    "inherited optic atrophy",
]

# ---------------------------------------------------------------- simulator / NPE
N_TRAIN_SIMS = 200_000        # NPE training simulations (learning-curve script may subsample)
N_POSTERIOR_SAMPLES = 1_000   # samples drawn per record at inference
SBC_N_DATASETS = 500
SBC_N_POSTERIOR = 250
MAX_PHASES = 3                # simulate K in {1..MAX_PHASES}; real records with more use first 3 + mask note
PARAM_NAMES = [               # per-eye mechanistic parameters (10) — simulator v1.1
    "log_aN",    # inner-retina early negative gain  (-> N35)
    "log_aB",    # bipolar/distal gain               (-> P50, ~30% share prior)
    "log_aS",    # RGC spiking gain                  (-> N95, TTX-abolished)
    "log_tauN",  # early kernel time constant
    "log_tauB",  # bipolar kernel time constant
    "log_tauS",  # spiking kernel time constant
    "dS_ms",     # spiking conduction delay
    "gamma",     # rectification exponent (frequency-doubling source)
    "kappa",     # optical blur / contrast attenuation (logMAR link, plan §C5)
    "d0_ms",     # global response latency (phototransduction delay) — added in simulator v1.1
]
PARAM_DIM = len(PARAM_NAMES)  # z and Delta each have this dim -> theta dim = 2*PARAM_DIM


@dataclass
class AblationFlags:
    """Plan §7. All False = full BEAM-PERG. Set exactly one True per ablation run."""
    a1_phenomenological_simulator: bool = False  # 3-bump simulator, same dim
    a2_no_equivariance: bool = False             # plain concat encoder, no eye-swap augmentation
    a3_mean_phase_only: bool = False             # collapse replicate phases to their mean
    a4_no_hierarchy: bool = False                # per-eye independent inference (no z/Delta split)
    a5_homoscedastic_noise: bool = False         # global sigma instead of per-record replicate sigma
    a6_point_estimate_features: bool = False     # classifier on posterior mean only
    a7_fixed_kappa: bool = False                 # kappa pinned to 0 in prior

    def tag(self) -> str:
        on = [k for k, v in asdict(self).items() if v]
        return "full" if not on else "+".join(on)


DEFAULT_FLAGS = AblationFlags()
