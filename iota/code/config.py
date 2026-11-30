# Copyright (c) 2026 Hoang Nhut Huynh
# Author: Hoang Nhut Huynh
# PERG-IOBA morphology models (BEAM-PERG and IOTA). Released under the MIT License.
"""IOTA frozen configuration.

Every constant mirrors the pre-specified IOTA study plan (v1.0, 2026-11-23).
Changing a value after the plan freeze is a protocol deviation.
"""
import os
from pathlib import Path

# ---------------------------------------------------------------- paths
CODE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = CODE_DIR.parent                                  # iota/
# PERG-IOBA v1.0.0 from PhysioNet; override the location with the PERG_IOBA_DIR environment variable.
DATASET_DIR = Path(os.environ.get("PERG_IOBA_DIR", PROJECT_DIR.parent / "data" / (
    "a-comprehensive-dataset-of-pattern-electroretinograms-for-ocular-"
    "electrophysiology-research-the-perg-ioba-dataset-1.0.0")))
CSV_DIR = DATASET_DIR / "csv"
RESULTS_DIR = PROJECT_DIR / "results"                          # numeric outputs (JSON/CSV)
FIGS_DIR = RESULTS_DIR / "figs"                                # only with --figures
BEAM_PILOT_IDS = PROJECT_DIR.parent / "beam_perg" / "results" / "prep" / "pilot_ids.txt"

# ---------------------------------------------------------------- signal (plan §2)
FS_HZ = 1000.0 / 0.6
N_SAMPLES = 255
EPOCH_MS = 150.0
K_MAX = 3                     # phases used by the stacked-CNN comparator C4

# ---------------------------------------------------------------- exclusion (plan §3, same as BEAM §3.2)
PHASE_FLATLINE_SD_UV = 0.05
PHASE_SATURATION_UV = 100.0

# ---------------------------------------------------------------- pilot / CV / stats (plan §2, §5, §9)
SEED_PILOT = 20261123         # same pilot ids as BEAM (asserted in 00_prep)
N_PILOT = 20
CV_SEEDS = list(range(1, 11))
N_OUTER_FOLDS = 5
N_INNER_FOLDS = 5
TUNING_BUDGET = 50
N_BOOTSTRAP = 10_000
ALPHA = 0.05
NONINFERIORITY_DELTA = 0.02   # H1b
ECE_BINS = 15

# ---------------------------------------------------------------- labels (plan §2, §5)
VA_ASYM_THRESHOLD = 0.2       # logMAR, 2 lines — clinical convention, not data-chosen
HEALTHY_LABEL = "normal"
OVH_TASKS = [
    "retinitis pigmentosa",
    "macular dystrophy",
    "stargardt disease",
    "cone-rod dystrophy",
    "chorioretinopathy birdshot type",
    "inherited optic atrophy",
]
# S6 diagnosis families (pre-specified keyword rules; macular checked first)
MACULAR_KEYWORDS = ("macul", "stargardt", "central serous", "foveal")
OPTIC_KEYWORDS = ("optic", "neuropathy", "neuritis", "chiasm")
WIN_P50_MS = (35.0, 65.0)
WIN_N95_MS = (70.0, 130.0)

# ---------------------------------------------------------------- measurement model (plan §4.1, from BEAM pilot)
DRIFT_DEGREE = 2

# ---------------------------------------------------------------- operator estimator (plan §4.2–4.4)
HPARAM_M_GRID = (4, 6, 8, 10)
HPARAM_LAMBDA_GRID = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2)   # extended down after synthetic test v2 (Deviation log)
COEF_BOUND_ALPHA = 2.0        # log-gain coefficient box (gain x0.14 .. x7.4)
COEF_BOUND_BETA = 1.5         # log-warp-rate coefficient box
MAXITER = 2000
FTOL = 1e-14                  # tight: minimizer must not depend on round-off (test T3)
GTOL = 1e-10
# estimator-level ablations (A1 and A7 reuse the full estimate; they differ in features)
ESTIMATOR_VARIANTS = ("full", "a2_one_way", "a3_warp_only", "a4_gain_only",
                      "a5_mean_phase_only", "a6_no_detrend")

# ---------------------------------------------------------------- comparators (plan §6)
DTW_BAND = 25                 # samples (~15 ms) Sakoe-Chiba band for C5

# ---------------------------------------------------------------- ground truth (plan §8)
G1_LEVELS = (0.1, 0.2, 0.3, 0.5, 0.8)   # x median ||v|| of the phantom source records
G1_H2_LEVEL_INDEX = 2                    # level 3/5 -> H2 threshold
G1_H2_MIN_CORR = 0.8
G2_GAINS = (0.5, 0.7, 1.4, 2.0)
G2_FIELD_AMP = 0.2            # +-20% smooth common gain field
G2_SHIFTS_MS = (-3.0, 3.0)
G2_STRETCHES = (0.95, 1.05)
G2_EXACT_TOL = 1e-3           # |dp| bound for Proposition 1
G3_NOTCH_WIDTH_MS = 10.0
G3_NOTCH_CENTER_RANGE_MS = (30.0, 120.0)
G3_OSC_AMP_UV = 0.4
G3_OSC_FREQ_PER_MS = 0.12
G3_NOISE_FACTOR = 2.0
G3_MIN_AUROC = 0.8
