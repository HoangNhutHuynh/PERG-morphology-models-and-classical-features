# PERG-IOBA morphology models: BEAM-PERG and IOTA

Code accompanying the manuscript

> **Mechanistic and inter-ocular models of the pattern electroretinogram do not improve on classical features in a public dataset**
> (under review at *Biomedical Signal Processing and Control*).

Code author: **Hoang Nhut Huynh**

![Graphical abstract](graphical_abstract/graphical_abstract.png)

## Summary

Two new morphology-dependent methods were tested on the public PERG-IOBA dataset (336 records, 304 patients), each against decision rules fixed before its primary outcomes were computed:

- **BEAM-PERG**, a mechanistic three-pathway generative model of the PERG designed for simulation-based inference. Only its pilot gate (posterior predictive check on 20 pilot records) was evaluated; it failed in 12 of 20 records, including 8 of 10 normal records, and the study stopped under its pre-specified rule.
- **IOTA**, an inter-ocular transfer operator that maps one eye's response onto the other's. It failed its pilot gate (held-out error ratio 1.51) and, by an author decision taken before any primary result was seen, was still run through the primary analysis. It did not exceed six comparators for detecting visual-acuity asymmetry (AUROC 0.635 versus 0.555 to 0.659), and adding it to classical features did not improve the macro-average AUROC in six disease-versus-healthy tasks.

A label-free census showed that 42.9% of records have a worse eye whose replicate-averaged SNR is below 2.

## Repository layout

```
beam_perg/
  code/        BEAM-PERG simulator, pilot posterior predictive check, NPE pipeline
  results/     numeric outputs of the steps that were run (prep, pilot), JSON/CSV/TXT
iota/
  code/        IOTA operator, comparators C1 to C6, nested CV, phantoms, SNR analyses
  results/     numeric outputs (JSON/CSV/TXT) for every reported number
data/          place the PERG-IOBA dataset here (not included, see data/README.md)
graphical_abstract/
```

Every script writes numeric outputs with reproducibility metadata (timestamp, Python and package versions, git commit, seed, configuration). Figures are produced only by the plotting scripts or when `--figures` is passed; figure files are not included in this repository.

## Installation

```bash
conda create -n perg python=3.11 -y
conda activate perg
pip install -r requirements.txt
```

`fdasrsf` is required for comparator C6 (elastic SRVF distance). `sbi` is needed only for the BEAM-PERG NPE steps (02 to 06), which were not run because the pilot gate failed.

## Data

Download PERG-IOBA v1.0.0 from PhysioNet (https://doi.org/10.13026/d24m-w054) and see `data/README.md`. The dataset location can also be set with the environment variable `PERG_IOBA_DIR`.

## Running

All commands are run from the corresponding `code/` folder.

### BEAM-PERG

| Step | Command | Output |
|---|---|---|
| 00 | `python 00_prep_data.py` | cohort, patient clusters, pilot ids (seed 20261123), per-eye noise estimates |
| 01 | `python 01_pilot_ppc.py` | pilot posterior predictive check (`results/pilot/`) |
| 02 to 06 | `02_train_npe.py`, `03_sbc_g0_g1.py`, `04_infer_real.py`, `05_cv_eval.py`, `06_phantom_g2.py` | planned NPE pipeline; not run, because the pilot gate failed |

`results/pilot_v1_rejected`, `pilot_v1.1_rejected` and `pilot_v1.2_preD5` keep the outputs of the earlier simulator versions and of the check before the post hoc drift correction described in the paper.

### IOTA

| Step | Command | Purpose |
|---|---|---|
| T | `python test_iota_op.py` | unit tests on synthetic signals |
| 00 | `python 00_prep.py` | cohort preparation (pilot ids identical to BEAM-PERG, asserted) |
| 01 | `python 01_select_hparams.py` | label-free hyperparameter selection on the pilot only; frozen afterwards (`iota-v1.0`) |
| 02 | `python 02_estimate_operators.py` | operator estimation for every record |
| 03 | `python 03_phantom.py` | semi-synthetic phantoms (G1, G3) |
| 04 | `python 04_cv_eval.py` | primary analysis, ablations and secondary analyses S1 to S8 (patient-grouped nested CV, 10 seeds) |
| 05 | `python 05_invariance_g2.py` | invariance experiment (G2) |
| 06 | `python 06_localization_s6.py` | temporal localization (S6) |
| 07 | `python 07_snr_census.py` | label-free SNR census |
| 08 | `python 08_g2_normalized.py` | G2 normalized by prediction spread |
| 10 | `python 10_lag_vs_snr.py` | inter-phase latency versus SNR |
| 11 | `python 11_calibration.py` | calibration data |
| 13, 19 | `python 13_snr_dose_response.py --subset all --noise-seed N`, then `python 19_dose_aggregate.py --subset all` | noise-injection dose-response (exploratory) |
| 14 to 18 | `14_extra_baselines.py` to `18_phantom_lambda.py` | additional baselines, census sensitivity, stratum case mix, intervals, phantom penalties |
| 20 | `python 20_perm_rank_check.py` | rank-scale check of the sign-flip permutation |
| 21 | `python 21_snr_decomposition.py` | amplitude and noise parts of the SNR-only model |
| 22 | `python 22_s3_amplitude.py` | amplitude baseline in the six disease-versus-healthy tasks |
| 09, 12 | `python 12_paper_figures.py` | figures, read from saved results only |

Steps 13 to 22 were added after the main results and are reported as exploratory in the paper.

## Fixed conventions

- Pilot: 20 records, seed 20261123, stratified 10 normal and 10 abnormal; all 28 records of the pilot patients are excluded from evaluation.
- Splits: `StratifiedGroupKFold` by patient cluster, 5 outer by 5 inner folds, CV seeds 1 to 10; every fold asserts that no patient crosses the split.
- Tuning budget identical for all feature-based methods.

## License

MIT License, see `LICENSE`. The PERG-IOBA dataset is distributed by PhysioNet under its own license and is not redistributed here.

## Citation

If you use this code, please cite the paper (citation details will be added on publication) and the dataset:

Fernández I, Cuadrado Asensio R, Larriba Y, Rueda C, Coco-Martin RM. A Comprehensive Dataset of Pattern Electroretinograms for Ocular Electrophysiology Research: The PERG-IOBA Dataset (version 1.0.0). PhysioNet, 2024. https://doi.org/10.13026/d24m-w054
