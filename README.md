# PERG-IOBA morphology models: BEAM-PERG and IOTA

Code accompanying the manuscript

> **Validation and incremental discrimination of model-based pattern electroretinogram features: a PERG-IOBA benchmark**
> (under review at *Biomedical Signal Processing and Control*).

Code author: **Hoang Nhut Huynh**

![Graphical abstract](graphical_abstract/graphical_abstract.png)

## Summary

Two morphology-dependent methods were tested on the public PERG-IOBA dataset (336 records, 304 patients) against decision rules fixed in advance, and the validation procedures themselves were tested by simulation.

- **BEAM-PERG**, a mechanistic three-pathway generative model. Its pilot goodness-of-fit check rejected 12 of 20 records, but the same check rejected correctly specified synthetic records at 35.5% (nominal 5%). A matched procedure (G4) reached 6%, rejected 6 of 20 pilot records and had low power; model adequacy is undetermined.
- **IOTA**, an inter-ocular transfer operator. It failed cross-replicate prediction (error ratio 1.51); under independent simulated noise it was closer to the truth than a zero estimate in at most 5% of phantoms at SNR 2. For visual-acuity asymmetry (291 records, 73 positive) it reached AUROC 0.631, against 0.558 to 0.661 for six comparators, 0.644 for response amplitude, 0.631 for worse-eye SNR and 0.669 for age and sex; adding it to age, sex and amplitude changed the AUROC by -0.003 (95% CI -0.036 to 0.030).
- Both neural comparators changed their predictions when the eyes were swapped, although the endpoint is symmetric.

A label-free census showed that 42.9% of records have a worse eye whose replicate-averaged SNR is below 2.

## Repository layout

```
beam_perg/
  code/        BEAM-PERG simulator, pilot posterior predictive check, NPE pipeline
  results/     numeric outputs of the steps that were run (prep, pilot), JSON/CSV/TXT
iota/
  code/        IOTA operator, comparators C1 to C6, nested CV, phantoms, SNR analyses
  results/     numeric outputs (JSON/CSV/TXT) for every reported number
archive_v1_69pos/
               code and outputs of the first submission (69 positive records, before the label
               correction), kept unchanged so that the original analysis can be compared with the
               corrected one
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
| 07 | `python 07_gof_calibration.py --reps 10 --n-boot 100 --pilot-boot 1000 --n-jobs 12` | false-rejection rate of the original check (G0), power, pilot with 1000 draws (`results/gof_calibration/`) |
| 08 | `python 08_gof_factorial.py --configs G1 G2 G3 G4 --reps 5 --n-boot 50`; then `--configs G4 --bumps 2 4 --reps 3` and `--configs G4 --pilot`; `--seed-offset k` repeats the pilot with independent draws | matched procedures G1 to G4, oracle diagnostics, power, pilot (`results/gof_factorial/`) |
| 09 | `python 09_g4_audit.py` | per-record null rates, rate uncertainty, B = 50 resolution, bump absorption |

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

| 23 to 26 | `23_nested_incremental.py` to `26_phantom_v2.py` | first revision: nested models, post hoc OOF checks, SNR estimators, shared-template phantoms (superseded by 27) |
| 27 | `python 27_phantom_v3.py --n-jobs 12` | phantoms with independent noise, Jacobian, multistart, drift |
| 28 | `python 28_classification_controls.py --n-jobs 12` | label and split control, fold-wise pooled sigma, amplitude, shape, SNR and demographic baselines |
| 29 | `python 29_estimand_checks.py` | AUROC estimands, cross-stratum share, Brier skill |
| 30 | `python 30_cnn_symmetry.py --gpu 1` | eye-order and replicate-order invariance of C3 and C4 |
| 31, 32 | `31_pilot_diagnostics.py`, `32_measurement_checks.py` | label-free pilot cross-phase alternatives; SNR interval coverage, detrending, S6 null |
| 33 | `python 33_demographic_nested.py --n-jobs 12` | nested models with age and sex |
| 34, 35 | `34_post_checks.py`, `35_rev3_figures.py` | summaries of saved outputs; Fig. 3 and Fig. 4 of the revised paper |

Analyses are of four kinds: originally planned (IOTA steps 00 to 12, BEAM-PERG 00 and 01), technical corrections (the label rounding in 00, rerun through 04 to 22), post hoc diagnostics (BEAM-PERG 07 to 09) and exploratory extensions (IOTA 13 to 35). Steps 13 onward were added after the main results; outputs of the original analysis are kept in `archive_v1_69pos/`.

## Environment used for the reported results

Python 3.11.9 (Windows 10, Anaconda), numpy 2.4.6, pandas 2.2.2, scipy 1.17.1, scikit-learn 1.9.1, torch 2.15.0+cu134 (one RTX A4000 for C3 and C4). Every output JSON records its own timestamp, package versions, seed and configuration.

**Splits depend on the scikit-learn version.** `StratifiedGroupKFold(shuffle=True)` gives different folds under different scikit-learn versions (observed between 1.7.2 and 1.9.1). The outer folds used in training are saved in the `fold` column of every out-of-fold file and are authoritative; post hoc scripts read them and do not rebuild them. Inner folds are generated inside `cvlib.select_and_fit` from the seed and are reproducible only under scikit-learn 1.9.1. `requirements-lock.txt` pins the versions recorded in the run metadata.

## Release

Version tag, commit hash and archive DOI: [to be added by the authors at submission].

## Fixed conventions

- Pilot: 20 records, seed 20261123, stratified 10 normal and 10 abnormal; all 28 records of the pilot patients are excluded from evaluation.
- Splits: `StratifiedGroupKFold` by patient cluster, 5 outer by 5 inner folds, CV seeds 1 to 10; every fold asserts that no patient crosses the split.
- Tuning budget identical for all feature-based methods.

## License

MIT License, see `LICENSE`. The PERG-IOBA dataset is distributed by PhysioNet under its own license and is not redistributed here.

## Citation

If you use this code, please cite the paper (citation details will be added on publication) and the dataset:

Fernández I, Cuadrado Asensio R, Larriba Y, Rueda C, Coco-Martin RM. A Comprehensive Dataset of Pattern Electroretinograms for Ocular Electrophysiology Research: The PERG-IOBA Dataset (version 1.0.0). PhysioNet, 2024. https://doi.org/10.13026/d24m-w054
