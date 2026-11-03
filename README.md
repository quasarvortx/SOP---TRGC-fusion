# TRCG-Fusion

TRCG-Fusion studies whether chest X-rays can add useful information to an EHR model for in-hospital mortality prediction. The main question is how to use an image taken earlier in an ICU stay without treating it as a current measurement. The model combines temporal alignment, modality reliability estimates, and a gated correction to an EHR prediction made at 48 hours.

## Data

The project uses MIMIC-IV and MIMIC-CXR, with processed EHR time series and paired chest X-rays from the MedMod pipeline. Historical Stages 1–12 used 4,956 training, 490 validation, and 1,231 test stays. The corrected P1R cohort contains 4,908 training, 487 historical-validation, and 1,227 retrospective-test stays. These cohort versions are reported separately throughout the repository.

MIMIC data require approved access and are not distributed here. Cohort manifests, identifiers, patient-level predictions, images, feature caches, and trained checkpoints are also excluded. The `results/` folder contains selected aggregate results from the completed experiments.

## Architecture

- **EHR encoder:** a causal, two-layer Transformer with 128-dimensional states and four attention heads. It represents 17 clinical variables using values, observation masks, time since observation, categorical embeddings, and continuous time embeddings.
- **CXR encoder:** an ImageNet-initialized ResNet34 with a 512-dimensional image representation and a mortality head. Stage 8 separately investigates a previously trained DenseNet121.
- **Temporal alignment:** project the EHR state available at the image time and the CXR representation into a shared 128-dimensional space. Contrastive training encourages agreement between paired representations.
- **Reliability and fusion:** use EHR quality descriptors, image features, image age, and CXR prediction entropy to estimate modality reliability. A learned gate controls a residual correction to the EHR state at 48 hours.

The original `TRCGFusion` includes a learned clinical-change branch. The final model is `SafeTRCG` with the `safe_age` setting in `scripts/18_train_stage7_refinement.py`: the learned change branch is disabled, the mortality heads are frozen, the image residual starts at zero, and an invalid pre-image EHR anchor suppresses the correction. A weak age-by-EHR-change penalty discourages reliance on stale images. This distinction matters when comparing the original proposal with the final evaluated model.

## Repository layout

```text
config.py                 Original data paths and Stage 1 settings
src/models/               EHR/CXR encoders and fusion modules
scripts/                  Numbered scripts 01–38 and shared Stage 11/12 utilities
p1/                       Shared verification guards used by corrected trainers
p1r/                      Corrected cohort, preprocessing, and artifact-isolation pipeline
p2_preparation/           CXR shuffling, incremental-benefit, and subgroup analyses
p3/                       Unrestricted MLP models and leakage-free clean protocol
notebooks/                Architecture and evaluation walkthrough
results/                  Reviewed aggregate metrics only
README_STAGE*.txt         Original notes for individual experiment stages
requirements*.txt         Research and notebook dependencies
```

## Setup

The completed runs used Python 3.14.2, PyTorch 2.11.0 with CUDA 12.8, and torchvision 0.26.0. The research package versions in `requirements.txt` were read from the local experiment environment; this is not a lockfile for every transitive dependency.

```powershell
git clone https://github.com/quasarvortx/SOP---TRGC-fusion.git
cd SOP---TRGC-fusion
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -r requirements-notebook.txt
python -m jupyterlab notebooks/architecture_and_evaluation.ipynb
```

The notebook's default cells review the actual model code and saved aggregate results without MIMIC data or checkpoints. Its optional inference section uses existing local checkpoints and cached features and is disabled by default.

Full reproduction needs the original processed data and paired split files, plus the local ImageNet ResNet34 weights expected by `06_train_unimodal.py`. Stage 8 also needs the existing MedMod DenseNet121 checkpoint. These inputs are not downloaded by this repository.

Data-dependent scripts require local, authorized inputs. Configure `TRCG_PAIRED_ROOT`, `TRCG_EHR_ROOT`, `MIMIC_CXR_ROOT`, and `MEDMOD_REPO`, or pass the corresponding CLI paths. The repository contains no default path to a clinical dataset and does not download MIMIC data.

## Running the scripts

Run commands from the repository root. These are the existing experiment entry points, not steps needed to read the results. Training and evaluation commands need the private inputs and preceding stage outputs. The original stage notes give individual options and resume behavior.

| Stage | Work completed | Entry points |
| --- | --- | --- |
| 1 | Audit paired data, build the temporal manifest, fit EHR preprocessing on training data, cache events | `01_audit_existing_data.py` through `05_build_event_cache.py`, in order |
| 2 | Train EHR-only and ResNet34 CXR mortality encoders | `07_run_stage2.py` |
| 3 | Cache causal EHR/CXR representations and train temporal alignment | `09_run_stage3.py` |
| 4A / 4B | Frozen-feature fusion and staged encoder fine-tuning | `11_run_stage4a.py`, `13_run_stage4b.py` |
| 5 | Validation temperature scaling and evaluation | `14_stage5_calibrate_evaluate.py` |
| 6 | Reliability diagnostics and component ablations | `15_stage6_diagnostics.py`, `17_run_stage6.py` |
| 7 | EHR-anchored fusion with learned, fixed, and age-regularized gates | `19_run_stage7.py` |
| 8 | Frozen DenseNet121 comparison | `21_audit_stage8_cxr.py`, `24_run_stage8.py` |
| 9 | Contribution analysis and paired bootstrap comparisons | `25_stage9_contribution_analysis.py` |
| 10 | CXR embedding shuffle controls on validation data | `26_stage10_image_shuffle.py` |
| 11 | Independent encoder training for seeds 43–44, alongside seed 42 | `31_run_stage11.py` |
| 12 | Add seeds 45–46, ensemble all five seeds, lock calibration, evaluate test | `37_run_stage12.py`, `38_run_stage12_final_test.py` |

## Experimental status

| Workstream | Status | Evaluation classification |
| --- | --- | --- |
| Stages 1–12 | Complete and preserved | Historical retrospective benchmark |
| P1R — Corrected Data and Training Pipeline | Implemented; corrected Seed 42 artifacts produced | Historical validation/test are retrospective |
| P2 — CXR Contribution and Reliability Analysis | Single-seed analysis complete | Exploratory historical validation |
| P3 — Unrestricted MLP Fusion Comparison | Implemented; clean CXR encoder training in progress | Training-derived internal development only; no P3 metrics yet |

## P1R — Corrected Data and Training Pipeline

P1R enforces the 48-hour prediction boundary using verified ICU, discharge,
death, and image timestamps. Fifty-five stays with a terminal event at or
before the prediction point were excluded, producing 4,908 training, 487
historical-validation, and 1,227 retrospective-test stays. EHR cleaning now
uses shared unit correction and physiological-range logic before fitting
training-only normalization statistics. Class weights are computed from the
actual training labels, negative or non-finite BCE losses fail closed, and
corrected artifacts cannot silently reuse affected historical SafeTRCG
checkpoints. See [`p1r/README.md`](p1r/README.md).

## P2 — CXR Contribution and Reliability Analysis

P2 evaluates the marginal contribution of the paired image rather than
substituting final predictions. It provides reproducible random and globally
age-matched one-to-one image permutations with same-subject assignments
forbidden, error-correction analysis, paired metrics, subject-clustered
bootstrap intervals, and predefined subgroup summaries.

The exploratory Seed 42 historical-validation results were:

| Metric | EHR-only | Fusion / correctly paired CXR | Random-shuffle mean | Age-matched mean |
| --- | ---: | ---: | ---: | ---: |
| AUROC | 0.8353 | 0.8407 | — | — |
| AUPRC | 0.5281 | 0.5397 | 0.5145 | 0.5082 |
| Brier score | 0.1070 | 0.1261 | — | — |

Correctly paired CXRs outperformed the shuffled-image controls in AUPRC, while
fusion's Brier score worsened relative to corrected EHR-only. At the fixed
descriptive threshold of 0.5—which was not selected on a development fold—
fusion corrected 8 false negatives but introduced 24 new false positives,
for a net 16 fewer correct predictions. These findings do not establish
clinical benefit or statistical significance. See
[`p2_preparation/README.md`](p2_preparation/README.md).

## P3 — Unrestricted MLP Fusion Comparison

P3 compares Frozen MLP, Selective MLP, and corrected SafeTRCG using the same
subject-grouped clean split and encoder initialization. The clean protocol
creates the split before supervised fitting, fits preprocessing and encoders
without development patients, records checkpoint provenance, requires
verified stage-completion markers, and prevents accidental historical-test
access. The internal split contains 2,944 fit, 982 monitor, and 982 development
stays. The EHR encoder stage is complete and clean CXR encoder training is in
progress. No P3 performance result is claimed. See [`p3/README.md`](p3/README.md).

For example, after completing the earlier stages and restoring their local inputs:

```powershell
# Train/validate the additional Stage 12 seeds; this can be expensive.
python scripts/37_run_stage12.py --smoke-only
python scripts/37_run_stage12.py

# Separate fixed-model test evaluation after validation calibration is locked.
python scripts/38_run_stage12_final_test.py
```

Stage 12 reuses earlier checkpoints and caches. Its runner does not recreate Stages 1–11. Several earlier runners also evaluate the test split, so rerunning the full historical sequence is not a new blind evaluation. Generated patient-level outputs must remain local.

## Historical Stage 12 retrospective results

Stage 12 averages predicted probabilities from seeds 42–46 and applies temperatures fitted on validation data. These are **calibrated five-seed ensemble test metrics**, not the mean of the individual seed metrics.

| Metric | EHR-only | TRCG-Fusion |
| --- | --- | --- |
| AUROC | 0.8131 | 0.8134 |
| AUPRC | 0.4459 | 0.4464 |
| Brier score | 0.1109 | 0.1085 |
| Log loss | 0.3608 | 0.3536 |

Fusion slightly improved probabilistic accuracy but did not demonstrate a statistically reliable improvement in AUROC or AUPRC. The paired subject-cluster bootstrap 95% intervals for fusion minus EHR were [−0.00245, 0.00384] for AUPRC and [−0.00051, 0.00106] for AUROC; both include zero. The Brier difference interval was [−0.00319, −0.00163], where lower is better.

Full-precision results, individual seed metrics, calibration temperatures, and bootstrap intervals are in `results/trcg_stage12_final_test_summary.json`. The notebook reads these files directly.

## Limitations

The validation cohort was repeatedly inspected during development, and the benchmark test set had been inspected in earlier stages. The final evaluation is retrospective rather than a fresh blind test. The five training seeds share the same patient split and ImageNet initialization; they do not establish generalization across hospitals or datasets. Bootstrap intervals measure patient-resampling uncertainty, not model-selection or dataset-shift uncertainty. The observed image contribution is small, and the experiments do not establish clinical utility. There is no independent prospective validation. Full reproduction requires authorized MIMIC access and the original processed split and local model inputs.
