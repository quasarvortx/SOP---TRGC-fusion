# SafeTRCG / TRCG-Fusion

TRCG-Fusion studies multimodal 48-hour in-hospital mortality prediction from longitudinal EHR measurements and a temporally eligible chest X-ray. The project asks when image information adds value beyond a strong EHR model, and how reliability, temporal alignment, missing images, calibration, and retrospective evaluation affect that conclusion.

This repository preserves the original Stages 1-12 and adds the corrected Phase 2 implementation, final experiment runners, reviewed aggregate results, and reproducibility documentation. It contains no MIMIC data, patient-level outputs, trained weights, or private authorization artifacts.

## Model overview

TRCG-Fusion uses a causal EHR encoder, a CXR encoder, an aligned representation at image time, modality-reliability estimates, and a gated residual correction to the EHR representation at 48 hours. SafeTRCG is the safety-constrained evaluated form: frozen mortality pathways anchor the prediction, invalid image-time anchors suppress fusion, and the learned clinical-change branch is disabled.

The corrected comparison includes EHR-only, CXR-only, Frozen MLP, SafeTRCG, Null-W, Age-W, Null-U, attention fusion, MedFuse-style, and late fusion. MedFuse-style is a frozen-feature adaptation, not an exact reproduction of the published MedFuse model.

## Corrected temporal eligibility

The corrected pipeline enforces the 48-hour landmark, excludes early terminal events, treats ambiguous death timing as a sensitivity analysis, checks measurement and recording availability where possible, resolves cross-modal identifiers, selects eligible AP acquisitions, keeps independent EHR-at-48-hour and EHR-at-CXR views, resolves duplicates deterministically, applies frozen preprocessing, and rejects invalid anchors.

An acquisition timestamp supports the implemented timing rule; it does not by itself prove that an image or report was operationally available at prediction time. See [`docs/methodology.md`](docs/methodology.md).

## Main aggregate findings

The corrected development evaluation contains 2,944 stays, 2,648 patients, and 442 deaths. Validation-calibrated SafeTRCG versus EHR-only results are:

| Model | AUROC | AUPRC | Brier | Log loss |
| --- | ---: | ---: | ---: | ---: |
| EHR-only | 0.789841 | 0.420262 | 0.106325 | 0.349960 |
| SafeTRCG | 0.798013 | 0.436433 | 0.105105 | 0.345532 |

SafeTRCG improves these point estimates, but only the AUROC comparison survives Holm adjustment in the final original 24-comparison development family (adjusted p = 0.0475). Simpler alternatives are competitive: late fusion has the highest corrected-development AUROC and AUPRC, while Null-W has the lowest Brier score and log loss. SafeTRCG is therefore not universally superior.

The corrected retrospective historical primary evaluation contains 1,226 stays, 1,113 patients, and 175 deaths. It averages nine fold-seed contexts, unlike the original Stage 12 five-seed ensemble:

| Model | AUROC | AUPRC | Brier | Log loss |
| --- | ---: | ---: | ---: | ---: |
| EHR-only | 0.796232 | 0.428875 | 0.102613 | 0.339502 |
| SafeTRCG | 0.810102 | 0.462326 | 0.099126 | 0.328381 |

Within the historical primary four-metric comparison family, all four SafeTRCG-EHR comparisons have Holm-adjusted p = 0.002. This is retrospective historical evaluation, not untouched independent validation. Nonsignificance elsewhere does not establish equivalence.

The missing-CXR study includes subject-consistent simulated unavailability at 0%, 10%, 25%, 50%, 75%, and 100%, plus a genuine no-eligible-AP primary cohort of 4,039 stays. That cohort should not be described as patients who necessarily received no imaging; the evaluated fallback is the frozen EHR-only pathway.

The synthetic complexity benchmark uses random weights, fixed input lengths, batch size one, and FP32. Its CPU/GPU latency and memory measurements are not clinical deployment latency.

Full-precision aggregate tables and their provenance are in [`results/phase2/`](results/phase2/) and [`results/phase3/`](results/phase3/). Phase 3 adds reviewed substitution, reliability, subgroup, preprocessing, and independent Arm A/B sensitivity projections. It contains no Arm C effect estimate. Historical Stage 12 results remain separately available under `results/trcg_stage12_*`.

## Repository layout

```text
src/models/                  Original EHR/CXR and fusion modules
scripts/                     Original Stages 1-12 runners
scripts/phase2/              Corrected availability, training, missing-CXR,
                             historical, statistics, and complexity runners
p1/, p1r/                    Verification and corrected cohort/EHR code
p2_preparation/, p3/         Contribution analysis and clean model protocol
p4/                          Corrected reliability and fusion implementation
p5/                          Corrected training, calibration, splitting, and gates
results/                     Historical reviewed aggregates
results/phase2/              Corrected aggregate-only projections
results/phase3/              Reviewed robustness and sensitivity projections
scripts/phase3/              Versioned reference, sensitivity, and audit source
configs/phase3/              Source hashes and experimental-version registries
docs/                        Methods, experiment map, access, results, and limits
tools/release/               Fail-closed Phase 2/3 projection utilities
tests/phase3/, tests/release/ Synthetic scientific, privacy, and precision tests
```

## Setup and safe inspection

The inspected audit environment used Python 3.14.2 and the direct versions listed in [`docs/environment.md`](docs/environment.md). This is an observation, not a tested clean-install lock.

```powershell
git clone https://github.com/quasarvortx/SOP---TRGC-fusion.git
cd SOP---TRGC-fusion
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q
```

Tests and aggregate inspection require no clinical data. Clinical cohort construction, training, calibration fitting, representation extraction, and inference require authorized MIMIC access plus private upstream artifacts. This repository does not download data and is not fully turnkey for the clinical experiments.

Start with:

- [`docs/experiments.md`](docs/experiments.md) for the original/corrected experiment map;
- [`docs/reproducibility.md`](docs/reproducibility.md) for safe commands and private prerequisites;
- [`docs/experimental_versions.md`](docs/experimental_versions.md) for reference versus Arm A/B/C/policy V2 separation;
- [`docs/results_description.md`](docs/results_description.md) for full-precision interpretations;
- [`docs/data_access.md`](docs/data_access.md) for the public-release boundary;
- [`docs/limitations.md`](docs/limitations.md) for claims the evidence does not support.

No software license file is present; do not infer reuse or redistribution permission.
