# Experiment map

## Original research

Stages 1-12 remain unchanged. Stage 12 reports a retrospective five-seed ensemble over seeds 42-46 and the original 1,231-stay historical test population. Those results are preserved under `results/trcg_stage12_*` and must not be substituted for the corrected Phase 2 evaluation.

| Stage | Completed work | Primary entry points |
| --- | --- | --- |
| 1 | Paired-data audit, temporal manifest, training-only EHR preprocessing, and event cache | `scripts/01_audit_existing_data.py` through `scripts/05_build_event_cache.py` |
| 2 | EHR-only and ResNet34 CXR mortality encoders | `scripts/07_run_stage2.py` |
| 3 | Causal EHR/CXR representation caches and temporal alignment | `scripts/09_run_stage3.py` |
| 4A / 4B | Frozen-feature fusion and staged encoder fine-tuning | `scripts/11_run_stage4a.py`, `scripts/13_run_stage4b.py` |
| 5 | Validation temperature scaling and evaluation | `scripts/14_stage5_calibrate_evaluate.py` |
| 6 | Reliability diagnostics and component ablations | `scripts/15_stage6_diagnostics.py`, `scripts/17_run_stage6.py` |
| 7 | EHR-anchored fusion with learned, fixed, and age-regularized gates | `scripts/19_run_stage7.py` |
| 8 | Frozen DenseNet121 comparison | `scripts/21_audit_stage8_cxr.py`, `scripts/24_run_stage8.py` |
| 9 | Contribution analysis and paired bootstrap comparisons | `scripts/25_stage9_contribution_analysis.py` |
| 10 | Validation-set CXR embedding shuffle controls | `scripts/26_stage10_image_shuffle.py` |
| 11 | Additional independent encoder training seeds | `scripts/31_run_stage11.py` |
| 12 | Five-seed ensemble, locked calibration, and retrospective test evaluation | `scripts/37_run_stage12.py`, `scripts/38_run_stage12_final_test.py` |

Several legacy runners accessed the historical test population during the original research sequence. Re-running them does not create a new blind evaluation. The original Stage 12 aggregate metrics, calibration values, and bootstrap intervals remain in `results/trcg_stage12_final_test_summary.json`.

## Corrected Phase 2 sequence

| Workstream | Purpose | Source location |
| --- | --- | --- |
| P1R / P4E4 | Corrected temporal eligibility, episodes, EHR tensors, and CXR provenance | `p1r/`, `scripts/phase2/availability/` |
| P4 / P5 | Reliability models, corrected ten-family training, calibration, and outer evaluation | `p4/`, `p5/`, `scripts/phase2/training/` |
| P6A | Subject-consistent simulated CXR unavailability at 0%, 10%, 25%, 50%, 75%, and 100% | `scripts/phase2/missing_cxr/` |
| P6B | Genuine no-eligible-AP cohort with frozen EHR-only fallback | `scripts/phase2/missing_cxr/` |
| P7A | Original-versus-corrected availability sensitivity | `scripts/phase2/missing_cxr/` |
| P7B | Corrected retrospective historical validation and test evaluation | `scripts/phase2/historical_evaluation/` |
| P4E7C / Task 4 | Paired inference, multiplicity, calibration diagnostics, and variability | `scripts/phase2/statistics/` |
| P8 | Synthetic parameter, latency, and GPU-memory benchmark | `scripts/phase2/complexity/` |

## Historical validation-before-test order

The P7B runners deliberately remain separate:

1. metadata and eligibility verification;
2. corrected episode generation;
3. EHR tensor generation;
4. validation CXR representation extraction;
5. validation inference and predictive calibration;
6. validation sealing;
7. test CXR representation extraction;
8. frozen test inference;
9. final statistical analysis.

The repository does not provide an automatic wrapper that bypasses these gates. Private authorization JSON, verification bindings, cohort membership, predictions, fitted calibration bundles, tensors, and checkpoints are required locally but are not distributed.

The historical population was examined in earlier research, so this is a retrospective historical evaluation rather than an untouched independent test.

## Phase 3 robustness and sensitivity investigations

Phase 3 reuses the recording-time-corrected reference predictions; it is not a
new jointly corrected model. P12 tests random and acquisition-age-matched CXR
substitution, P13 examines reliability mechanisms, and P15 reports reviewed
aggregate subgroup analyses. P14 source is retained for provenance review, but
its internal clinical-change numerical output is not public.

Arm A evaluates selected measurement unit/cell corrections independently. Arm
B independently evaluates same-subject negative masking during alignment. Arm
C remains a provenance investigation: its exclusion experiment was not
performed and no effect estimate exists. Candidate duplicate/unit policy V2 is
synthetically tested only and was not incorporated into the reference, Arm A,
or Arm B evaluations. Exact source/result routing is in
[`phase3_experiment_map.md`](phase3_experiment_map.md).
