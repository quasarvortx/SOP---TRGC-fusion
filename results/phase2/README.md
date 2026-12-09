# Phase 2 aggregate results

This directory contains aggregate-only projections from the authenticated `TRCG_P10_MASTER_MANUSCRIPT_EVIDENCE_V1.zip` evidence index. The source ZIP SHA-256, individual source-table hashes, dropped columns, and exclusions are recorded in `provenance.json`.

The projection is deterministic and preserves numerical strings without rounding. It removes internal source paths and JSON pointers. The internal aggregate JSON files, patient-level predictions, identifiers, membership records, authorization records, checkpoints, and evidence ZIP are not distributed.

## Files

| File | Population or experiment | Probability scale and interpretation |
| --- | --- | --- |
| `cohort_flow.csv` | Legacy and corrected cohort counts | Counts only; legacy and corrected populations are not interchangeable |
| `corrected_development_results.csv` | 2,944 stays / 2,648 patients / 442 deaths | Raw and validation-calibrated probabilities; seeds are averaged within fold before pooling |
| `historical_test_results.csv` | Corrected historical primary (1,226 stays) and ambiguity-sensitivity union (1,227 stays) | Raw, context-calibrated, and final validation-fitted calibration; nine fold-seed contexts |
| `paired_statistical_comparisons.csv` | Corrected development and corrected historical test | Patient-clustered paired comparisons with named multiplicity families |
| `calibration_diagnostics.csv` | Corrected development and historical evaluation | Test-population diagnostic intercept/slope/ECE summaries, not newly fitted predictive calibrators |
| `fold_seed_variability.csv` | Fold-wise and seed-wise corrected results | Descriptive variability; folds/seeds are not independent hospitals |
| `missing_cxr_results.csv` | Simulated unavailability and genuine no-eligible-AP cohort | Simulated levels 0%, 10%, 25%, 50%, 75%, 100%; genuine cohort uses frozen EHR-only fallback |
| `availability_sensitivity.csv` | Original-versus-corrected availability analysis | Aggregate metric paths and values only |
| `computational_complexity.csv` | Synthetic random-weight benchmark | Batch one, FP32, fixed token lengths; not clinical deployment latency |

Reliability-bin rows are deliberately excluded because zero/small cells occur and explicit public small-cell clearance was not established. See [`docs/results_description.md`](../../docs/results_description.md) for metric definitions and interpretation.
