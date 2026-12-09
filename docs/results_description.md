# Results and interpretation

## Corrected development evaluation

The corrected development outer evaluation contains 2,944 stays, 2,648 patients, and 442 deaths. Seed probabilities are averaged within fold and then pooled across folds.

| Model | AUROC | AUPRC | Brier | Log loss |
| --- | ---: | ---: | ---: | ---: |
| EHR-only | 0.7898414300234021 | 0.42026152715258663 | 0.10632532442195489 | 0.3499601681331773 |
| SafeTRCG | 0.7980131731718697 | 0.43643331448107664 | 0.10510451126601972 | 0.34553209579829275 |

SafeTRCG improves all four point estimates versus EHR-only. In the final original 24-comparison family, the SafeTRCG-EHR AUROC comparison has Holm-adjusted p = 0.0475; the AUPRC, Brier, and log-loss comparisons do not survive that family correction. This does not establish broad superiority.

Simpler corrected alternatives are competitive. Late fusion has the highest development AUROC (0.808933848396396) and AUPRC (0.43871186499886117). Null-W has the lowest Brier score (0.1049837158704288) and log loss (0.3449685771957827). Some simpler methods therefore outperform SafeTRCG on specific metrics.

## Corrected retrospective historical test

The primary population contains 1,226 stays, 1,113 patients, and 175 deaths. Final calibration is fitted on validation and frozen before the nine-context test probability mean.

| Model | AUROC | AUPRC | Brier | Log loss |
| --- | ---: | ---: | ---: | ---: |
| EHR-only | 0.7962321598477641 | 0.42887527192957764 | 0.10261310570457448 | 0.3395020282864549 |
| SafeTRCG | 0.8101019437270627 | 0.46232565794706987 | 0.09912636301536315 | 0.328381148565497 |

Within the historical primary four-metric comparison family, SafeTRCG-EHR Holm-adjusted p-values are 0.002 for each reported metric. The ambiguity-sensitivity union of 1,227 stays is reported separately. These are retrospective historical results, not independent or prospective validation.

## Missing CXR

The simulated experiment uses subject-consistent random masks at 0%, 10%, 25%, 50%, 75%, and 100% over multiple missingness seeds, with endpoint reproduction checks. The genuine no-eligible-AP primary population contains 4,039 stays, 3,461 patients, and 465 deaths. It should not be described as a cohort that necessarily received no imaging.

The genuine-cohort fallback is exactly the frozen EHR-only pathway. Its calibrated primary metrics are AUROC 0.8405292705381158, AUPRC 0.46695332728132577, Brier 0.08079464603883203, and log loss 0.27665953816753114. These values describe that observational cohort and do not demonstrate missingness robustness under deployment shift.

## Synthetic complexity

SafeTRCG's fusion module contains 628,502 parameters; the complete logical wrapper count is 22,187,606 parameters. The synthetic batch-one medians are 0.97875 ms for cached-feature CPU prediction, 198.9715 ms for encoder-inclusive CPU prediction, 3.1561000000000003 ms for cached-feature GPU prediction, and 23.18535 ms for encoder-inclusive GPU prediction.

These measurements use synthetic random weights, fixed token lengths, batch size one, and FP32. They exclude data extraction, collation, image decoding, quality-feature computation, transfer, and calibration. They are not clinical deployment latency, ensemble latency, FLOPs, or training time.

## Metric definitions

- AUROC and AUPRC are discrimination summaries; higher is better.
- Brier score and log loss are proper scoring rules; lower is better.
- Calibration intercept, slope, and ECE are diagnostic summaries on the stated population.
- Paired confidence intervals resample patient clusters and keep predictions paired.
- Holm-adjusted p-values apply only to their named family. Nonsignificance is not evidence of equivalence.
