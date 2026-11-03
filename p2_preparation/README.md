# P2 — CXR Contribution and Reliability Analysis

P2 measures what the paired chest X-ray contributes beyond corrected EHR-only
predictions. It never substitutes one patient's final prediction for another;
it substitutes image-derived inputs and recomputes fusion predictions.

## Implemented analysis

- Reproducible random and image-age-matched repeated permutations.
- Globally minimum-cost, one-to-one age matching with same-subject donors
  forbidden, including patients with multiple stays.
- Preservation of recipient EHR, outcome, temporal anchor, and original
  `Delta_t` in the primary control.
- Error corrections, harms, false-positive/false-negative transitions,
  individual Brier changes, and individual log-loss changes. The reported
  descriptive classification analysis uses the fixed threshold 0.5; it was
  not selected on a development fold.
- Paired AUROC, AUPRC, Brier score, and log loss with subject-clustered
  bootstrap intervals.
- Predefined EHR-risk, image-age, clinical-change, and other numeric subgroup
  summaries with explicit small/empty-group handling.

## Exploratory finding

The exploratory Seed 42 historical-validation results were:

| Metric | EHR-only | Fusion / correctly paired CXR | Random-shuffle mean | Age-matched mean |
| --- | ---: | ---: | ---: | ---: |
| AUROC | 0.8353 | 0.8407 | — | — |
| AUPRC | 0.5281 | 0.5397 | 0.5145 | 0.5082 |
| Brier score | 0.1070 | 0.1261 | — | — |

Correctly paired images outperformed shuffled controls in AUPRC, while the
fusion Brier score worsened relative to corrected EHR-only. At the fixed
descriptive threshold of 0.5—which was not selected on a development fold—
fusion corrected 8 false negatives and introduced 24 new false positives,
for a net 16 fewer correct predictions. This is a single-seed exploratory
result, not evidence of clinical benefit, statistical significance, or
independent generalization.

Patient-level predictions, permutation assignments, and run directories are
not public. The repository contains implementation, synthetic tests, and this
aggregate interpretation only.

## CPU verification

```powershell
$env:CUDA_VISIBLE_DEVICES = '-1'
python -B -m unittest discover -s p2_preparation -p 'test*.py' -v
Remove-Item Env:CUDA_VISIBLE_DEVICES
```
