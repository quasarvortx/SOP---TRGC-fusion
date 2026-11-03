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
  individual Brier changes, and individual log-loss changes at a threshold
  selected outside evaluation patients.
- Paired AUROC, AUPRC, Brier score, and log loss with subject-clustered
  bootstrap intervals.
- Predefined EHR-risk, image-age, clinical-change, and other numeric subgroup
  summaries with explicit small/empty-group handling.

## Exploratory finding

The completed Seed 42 historical-validation analysis found small AUROC/AUPRC
improvements, while correctly paired images outperformed shuffled controls.
Brier score and log loss worsened relative to corrected EHR-only. At the fixed
development-selected threshold, fusion corrected 8 false negatives and
introduced 24 false positives. This is a single-seed exploratory result, not
evidence of clinical benefit, statistical significance, or independent
generalization.

Patient-level predictions, permutation assignments, and run directories are
not public. The repository contains implementation, synthetic tests, and this
aggregate interpretation only.

## CPU verification

```powershell
$env:CUDA_VISIBLE_DEVICES = '-1'
python -B -m unittest discover -s p2_preparation -p 'test*.py' -v
Remove-Item Env:CUDA_VISIBLE_DEVICES
```
