# TRCG-Fusion — Task 3 clinical-change mechanism diagnostics

**Evidence:** Authorized aggregate-only fit/monitor analysis; 3 outer folds × 2 roles = 6 groups. Original artifact SHA-256: `bed5a6c84e5b754c09486406bd623c3b285c151df48e18b99e406492e9a353c7`.

## Findings

| Quantity | Across the six reported groups | Interpretation |
|---|---|---|
| GCS total paired availability | 0% | Completely absent, not measured zero |
| FiO₂ paired availability | 52.7–55.2% | Approximately half of stays without paired measurements |
| Glucose paired availability | 76.6–79.4% | Moderate missingness |
| Temperature paired availability | 85.7–88.0% | Some missingness |
| Vital-sign pairs (heart rate / BP / RR / SpO₂) | Mostly ~97–98% | High observed coverage |
| CXR age vs post-image observation count (Pearson) | +0.842 to +0.897 | Strong timing/documentation association |
| Correlation among reported BP clinical changes | Up to +0.884 | Potential physiological redundancy |
| Encoded availability-mask correlations | Several ≥+0.90, some exactly +1.00 | Repeated information in missingness/documentation features |
| Clipping/extreme standardized values | Low fractions overall | Extreme-value clipping unlikely to dominate globally |

The change representation mixes physiology, observation availability and post-image documentation counts. Because the length of the post-image observation window depends on when the image was obtained, documentation-count features contain strong image-age-related signal. GCS is absent, and FiO₂ has substantial missingness. Together these are **plausible**, not demonstrated causal, explanations for why clinical change adds little incremental predictive information and worsens probability losses compared with the age-only model.

## Locked predictive comparison (AC vs A)

| Metric (positive benefit favors AC) | Benefit | Paired subject-bootstrap 95% CI |
|---|---:|---|
| AUROC | +0.002519 | +0.000429 to +0.004512 |
| AUPRC | +0.006151 | −0.001809 to +0.013873 |
| Brier | −0.002244 | −0.003062 to −0.001450 |
| Log loss | −0.006266 | −0.008620 to −0.003947 |

**Conclusion:** Small AUROC improvement; uncertain primary AUPRC change; worse Brier/log loss. Outcome-blind mechanistic diagnostics identify plausible redundancy and measurement limitations but cannot attribute causal reasons for the performance pattern. Image-age-only sufficiency or clinical equivalence is **not established**.

**Methodological limits:** Fit/monitor data only, previously examined internal folds, no labels/predictions read in the diagnostic, groups across folds are not independent patients and should not be summed as a unique cohort, no external validation, no causal claims.
