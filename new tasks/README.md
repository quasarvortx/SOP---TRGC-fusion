# TRCG-Fusion — Additional Research Analyses

This folder collects the publication-safe code and aggregate results for six secondary analyses of the TRCG-Fusion project. The preserved P5 analysis population comprised 2,944 ICU stays from 2,648 subjects, including 442 deaths. All results are retrospective internal analyses of previously examined folds 2–4; they are not independent external validation.

## Contents

| Task | Question | Published material | Main finding |
|---|---|---|---|
| [1. Statistical comparison](task1_statistical_comparison/) | How do the models compare under paired uncertainty, and what are their computational profiles? | Paired subject-cluster bootstrap implementation and final report | Calibrated SafeTRCG improved AUROC, Brier score, and log loss over EHR-only in this internal analysis; intervals are descriptive and unadjusted for multiplicity. |
| [2. CXR shuffling](task2_cxr_shuffling/) | Does patient-specific CXR information contribute beyond a mismatched image? | Subject-safe donor-map implementation, final brief, and aggregate headline metrics | Correct pairing outperformed random and age-matched shuffling for SafeTRCG discrimination, supporting a patient-specific image-signal interpretation rather than a causal claim. |
| [3. Clinical change](task3_clinical_change/) | Do clinical-change inputs add useful information beyond image age? | Outcome-blind diagnostics, reusable statistical helpers, report, and aggregate summary | Clinical change produced a small AUROC gain in the retrained comparison but worsened raw Brier score and log loss; missingness and documentation intensity remain important confounders. |
| [4. CXR benefit/harm](task4_cxr_benefit_harm/) | Where did fusion improve or worsen individual squared error? | Case-stratification implementation, report, and privacy-safe aggregate summary | Calibrated fusion reduced individual squared error for 64.5% of stays, but subgroup estimates are exploratory and not causal. |
| [5. Cohort reproducibility](task5_cohort_reproducibility/) | Are cohort, timing, preprocessing, and split rules reproducible? | Final report plus links to the already published P1R implementation | The 48-hour cutoff and corrected cohort pipeline are documented; two date-only death timestamps remain intrinsically ambiguous. |
| [6. Calibration](task6_calibration/) | How well calibrated are the models, and what happens without CXR? | Calibration implementation, final report, model-level metrics, and publication-masked figures | Calibrated SafeTRCG Brier score was 0.104416. A genuine missing-CXR fallback experiment was not performed. |

The [consolidated report](consolidated/TRCG_Fusion_Consolidated_Results.pdf) gives a short cross-task summary. [PUBLICATION_MANIFEST.md](PUBLICATION_MANIFEST.md) records file provenance, SHA-256 values, and any publication-safe transformations.

## Reproduction scope

The Python files are snapshots of the scientific analysis implementations used in the private authenticated pipeline. Private patient loaders, authorization records, source inventories, checkpoints, predictions, and clinical caches are intentionally excluded. Consequently, modules that reference those private adapters are provided for method review and cannot execute the original patient analysis from this public repository alone.

The outcome-blind diagnostics and statistical helpers require Python, NumPy, SciPy, and scikit-learn. The existing public P1R and P2 code supplies cohort/preprocessing and shuffling primitives. Reproducing the numerical results additionally requires credentialed access to MIMIC-derived data and the locked private artifacts; those materials cannot be distributed here.

## Interpretation limits

- These analyses reuse internal folds that had already been examined; they do not constitute new external validation.
- Bootstrap intervals describe uncertainty conditional on the existing cohort, folds, checkpoints, and fitted models. They do not capture retraining or site-shift uncertainty.
- CXR shuffling is a negative-control perturbation of cached representations, not a causal intervention on radiographs.
- Clinical-change features are affected by EHR charting time, missingness, and documentation intensity.
- Two mortality records contain date-only timestamps and cannot be placed unambiguously relative to the exact 48-hour boundary.
- Missing-CXR fallback performance has not been experimentally established.

No patient-level rows, identifiers, donor assignments, prediction arrays, model weights, private approvals, or protected source inventories are included.
