# P2 Remaining Blockers

Date: 2026-11-03

1. **The corrected Seed 42 run is still external/live.** Do not run model
   evaluation until that session finishes cleanly. Afterwards,
   `check-artifacts --require-complete` must confirm the corrected EHR, CXR,
   alignment, and fusion checkpoints. The appropriate corrected validation
   feature cache must also exist.

2. **A classification threshold has not been locked.** Error-correction counts
   require a threshold chosen exclusively from a training-derived development
   fold. The implementation refuses an unlocked, test-derived, or same-cohort
   threshold. This report does not invent one.

3. **EHR-risk and clinical-change cut points have not been locked.** Their
   edges must be chosen on training-derived development patients and recorded
   before evaluation. CXR-age bands may instead use a fixed protocol declared
   in advance. Evaluation-cohort quantiles are prohibited.

4. **The historical test set is not independent.** If it is used after every
   choice is frozen, the result must be called retrospective. A genuinely
   independent claim still requires an external or prospectively sealed
   cohort.

5. **Real-model adapter execution remains unverified by design.** The adapter
   was compiled and its data/provenance boundaries were tested synthetically,
   but checkpoint loading and inference were not executed because Seed 42 is
   currently training and GPU interference is forbidden. The first manual
   run should be the one-permutation validation smoke command after the GPU is
   free.

6. **Raw-image versus cached-representation protocol must remain explicit.**
   The corrected CLI swaps exact seed-matched cached CXR representations and
   entropy. If future P2 work changes transforms or encoders, raw donor images
   must be re-encoded via `recompute_cxr`; representations from another seed
   or encoder are invalid.

7. **Subgroup inference is descriptive.** Small/one-class groups may not
   support AUROC/AUPRC or stable confidence intervals. No multiplicity-adjusted
   confirmatory subgroup hypothesis family has been pre-registered.
