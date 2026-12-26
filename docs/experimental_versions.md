# Experimental versions

SafeTRCG has several scientifically distinct versions. They must not be combined in prose, configuration, or result interpretation.

## Corrected reference pipeline

The principal corrected evaluation used outer folds 2, 3, and 4 with seeds 42, 43, and 44. Learned clinical-change conditioning was disabled. This reference underlies the principal corrected evaluation and the P12/P13/P15 substitution, reliability, and subgroup investigations.

The P12–P15 package pins eight historical dependencies in `configs/phase3/reference_versions.json`. Five share basenames with later public Phase 2 files but have different complete hashes. The authenticated historical dependency copies therefore live separately under `scripts/phase3/reference/historical/`; they do not replace the later public versions. The exact historical producing Git commit is unknown.

## Sensitivity and candidate versions

- **Arm A:** selected measurement unit/cell corrections, independently trained and evaluated.
- **Arm B:** same-subject negative masking in alignment, independently trained and evaluated.
- **Arm C:** provenance/dependency investigation only. The exclusion experiment was not performed and there is no effect estimate.
- **Conservative policy V2:** synthetically verified candidate duplicate/unit policy. It was not incorporated into the evaluated reference, is not a clinically approved precedence policy, and has no full raw replay or downstream model evaluation.

Arm A, Arm B, Arm C, and policy V2 were not jointly applied to the corrected reference models.

## Targeted combined V1 sensitivity

The later `targeted-combined-v1` investigation applied authenticated duplicate-V2 handling and a conservative explicit-unit policy in one separate sensitivity run while preserving folds 2–4, seeds 42/43/44, roles, schedules, and model families. It is neither the corrected reference nor a retroactive combination of Arms A/B/C. Its execution map, public source boundary, aggregate outputs, and interpretation limits are documented in [`targeted_combined_sensitivity.md`](targeted_combined_sensitivity.md).

## Historical clinical-change investigation

The F6C consolidation authenticated 13 source files for a separate historical clinical-change-head investigation. Five differ from later same-path public modules and eight were previously absent, so the authenticated versions are preserved under `scripts/phase3/clinical_change_historical/` rather than overwriting the corrected reference implementation.

This source lineage includes eight configurations across three folds and three seeds (72 trained heads) and recovered training-history structure. It is not the final SafeTRCG reference model. Selected-monitor numerical results are not published here, and independent historical outer-evaluation metrics for these heads are not fully authenticated. The source therefore does not demonstrate that learned clinical-change conditioning improved generalization.

## Interpretation boundary

The investigations test robustness and mechanisms. They do not establish consistent superiority over simpler fusion architectures, independent external validation, or faithful reproduction of every competing method. Retrospectively selected folds and the previously examined historical test population must be considered when interpreting results.
