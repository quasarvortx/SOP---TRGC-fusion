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

## Interpretation boundary

The investigations test robustness and mechanisms. They do not establish consistent superiority over simpler fusion architectures, independent external validation, or faithful reproduction of every competing method. Retrospectively selected folds and the previously examined historical test population must be considered when interpreting results.
