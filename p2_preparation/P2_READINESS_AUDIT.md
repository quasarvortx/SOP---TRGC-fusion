# P2 Readiness Audit

Date: 2026-11-03
Scope: read-only audit of corrected P1R/Stage 11–12 inference and evaluation code

No model was loaded, no GPU inference was started, and no real patient
predictions or historical test records were opened during this audit.

## 1. Corrected checkpoint loading

Status: **PASS for implementation; execution intentionally deferred**.

- Corrected runs are selected by `TRCG_ARTIFACT_ROOT` and require a valid
  `p1r_run.json`; historical-root reuse is rejected in
  `p1r/runtime.py:17-38`.
- Existing seed-specific names are defined in `scripts/stage12_common.py:10-40`.
  Seed 42 uses:
  `trcg_stage2_ehr_seed42_best.pt`,
  `trcg_stage2_cxr_seed42_best.pt`,
  `trcg_stage3_align_seed42_best.pt`, and
  `trcg_stage11_safe_age_seed42_best.pt`.
- The existing finalizer reconstructs the model from the EHR/CXR heads,
  alignment state, and fusion state at `scripts/36_stage12_finalize.py:23-32`.
- The isolated implementation validates the P1R marker and resolves these
  exact paths without importing Torch at `p2_preparation/guards.py:64-93`.
  Lazy model construction is at `p2_preparation/p1r_adapter.py:191-230`.
- `scripts/18_train_stage7_refinement.py:36-39` creates historical directories
  and auto-selects CUDA at import time. P2 therefore does not import that
  script; it reconstructs the audited SafeTRCG forward path inside the
  isolated adapter.

## 2. Matched EHR/CXR predictions

Status: **PASS**.

- Raw paired loading preserves each manifest row's image, EHR event cache,
  `cxr_hour`, label, and stay ID at
  `scripts/08_train_temporal_alignment.py:71-107`.
- Seed-matched feature extraction encodes the image, constructs the causal
  EHR-at-CXR anchor, computes `cxr_age = 48 - cxr_hour`, and checks labels
  against the manifest at `scripts/33_stage12_cache_features.py:51-105`.
- SafeTRCG consumes recipient `ehr_at_48`, `ehr_at_cxr`, `cxr`, `cxr_age`,
  anchor validity, EHR quality, and CXR entropy at
  `scripts/18_train_stage7_refinement.py:116-140`.
- Existing validation prediction export obtains the EHR anchor and fusion
  probability from the same model call at
  `scripts/35_stage12_train_fusion.py:35-50`.
- Multi-seed evaluation aligns by `stay_id` and verifies labels and subjects
  across seeds at `scripts/36_stage12_finalize.py:51-82`.
- P2 feature loading rechecks the feature IDs, subjects, and labels against
  the active corrected manifest at `p2_preparation/p1r_adapter.py:49-108`.
  Paired prediction frames are independently aligned at
  `p2_preparation/alignment.py:32-57`.

## 3. Patient-level CXR swapping

Status: **FAIL in historical Stage 10; PASS in P2 implementation**.

The historical permutation function at
`scripts/26_stage10_image_shuffle.py:56-64` permutes rows, optionally within
age quartiles, but does not inspect `subject_id`. Consequently it can retain
the same row, swap between two stays belonging to the same patient, or leave
singleton age-bin rows unchanged. It also reads historical roots directly at
`scripts/26_stage10_image_shuffle.py:28-30` and hard-codes the old 490-row
validation cohort at `scripts/26_stage10_image_shuffle.py:82-86`.

The historical intervention itself correctly identifies the image-derived
channels—`cxr` and `cxr_entropy`—at
`scripts/26_stage10_image_shuffle.py:67-72`. P2 retains that principle but
adds subject-safe one-to-one assignments:

- random and image-age-matched permutations:
  `p2_preparation/shuffling.py:98-134`;
- joint CXR representation/entropy substitution while recipient EHR, label,
  anchor, quality, and Delta_t remain fixed:
  `p2_preparation/shuffling.py:138-182`;
- repeated prediction after every substitution, with optional raw-image
  representation recomputation callback:
  `p2_preparation/shuffling.py:194-310`.

The default corrected CLI uses the exact seed-matched frozen representation
already produced by the corrected CXR encoder. If raw images are supplied in
a later protocol, `recompute_cxr` must encode the donor image with that same
frozen encoder and return both `cxr` and `cxr_entropy`.

## 4. Leakage and evaluation risks

| Finding | Evidence | P2 handling |
| --- | --- | --- |
| Historical validation has already selected checkpoints/variants. | `p1r/remaining_issues.md:16-20`; `scripts/26_stage10_image_shuffle.py:12-13` | Validation outputs are labeled exploratory. |
| Historical test was examined previously. | `p1r/remaining_issues.md:18-20` | Test access requires an explicit flag and is labeled retrospective, never independent. |
| Historical shuffle permits same-subject/self assignment. | `scripts/26_stage10_image_shuffle.py:56-64` | Subject-safe derangements; impossible cohorts fail. |
| Historical subgroup quartiles are fitted on evaluation predictions. | `scripts/25_stage9_contribution_analysis.py:343-347` | P2 requires locked development/fixed-protocol edges and rejects test-derived edges. |
| Existing finalizer bootstrap omits log loss. | `scripts/36_stage12_finalize.py:105-125` | P2 includes AUROC, AUPRC, Brier, and log loss. |
| Existing Brier difference is fusion minus EHR, where negative means benefit. | `scripts/36_stage12_finalize.py:118-125` | P2 uses positive-is-fusion-better for every metric. |
| Existing finalizer auto-selects CUDA through shared imports. | `scripts/stage11_common.py:17-21` | P2 imports no Torch until explicit `shuffle-seed`. Device is an explicit CLI argument. |
| Row-position joins can misalign outcomes and predictions. | Existing finalizer correctly guards this at `scripts/36_stage12_finalize.py:67-76`. | P2 independently rejects duplicate/different IDs and label/subject mismatches. |

## 5. Missing historical functionality now supplied

- Development-provenance threshold guard and patient-level correction/harm
  accounting: `p2_preparation/error_correction.py:13-100`.
- Four-metric paired comparison and subject-clustered bootstrap:
  `p2_preparation/metrics.py:63-145`.
- Locked risk/age/clinical-change/other numeric group assignment and robust
  empty/small/one-class reporting:
  `p2_preparation/subgroups.py:18-171`.
- Read-only artifact inspection, frozen seed shuffling, and paired analysis
  commands: `p2_preparation/cli.py`.

## Evaluation classification

- Corrected validation analyses: **exploratory** because validation has been
  repeatedly inspected and used for model selection.
- Historical test analyses after all choices are frozen: **retrospective**.
- Genuinely independent evaluation: **not currently available**; it requires
  a prospectively sealed or external cohort.
