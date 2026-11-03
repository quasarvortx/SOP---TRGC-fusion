# P2 Evaluation Preparation Design

Date: 2026-11-03

## Intent

Prepare a read-only, reproducible implementation for Professor Task 2 without
touching the live corrected P1R training run.  The implementation evaluates
paired EHR-only and fusion probabilities, constructs patient-level CXR
negative controls, quantifies error correction and incremental benefit, and
supports predefined subgroup analyses.

## Constraints and non-goals

- Every new artifact lives under `p2_preparation/`.
- Existing code, data, checkpoints, caches, logs, and results are read-only.
- Preparation tests use small synthetic arrays on CPU and never import Torch.
- No real-patient inference or full evaluation is run in this phase.
- The historical test split is never used to choose thresholds, bins,
  calibration, models, permutations, or any other evaluation setting.
- The code does not train, calibrate, or overwrite model artifacts.

## Approaches considered

1. Modify the Stage 12 finalizer and Stage 10 shuffle script. Rejected because
   both are coupled to CUDA and protected live-pipeline paths.
2. Shuffle already-computed final patient predictions. Rejected because this
   does not test whether the model uses the recipient-specific image.
3. Build an isolated, model-agnostic evaluation library that shuffles
   seed-specific image inputs/representations and accepts a prediction
   callback. Selected because it preserves the live pipeline, permits honest
   CPU tests, and forces real P2 execution to recompute fusion predictions.

## Design

The CXR permutation is a one-to-one donor assignment.  Donors must belong to
different subjects.  Random mode samples reproducible derangements.  Age-
matched mode solves a seeded, subject-constrained linear assignment that
globally minimizes total absolute donor/recipient image-age difference.  It
records row-level mismatch plus mean, maximum, and percentile summaries.
Both modes preserve
the recipient's label, EHR features, identifiers, anchor validity, EHR
quality, and primary-control `cxr_age`/Delta_t.  Only the CXR representation
and its derived entropy move together.  If raw images rather than compatible
seed-specific representations are supplied, the execution adapter must encode
the donor images with the same frozen CXR encoder before fusion prediction.

Prediction comparisons align strictly by `stay_id`, then verify `subject_id`
and label equality.  Classification changes require a locked threshold with
development provenance.  Metric differences use a single convention:
positive values always mean fusion improved over EHR (fusion minus EHR for
AUROC/AUPRC; EHR minus fusion for Brier/log loss).

Bootstrap resampling draws subjects with replacement and includes every stay
for each sampled subject.  Subgroups are supplied by a predefined group
column or by externally locked group edges; evaluation-cohort quantiles are
not created by this implementation.  Empty, one-class, and undersized groups
are reported as unavailable/insufficient rather than assigned unsupported
significance claims.

## Deliverables

The package contains artifact/split guards, P1R checkpoint layout validation,
CXR permutations and feature substitution, prediction alignment, correction
analysis, paired metrics and clustered bootstrap, subgroup summaries, a
read-only analysis CLI, focused synthetic tests, and the four requested P2
reports.
