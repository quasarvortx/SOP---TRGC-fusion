# P3 Leakage-Free Development Protocol Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a scientifically valid P3 option whose outer development subjects are excluded before preprocessing and every supervised encoder, alignment, and fusion fitting step.

**Architecture:** Keep `p3.train` as the explicitly exploratory inherited-checkpoint path. Add a staged `p3.clean_pipeline` CLI that creates one immutable subject-grouped outer development fold and a nested fit/monitor split, fits P1R preprocessing inside outer inner-training only, trains clean EHR/CXR encoders, caches clean representations, trains temporal alignment, and then trains the three P3 comparators from the same clean artifacts. Every artifact carries machine-checked subject and initialization provenance.

**Tech Stack:** Python, PyTorch, NumPy, pandas, scikit-learn, existing P1R cleaning and TRCG model classes.

**Spec:** User request dated 2026-11-03 in this session.

## Global Constraints

- Write only below `p3/`; preserve P1R/P2 artifacts and existing P3 runs.
- Never read historical validation/test rows for development or tuning.
- Do not run expensive training or GPU inference during implementation.
- Seed 42 commands must be resume-safe and viable on an RTX 3050 with 4 GB VRAM.
- The outer development labels may be used only for final reporting, never fitting or early stopping.

## Review Focus

- Multiple stays for one subject must remain in exactly one role.
- Unknown or overlap-ambiguous external initialization must be rejected.
- Any checkpoint fitted on an outer-development subject must be rejected before state loading.
- Resuming with a changed split or training configuration must fail before model mutation.
- Representation caches must match role IDs, labels, clean encoder provenance, and Delta_t.

---

### Task 1: Clean split and provenance contracts

**Files:**
- Create: `p3/clean_protocol.py`
- Test: `p3/test_clean_protocol.py`

- [x] Write failing synthetic tests for disjoint fit/monitor/development subjects, preprocessing scope, checkpoint overlap rejection, unknown initialization rejection, and cache provenance.
- [x] Run the focused tests and confirm failures are caused by the missing module.
- [x] Implement deterministic split manifests, subject hashing, immutable protocol metadata, and provenance validators.
- [x] Run the focused tests to green.

### Task 2: Staged clean artifacts and training

**Files:**
- Create: `p3/clean_pipeline.py`
- Test: `p3/test_clean_pipeline.py`

- [x] Write failing CPU tests for CLI test-data exclusion, accumulated optimizer steps, resume compatibility, and clean model construction.
- [x] Implement `prepare`, `train-encoder`, `cache-features`, `train-alignment`, and `train-fusion` stages with atomic outputs and exact resume state.
- [x] Reuse P1R cleaning and existing P3 models/metrics; keep data loaders role-bound to the clean manifest.
- [x] Run focused tests and one CPU synthetic smoke path.

### Task 3: Exploratory labeling and documentation

**Files:**
- Modify: `p3/train.py`
- Modify: `p3/IMPLEMENTATION_SUMMARY.md`
- Modify: `p3/MANUAL_COMMANDS.md`
- Modify: `p3/REMAINING_ISSUES.md`

- [x] Mark the inherited P1R checkpoint mode as exploratory and encoder-contaminated in emitted settings/summary without changing its computation.
- [x] Document exact clean Seed 42 stage and resume commands, artifact boundaries, and remaining scientific limitations.
- [x] Run all P3 CPU tests, compilation, CLI help, and read-only artifact-path checks.
