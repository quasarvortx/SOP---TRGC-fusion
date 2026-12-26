# Phase 3 aggregate results

This directory contains reviewed, aggregate-only projections from authenticated
local evidence. The private evidence JSON files are not redistributed. Source
filenames and SHA-256 digests are recorded in `provenance.json`; the projection
code authenticates each input before parsing it and rejects unreviewed fields,
identifier-bearing structures, private paths, sparse unsuppressed subgroup
cells, unsupported evidence types, and existing output files.

The CSV files preserve the numeric lexemes in the authenticated JSON. They are
not rounded for display. Paper tables and figures may round only at rendering
time.

## Experimental separation

- The reference results use the recording-time-corrected configuration, outer
  folds 2/3/4, seeds 42/43/44, and disabled learned clinical-change
  conditioning.
- Arm A is an independently evaluated measurement-correction sensitivity.
- Arm B is an independently evaluated same-subject-negative-masking
  sensitivity.
- Arm C remains blocked: the provenance issue is unresolved, the exclusion
  experiment was not performed, and this directory contains no Arm C effect
  estimate.
- Duplicate/unit policy V2 is a synthetically verified candidate, not part of
  the evaluated reference pipeline.

The subgroup table retains explicit `SUPPRESSED` records and omits numerical
values for those cells. These aggregate projections do not contain patient
identifiers, predictions, donor assignments, score shards, checkpoints, fitted
preprocessing artifacts, or private caches.

## Rebuilding

Use `tools/release/build_phase3_results.py` with one `--evidence KEY=PATH` and
one `--sha256 KEY=DIGEST` argument per authenticated input. Run
`python -m pytest tests/release/test_build_phase3_results.py` before rebuilding.
The utility intentionally refuses to overwrite an existing projection.

These tables support result auditing; they are not evidence of an independent
clinical reproduction or external validation.

The `targeted_combined_v1/` subdirectory is a distinct, authenticated aggregate-only projection from the later T0–T9 sensitivity investigation. It must not be pooled with the corrected reference or Arm A/B tables. See `docs/targeted_combined_sensitivity.md` for its execution and interpretation boundary.
