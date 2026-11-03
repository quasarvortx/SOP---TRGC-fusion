# P1R — Corrected Data and Training Pipeline

P1R is the versioned repair path for the 48-hour mortality pipeline. It does
not overwrite historical Stages 1–12 artifacts.

## Corrected cohort

| Partition | Stays | Deaths | Interpretation |
| --- | ---: | ---: | --- |
| Training | 4,908 | 736 | Model fitting and training-only preprocessing |
| Historical validation | 487 | 70 | Retrospective exploratory evaluation |
| Retrospective test | 1,227 | 176 | Previously examined; not for further tuning |

Fifty-five stays were excluded because a verified ICU discharge, hospital
discharge, or precise death timestamp occurred at or before the ICU admission
plus 48-hour prediction point. Equality at exactly 48 hours is excluded.
Date-only events that cannot establish within-day ordering remain explicitly
ambiguous rather than receiving an invented timestamp.

## Repairs

- `cohort.py` verifies label lineage, recomputes CXR timing, applies the
  48-hour eligibility boundary, and checks subject-level isolation.
- `ehr.py` applies deterministic unit repair and MedMod physiological ranges
  before fitting statistics on corrected training rows only.
- `build.py` writes versioned corrected artifacts beneath `p1r/artifacts/`.
- `runtime.py` prevents corrected runs from silently loading historical
  caches or affected SafeTRCG checkpoints.
- Training guards compute `pos_weight` from actual training labels and reject
  negative or non-finite objectives before backpropagation.

Only source and synthetic tests are public. Corrected manifests, audit rows,
event caches, fitted statistics, predictions, and checkpoints are excluded
because they contain restricted or patient-level information.

## Minimal verification

```powershell
$env:CUDA_VISIBLE_DEVICES = '-1'
python -B -m unittest discover -s p1r -p 'test*.py' -v
python -B -m unittest p1.test_verification -v
Remove-Item Env:CUDA_VISIBLE_DEVICES
```

Building real artifacts requires authorized MIMIC-derived inputs supplied via
`--historical-manifest` and `--all-stays`. Do not use the historical test
partition for model development.
