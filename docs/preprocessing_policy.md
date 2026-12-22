# Phase 3 preprocessing and sensitivity policy

The recording-time-corrected reference pipeline remains unchanged. The files in `scripts/phase3/preprocessing/` preserve authenticated audit algorithms and a separate conservative duplicate/unit policy candidate. They do not represent a new clinical replay.

## Reference versus candidate policy

The evaluated reference used its original pinned preprocessing. `measurement_policy_v2.py` is a synthetically verified candidate that groups exact stay/variable/measurement-time observations, excludes unavailable or temporally invalid rows, retains exact agreement, and masks unresolved conflicts. Its FiO2 handling requires recognized row units or an independently verified dictionary unit; the optional magnitude sensitivity is isolated and is not clinical unit authentication.

Policy V2 was not adopted by the reference models. No complete V2 raw replay, refitting, model selection, calibration, or dependent evaluation was performed. It is not a clinically approved source-precedence rule. Adoption would require a separately approved, hash-pinned replay and reevaluation of every affected dependency.

## Sensitivity arms

- Arm A applies selected measurement unit/cell corrections and was trained and evaluated independently.
- Arm B changes alignment by masking same-subject negatives and was trained and evaluated independently.
- Arm C is provenance investigation only; it was not executed as an exclusion experiment.

These arms and policy V2 were not jointly applied to the corrected reference models. The source registry at `configs/phase3/sensitivity_sources.json` records exact hashes and labels the one portable path adaptation. The original Arm B calibration runner remains privately authenticated by hash; the public adapter only replaces machine-specific roots and did not produce the historical result.

Clinical execution still requires credentialed data, private checkpoints, private aggregate gates, and separately authorized local artifact roots. Synthetic policy tests run with:

```text
python -m pytest -q tests/phase3/test_measurement_policy_v2.py tests/phase3/test_sensitivity_provenance.py
```
