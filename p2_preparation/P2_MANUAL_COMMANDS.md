# P2 Manual Commands

Run from the repository root in PowerShell. Do not run the model commands
while corrected P1R training is active.

## 1. CPU-only verification (safe now)

These tests use only synthetic data and do not import Torch.

```powershell
$CpuPython = (Get-Command python).Source
$env:CUDA_VISIBLE_DEVICES = '-1'

& $CpuPython -B -m unittest discover -s p2_preparation -p 'test*.py' -v
& $CpuPython -B -m py_compile `
  p2_preparation\__init__.py `
  p2_preparation\guards.py `
  p2_preparation\p1r_adapter.py `
  p2_preparation\shuffling.py `
  p2_preparation\alignment.py `
  p2_preparation\error_correction.py `
  p2_preparation\metrics.py `
  p2_preparation\subgroups.py `
  p2_preparation\cli.py

Remove-Item Env:CUDA_VISIBLE_DEVICES
```

## 2. Inspect corrected Seed 42 paths without loading models (safe now)

```powershell
$CpuPython = (Get-Command python).Source
$ArtifactRoot = (Resolve-Path '.\p1r\artifacts').Path
& $CpuPython -B -m p2_preparation.cli check-artifacts `
  --artifact-root $ArtifactRoot `
  --seed 42
```

## 3. Confirm training completion (run only after the live session finishes)

This checks file existence and P1R provenance; it does not load a network.

```powershell
$Python = (Get-Command python).Source
& $Python -B -m p2_preparation.cli check-artifacts `
  --artifact-root $ArtifactRoot `
  --seed 42 `
  --require-complete
```

## 4. One-permutation corrected validation smoke (deferred)

Run only after training and corrected validation feature caching are complete
and the GPU is free. This performs inference but no optimization.

```powershell
$Python = (Get-Command python).Source
& $Python -B -m p2_preparation.cli shuffle-seed `
  --artifact-root $ArtifactRoot `
  --seed 42 `
  --split val `
  --repeats 1 `
  --modes random image_age_matched `
  --seed-control 12046 `
  --device cuda `
  --batch-size 256 `
  --output-dir 'p2_preparation\runs\seed42_val_shuffle_smoke'
```

The command refuses to overwrite an existing output directory's P2 files.
Choose a new run directory rather than deleting prior evidence.

## 5. Full corrected validation shuffle control (deferred)

Validation is exploratory, not independent.

```powershell
& $Python -B -m p2_preparation.cli shuffle-seed `
  --artifact-root $ArtifactRoot `
  --seed 42 `
  --split val `
  --repeats 100 `
  --modes random image_age_matched `
  --seed-control 12046 `
  --device cuda `
  --batch-size 256 `
  --output-dir 'p2_preparation\runs\seed42_val_shuffle_100'
```

## 6. Paired benefit, error correction, and fixed CXR-age subgroups

Do not proceed until a threshold has been locked on a training-derived
development fold. The prompt prevents this document from fabricating a value.

```powershell
$Threshold = [double](Read-Host 'Enter the threshold already locked on the training-derived development fold')

& $Python -B -m p2_preparation.cli analyze `
  --predictions 'p2_preparation\runs\seed42_val_shuffle_100\matched_predictions.csv' `
  --ehr-column ehr_probability `
  --fusion-column fusion_probability `
  --split val `
  --threshold $Threshold `
  --threshold-source training_derived_development_fold `
  --threshold-method 'pre-specified development-fold threshold' `
  --bootstrap 1500 `
  --seed 12046 `
  --group-variable cxr_age `
  --group-name cxr_age_group `
  --group-edges 0 12 24 48.0001 `
  --group-labels 0-12h 12-24h 24-48h `
  --group-source fixed_protocol `
  --group-method 'predefined image-age bands' `
  --subgroup-min-n 20 `
  --output-dir 'p2_preparation\runs\seed42_val_age_analysis'
```

For EHR-risk or clinical-change groups, rerun `analyze` into a new output
directory using `ehr_probability` or `ehr_change_norm` as `--group-variable`
and the development-locked values as `--group-edges`. Never derive those
edges from the validation or test patients.

## 7. Explicit retrospective test evaluation (not for development)

Run only after every model, calibration, threshold, group edge, and analysis
choice is frozen. The corrected test feature cache must already have been
built through the P1R commands. This is retrospective, not independent.

```powershell
& $Python -B -m p2_preparation.cli shuffle-seed `
  --artifact-root $ArtifactRoot `
  --seed 42 `
  --split test `
  --allow-retrospective-test `
  --repeats 100 `
  --modes random image_age_matched `
  --seed-control 12046 `
  --device cuda `
  --batch-size 256 `
  --output-dir 'p2_preparation\runs\seed42_retrospective_test_shuffle_100'
```

Use the already locked threshold with `analyze --split test
--allow-retrospective-test`; do not change it after observing these patients.
