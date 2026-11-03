# P3 Manual Commands

Run from the repository root in PowerShell. The clean CLI has no
historical validation/test option. Use a new clean root instead of deleting or
overwriting a prior protocol.

## 1. CPU verification

```powershell
$Python = (Get-Command python).Source
$env:CUDA_VISIBLE_DEVICES = '-1'

& $Python -B -m unittest discover -s p3 -p 'test*.py' -v
& $Python -B -m py_compile `
  p3\clean_protocol.py p3\clean_pipeline.py p3\train.py `
  p3\data.py p3\datasets.py p3\models.py p3\metrics.py p3\checkpointing.py
& $Python -B -m p3.clean_pipeline --help

Remove-Item Env:CUDA_VISIBLE_DEVICES
```

## 2. Define the clean Seed 42 paths

```powershell
$ArtifactRoot = (Resolve-Path '.\p1r\artifacts').Path
$CleanRoot = Join-Path $PWD 'p3\clean\seed42_fold0'
$ImageNet = Join-Path $env:USERPROFILE '.cache\torch\hub\checkpoints\resnet34-b627a593.pth'

if (-not (Test-Path -LiteralPath $ImageNet -PathType Leaf)) {
  throw "Required local ImageNet checkpoint is missing: $ImageNet"
}
```

## 3. Create the split before learned preprocessing

This creates the immutable outer fold, nested fit/monitor roles, inner-only
preprocessor, and role event caches. It reads only corrected P1R `train` rows.

```powershell
& $Python -B -m p3.clean_pipeline prepare `
  --artifact-root $ArtifactRoot `
  --clean-root $CleanRoot `
  --seed 42 --split-seed 12046 `
  --outer-folds 5 --outer-fold 0 `
  --monitor-folds 4 --monitor-fold 0
```

Re-running the same command verifies a complete preparation or safely resumes
an incomplete one. Changed split settings are rejected.

## 4. Train clean encoders

These are expensive GPU commands and were not run during implementation.

```powershell
& $Python -B -m p3.clean_pipeline train-encoder `
  --clean-root $CleanRoot --model ehr --seed 42 --device cuda `
  --batch-size 16 --accumulation-steps 2 `
  --epochs 35 --patience 8 --lr 3e-4

& $Python -B -m p3.clean_pipeline train-encoder `
  --clean-root $CleanRoot --model cxr --seed 42 --device cuda `
  --cxr-init imagenet --imagenet-checkpoint $ImageNet `
  --batch-size 1 --accumulation-steps 16 `
  --epochs 35 --patience 8 --lr 2e-5
```

To resume either interrupted command, repeat it exactly and append `--resume`.
Do not append `--resume` after the corresponding `*_complete.json` exists.

## 5. Cache clean representations

Each command performs inference only. Batch size 1 is the conservative 4 GB
setting. It does not train or select on the outer development role.

```powershell
& $Python -B -m p3.clean_pipeline cache-features `
  --clean-root $CleanRoot --role fit --device cuda --batch-size 1

& $Python -B -m p3.clean_pipeline cache-features `
  --clean-root $CleanRoot --role monitor --device cuda --batch-size 1

& $Python -B -m p3.clean_pipeline cache-features `
  --clean-root $CleanRoot --role development --device cuda --batch-size 1
```

Existing caches are not overwritten. `--force` exists only for an intentional
rebuild after verifying that the clean encoder artifacts are the desired ones.

## 6. Train clean temporal alignment

```powershell
& $Python -B -m p3.clean_pipeline train-alignment `
  --clean-root $CleanRoot --seed 42 --device cuda `
  --batch-size 128 --epochs 50 --patience 8 --lr 1e-3
```

For an interrupted run, repeat exactly and append `--resume`.

## 7. Train the three comparable clean configurations

These commands use the same split fingerprint and clean EHR/CXR initialization.
They fit/select only with `fit`/`monitor`, then write one outer-development
prediction file and metric summary. Do not tune commands after reading those
development results.

```powershell
& $Python -B -m p3.clean_pipeline train-fusion `
  --clean-root $CleanRoot `
  --output-dir 'p3\clean_runs\seed42_fold0_frozen_mlp' `
  --config frozen_mlp --seed 42 --device cuda `
  --batch-size 128 --accumulation-steps 1 `
  --epochs 30 --patience 6 --lr 3e-4

& $Python -B -m p3.clean_pipeline train-fusion `
  --clean-root $CleanRoot `
  --output-dir 'p3\clean_runs\seed42_fold0_selective_mlp' `
  --config selective_mlp --seed 42 --device cuda `
  --batch-size 1 --accumulation-steps 8 `
  --epochs 30 --patience 6 --lr 3e-4 --encoder-lr 1e-5

& $Python -B -m p3.clean_pipeline train-fusion `
  --clean-root $CleanRoot `
  --output-dir 'p3\clean_runs\seed42_fold0_safe_trcg' `
  --config safe_trcg --seed 42 --device cuda `
  --batch-size 128 --accumulation-steps 1 `
  --epochs 30 --patience 6 --lr 3e-5
```

To resume, repeat the exact corresponding command and append `--resume`.
Changing batch size, accumulation, learning rate, architecture, source
checkpoint, or split makes resume fail by design.

The completed run contains `best.pt`, `last.pt`, `history.csv`,
`development_predictions.csv`, `summary.json`, and immutable `complete.json`.

## 8. Preserved inherited mode

`python -m p3.train` remains available only to reproduce the original
inherited-checkpoint experiment. Its outputs are explicitly classified as
`exploratory_pretrained_encoder_overlap_not_leakage_free`; do not compare them
as leakage-free P3 baselines.
