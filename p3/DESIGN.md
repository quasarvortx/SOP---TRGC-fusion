# P3 Unrestricted MLP Fusion Design

Date: 2026-11-03

## Intent

Implement Professor Phase P3 as an isolated, reproducible comparison of an
unrestricted fusion MLP against corrected SafeTRCG. The comparison must use
the corrected P1R cohort and inputs while excluding the historical test set
and the repeatedly inspected historical validation split from P3 model
selection.

## Selected approach

All configurations use the same deterministic, subject-grouped development
fold drawn only from the corrected P1R `train` split. The frozen MLP and
SafeTRCG configurations consume the corrected seed-matched cached features.
The selective MLP consumes the corresponding corrected event cache and CXR
paths so gradients can reach the final EHR Transformer block and ResNet
`layer4`. This is the only approach that makes actual encoder fine-tuning
possible without changing P1R artifacts.

The alternatives rejected were evaluating on historical validation, which is
not training-derived, and calling trainable adapters on frozen embeddings
"encoder fine-tuning," which would not satisfy the professor's requirement.

## Configurations

1. `frozen_mlp`: corrected 128-dimensional EHR and 512-dimensional CXR
   embeddings are frozen; only the fusion MLP and output layer train.
2. `selective_mlp`: the final EHR Transformer block plus output normalization
   and CXR ResNet `layer4` train with the fusion MLP; all earlier encoder
   parameters and both unimodal heads remain frozen.
3. `safe_trcg`: the corrected SafeTRCG `safe_age` architecture is initialized
   from corrected EHR/CXR heads and alignment weights, then fit on the same P3
   inner-training fold. Existing SafeTRCG checkpoints remain untouched.

For both MLP configurations:

`z_F = MLP(concat(z_E, z_C, Delta_t / 48))`

`logit = Linear(z_F)`

`Delta_t` is the corrected `cxr_age = 48 - cxr_hour`. The MLP contains no
reliability, concordance, complementarity, or gating branch.

## Evaluation and isolation

- Development selection uses AUPRC, with AUROC as a deterministic tie-break.
- Reports include AUROC, AUPRC, Brier score, log loss, loss, and trainable and
  total parameter counts.
- The CLI accepts no `test` split and never reads P1R validation/test caches.
- Split membership is subject-isolated and fingerprinted into checkpoints.
- Checkpoints are written atomically under a new child of `p3/runs/`; existing
  files are never overwritten without a compatible explicit resume.
- Resume requires an exact settings and split fingerprint match and restores
  model, optimizer, scaler, early-stopping state, history, and RNG state.

## Non-goals

This implementation does not run full training, GPU evaluation, calibration,
historical-test inference, or hyperparameter selection. It does not modify
P1R/P2 code or artifacts.
