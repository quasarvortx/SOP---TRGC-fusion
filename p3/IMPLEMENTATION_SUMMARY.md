# P3 Implementation Summary

Date: 2026-11-03
Clean protocol version: `p3-clean-v1`

## Leakage finding and classification

The original `p3.train` mode is preserved, but it is not leakage-free. It
creates its subject-grouped fold after loading P1R Seed 42 representations and
checkpoints whose EHR/CXR encoders were supervised on the entire corrected
P1R training partition. Its emitted classification is now:

`exploratory_pretrained_encoder_overlap_not_leakage_free`

No historical P1R checkpoint or result was changed.

## Leakage-free option

`p3.clean_pipeline` implements a separate staged protocol:

1. `prepare` filters the corrected P1R manifest to `split == train`, assigns
   the outer development subjects first, and then divides only the remaining
   subjects into nested `fit` and `monitor` roles. Multiple stays from a
   subject cannot cross roles.
2. P1R EHR cleaning is reused, but numeric statistics and categorical
   vocabularies are re-fitted using only outer-inner-training subjects
   (`fit + monitor`). Role-specific event caches are rebuilt below the clean
   P3 root. Outer development rows do not contribute learned preprocessing.
3. `train-encoder` initializes and supervises EHR/CXR encoders only on `fit`
   subjects. `monitor` subjects select checkpoints; outer development is not
   loaded. CXR permits random initialization or a locally supplied ResNet-34
   ImageNet checkpoint whose provenance declares no MIMIC patient overlap and
   no development-label use. P1R supervised encoder initialization is not
   permitted in clean mode.
4. `cache-features` validates clean encoder provenance before loading weights,
   recomputes EHR-at-48h, causal EHR-at-CXR, CXR, Delta_t, anchor, EHR-quality,
   and CXR-entropy features, and binds each cache to exact encoder checkpoint
   SHA-256 values. Development representations therefore come from encoders
   never supervised or selected on outer-development patients.
5. `train-alignment` fits temporal/cross-modal projectors on clean `fit`
   representations and selects with `monitor`; it never opens development
   features.
6. `train-fusion` trains Frozen MLP, Selective MLP, or corrected SafeTRCG on
   `fit`, selects on `monitor`, and evaluates the selected checkpoint once on
   the outer development role. All configurations start from the same clean
   encoder checkpoints and split protocol. SafeTRCG additionally uses the
   clean alignment checkpoint; Selective MLP fine-tunes only its declared
   final encoder layers.

The outer result is classified as
`leakage_free_internal_development`, not as an external or genuinely
independent test result.

## Provenance and resume safeguards

- `p3/clean_protocol.py` stores an immutable split fingerprint, role subject
  hashes, and exact subject lists in checkpoint provenance.
- A checkpoint is rejected before model mutation if its fold, component,
  fitted subjects, label-trained subjects, initialization, or historical-data
  flags are incompatible.
- Any fitted or label-trained outer-development subject causes a hard failure.
- Unknown external patient overlap, development-label use, and unapproved
  initialization kinds cause hard failures.
- Feature sidecars validate role IDs, labels, Delta_t, clean encoder
  provenance, and exact encoder checkpoint hashes.
- Last checkpoints contain optimizer/scaler, early-stopping state, history,
  settings, provenance, and Python/NumPy/Torch/CUDA RNG state.
- Completed stages/runs are immutable. Incomplete `prepare` is safely rebuilt;
  training resumes only from a compatible `last.pt`.

## RTX 3050 4 GB operation

The pipeline is stagewise: encoder fitting, inference-only feature caching,
small alignment heads, and fusion fitting do not share one monolithic GPU
graph. CXR and Selective MLP commands use batch size 1 with gradient
accumulation and AMP. Frozen-feature MLP/SafeTRCG use larger cached-feature
batches. Data loaders use zero workers, and no full patient tensor collection
is moved to GPU.

## Verification and current execution status

- Focused CPU tests cover subject grouping, preprocessor scope,
  development-subject overlap rejection, wrong-fold rejection, unknown
  initialization rejection, checkpoint-before-state-load validation,
  accumulated optimizer steps, cache alignment, deterministic folds/resume,
  metrics, models, and inherited-mode labeling.
- The new modules and existing changed trainer compile successfully.
- CLI help and the actual corrected P1R manifest/checkpoint layout were checked.
- The local ImageNet ResNet-34 checkpoint used by the manual command exists.

The clean EHR encoder has completed and the clean CXR encoder is currently
training. No fusion training, development metric generation, historical
validation/test access, or P3 performance claim has been made.
