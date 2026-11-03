# P3 — Unrestricted MLP Fusion Comparison

P3 compares three configurations under one subject-grouped clean protocol:

1. Frozen EHR/CXR encoders with a trainable unrestricted fusion MLP.
2. Selective fine-tuning of the final encoder layers with the same MLP.
3. Corrected SafeTRCG as the gated comparator.

The MLP consumes `concat(z_E, z_C, Delta_t)` and contains no reliability or
complementarity gate.

## Leakage-free clean protocol

The outer development subjects are assigned before preprocessing or
supervised encoder fitting. Learned preprocessing, encoder fitting, temporal
alignment, and checkpoint selection use only the clean inner-training roles.
Development representations are cached only from encoders never supervised or
selected on development patients. Checkpoint provenance, split fingerprints,
source hashes, and upstream completion markers are verified before downstream
stages load artifacts.

The Seed 42 internal split is:

| Role | Stays |
| --- | ---: |
| Fit | 2,944 |
| Monitor | 982 |
| Development | 982 |

This is internal training-derived development, not an external or prospective
test. Historical validation and test partitions are unavailable to the clean
CLI.

## Current status

As of 2026-11-03, implementation and focused CPU tests are complete, the clean
EHR encoder stage has completed, and the clean CXR encoder is training. No P3
fusion metric or final comparison is reported. The inherited pretrained mode
is retained only as exploratory and is explicitly classified as not
leakage-free.

See `MANUAL_COMMANDS.md` for staged reproduction and
`REMAINING_ISSUES.md` for scientific limitations.
