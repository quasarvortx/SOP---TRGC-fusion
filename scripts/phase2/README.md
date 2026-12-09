# Phase 2 runners

These files preserve the final selected experiment entry points and original basenames for evidence traceability. They are not a turnkey pipeline.

- `availability/`: corrected temporal audit, episode/tensor generation, context checks, and CXR provenance replay.
- `training/`: corrected unimodal/fusion training, validation calibration, and outer evaluation.
- `missing_cxr/`: simulated unavailability, EHR fallback, genuine no-eligible-AP evaluation, and availability sensitivity.
- `historical_evaluation/`: separate metadata, episode, tensor, validation, sealing, test, and statistics stages.
- `statistics/`: corrected paired inference and synthetic-only correctness tests.
- `complexity/`: synthetic random-weight complexity benchmark.

The runners retain their original authorization and provenance gates. Private authorization files, verification bindings, manifests, predictions, tensors, fitted calibration artifacts, and checkpoints are intentionally absent. Do not bypass those gates or combine the historical stages into an automatic test-access workflow.
