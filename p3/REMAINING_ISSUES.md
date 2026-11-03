# P3 Remaining Issues

Date: 2026-11-03

1. **Clean P3 evaluation is still in progress.** The EHR encoder stage has
   completed and the CXR encoder is training. Fusion configurations have not
   produced a real development metric, so no final P3 comparison is claimed.

2. **The clean fold is internal development, not an independent test.** Its
   patients originate from corrected P1R training data and were isolated
   before fitting, which removes the identified supervised-encoder leakage.
   This does not turn it into an external or prospective cohort.

3. **Development reuse can make later work exploratory.** Fold 0 and all
   settings should be locked before its results are inspected. Repeated tuning
   after viewing outer-development metrics would consume that holdout and must
   be disclosed. A future external/prospectively sealed cohort is still needed
   for genuinely independent claims.

4. **ImageNet provenance is dataset-level.** The command records the exact
   local ResNet-34 file hash and permits it because ImageNet is a distinct
   nonclinical source with no MIMIC development labels or patients. There is
   no patient-identifier linkage file to test across those unrelated datasets;
   any alternative external initialization with unknown overlap is rejected.

5. **Nested monitor labels select checkpoints.** EHR, CXR, alignment, and
   fusion fitting use `fit`; `monitor` is within outer inner-training and is
   used for early stopping. Outer development is not used for preprocessing,
   gradient fitting, or checkpoint selection.

6. **One predefined fold is implemented in the commands.** Repeating outer
   folds can quantify variability, but fold definitions and aggregation must
   be prespecified before inspecting results. It is not valid to choose the
   best-looking fold.

7. **Calibration is not added.** AUROC, AUPRC, Brier score, and log loss are
   reported. Any future calibration model must be fitted within fit/monitor
   data and locked before outer-development application.

8. **Selective MLP remains the 4 GB memory bottleneck.** Batch size 1, AMP,
   frozen early layers, zero-worker loading, and accumulation are implemented.
   Actual peak VRAM must still be observed on the target RTX 3050. An OOM-safe
   reduction in accumulation microbatch size does not exist below 1; further
   memory changes would require a new documented implementation decision.

9. **The inherited P3 mode remains for reproducibility only.** It uses P1R
   supervised encoders with outer-development patient overlap and is now
   explicitly labeled not leakage-free. Its checkpoints/results must not be
   promoted as corrected P3 baselines.

10. **Historical validation/test remain excluded.** The clean CLI cannot name
    either split. Existing historical results are preserved but do not regain
    independence.
