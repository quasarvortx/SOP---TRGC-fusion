# TRCG-Fusion | Professor Task 1: Direct Comparisons and Computational Complexity
**Secondary/post-hoc research report | 18 November 2026**

**Decision:** Statistical reanalysis completed; synthetic model-complexity and repeated hardware measurements completed. Interpret all uncertainty intervals as *nominal descriptive* intervals only. The scientific protocol remains pending approval, and no multiplicity-adjusted inference has been performed.

## 1. Scope and population
The authenticated P5 v6 internal outer-fold replication includes folds 2, 3 and 4, and seeds 42, 43 and 44. The pooled analysis covers **2,944 ICU stays, 2,648 disjoint subjects, and 442 deaths**. Six models were evaluated. The original sealed results were not retrained, recalibrated, or overwritten; this is **not independent final/external validation**.

Stage 2A: calibrated probabilities primary, raw probabilities sensitivity; within-fold averaging of three seed predictions before pooling. For each of six planned model pairs, AUROC, AUPRC, Brier and log loss were compared as model A minus model B. Within each fold, 2,000 paired subject-cluster bootstrap resamples (RNG seed 4242) preserve all stays for selected subjects; nominal percentile 95% CIs are reported. The same subject sample was used for both compared models. All reported comparisons have 2,000 valid replicates. Fold/seed summaries are descriptive (only three folds and three seeds).

## 2. Calibrated pooled performance
| Model | AUROC ↑ | AUPRC ↑ | Brier ↓ | Log loss ↓ |
|---|---:|---:|---:|---:|
| EHR-only | 0.792072 | 0.437600 | 0.105523 | 0.347619 |
| Frozen MLP | 0.794875 | 0.412506 | 0.107038 | 0.351816 |
| SafeTRCG | 0.798914 | 0.447220 | 0.104416 | 0.343817 |
| Null-W | 0.796609 | 0.441296 | 0.104812 | 0.345060 |
| Age-W | 0.797981 | 0.447100 | 0.104520 | 0.344158 |
| Null-U | 0.797204 | 0.439482 | 0.104926 | 0.345246 |

These values match the original P5 sealed pooled metrics. They are metrics of the **pooled seed-averaged ensemble**, not averages of per-fold metric values.

## 3. Direct paired comparisons (calibrated predictions)
The direction is always **first model minus second model**. Positive AUROC/AUPRC and negative Brier/log loss favor the first model. Values are point differences and nominal 95% paired bootstrap percentile intervals; no adjustment for multiple comparisons.

| Comparison | AUROC difference [95% CI] | AUPRC difference [95% CI] |
|---|---|---|
| SafeTRCG − EHR-only | +0.006842 [+0.001731, +0.012111] | +0.009620 [-0.011150, +0.032310] |
| SafeTRCG − Frozen MLP | +0.004039 [-0.006586, +0.015121] | +0.034715 [+0.009145, +0.060119] |
| SafeTRCG − Age-W | +0.000933 [-0.000025, +0.001877] | +0.000120 [-0.002953, +0.003391] |
| SafeTRCG − Null-W | +0.002305 [+0.001109, +0.003491] | +0.005925 [+0.001328, +0.009760] |
| Age-W − Null-W | +0.001372 [+0.000455, +0.002281] | +0.005805 [+0.001512, +0.009227] |
| Null-U − Null-W | +0.000595 [-0.001452, +0.002787] | -0.001813 [-0.010973, +0.006462] |

| Comparison | Brier difference [95% CI] | Log-loss difference [95% CI] |
|---|---|---|
| SafeTRCG − EHR-only | -0.001106 [-0.002189, -0.000023] | -0.003802 [-0.006767, -0.000726] |
| SafeTRCG − Frozen MLP | -0.002621 [-0.004600, -0.000691] | -0.007999 [-0.013678, -0.002260] |
| SafeTRCG − Age-W | -0.000104 [-0.000286, +0.000081] | -0.000341 [-0.000869, +0.000207] |
| SafeTRCG − Null-W | -0.000396 [-0.000645, -0.000167] | -0.001243 [-0.001917, -0.000573] |
| Age-W − Null-W | -0.000292 [-0.000489, -0.000095] | -0.000902 [-0.001428, -0.000349] |
| Null-U − Null-W | +0.000114 [-0.000323, +0.000562] | +0.000186 [-0.001109, +0.001419] |

**Interpretation.** SafeTRCG exceeds EHR-only in pooled calibrated AUROC and has lower Brier and log loss; its AUPRC interval includes zero. SafeTRCG exceeds Null-W across all four pooled calibrated metrics, with nominal intervals excluding zero. Age-W also exceeds Null-W across all four metrics. SafeTRCG and Age-W differ only minimally, with all four intervals including zero. Differences between Null-U and Null-W are unresolved. None of these descriptive CI findings are claimed statistically significant after familywise adjustment.

The Age-W vs Null-W contrast is an **age/context ablation**, not proof that image age by itself explains the improvement. Isolating age alone and disentangling clinical-change inputs requires the later feature-diagnostic task.

## 4. Fold and seed variability
SafeTRCG outperformed EHR-only on all four calibrated metrics in **all three folds**, but it did not consistently dominate Frozen MLP or Age-W in each fold. Across-fold calibrated AUROC standard deviation (for within-fold seed-averaged predictions) was 0.005159 for SafeTRCG, 0.006888 for EHR-only, and 0.026807 for Frozen MLP. Across individual pooled-seed AUROCs, the standard deviation was 0.012229 for SafeTRCG versus 0.009371 for EHR-only. Therefore SafeTRCG cannot be called universally more stable; these estimates describe only three fold and seed realizations.

## 5. Model parameters and profiler-counted FLOPs
Exact constructed-topology parameter counts use verified P5 v6 categorical vocabularies `(0, 3, 6, 6)` in all nine fold/seed contexts. Each CXR encoder has 21,285,185 parameters; the EHR encoder has 274,561. The full neural pipeline represents unique registered parameters of EHR, CXR and primary model.

| Model | Primary total | Primary trainable* | Full neural pipeline | Counted GFLOPs† |
|---|---:|---:|---:|---:|
| EHR-only | 274,561 | 274,561 | 274,561 | 0.0219 |
| Frozen MLP | 197,889 | 197,889 | 21,757,635 | 7.3488 |
| SafeTRCG | 628,502 | 578,324 | 22,188,248 | 7.3496 |
| Null-W | 357,523 | 240,913 | 21,917,269 | 7.3491 |
| Age-W | 357,523 | 240,913 | 21,917,269 | 7.3491 |
| Null-U | 357,523 | 240,913 | 21,917,269 | 7.3491 |

*`Trainable` is `requires_grad` of newly instantiated primary modules, not a measured historical number of updated P5 weights. Full neural-pipeline trainable flags similarly do not reconstruct P5 training strategy.

†CPU `torch.profiler` counts only FLOPs from supported operations. These are incomplete *accounted-operation* counts, not mathematically exact model FLOPs or measured total compute. Single synthetic EHR sequence of length 48, and CXR tensor of 3 × 224 × 224 for multimodal models. Image decoding, calibration and input pipeline excluded.

SafeTRCG's full neural pipeline has 1.98% more registered parameters than Frozen MLP, even though its primary module has 3.18 times the parameters; the shared image encoder dominates full-pipeline size and counted operations.

## 6. GPU latency and peak allocations
Hardware: NVIDIA GeForce RTX 3050 Laptop GPU (4 GB), PyTorch 2.11.0+cu128, Python 3.14.2. Three separate benchmark runs per mode and model; each run 20 warm-up passes and 60 timed synchronized forward passes, FP32 synthetic random weights and inputs, `eval()` and `inference_mode()`. The table reports **median of three within-run medians** with the full min–max interval of those three medians. These are not patient workloads or historical P5 timings.

| Model | Full pipeline batch 1, ms (three-run range) | Fusion-only batch 32, ms (three-run range) | Peak GPU allocation, full, MiB‡ |
|---|---:|---:|---:|
| EHR-only | 4.29 (4.28–4.30) | 4.66 (4.23–13.02) | 10.46 |
| Frozen MLP | 14.00 (13.76–14.44) | 0.78 (0.70–1.74) | 102.51 |
| SafeTRCG | 18.72 (17.60–19.78) | 4.99 (3.11–10.42) | 104.68 |
| Null-W | 18.10 (17.26–19.00) | 4.17 (3.81–12.21) | 103.15 |
| Age-W | 18.61 (17.85–18.76) | 4.16 (3.87–4.64) | 103.15 |
| Null-U | 17.53 (16.88–18.05) | 3.90 (3.71–4.00) | 103.15 |

‡PyTorch peak allocated tensor memory, including in-process model/input tensor allocations, **not total GPU memory**, driver memory, reserved caching allocator memory, host RAM, or complete operational peak. The fusion-only EHR entry runs EHR inference itself, not a fusion head, and so is not directly comparable to fusion-head entries.

Full-pipeline timings were comparatively consistent across repeats (relative SD of the three run medians approximately 0.2–5.8%). Fusion-only timings remain unstable for some models: SafeTRCG 3.11–10.42 ms and Null-W 3.81–12.21 ms. Do **not** use fusion-only figures to declare a speed ranking. In the more repeatable full-pipeline measurements SafeTRCG was ~34% slower than Frozen MLP on this particular laptop GPU, but this is hardware- and method-specific, not proof of deployed throughput differences.

## 7. Uncertainty, limitations, and preservation
**Multiplicity:** 24 primary calibrated comparisons were planned; no null-distribution test or valid nominal p-values were implemented, so Holm adjustment was not applied. All CIs are nominal/unadjusted and descriptive; avoid claims of multiplicity-controlled significance or equivalence. Raw-scale results are available in the aggregate Stage 2A JSON but not duplicated here. Results condition on the three previously trained fold/seed ensembles; patient bootstrap does not estimate uncertainty from new training/fold assignments. No external validation, no new model selection, and no causal attribution to isolated image age or individual clinical features.

**Benchmark limits:** Synthetic random initialization, architecture/topology level only; no checkpoints, patient records or calibration. GPU timing excludes I/O, data transfers, image decode/augmentation and calibration. Reported CPU FLOPs omit unsupported operators. Benchmarks do not reconstruct historical training cost or frozen encoder training status. V6 vocabulary shapes verified separately across all nine runs; per-model model states were not reloaded for benchmark.

**Preservation:** The user independently verified the sealed P5 evaluation SHA-256 remained `1e8d08d6305557d507e82508e4c9b5472c5e85aa59dc2b9a481cd1293397c045` after benchmarks. Stage 1 independently passed 37/37 tests. Stage 2A source review was completed; its implementation report stated 52 combined tests passed. The exact test output of this latest run was not provided in this turn. No patient identifiers or row-level predictions appear in the aggregate files reviewed.

**Status:** Task 1 numerical and synthetic complexity analyses **complete for descriptive secondary reporting**. Scientific protocol approval and multiplicity-controlled inference remain open, and any future method modifications must be separately versioned and labeled post-hoc.

## 8. Reproducibility references
Original sealed aggregate SHA-256: `1e8d08d6305557d507e82508e4c9b5472c5e85aa59dc2b9a481cd1293397c045`. Authenticated Stage 2A source aggregate seal: `d32e40be679d86b345429c7d88c35c4a41eae99030c44a6d3b8350adb0498119`.

| Uploaded source | SHA-256 of uploaded file |
|---|---|
| `stage2a_pairwise_v1.json` | `6dcff71d23703b557f7890f1c3457bbb10307a70cb79abe8f8ed61a1fbb95d1a` |
| `stage2b_counts.json` | `9cf436109eebbf0cae2f9989923e09db9d7537b54eace383969a866ee167bc1f` |
| `stage2b_flops.json` | `129f12550911a965e84750f21492be8e11335e90a1accfb094f52af47ff821ee` |
| `stage2b_repeat_fusion_run1.json` | `8582c2200485f50dc2a369af8319ac5b1d30921877da83ee99cc503aabafe86f` |
| `stage2b_repeat_fusion_run2.json` | `22ddc93a90716c1363e52fb3f337d94b517e64566cd3e893ca25eb3a8ecbae9f` |
| `stage2b_repeat_fusion_run3.json` | `8b023fcc7e62785a336a473266a15791f3d95d0eebb8f13022e7eda56ec7cd8e` |
| `stage2b_repeat_pipeline_run1.json` | `54b39dd92d5ea19d5d63c1c8986276312a1b6162071494a03096d304ca6450af` |
| `stage2b_repeat_pipeline_run2.json` | `884f96efa5f821a7d8e894045c00c76a0a5b24d344324bcbf61d3b66503a80f4` |
| `stage2b_repeat_pipeline_run3.json` | `653a2c78e0dcb433cb8b88346515b7fd8167a8ff33022c37ae4d4492274500f1` |

The original local approved P5 protocol and task-level secondary analysis plan should be cited separately in any submission; this report describes only the supplied authenticated aggregate outputs and synthetic benchmark records.
