# Publication manifest

This manifest describes the explicit publication allowlist prepared on 2026-11-26. Paths are relative to `new tasks/`. SHA-256 values refer to the published bytes. Source references are repository-relative names or report filenames only; no private machine paths are recorded.

## Documentation and consolidated report

| Published file | Purpose | Source / transformation | SHA-256 |
|---|---|---|---|
| `README.md` | Scope, navigation, findings, and limitations | Publication documentation written from the validated final reports | `bfe126935c2d5928605c7a096ae958df630d649ea40f3def48f3e7c6fcaeebc4` |
| `consolidated/TRCG_Fusion_Consolidated_Results.pdf` | Professor-facing six-task overview | `TRCG_Fusion_Consolidated_Results.pdf`; copied byte-for-byte | `9e0241e448959007c1973cf3f43d961d6cce79e0e278367529ad214094ffb7f2` |

## Task 1 — statistical comparison and complexity

| Published file | Purpose | Source / transformation | SHA-256 |
|---|---|---|---|
| `task1_statistical_comparison/code/pairwise_statistics.py` | Paired, fold-stratified subject-cluster bootstrap and model comparisons | `professor_tasks/src/pairwise_statistics.py`; unchanged source snapshot; private artifact loader not included | `ca7168d8d461281803276f8dd4235c0582908f5c67f87719c43ca07de1dcb3c7` |
| `task1_statistical_comparison/results/TRCG_Task1_Statistical_Complexity_Report.md` | Accessible final report | `TRCG_Task1_Statistical_Complexity_Report.md`; copied byte-for-byte | `f730cda4e2ad19ef4be4d96ce5d47a1d7173e4c7851c1dfef2bdfbb1c11bd338` |
| `task1_statistical_comparison/results/TRCG_Task1_Statistical_Complexity_Report.pdf` | Final formatted report | `TRCG_Task1_Statistical_Complexity_Report.pdf`; copied byte-for-byte | `9dced7206117b297fa61c62c943c07a487c337e134d295f4ffc8e9c9f6bf4a5b` |

## Task 2 — corrected CXR shuffling

| Published file | Purpose | Source / transformation | SHA-256 |
|---|---|---|---|
| `task2_cxr_shuffling/code/cxr_shuffle.py` | Subject-safe random and Hungarian age-matched donor assignment and aggregate degradation analysis | `professor_tasks/src/cxr_shuffle.py`; unchanged source snapshot; private P5 adapter omitted | `d9056e0cfe086a76f352a6c54c4ec2d3a6d957a29addd8f587d37098c59018be` |
| `task2_cxr_shuffling/results/results_summary.json` | Aggregate headline metrics | Manually curated from the completed Stage 3C report and consolidated closeout; no row-level records | `96da763ee85008fa17a83761890c0cd2b4701cc9d2c63b2773050550ab5b2602` |
| `task2_cxr_shuffling/results/TRCG_Fusion_Stage3C_Brief_Report.pdf` | Final brief report | `TRCG_Fusion_Stage3C_Brief_Report.pdf`; copied byte-for-byte | `d17abc1e809923c5f90f06ca27af242e0279d822b2aeef11cb9ffa2dce2677ae` |

## Task 3 — clinical-change investigation

| Published file | Purpose | Source / transformation | SHA-256 |
|---|---|---|---|
| `task3_clinical_change/code/task3_feature_diagnostics.py` | Outcome-blind availability, correlation, missingness, and redundancy diagnostics | `professor_tasks/src/task3_feature_diagnostics.py`; unchanged source snapshot | `652b298b0ccd0147b231ae9b14c14a5796edbd16e0f7a42c088b4e7618e283d6` |
| `task3_clinical_change/code/safe_posthoc.py` | Reusable aggregate metrics, paired bootstrap, privacy-suppressed grouping, and calibration summaries | `professor_tasks/remaining_tasks_2026/analysis_core/safe_posthoc.py`; unchanged source snapshot | `ab0a1773337430ab4e185d68793e7ae3f2426a9109fb79de4a2dfb3d1bab7f6d` |
| `task3_clinical_change/results/results_summary.json` | Aggregate mechanism and performance summary | Manually curated from the validated Task 3 reports and aggregate; approval metadata and clinical rows omitted | `6b91f29043233d6d6d3bd4224355baee9ffbec52f99c8668f2d5ca85ec634fbe` |
| `task3_clinical_change/results/TRCG_Task3_Clinical_Change_Investigation_Report.pdf` | Final investigation report | Report copied byte-for-byte | `f2e34080a55518cd1dd3e71bb546806342d1cf0ce90043aabbde0a83281ffaff` |
| `task3_clinical_change/results/TRCG_Task3_Mechanism_Results_Summary.md` | Accessible mechanism summary | Summary copied byte-for-byte | `abacaa97293c364b8a2b4fad19f3074bf9606389ae15d95e50aa8011899b3485` |

## Task 4 — CXR benefit and harm

| Published file | Purpose | Source / transformation | SHA-256 |
|---|---|---|---|
| `task4_cxr_benefit_harm/code/task4_case_strata.py` | Seed alignment, predefined strata, paired uncertainty, privacy suppression, and export validation | `professor_tasks/remaining_tasks_2026/task4_case_strata.py`; unchanged source snapshot; private authorization records and loaders omitted | `8d88b79ae338522dc3ea0a3d0d0e4c2a053436b2cb448e39608eae7eb0528796` |
| `task4_cxr_benefit_harm/results/results_summary.json` | Privacy-safe aggregate benefit/harm table | Manually curated from the validated aggregate and report; suppressed cells, approval metadata, and individual records omitted | `1438e5ef74c28de17b00f3cccbb2072595398608e2696252883fc46a4ca67b63` |
| `task4_cxr_benefit_harm/results/TRCG_Task4_CXR_Benefit_Harm_Quantitative_Report.pdf` | Final quantitative report | Report copied byte-for-byte | `df1449d372a3f1f5f329f553947e5f41895b9d9ab3191774989a3006b1e4cd02` |

## Task 5 — cohort and preprocessing reproducibility

| Published file | Purpose | Source / transformation | SHA-256 |
|---|---|---|---|
| `task5_cohort_reproducibility/code/README.md` | Links to existing public P1R cohort, EHR, build, and test code | New documentation; avoids duplicating already published implementation | `7895ee6918ea461617417216d24294770616c9e3eefea60e45b09660760d158c` |
| `task5_cohort_reproducibility/results/TRCG_Task5_Cohort_Timestamps_Reproducibility_Report.pdf` | Final cohort/timestamp/preprocessing report | Report copied byte-for-byte | `27d974baae066c32304e4fc619796d9f45e29dcc4848e5591cda4f859be1d185` |

## Task 6 — calibration and missing-CXR status

| Published file | Purpose | Source / transformation | SHA-256 |
|---|---|---|---|
| `task6_calibration/code/task6_calibration.py` | Fixed-bin calibration, privacy-aware export checks, plotting, and explicit missing-modality guard | `professor_tasks/remaining_tasks_2026/task6_calibration.py`; unchanged source snapshot; private runtime records omitted | `7d9b03595b42d22928091f44dfb3b4f9e2acbfadf17295110eb38eb755330ccf` |
| `task6_calibration/results/headline_metrics.json` | Safe model-level calibration metrics and missing-CXR status | Manually curated; full bin table and approval metadata omitted | `b715830782945232060034f79f717fecbbc607a6ec829a5e3f2fc5b03a26194c` |
| `task6_calibration/results/PUBLICATION_REVIEW_DERIVATIVE_MANIFEST.json` | Declares the additional-masking review derivative and figure hashes | Copied byte-for-byte from the vetted masked review package | `6616432881145e5e396796f09798b30eee477b7e7160d42d2063d2bfaa396161` |
| `task6_calibration/results/task6_reliability_ehr_calibrated_PUBLICATION_MASKED.png` | Additional-masking EHR calibrated reliability plot | Vetted publication review derivative | `c05ef2563c7cba2ef2bf6192247fa8d742ee043d6a615f4af8fc003e47ed04c2` |
| `task6_calibration/results/task6_reliability_ehr_raw_v1.png` | EHR raw reliability plot | Vetted by the publication derivative manifest | `d79c59320123f0a3603665b21b630d78730dda096d2d4d52221912daf31994d6` |
| `task6_calibration/results/task6_reliability_p4_a_w_calibrated_PUBLICATION_MASKED.png` | Additional-masking P4 Age-W calibrated reliability plot | Vetted publication review derivative | `036725707f3167376f23a089414e372d8419818871116faf24eba94a92c07fa6` |
| `task6_calibration/results/task6_reliability_p4_a_w_raw_v1.png` | P4 Age-W raw reliability plot | Vetted by the publication derivative manifest | `c083eac91756afbe43049dac1b85b00a8194f152e883e27af739ba683ccba193` |
| `task6_calibration/results/task6_reliability_safe_trcg_calibrated_PUBLICATION_MASKED.png` | Additional-masking SafeTRCG calibrated reliability plot | Vetted publication review derivative | `465b6ce88a32f074abdea4a0cf3f961ee813dfec21f4c2e477923f7597843543` |
| `task6_calibration/results/task6_reliability_safe_trcg_raw_v1.png` | SafeTRCG raw reliability plot | Vetted by the publication derivative manifest | `2cfb7ba419e276d3a593ddc3fde9bf3173712aa24580570ff8888a2b11743c5a` |
| `task6_calibration/results/TRCG_Task6_Calibration_and_Missing_CXR_Report.pdf` | Final calibration and missing-CXR status report | Report copied byte-for-byte | `e2760a87f999245cb34e2e1b09db1dacedab1407b989e0120a1c6120e7cfab3c` |

## Deliberate exclusions

The allowlist excludes all patient/stay rows, prediction arrays, donor maps, embeddings, `.npz`/`.npy` files, images and clinical source data, checkpoints, caches, logs, source inventories, approval records, execution markers, runner scripts containing machine-specific private bindings, historical patch/debug scripts, the 18.5 MB private shuffle output, the original Task 6 aggregate, and the original unmasked calibrated figures. The original Task 3 and Task 4 aggregates were replaced by small manually reviewed summaries because the originals contained private authorization metadata; no scientific metric was recalculated.
