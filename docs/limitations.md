# Limitations

- The validation population was repeatedly inspected during development, and the historical test population had been examined in earlier work. The evaluation is retrospective, not a fresh blind test.
- No prospective, external, or independent-hospital validation is provided.
- Acquisition timestamps establish the implemented CXR timing rule but do not by themselves prove operational image or radiology-report availability at prediction time.
- Exact version evidence is incomplete for parts of the original historical dataset pipeline; the repository does not assert unverified dataset versions.
- Corrected folds and seeds share the same data source and are not independent hospitals or replications.
- Bootstrap intervals quantify patient-resampling uncertainty conditional on frozen predictions; they do not capture all model-selection or dataset-shift uncertainty.
- MedFuse-style is a frozen-feature adaptation rather than an exact reproduction.
- Simulated missing-CXR results do not prove robustness to real operational missingness. The genuine no-eligible-AP cohort is observational and does not imply no imaging was received.
- Some simpler models outperform SafeTRCG on individual corrected-development metrics. No universal superiority claim is supported.
- Statistical nonsignificance does not demonstrate equivalence.
- Synthetic complexity measurements are not clinical deployment latency and do not include preprocessing, I/O, ensemble execution, or training time.
- Full clinical reproduction requires restricted data and private upstream artifacts that cannot be distributed.
- The separately preserved historical clinical-change sources have recovered monitor-selection history but lack fully authenticated independent historical outer-evaluation metrics. They do not establish a generalization benefit and are not the corrected reference model.
- Arm A and Arm B are separate sensitivities and were not jointly applied to the reference. Arm C has no completed exclusion experiment or effect estimate.
- Candidate duplicate/unit policy V2 has synthetic verification only; it has no full V2 raw replay, dependent model evaluation, or clinical source-precedence approval.
- Public aggregate projections and synthetic audit kernels verify calculations and release boundaries, not independent clinical reproduction.
- No causal or clinical-utility conclusion follows from these retrospective predictive experiments.
