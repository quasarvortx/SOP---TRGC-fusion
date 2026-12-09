# Data access and public-release boundary

MIMIC-IV and MIMIC-CXR require authorized access under PhysioNet's terms. This repository contains source code and reviewed aggregate projections only. It does not distribute images, radiology reports, patient-level EHR data, identifiers, cohort membership, predictions, logits, labels, donor mappings, features, tensors, SQLite databases, checkpoints, fitted preprocessing state, private caches, authorization records, tokens, credentials, dataset certificates, or private correspondence.

Aggregate-only does not automatically mean publicly releasable. The Phase 2 tables here are projections from an evidence package whose privacy gate was verified; internal provenance fields and reliability bins with zero/small cells were excluded. The original evidence archives are not included.

Stage 4I clinical-change recovery is `RELEASED_POSTCLAIM_RECOVERY_INTERNAL_ONLY`; its original evaluation claim was `CLAIMED_NOT_RELEASABLE`. Neither Stage 4I/P9B numerical results nor the P9B consolidation package are present. Internal external-validation investigations are also excluded.

The repository contains no automatic data download. Keep authorized datasets outside the checkout and supply paths explicitly. Review generated outputs before any Git operation; `.gitignore` is a guardrail, not a substitute for checking tracked history.
