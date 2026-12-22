# Data access and public-release boundary

MIMIC-IV and MIMIC-CXR require authorized access under PhysioNet's terms. This repository contains source code and reviewed aggregate projections only. It does not distribute images, radiology reports, patient-level EHR data, identifiers, cohort membership, predictions, logits, labels, donor mappings, features, tensors, SQLite databases, checkpoints, fitted preprocessing state, private caches, authorization records, tokens, credentials, dataset certificates, or private correspondence.

Aggregate-only does not automatically mean publicly releasable. The Phase 2 tables here are projections from an evidence package whose privacy gate was verified; internal provenance fields and reliability bins with zero/small cells were excluded. Phase 3 tables likewise use explicit schemas, authenticated input hashes, identifier/path rejection, and required subgroup suppression. The original evidence archives are not included.

Stage 4I clinical-change recovery is `RELEASED_POSTCLAIM_RECOVERY_INTERNAL_ONLY`; its original evaluation claim was `CLAIMED_NOT_RELEASABLE`. Neither Stage 4I/P9B numerical results nor the P9B consolidation package are present. Internal external-validation investigations are also excluded.

Arm C performance, P14 internal results, donor assignments, selected-monitor
values, and historical clinical-change outer metrics are not published. Source
availability does not imply clearance for related data or numerical results.

The repository contains no automatic data download. Keep authorized datasets outside the checkout and supply paths explicitly. Review generated outputs before any Git operation; `.gitignore` is a guardrail, not a substitute for checking tracked history.
