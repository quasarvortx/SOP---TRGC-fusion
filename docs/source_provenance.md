# Source provenance and publication boundary

This repository separates public source history from private research evidence. The Phase 3 consolidation starts from public commit `d9a2d1c3fb3b393b395c88d8548ad6e673e5b9c9`; it does not recreate or relabel historical producing commits.

Recovered files are admitted only after their complete SHA-256 values match an authenticated local manifest. A private audit manifest records each absolute recovery source, digest, proposed public destination, experimental role, review status, and commit association. Absolute recovery paths and private manifests are intentionally not stored in Git.

The repository distinguishes historical-producing source, later review/loader fixes, and portable adaptations. Review fixes retain versioned names. Portable adaptations are labeled, tested with synthetic inputs, and are not claimed to have produced historical results.

`review_runners/TRCG_P4E4A_CORRECTED_EXTRACTION_AUDIT_V4_REVIEW.py` and `review_runners/TRCG_P4E4B1_EPISODE_GENERATOR_DRAFT_V2_REVIEW.py` are later loader/review corrections. They are not represented as the exact historical producing runners. The recovered `p4e1` synthetic suite can exercise its authentic mapping/cleaning path only when the separately licensed `mimic3benchmark` extractor is supplied on `PYTHONPATH`; that dependency is not redistributed here.

Raw evidence, patient-level data, predictions, checkpoints, fitted preprocessing objects, caches, databases, private authorization records, and evidence archives are outside the public boundary. Aggregate evidence is projected through explicit schemas; it is never copied merely because its filename says "aggregate."

The portable final-audit kernels are adaptations, not byte-identical historical runners. `configs/phase3/final_audit_sources.json` records the four authenticated source hashes and retained functions. Machine-bound path discovery, clinical database access, checkpoint/cache loading, artifact bindings, and historical report emission remain excluded.

`tools/release/check_publication_boundary.py` provides a conservative static gate for candidate public files. It rejects common clinical artifacts, patient-level CSV columns, private absolute paths, secrets, and unreviewed binary content. This scanner supplements--rather than replaces--semantic, provenance, small-cell, licensing, and author-clearance review.

The targeted-combined registry records seven reviewed source hashes and reuses 25 already tracked dependencies that were byte-identical to the authenticated T10 package. The private package, raw T0–T10 reports, schedules, checkpoints, and vendor tree are not redistributed. The exact Arm B fusion-producing source remains unrecovered; no later review file is represented as that historical source.
