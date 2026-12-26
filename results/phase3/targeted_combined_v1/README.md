# Targeted combined sensitivity results

These six CSV files are byte-preserving, SHA-256-authenticated aggregate projections from the completed T0–T9 targeted investigation. They contain no patient-level records, predictions, donor assignments, checkpoints, or private paths. `provenance.json` records the allowlisted schema, row count, and digest of every table.

This investigation is a separate sensitivity analysis. It does not replace the recording-time-corrected reference pipeline, combine Arm A/B/C changes, establish Arm C effects, demonstrate equivalence to historical models, or provide external validation. Full clinical execution still requires credentialed data and private authenticated artifacts that are intentionally excluded.

Regenerate from an authorized local evidence directory with:

```text
python tools/release/build_targeted_results.py <reviewed-table-directory> <new-output-directory>
```

The tool refuses overwrites, authenticates exact inputs, checks schemas and row counts, screens restricted identifiers and private paths, and preserves numeric text without rounding.
