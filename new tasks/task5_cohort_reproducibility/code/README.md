# Published pipeline references

Task 5 documents the corrected cohort, 48-hour timing boundary, preprocessing, and subject-grouped split contracts. The implementation is already published elsewhere in this repository and is not duplicated here:

- [`p1r/cohort.py`](../../../p1r/cohort.py) — corrected cohort construction and eligibility rules
- [`p1r/ehr.py`](../../../p1r/ehr.py) — EHR cleaning and preprocessing
- [`p1r/build.py`](../../../p1r/build.py) — corrected artifact construction
- [`p1r/test_cohort.py`](../../../p1r/test_cohort.py) and [`p1r/test_ehr.py`](../../../p1r/test_ehr.py) — focused regression tests

The accompanying report is the authoritative publication summary. It retains the limitation that two date-only death timestamps cannot be ordered unambiguously relative to the exact 48-hour cutoff.
