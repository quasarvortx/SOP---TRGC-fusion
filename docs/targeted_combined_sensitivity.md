# Targeted combined preprocessing sensitivity

## Scientific status

`targeted-combined-v1` is a separate, retrospectively selected sensitivity investigation. It applies the authenticated duplicate-V2 policy and a conservative explicit-unit policy to selected measurements, then preserves the original folds, roles, schedules, seeds, and model families. It is not the corrected reference pipeline, Arm A, Arm B, Arm C, or a joint application of all prior candidates.

The explicit-unit policy covers FiO2, SpO2, and temperature only. Duplicate handling collapses exact canonical agreement and masks unresolved conflicts; it does not infer device, source-item, magnitude, or recording precedence. Arm C remains unexecuted and has no effect estimate.

## T0–T9 execution map

| Stage | Reviewed role |
|---|---|
| T0/T0B | Preflight, context binding, and source/evidence hash recovery |
| T1 | Raw replay, policy application, and materiality accounting |
| T2 | Fit-only normalization refit with unchanged vocabulary |
| T3B/T4 | EHR, alignment, and fusion refits using authenticated CXR reuse |
| T5 | Validation-only calibration fitting |
| T6 | Matched outer evaluation |
| T7 | Patient-cluster paired bootstrap contrasts with Holm adjustment |
| T8 | Random and acquisition-age-matched CXR substitution analysis |
| T9 | Data-free fusion structural parameter accounting |

The authenticated run used outer folds 2–4 and seeds 42/43/44: nine matched contexts, 54 component checkpoints, and 45 calibration fits. Outer evaluation covered the same 2,944 stays, 2,648 patients, and 442 deaths; these are aggregate cohort counts, not distributed membership records. Corrected anchor support was 2,902 versus 2,904 in the reference, with 2,615 patients on common support.

## Public source and results

The reviewed portable entry points are under `scripts/phase3/targeted_combined/`. Their registry and complete authenticated hashes are in `configs/phase3/targeted_combined_v1.json`. These files preserve the reviewed source bytes but do not make clinical execution turnkey: private inputs, checkpoints, schedules, and authenticated internal dependencies remain excluded.

Six reviewed aggregate tables and their schema/hash provenance are under `results/phase3/targeted_combined_v1/`. Rebuild them only from the authenticated local table directory with `tools/release/build_targeted_results.py`; the projector preserves numeric text and rejects unallowlisted or identifier-bearing content.

## Interpretation limits

T7 used 1,999 paired within-fold patient-cluster bootstrap replicates and 20 Holm-adjusted contrasts. Operational review thresholds were prespecified engineering triggers, not clinically validated equivalence margins. The results do not establish equivalence, external validation, or invariance to other preprocessing policies. Simpler fusion models outperform SafeTRCG on some matched metrics. Substitution findings show residual attenuation, not proven selective recognition or suppression of misleading imaging.

The exact Arm B fusion-producing source remains unrecovered. Historical and corrected reference results remain intact and must not be relabeled as outputs of this sensitivity investigation.
