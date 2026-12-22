# Corrected methodology

## Prediction task

The task is in-hospital mortality prediction at a 48-hour ICU landmark. EHR information is limited to what is available at that landmark. A paired AP chest X-ray may be used only when its acquisition time satisfies the corrected eligibility policy.

## Temporal availability policy

The corrected pipeline:

1. establishes ICU admission, discharge, and outcome timestamps;
2. excludes terminal events at or before the 48-hour landmark;
3. handles ambiguous death timestamps through a separate sensitivity population;
4. applies both measurement-time and recording-time availability checks where those fields are available;
5. resolves subject, admission, stay, study, and image linkage with fail-closed checks;
6. selects eligible AP acquisitions without asserting that acquisition proves report or operational image availability;
7. constructs independent EHR-at-48-hour and EHR-at-CXR views;
8. resolves duplicate measurements deterministically;
9. applies the frozen preprocessing definition and rejects invalid anchors;
10. records original-versus-corrected availability sensitivity separately.

The corrected paired cohort contains 6,622 ICU stays. Corrected historical training contains 4,908 stays; historical validation contains 487 stays. The corrected historical test sensitivity union contains 1,227 stays, while the primary population contains 1,226 stays, 1,113 patients, and 175 deaths.

## Models

TRCG-Fusion combines causal EHR and CXR representations using temporal alignment, reliability estimation, and a gated residual correction to the 48-hour EHR state. SafeTRCG is the safety-constrained form used in the corrected evaluation: frozen mortality pathways anchor the prediction, invalid image-time anchors suppress the correction, and the learned clinical-change branch is disabled.

The corrected study evaluates EHR-only, CXR-only, Frozen MLP, SafeTRCG, Null-W, Age-W, Null-U, attention fusion, MedFuse-style fusion, and late fusion. MedFuse-style is a frozen-feature adaptation; it is not an exact reproduction of the published MedFuse architecture.

## Training and calibration

Patient-grouped folds 2-4 and seeds 42-44 form nine fold-seed contexts. Class weighting is derived from the applicable training labels. Encoders and branches are frozen or enabled according to each model specification. Predictive calibrators are fitted on validation data only and then frozen. Calibration intercept, slope, and ECE on an evaluation population are diagnostic summaries and are not predictive calibrators fitted for deployment.

## Statistical analysis

Reported predictive metrics are AUROC, AUPRC, Brier score, and log loss. Paired comparisons use patient-clustered bootstrap resampling, with all stays for a patient sampled together. The tables retain the original named primary and secondary comparison families, Holm-Bonferroni adjustments, and the joint-family sensitivity where applicable. A nonsignificant comparison does not demonstrate equivalence.

## Robustness and sensitivity versions

The corrected reference is the source for the substitution, reliability, and
subgroup investigations. Random and acquisition-age-matched substitution test
whether the observed image assignment contributes beyond a shuffled image;
they do not simulate every operational distribution shift. Reliability
associations are mechanism diagnostics, not causal effects.

Arm A changes selected measurement handling and Arm B changes alignment
negative masking; each is evaluated separately against the same reference.
Arm C is unresolved provenance work, not an evaluated sensitivity. Candidate
policy V2 masks unresolved duplicate/method conflicts and uses conservative
FiO2 unit evidence, but it remains synthetic and unevaluated. Residual
attenuation must not be interpreted as proof that the model selectively detects
and suppresses every misleading image.
