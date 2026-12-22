# Phase 3 experiment map

Phase 3 is a set of retrospective development investigations built on the recording-time-corrected reference pipeline. It is not a jointly corrected model and is not independent external validation.

| Investigation | Question | Public source | Public boundary |
|---|---|---|---|
| P12 | How do predictions change under random and acquisition-age-matched cross-subject CXR substitution? | `analysis.py`, `stages.py`, `replay.py` | Donor assignments, maps, score shards, identities, and predictions remain private. |
| P13 | What gate and residual mechanisms accompany own-image and substituted-image predictions? | `analysis.py`, `stages.py`, `replay.py` | Mechanism algorithms are public; per-patient gates and features are not. |
| P14 | What can the historical clinical-change factorial source establish? | `factorial_detail.py` and internal-stage logic | The legacy output and row-level factorial inputs remain restricted. No public numerical conclusion is made here. |
| P15 | How do paired model differences vary across prespecified aggregate subgroups? | `analysis.py`, `stages.py` | Sparse groups are suppressed; row-level subgroup membership stays private. |

## Version and execution boundary

The package uses outer folds 2, 3, and 4 with seeds 42, 43, and 44. Its five authenticated public files are pinned in `configs/phase3/p12_p15_sources.json`; required historical reference dependencies are pinned separately in `configs/phase3/reference_versions.json`. The checked-in `reference_runs.json` is a reviewed hash/count registry with no filesystem paths or row identifiers.

`portable_entry.py` is a public path guard, not a historical producing runner. It refuses research or results roots inside this public checkout. Authorized clinical execution still requires credentialed data, private checkpoints, fitted preprocessing, authenticated aggregate gates, and private caches. The exact source modules keep those artifacts local.

Synthetic tests cover matching, source-order rejection, loss estimability, ties, cluster resampling, factorial contrasts, and synthetic P12/P13/P15 report flow. They neither run clinical inference nor reproduce historical estimates:

```text
python -m pytest -q tests/phase3/test_p12_p15_analysis.py tests/phase3/test_p12_p15_factorial_detail.py tests/phase3/test_p12_p15_pipeline.py tests/phase3/test_p12_p15_portability.py
```

Interpretation must distinguish attenuation of a residual contribution from selective detection and suppression of misleading imaging. These analyses do not establish consistent superiority over simpler fusion models, prospective performance, or external validation.
