# Reproducibility guide

## Recorded environment

The completed research environment recorded Python 3.14.2, PyTorch 2.11.0 with CUDA 12.8, torchvision 0.26.0, NumPy 2.5.3, pandas 3.0.5, SciPy 1.18.1, scikit-learn 1.9.0, Pillow 12.3.0, and tqdm 4.70.0. `requirements.txt` records direct versions; it is not a full transitive lockfile.

Create a separate environment if needed. Do not point setup commands at an existing research environment unless you intend to change it.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q
```

## Operations that require no MIMIC data

- parse and inspect every file in `results/phase2/`;
- run the unit and synthetic tests;
- inspect model definitions and experiment runners;
- open `notebooks/architecture_and_evaluation.ipynb` for its data-free code and aggregate-result walkthrough;
- run `TRCG_PHASE2_TASK4_SYNTHETIC_TESTS_V1.py` on invented arrays;
- reproduce the aggregate projection if the authenticated P10 evidence ZIP is available locally.

```powershell
python tools/release/build_phase2_results.py <P10_EVIDENCE_ZIP> <EMPTY_OUTPUT_DIRECTORY>
python scripts/phase2/statistics/TRCG_PHASE2_TASK4_SYNTHETIC_TESTS_V1.py
```

Notebook dependencies are listed separately in `requirements-notebook.txt`. Its optional local-inference section requires private checkpoints and cached features and should remain disabled during public-repository inspection.

The projection tool verifies the expected P10 SHA-256, requires exact reviewed schemas, removes internal source/pointer columns, rejects unreviewed columns and unsafe paths, and refuses to overwrite outputs.

## Operations requiring authorized private inputs

Clinical cohort construction, tensor generation, training, calibration fitting, CXR representation extraction, and historical inference require authorized MIMIC access and earlier private artifacts. These include private manifests, fitted preprocessing state, checkpoints, feature caches, authorization bindings, and sealed validation outputs. They are intentionally absent.

Configure paths explicitly through each runner's command-line interface or environment variables. Do not place MIMIC data inside this repository and do not add automatic download logic.

## Reproduction limits

The public source preserves the implemented methods and fail-closed gates, but the clinical experiments are not turnkey without restricted data and private upstream artifacts. Static and synthetic tests do not reproduce the clinical results. Exact dataset-version evidence remains incomplete for parts of the original historical pipeline, and no external validation is provided.

No software license file is present. Do not infer reuse or redistribution rights beyond applicable law and explicit owner permission.

## Portable P8 outline

The P8 runner uses synthetic random weights, fixed input lengths, batch size one, and FP32. It requires explicit repository and evidence-directory arguments plus its original manual authorization binding. The one-time local PowerShell command is not distributed because it embeds machine-specific paths. Do not remove the runner's authorization checks; use placeholder paths in local commands.
