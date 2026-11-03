import os
from pathlib import Path


# ============================================================
# PROJECT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

MEDMOD_REPO = Path(os.environ.get("MEDMOD_REPO", PROJECT_ROOT / "external" / "MedMod"))


# ============================================================
# EXISTING DATA
# ============================================================

PAIRED_ROOT = Path(os.environ.get("TRCG_PAIRED_ROOT", PROJECT_ROOT / "data" / "paired"))

PAIRED_TRAIN = (
    PAIRED_ROOT
    / "paired_train.csv"
)

PAIRED_VAL = (
    PAIRED_ROOT
    / "paired_val.csv"
)

PAIRED_TEST = (
    PAIRED_ROOT
    / "paired_test.csv"
)


EHR_ROOT = Path(os.environ.get("TRCG_EHR_ROOT", PROJECT_ROOT / "data" / "ehr_processed"))


CXR_ROOT = Path(os.environ.get("MIMIC_CXR_ROOT", PROJECT_ROOT / "data" / "mimic-cxr-jpg"))


# ============================================================
# EXISTING MEDMOD OBJECTS
# ============================================================

PAIRED_NORMALIZER = (
    MEDMOD_REPO
    / "normalizer_v31.pkl"
)


# ============================================================
# TRCG SETTINGS
# ============================================================

OBSERVATION_HOURS = 48

NUM_CLINICAL_VARIABLES = 17

SEED = 42


# ============================================================
# NEW PROJECT OUTPUTS
# ============================================================

CHECKPOINT_DIR = (
    PROJECT_ROOT
    / "checkpoints"
)

RESULT_DIR = (
    PROJECT_ROOT
    / "results"
)

CACHE_DIR = (
    PROJECT_ROOT
    / "cache"
)

LOG_DIR = (
    PROJECT_ROOT
    / "logs"
)


for folder in [
    CHECKPOINT_DIR,
    RESULT_DIR,
    CACHE_DIR,
    LOG_DIR,
]:
    folder.mkdir(
        parents=True,
        exist_ok=True,
    )
