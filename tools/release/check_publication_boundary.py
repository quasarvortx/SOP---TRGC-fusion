"""Reject restricted artifacts and patient-level material from public trees."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Iterable


_FORBIDDEN_EXTENSIONS = {
    ".arrow", ".ckpt", ".db", ".dcm", ".dicom", ".feather", ".gz",
    ".h5", ".hdf5", ".joblib", ".jpeg", ".jpg", ".key", ".log",
    ".npy", ".npz", ".onnx", ".p12", ".parquet", ".pem", ".pickle",
    ".pkl", ".pt", ".pth", ".safetensors", ".sqlite", ".sqlite3",
    ".tar", ".zip",
}
_RESTRICTED_NAME = re.compile(
    r"(?i)(?:authorization|donor[_-]?map|patient[_-]?level|predictions?|"
    r"probabilities|logits|private[_-]?cache)"
)
_PRIVATE_ABSOLUTE_PATH = re.compile(
    r"(?i)(?:[a-z]:[\\/]+(?:users|medmodwork)[\\/]|/(?:home|users)/[^/\s]+/)"
)
_SECRET_PATTERNS = (
    re.compile(r"(?i)OPENAI_API_KEY\s*=\s*sk-[A-Za-z0-9_-]{10,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
)
_PATIENT_LEVEL_COLUMNS = {
    "admission_id", "dicom_id", "hadm_id", "label", "logit", "patient_id",
    "prediction", "probability", "stay_id", "study_id", "subject_id",
}
_SKIP_DIRECTORIES = {".git", ".pytest_cache", ".superpowers", "__pycache__"}


@dataclass(frozen=True, order=True)
class Violation:
    code: str
    path: str
    detail: str = ""


class PublicationBoundaryError(ValueError):
    """Raised when a candidate public tree contains restricted material."""


def _candidate_files(root: Path, paths: Iterable[Path] | None) -> list[Path]:
    if paths is not None:
        return sorted(path for path in paths if path.is_file())
    return sorted(
        path for path in root.rglob("*")
        if path.is_file() and not (_SKIP_DIRECTORIES & set(path.relative_to(root).parts))
    )


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        return None


def scan_public_tree(root: Path, paths: Iterable[Path] | None = None) -> list[Violation]:
    """Return deterministic violations for a candidate public tree or file set."""

    root = root.resolve()
    violations: list[Violation] = []
    for path in _candidate_files(root, paths):
        relative = path.resolve().relative_to(root).as_posix()
        suffix = path.suffix.lower()
        if suffix in _FORBIDDEN_EXTENSIONS:
            violations.append(Violation("forbidden-extension", relative, suffix))
            continue
        if _RESTRICTED_NAME.search(path.name):
            violations.append(Violation("restricted-name", relative, path.name))
        text = _read_text(path)
        if text is None:
            violations.append(Violation("unreviewed-binary", relative))
            continue
        if _PRIVATE_ABSOLUTE_PATH.search(text):
            violations.append(Violation("private-absolute-path", relative))
        if any(pattern.search(text) for pattern in _SECRET_PATTERNS):
            violations.append(Violation("secret-material", relative))
        if suffix == ".csv":
            header = next(csv.reader(text.splitlines()), [])
            restricted = sorted(
                {column.strip().lower() for column in header} & _PATIENT_LEVEL_COLUMNS
            )
            if restricted:
                violations.append(
                    Violation("patient-level-column", relative, ",".join(restricted))
                )
    return sorted(violations)


def assert_public_tree_safe(root: Path, paths: Iterable[Path] | None = None) -> None:
    """Raise with every detected violation; return normally for a safe candidate."""

    violations = scan_public_tree(root, paths)
    if violations:
        summary = "\n".join(
            f"{item.code}: {item.path}{': ' + item.detail if item.detail else ''}"
            for item in violations
        )
        raise PublicationBoundaryError(summary)
