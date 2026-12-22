"""Task 3, Stage 4C2: prespecified eight-cell P4 reliability-head adapter.

This module defines *model source only*. It cannot authorize real clinical-cache
creation, checkpoint training, or outer-fold evaluation. All ablations retain
identical P4 trainable topology; only optional conditioning is masked.
"""
from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass

import torch
from torch import nn

from p4.reliability_models import ReliabilityFusion

TASK3_CELLS = (
    "null", "a", "c", "ac", "c_phys", "ac_phys", "c_doc", "ac_doc",
)
TASK3_FOLDS = (2, 3, 4)
TASK3_SEEDS = (42, 43, 44)
CLINICAL_VECTOR_WIDTH = 35
FULL_CLINICAL_INDICES = frozenset(range(35))
PHYSIOLOGICAL_INDICES = frozenset((*range(31), 34))
DOCUMENTATION_INDICES = frozenset((*range(20, 30), *range(31, 35)))


@dataclass(frozen=True)
class Task3Cell:
    name: str
    age: bool
    clinical: bool
    indices: frozenset[int]

    @property
    def p4_variant(self) -> str:
        if self.age:
            return "ac" if self.clinical else "a"
        return "c" if self.clinical else "null"


CELLS: dict[str, Task3Cell] = {
    "null": Task3Cell("null", False, False, frozenset()),
    "a": Task3Cell("a", True, False, frozenset()),
    "c": Task3Cell("c", False, True, FULL_CLINICAL_INDICES),
    "ac": Task3Cell("ac", True, True, FULL_CLINICAL_INDICES),
    "c_phys": Task3Cell("c_phys", False, True, PHYSIOLOGICAL_INDICES),
    "ac_phys": Task3Cell("ac_phys", True, True, PHYSIOLOGICAL_INDICES),
    "c_doc": Task3Cell("c_doc", False, True, DOCUMENTATION_INDICES),
    "ac_doc": Task3Cell("ac_doc", True, True, DOCUMENTATION_INDICES),
}

CLINICAL_NAME_INDICES: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("clinical_signed_standardized", tuple(range(0, 10))),
    ("clinical_absolute_standardized", tuple(range(10, 20))),
    ("clinical_pair_mask", tuple(range(20, 30))),
    ("clinical_change_magnitude", (30,)),
    ("clinical_change_coverage", (31,)),
    ("clinical_post_observation_count", (32,)),
    ("clinical_post_variable_count", (33,)),
    ("clinical_change_available", (34,)),
)


def assert_task3_scientific_cells(scientific: Mapping[str, object]) -> None:
    """Reject a drifted model schedule or secondary 35-input masks."""
    if not isinstance(scientific, Mapping):
        raise ValueError("Task 3 scientific configuration is missing")
    model = scientific.get("model_design")
    if not isinstance(model, Mapping):
        raise ValueError("Task 3 model design is missing")
    primary = model.get("primary_cells")
    secondary = model.get("secondary_cells")
    if not isinstance(primary, Mapping) or not isinstance(secondary, Mapping):
        raise ValueError("Task 3 factorial cells are missing")
    if set(primary) != set(TASK3_CELLS[:4]) or set(secondary) != set(TASK3_CELLS[4:]):
        raise ValueError("Task 3 scheduled cells differ from the scientific protocol")
    expected_idx = {
        "null": [], "a": [], "c": "0-34", "ac": "0-34",
        "c_phys": "0-30,34", "ac_phys": "0-30,34",
        "c_doc": "20-29,31-34", "ac_doc": "20-29,31-34",
    }
    for name, spec in CELLS.items():
        entry = (primary if name in primary else secondary)[name]
        if not isinstance(entry, Mapping):
            raise ValueError(f"Task 3 {name} is invalid")
        if (entry.get("age_enabled") is not spec.age
                or entry.get("clinical_enabled") is not spec.clinical
                or entry.get("clinical_indices_enabled") != expected_idx[name]):
            raise ValueError(f"Task 3 {name} mask differs from locked protocol")
        if name in secondary:
            required_disabled = "31-33" if name.endswith("phys") else "0-19,30"
            if entry.get("clinical_indices_forced_zero") != required_disabled:
                raise ValueError(f"Task 3 {name} excluded index set differs")
    if model.get("acquisition_quality", {}).get("acq_included") is not False:
        raise ValueError("Task 3 acquisition proxy Q is not approved")
    counts = scientific.get("runtime_counts")
    if not isinstance(counts, Mapping) or counts.get("total_planned_head_runs") != 72:
        raise ValueError("Task 3 locked schedule must comprise 72 head runs")


def trainable_state_sha256(model: nn.Module) -> str:
    """P4-compatible trainable-state byte hash, ignoring frozen upstream weights."""
    digest = hashlib.sha256()
    parameters = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    if not parameters:
        raise ValueError("Task 3 head has no trainable parameters")
    for name, parameter in parameters:
        tensor = parameter.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(json.dumps(list(tensor.shape), separators=(",", ":")).encode("ascii"))
        digest.update(tensor.numpy().tobytes(order="C"))
    return digest.hexdigest()


def trainable_schema(model: nn.Module) -> tuple[tuple[str, tuple[int, ...], str], ...]:
    return tuple((n, tuple(p.shape), str(p.dtype))
                 for n, p in model.named_parameters() if p.requires_grad)


class Task3ReliabilityHead(nn.Module):
    """The original P4 head with fixed, non-trainable input sub-block masks.

    In particular, zeroing documentation *conditioning inputs* in phys variants
    is distinct from pretending their values were physiologically zero.
    Masks 20:30 and 34 always survive when the C branch is enabled.
    """
    def __init__(
        self,
        *,
        cell: str,
        ehr_head: nn.Module,
        alignment: nn.Module,
        hidden_dim: int = 128,
        dropout: float = 0.2,
        ehr_dim: int = 128,
        cxr_dim: int = 512,
        projection_dim: int = 128,
    ) -> None:
        super().__init__()
        if cell not in CELLS:
            raise ValueError("Unknown Task 3 cell")
        self.cell = cell
        self.spec = CELLS[cell]
        # Copies prevent freezing the caller's shared upstream objects.
        self.fusion = ReliabilityFusion(
            copy.deepcopy(ehr_head), copy.deepcopy(alignment),
            variant=self.spec.p4_variant, clinical_dim=10, quality_dim=10,
            hidden_dim=hidden_dim, dropout=dropout,
            ehr_dim=ehr_dim, cxr_dim=cxr_dim, projection_dim=projection_dim,
        )
        self.fusion.ehr_head.requires_grad_(False)
        self.fusion.alignment.requires_grad_(False)
        # This buffer never adds trainable parameters or alters capacity.
        self.register_buffer(
            "task3_clinical_mask",
            torch.tensor([int(i in self.spec.indices) for i in range(35)], dtype=torch.bool),
            persistent=False,
        )

    def forward(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if not isinstance(batch, Mapping):
            raise TypeError("Task 3 batch must be a mapping")
        if not self.spec.clinical or self.spec.indices == FULL_CLINICAL_INDICES:
            return self.fusion(batch)
        updated = dict(batch)  # never mutate the caller's authenticated arrays
        for name, indices in CLINICAL_NAME_INDICES:
            if name not in updated:
                raise KeyError(f"Task 3 clinical field is missing: {name}")
            value = updated[name]
            if not isinstance(value, torch.Tensor):
                raise TypeError(f"Task 3 {name} must be a torch.Tensor")
            if value.ndim not in (1, 2) or (len(indices) == 10 and
                    (value.ndim != 2 or value.shape[1] != 10)):
                raise ValueError(f"Task 3 {name} has invalid dimensions")
            selected = torch.tensor(
                [idx in self.spec.indices for idx in indices],
                dtype=torch.bool, device=value.device,
            )
            updated[name] = value * selected.to(dtype=value.dtype).reshape((1, -1) if len(indices) > 1 else ())
        return self.fusion(updated)

    def train(self, mode: bool = True):
        super().train(mode)
        self.fusion.ehr_head.eval()
        self.fusion.alignment.eval()
        return self


def build_head(
    cell: str, *, ehr_head: nn.Module, alignment: nn.Module, seed: int,
    hidden_dim: int = 128, dropout: float = 0.2,
    ehr_dim: int = 128, cxr_dim: int = 512, projection_dim: int = 128,
) -> Task3ReliabilityHead:
    """Build with a reset CPU seed without leaking mutations to global RNG."""
    if cell not in CELLS or seed not in TASK3_SEEDS:
        raise ValueError("Task 3 cell or seed is outside the locked schedule")
    if any(p.device.type != "cpu" for module in (ehr_head, alignment)
           for p in module.parameters()):
        raise ValueError("Task 3 upstream dependencies must be loaded on CPU initially")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        result = Task3ReliabilityHead(
            cell=cell, ehr_head=ehr_head, alignment=alignment,
            hidden_dim=hidden_dim, dropout=dropout,
            ehr_dim=ehr_dim, cxr_dim=cxr_dim, projection_dim=projection_dim,
        )
    return result


def verify_common_initialization(
    models: Mapping[str, Task3ReliabilityHead],
) -> tuple[str, tuple[tuple[str, tuple[int, ...], str], ...]]:
    if set(models) != set(TASK3_CELLS):
        raise ValueError("Task 3 must compare all eight prespecified cells")
    identities = {name: trainable_state_sha256(model) for name, model in models.items()}
    schemas = {name: trainable_schema(model) for name, model in models.items()}
    if len(set(identities.values())) != 1 or len(set(schemas.values())) != 1:
        raise ValueError("Task 3 eight-cell initialization differs")
    return next(iter(identities.values())), next(iter(schemas.values()))
