"""Cached and raw corrected P1R datasets for P3."""
from __future__ import annotations

from pathlib import Path
from typing import Sized

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, Sampler

from p3.data import FEATURE_FIELDS, FeatureBundle


class EpochRandomSampler(Sampler[int]):
    """Deterministic epoch-indexed permutation, including after resume."""

    def __init__(self, data_source: Sized, *, seed: int) -> None:
        self.data_source = data_source
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self):
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        return iter(torch.randperm(len(self.data_source), generator=generator).tolist())

    def __len__(self) -> int:
        return len(self.data_source)


class CachedFeatureDataset(Dataset):
    def __init__(self, bundle: FeatureBundle, indices: np.ndarray) -> None:
        selected = np.asarray(indices, dtype=np.int64)
        self.features = {
            name: torch.as_tensor(bundle.features[name][selected], dtype=torch.float32)
            for name in FEATURE_FIELDS
        }
        self.labels = torch.as_tensor(bundle.labels[selected], dtype=torch.float32)
        self.stay_ids = bundle.stay_ids[selected]
        self.subject_ids = bundle.subject_ids[selected]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        return (
            {name: value[index] for name, value in self.features.items()},
            self.labels[index],
            str(self.stay_ids[index]),
            str(self.subject_ids[index]),
        )


class RawPairedDataset(Dataset):
    """Corrected event sequences and matched CXR images for selective tuning."""

    def __init__(
        self,
        artifact_root: str | Path,
        bundle: FeatureBundle,
        indices: np.ndarray,
        *,
        augment: bool,
    ) -> None:
        from torchvision import transforms

        root = Path(artifact_root).resolve()
        selected = np.asarray(indices, dtype=np.int64)
        selected_ids = bundle.stay_ids[selected]
        manifest = pd.read_csv(
            root / "cache" / "trcg_manifest.csv",
            dtype={"stay_id": str, "subject_id": str},
        )
        manifest = manifest.loc[manifest["split"] == "train"].set_index("stay_id")
        self.rows = manifest.loc[selected_ids].reset_index().to_dict("records")
        events = torch.load(
            root / "cache" / "train_event_cache.pt",
            map_location="cpu",
            weights_only=False,
        )
        event_by_stay = {str(item["stay_id"]): item for item in events}
        if len(event_by_stay) != len(events):
            raise ValueError("corrected training event cache has duplicate stay IDs")
        missing = [stay_id for stay_id in selected_ids if stay_id not in event_by_stay]
        if missing:
            raise ValueError(f"corrected event cache is missing P3 stays: {missing[:3]}")
        self.events = [event_by_stay[stay_id] for stay_id in selected_ids]
        self.ages = bundle.features["cxr_age"][selected].astype(np.float32)
        self.labels = bundle.labels[selected]
        self.stay_ids = selected_ids
        self.subject_ids = bundle.subject_ids[selected]

        steps = [transforms.Resize(256)]
        if augment:
            steps.append(transforms.RandomAffine(
                degrees=7,
                translate=(0.025, 0.025),
                scale=(0.97, 1.03),
            ))
        steps.extend((
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ))
        self.transform = transforms.Compose(steps)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        row = self.rows[index]
        with Image.open(str(row["cxr_path"])) as image:
            image_tensor = self.transform(image.convert("RGB"))
        return (
            self.events[index],
            image_tensor,
            float(self.ages[index]),
            float(self.labels[index]),
            str(self.stay_ids[index]),
            str(self.subject_ids[index]),
        )


def raw_paired_collate(samples):
    events, images, ages, labels, stay_ids, subject_ids = zip(*samples)
    lengths = torch.tensor([len(item["times"]) for item in events], dtype=torch.long)
    if torch.any(lengths <= 0):
        raise ValueError("P3 selective input contains an empty EHR sequence")
    batch_size, max_time, variables = len(samples), int(lengths.max()), 17
    ehr = {
        "values": torch.zeros(batch_size, max_time, variables),
        "categories": torch.zeros(batch_size, max_time, variables, dtype=torch.long),
        "mask": torch.zeros(batch_size, max_time, variables),
        "delta": torch.zeros(batch_size, max_time, variables),
        "times": torch.zeros(batch_size, max_time),
        "lengths": lengths,
    }
    for row, item in enumerate(events):
        length = int(lengths[row])
        times = item["times"].float()
        if not torch.isfinite(times).all() or torch.any(times < 0) or torch.any(times > 48.00001):
            raise ValueError(f"EHR event outside the 48h cutoff: {stay_ids[row]}")
        if torch.any(times[1:] < times[:-1]):
            raise ValueError(f"unsorted EHR times: {stay_ids[row]}")
        for name in ("values", "categories", "mask", "delta"):
            if item[name].shape != (length, variables):
                raise ValueError(f"invalid {name} shape: {stay_ids[row]}")
            ehr[name][row, :length] = item[name]
        ehr["times"][row, :length] = times
    return (
        {
            "ehr": ehr,
            "image": torch.stack(images),
            "cxr_age": torch.tensor(ages, dtype=torch.float32),
        },
        torch.tensor(labels, dtype=torch.float32),
        list(stay_ids),
        list(subject_ids),
    )
