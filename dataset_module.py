"""PyTorch Dataset and transforms."""

from __future__ import annotations

from typing import Callable

import torch
from torch.utils.data import Dataset
from torchvision import transforms

from data_utils import Sample, load_thermal_image
import config


def build_transforms(train: bool) -> Callable:
    normalize = transforms.Normalize(mean=[0.5], std=[0.5])
    if train:
        return transforms.Compose(
            [
                transforms.Resize(config.IMAGE_SIZE),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=8),
                transforms.ToTensor(),
                normalize,
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize(config.IMAGE_SIZE),
            transforms.ToTensor(),
            normalize,
        ]
    )


class ThermalFaceDataset(Dataset):
    def __init__(self, samples: list[Sample], train: bool):
        self.samples = samples
        self.transform = build_transforms(train)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        image = load_thermal_image(sample.image_path)
        tensor = self.transform(image)
        label = torch.tensor(sample.label, dtype=torch.long)
        return tensor, label, sample.image_id
