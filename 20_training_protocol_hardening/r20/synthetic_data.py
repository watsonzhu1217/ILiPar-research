"""Tiny in-memory fixtures; deliberately incapable of reading the formal PNG tree."""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader, TensorDataset


class SyntheticTinyNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Flatten(), torch.nn.Linear(3 * 9 * 9, 16),
            torch.nn.ReLU(), torch.nn.Dropout(0.1), torch.nn.Linear(16, 5))

    def forward(self, images):
        return self.net(images)


class TaggedSyntheticDataset(TensorDataset):
    synthetic_only = True

    def __getitem__(self, index):
        images, labels, positions = super().__getitem__(index)
        return images, labels, positions


def make_synthetic_loaders(*, seed: int, batch_size: int, generator: torch.Generator):
    if not isinstance(generator, torch.Generator):
        raise TypeError("A dedicated DataLoader generator is required")
    data_generator = torch.Generator().manual_seed(seed + 101)
    x_train = torch.randn(40, 3, 9, 9, generator=data_generator)
    x_val = torch.randn(10, 3, 9, 9, generator=data_generator)
    y_train = (torch.arange(40) % 5).to(torch.long)
    y_val = (torch.arange(10) % 5).to(torch.long)
    train = TaggedSyntheticDataset(x_train, y_train, torch.arange(40))
    val = TaggedSyntheticDataset(x_val, y_val, torch.arange(10))
    return (
        DataLoader(train, batch_size=batch_size, shuffle=True, generator=generator,
                   num_workers=0, pin_memory=False),
        DataLoader(val, batch_size=batch_size, shuffle=False,
                   num_workers=0, pin_memory=False),
    )
