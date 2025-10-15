"""Fast tensor-native data loading utilities for large tabular tensors.

This module provides `FastTensorDataLoader`, a minimal iterator that batches
directly from preloaded tensors via indexed slicing, avoiding Python object
collation and inter-process overhead from `torch.utils.data.DataLoader`.
"""

from __future__ import annotations

import math
from typing import Iterator, Sequence, Tuple, Optional

import torch

from .core import DataLoaders


class _PseudoDataset:
    def __init__(self, length: int) -> None:
        self._len = int(length)

    def __len__(self) -> int:
        return self._len

    def new_empty(self) -> "_PseudoDataset":
        return _PseudoDataset(0)


class FastTensorDataLoader:
    """A lightweight, tensor-native data loader.

    Batches are produced by indexing into the provided tensors using a vector of
    indices for each step. This avoids Python-level collation and reduces memory
    copies when data is already in memory and on the desired device.
    """

    def __init__(
        self,
        *tensors: torch.Tensor,
        batch_size: int = 1024,
        shuffle: bool = False,
    ) -> None:
        if len(tensors) == 0:
            raise ValueError("At least one tensor is required")
        first_dim = tensors[0].shape[0]
        if any(t.shape[0] != first_dim for t in tensors):
            raise AssertionError("All tensors must have the same size in dim 0")
        self.tensors: Tuple[torch.Tensor, ...] = tuple(tensors)
        self.dataset_len: int = int(first_dim)
        self.batch_size: int = int(batch_size)
        self.shuffle: bool = bool(shuffle)
        self.num_batches: int = math.ceil(self.dataset_len / self.batch_size)
        self.dataset = _PseudoDataset(self.dataset_len)

    def __len__(self) -> int:
        return self.num_batches

    def __iter__(self) -> Iterator[Tuple[torch.Tensor, ...]]:
        device = self.tensors[0].device
        if self.shuffle:
            indices = torch.randperm(self.dataset_len, device=device)
        else:
            indices = torch.arange(self.dataset_len, device=device)
        for start in range(0, self.dataset_len, self.batch_size):
            end = min(start + self.batch_size, self.dataset_len)
            batch_idx = indices[start:end]
            yield tuple(t[batch_idx] for t in self.tensors)

    def to(self, device: torch.device) -> "FastTensorDataLoader":
        self.tensors = tuple(t.to(device) for t in self.tensors)
        return self

    def new(self, *args, **kwargs) -> "FastTensorDataLoader":
        return self


def dataloaders_from_tensors(
    train_tensors: Sequence[torch.Tensor],
    valid_tensors: Sequence[torch.Tensor],
    *,
    bs: int,
    shuffle_train: bool = False,
    shuffle_valid: bool = False,
    device: Optional[torch.device] = None,
) -> DataLoaders:
    """Create a `DataLoaders` from preloaded train/valid tensors."""

    train_dl = FastTensorDataLoader(*train_tensors, batch_size=bs, shuffle=shuffle_train)
    valid_dl = FastTensorDataLoader(*valid_tensors, batch_size=bs, shuffle=shuffle_valid)
    dls = DataLoaders(train_dl, valid_dl)
    if device is not None:
        dls.to(device)
    return dls


