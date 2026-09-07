"""Image datasets for the PyTorch Siamese network.

:func:`load_split` returns a ``(train, test)`` pair of datasets whose items are
``(image_tensor[1, H, W], int_label)``:

* MNIST (28x28) via ``torchvision.datasets.MNIST`` - downloaded on demand.
* With ``fallback_digits=True`` (CLI flag ``--fallback-digits``) the
  scikit-learn 8x8 digits are used instead. They ship with scikit-learn, so
  training works offline.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
from torch.utils.data import Dataset


class LabeledTensorDataset(Dataset):
    """In-memory ``(image, label)`` dataset backed by tensors; exposes ``targets`` like MNIST."""

    def __init__(self, images: torch.Tensor, labels: torch.Tensor) -> None:
        if images.ndim != 4 or images.shape[1] != 1:
            raise ValueError("images must have shape (n, 1, H, W)")
        self.images = images.float()
        self.targets = labels.long()

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        return self.images[index], int(self.targets[index])


def load_sklearn_digits(test_fraction: float = 0.2, seed: int = 0) -> tuple[LabeledTensorDataset, LabeledTensorDataset]:
    """The 1797 bundled 8x8 digits as two :class:`LabeledTensorDataset` splits."""
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split

    digits = load_digits()
    images = (digits.images / 16.0).astype(np.float32)[:, None, :, :]
    labels = digits.target.astype(np.int64)
    x_tr, x_te, y_tr, y_te = train_test_split(images, labels, test_size=test_fraction, random_state=seed, stratify=labels)
    return (
        LabeledTensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr)),
        LabeledTensorDataset(torch.from_numpy(x_te), torch.from_numpy(y_te)),
    )


def load_mnist(root: str = "data", download: bool = True) -> tuple[Dataset, Dataset]:
    """MNIST train/test via torchvision (28x28, scaled to [0, 1])."""
    from torchvision import datasets, transforms

    transform = transforms.ToTensor()
    train = datasets.MNIST(root, train=True, download=download, transform=transform)
    test = datasets.MNIST(root, train=False, download=download, transform=transform)
    return train, test


def subset(dataset: Dataset, size: int | None, seed: int = 0) -> Dataset:
    """Random subset of ``size`` items (keeps ``targets`` available for pair sampling)."""
    if size is None or size >= len(dataset):
        return dataset
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=generator)[:size].tolist()
    return _Subset(dataset, indices)


class _Subset(Dataset):
    def __init__(self, base: Dataset, indices: Sequence[int]) -> None:
        self.base = base
        self.indices = list(indices)
        base_targets = torch.as_tensor(getattr(base, "targets"))
        self.targets = base_targets[self.indices]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        return self.base[self.indices[index]]


def load_split(fallback_digits: bool = False, root: str = "data", subset_size: int | None = None, seed: int = 0) -> tuple[Dataset, Dataset]:
    """Load train/test datasets; MNIST by default, sklearn digits with ``fallback_digits``.

    If MNIST cannot be downloaded (no network), the sklearn digits are used
    automatically and a warning is printed.
    """
    if not fallback_digits:
        try:
            train, test = load_mnist(root)
        except Exception as exc:  # noqa: BLE001 - any download/IO failure -> fallback
            print(f"warning: MNIST unavailable ({type(exc).__name__}: {exc}); using sklearn 8x8 digits instead")
            fallback_digits = True
    if fallback_digits:
        train, test = load_sklearn_digits(seed=seed)
    return subset(train, subset_size, seed), test
