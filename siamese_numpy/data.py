"""Data loading and pair sampling for the NumPy Siamese network.

Uses scikit-learn's bundled 8x8 digits (1797 images, no download needed).

Pair-label convention (shared with the PyTorch package):

* ``label = 0`` -> the two images show the **same** digit class
* ``label = 1`` -> the two images show **different** digit classes

so ``y = 1`` in the contrastive loss means "push apart".
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


@dataclass(frozen=True)
class Split:
    """Flattened, [0, 1]-scaled images and integer labels."""

    x: np.ndarray  # (n, 64) float32
    y: np.ndarray  # (n,) int64

    def __len__(self) -> int:
        return len(self.y)


def load_digits_split(test_size: float = 0.2, seed: int = 0) -> tuple[Split, Split]:
    """Load the sklearn digits and return a stratified train/test split."""
    digits = load_digits()
    x = (digits.data / 16.0).astype(np.float32)
    y = digits.target.astype(np.int64)
    x_tr, x_te, y_tr, y_te = train_test_split(x, y, test_size=test_size, random_state=seed, stratify=y)
    return Split(x_tr, y_tr), Split(x_te, y_te)


class PairSampler:
    """Sample (img_a, img_b, label) pairs, half same-class and half different-class.

    Mirrors the ``SiameseDataset`` logic of the PyTorch package: for each anchor
    a coin decides whether the partner must have the same label (``flag == 1``)
    or a different one (``flag == 0``); the sampler then draws random indices
    until the condition holds. The returned pair label is ``0`` for same class
    and ``1`` for different class.
    """

    def __init__(self, split: Split, seed: int = 0) -> None:
        self.split = split
        self.rng = np.random.default_rng(seed)
        self._by_label = {int(c): np.flatnonzero(split.y == c) for c in np.unique(split.y)}

    def sample_partner(self, anchor: int, same_class: bool) -> int:
        """Loop until a partner index satisfying ``same_class`` is found."""
        anchor_label = self.split.y[anchor]
        while True:
            candidate = int(self.rng.integers(len(self.split)))
            if candidate == anchor:
                continue
            if (self.split.y[candidate] == anchor_label) == same_class:
                return candidate

    def sample_indices(self, batch_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(anchor_indices, partner_indices, labels)``; labels are 0 same / 1 different."""
        anchors = self.rng.integers(len(self.split), size=batch_size)
        flags = self.rng.integers(0, 2, size=batch_size)  # 1 -> same class, 0 -> different class
        partners = np.array([self.sample_partner(int(a), bool(f)) for a, f in zip(anchors, flags)])
        labels = (1 - flags).astype(np.float32)  # same -> 0, different -> 1
        return anchors, partners, labels

    def sample(self, batch_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(xa, xb, labels)`` with shapes ``(B, 64)``, ``(B, 64)``, ``(B,)``."""
        anchors, partners, labels = self.sample_indices(batch_size)
        return self.split.x[anchors], self.split.x[partners], labels

    def all_labels_for(self, anchors: np.ndarray, partners: np.ndarray) -> np.ndarray:
        """Ground-truth pair labels for explicit index arrays (0 same, 1 different)."""
        return (self.split.y[anchors] != self.split.y[partners]).astype(np.float32)
