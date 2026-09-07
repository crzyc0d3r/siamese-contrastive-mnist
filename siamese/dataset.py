"""Pair dataset for Siamese training.

Pair-label convention: **0 = same class, 1 = different class** (``y = 1`` in
the contrastive loss means "push apart").
"""

from __future__ import annotations

import random

import torch
from torch.utils.data import Dataset


class SiameseDataset(Dataset):
    """Wraps a labelled image dataset and yields ``(img_a, img_b, pair_label)``.

    On every ``__getitem__`` a coin flip ``flag`` decides the kind of pair:

    * ``flag == 1`` - keep drawing random partners until one has the **same**
      label; the pair label is ``0``.
    * ``flag == 0`` - keep drawing until the label is **different**; the pair
      label is ``1``.

    The anchor image is the item at ``index`` so one epoch visits every image
    once as an anchor. Roughly half of the pairs are positives.

    Args:
        base: Dataset of ``(image, label)`` items exposing ``targets``.
        seed: Seed for the private RNG (``None`` for non-deterministic pairs).
    """

    def __init__(self, base: Dataset, seed: int | None = 0) -> None:
        self.base = base
        self.targets = [int(t) for t in torch.as_tensor(getattr(base, "targets")).tolist()]
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.targets)

    def _partner_index(self, anchor: int, same_class: bool) -> int:
        anchor_label = self.targets[anchor]
        while True:
            candidate = self.rng.randrange(len(self.targets))
            if candidate == anchor:
                continue
            if (self.targets[candidate] == anchor_label) == same_class:
                return candidate

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        img_a, _ = self.base[index]
        flag = self.rng.randint(0, 1)  # 1 -> same class, 0 -> different class
        partner = self._partner_index(index, same_class=flag == 1)
        img_b, _ = self.base[partner]
        pair_label = torch.tensor([0.0 if flag == 1 else 1.0], dtype=torch.float32)
        return img_a, img_b, pair_label
