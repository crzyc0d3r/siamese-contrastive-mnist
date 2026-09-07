"""Contrastive loss for Siamese networks (Hadsell, Chopra & LeCun, 2006)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class ContrastiveLoss(nn.Module):
    """``loss = mean( (1 - y) * D^2 + y * clamp(margin - D, min=0)^2 )``.

    ``D`` is the Euclidean distance between the two embeddings and ``y`` is
    the pair label with **``y = 1`` meaning the images belong to different
    classes** (and ``y = 0`` the same class). Same-class pairs are pulled
    together (``D^2`` term); different-class pairs are pushed apart until they
    are ``margin`` away, after which they stop contributing.

    Args:
        margin: Minimum distance demanded between different-class embeddings.
    """

    def __init__(self, margin: float = 1.0) -> None:
        super().__init__()
        if margin <= 0:
            raise ValueError("margin must be positive")
        self.margin = margin

    def forward(self, output_a: torch.Tensor, output_b: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
        distance = F.pairwise_distance(output_a, output_b, keepdim=True)
        label = label.view_as(distance).float()
        same_term = (1.0 - label) * distance.pow(2)
        different_term = label * torch.clamp(self.margin - distance, min=0.0).pow(2)
        return torch.mean(same_term + different_term)
