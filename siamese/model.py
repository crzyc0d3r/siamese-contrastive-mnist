"""Siamese network: one shared CNN embeds both images of a pair."""

from __future__ import annotations

import torch
from torch import nn


class EmbeddingNet(nn.Module):
    """Small CNN that maps a ``(1, H, W)`` image to an ``embedding_dim`` vector.

    Adaptive pooling makes it work for both 28x28 MNIST and the 8x8 sklearn
    digits without changing the fully connected layers.
    """

    def __init__(self, embedding_dim: int = 64) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, ceil_mode=True),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, embedding_dim),
        )
        self.embedding_dim = embedding_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


class SiameseNetwork(nn.Module):
    """Applies the *same* :class:`EmbeddingNet` to both inputs.

    ``forward(a, b)`` returns ``(output_a, output_b)``; the distance between
    them is computed by the loss, not by the network.
    """

    def __init__(self, embedding_dim: int = 64) -> None:
        super().__init__()
        self.embedding_net = EmbeddingNet(embedding_dim)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """Embed a batch of images (used at evaluation time)."""
        return self.embedding_net(x)

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.embedding_net(a), self.embedding_net(b)
