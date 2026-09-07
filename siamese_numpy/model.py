"""A small MLP embedding network with manual forward/backward passes.

Architecture: ``in -> hidden (ReLU) -> hidden (ReLU) -> embedding_dim``.
The same weights embed both images of a pair - that is what makes the
network "Siamese". Because the weights are shared, both branches can be
pushed through the network as one batch and their gradients simply add up.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Params:
    """Weights and biases of the three linear layers."""

    w1: np.ndarray
    b1: np.ndarray
    w2: np.ndarray
    b2: np.ndarray
    w3: np.ndarray
    b3: np.ndarray

    def as_dict(self) -> dict[str, np.ndarray]:
        return {"w1": self.w1, "b1": self.b1, "w2": self.w2, "b2": self.b2, "w3": self.w3, "b3": self.b3}

    @classmethod
    def from_dict(cls, data: dict[str, np.ndarray]) -> "Params":
        return cls(**{k: np.asarray(data[k], dtype=np.float32) for k in ("w1", "b1", "w2", "b2", "w3", "b3")})


@dataclass
class Cache:
    """Intermediate activations kept for the backward pass."""

    x: np.ndarray
    a1: np.ndarray
    h1: np.ndarray
    a2: np.ndarray
    h2: np.ndarray


def he_init(fan_in: int, fan_out: int, rng: np.random.Generator) -> np.ndarray:
    """He/Kaiming-normal initialisation for ReLU layers."""
    return (rng.standard_normal((fan_in, fan_out)) * np.sqrt(2.0 / fan_in)).astype(np.float32)


@dataclass
class EmbeddingMLP:
    """MLP that maps flattened images to embeddings.

    Args:
        input_dim: Number of input features (64 for the 8x8 digits).
        hidden_dim: Width of the two hidden layers.
        embedding_dim: Output dimensionality (2 for plotting, 16-64 for accuracy).
        seed: RNG seed for initialisation.
    """

    input_dim: int = 64
    hidden_dim: int = 128
    embedding_dim: int = 16
    seed: int = 0
    params: Params = field(init=False)

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed)
        self.params = Params(
            w1=he_init(self.input_dim, self.hidden_dim, rng),
            b1=np.zeros(self.hidden_dim, dtype=np.float32),
            w2=he_init(self.hidden_dim, self.hidden_dim, rng),
            b2=np.zeros(self.hidden_dim, dtype=np.float32),
            w3=(rng.standard_normal((self.hidden_dim, self.embedding_dim)) / np.sqrt(self.hidden_dim)).astype(np.float32),
            b3=np.zeros(self.embedding_dim, dtype=np.float32),
        )

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, Cache]:
        """Embed a batch ``x`` of shape ``(n, input_dim)``; keep activations for backward."""
        p = self.params
        a1 = x @ p.w1 + p.b1
        h1 = np.maximum(a1, 0.0)
        a2 = h1 @ p.w2 + p.b2
        h2 = np.maximum(a2, 0.0)
        z = h2 @ p.w3 + p.b3
        return z, Cache(x, a1, h1, a2, h2)

    def embed(self, x: np.ndarray) -> np.ndarray:
        """Inference-only forward pass."""
        return self.forward(np.asarray(x, dtype=np.float32))[0]

    def backward(self, dz: np.ndarray, cache: Cache) -> dict[str, np.ndarray]:
        """Backpropagate ``dL/dz`` (shape ``(n, embedding_dim)``) to parameter gradients."""
        p = self.params
        grads: dict[str, np.ndarray] = {}
        grads["w3"] = cache.h2.T @ dz
        grads["b3"] = dz.sum(axis=0)
        dh2 = dz @ p.w3.T
        da2 = dh2 * (cache.a2 > 0.0)
        grads["w2"] = cache.h1.T @ da2
        grads["b2"] = da2.sum(axis=0)
        dh1 = da2 @ p.w2.T
        da1 = dh1 * (cache.a1 > 0.0)
        grads["w1"] = cache.x.T @ da1
        grads["b1"] = da1.sum(axis=0)
        return grads

    def forward_pair(self, xa: np.ndarray, xb: np.ndarray) -> tuple[np.ndarray, np.ndarray, Cache]:
        """Shared-weight forward for both branches (one stacked batch)."""
        n = len(xa)
        z, cache = self.forward(np.vstack([xa, xb]).astype(np.float32))
        return z[:n], z[n:], cache

    def save(self, path: str) -> None:
        np.savez(path, **self.params.as_dict(), input_dim=self.input_dim, hidden_dim=self.hidden_dim, embedding_dim=self.embedding_dim)

    @classmethod
    def load(cls, path: str) -> "EmbeddingMLP":
        with np.load(path) as data:
            model = cls(int(data["input_dim"]), int(data["hidden_dim"]), int(data["embedding_dim"]))
            model.params = Params.from_dict({k: data[k] for k in ("w1", "b1", "w2", "b2", "w3", "b3")})
        return model


class Adam:
    """Minimal Adam optimiser operating on a :class:`Params` instance."""

    def __init__(self, params: Params, lr: float = 1e-3, betas: tuple[float, float] = (0.9, 0.999), eps: float = 1e-8) -> None:
        self.params = params
        self.lr, self.betas, self.eps = lr, betas, eps
        self.m = {k: np.zeros_like(v) for k, v in params.as_dict().items()}
        self.v = {k: np.zeros_like(v) for k, v in params.as_dict().items()}
        self.t = 0

    def step(self, grads: dict[str, np.ndarray]) -> None:
        self.t += 1
        b1, b2 = self.betas
        for name, value in self.params.as_dict().items():
            g = grads[name]
            self.m[name] = b1 * self.m[name] + (1 - b1) * g
            self.v[name] = b2 * self.v[name] + (1 - b2) * g * g
            m_hat = self.m[name] / (1 - b1**self.t)
            v_hat = self.v[name] / (1 - b2**self.t)
            value -= (self.lr * m_hat / (np.sqrt(v_hat) + self.eps)).astype(value.dtype)
