"""Contrastive loss values, its gradient, and the manual backprop."""

from __future__ import annotations

import numpy as np
import pytest

from siamese_numpy.loss import contrastive_loss, contrastive_loss_and_grad, pair_distance
from siamese_numpy.model import EmbeddingMLP


def test_identical_same_class_embeddings_give_zero_loss() -> None:
    z = np.random.default_rng(0).standard_normal((4, 8)).astype(np.float32)
    y = np.zeros(4, dtype=np.float32)  # 0 = same class
    assert contrastive_loss(z, z.copy(), y, margin=1.0) == pytest.approx(0.0, abs=1e-6)


def test_far_apart_different_class_embeddings_give_zero_loss() -> None:
    za = np.zeros((4, 8), dtype=np.float32)
    zb = np.full((4, 8), 10.0, dtype=np.float32)  # distance ~28 >> margin
    y = np.ones(4, dtype=np.float32)  # 1 = different class
    assert contrastive_loss(za, zb, y, margin=1.0) == 0.0


def test_close_different_class_pairs_are_penalised_up_to_the_margin() -> None:
    za = np.zeros((1, 2), dtype=np.float32)
    zb = np.array([[0.3, 0.0]], dtype=np.float32)
    y = np.ones(1, dtype=np.float32)
    assert contrastive_loss(za, zb, y, margin=1.0) == pytest.approx(0.7**2, abs=1e-6)
    assert contrastive_loss(za, zb, y, margin=0.2) == 0.0  # already beyond a smaller margin


def test_same_class_pairs_pay_squared_distance() -> None:
    za = np.zeros((1, 3), dtype=np.float32)
    zb = np.array([[3.0, 4.0, 0.0]], dtype=np.float32)  # distance 5
    y = np.zeros(1, dtype=np.float32)
    assert pair_distance(za, zb)[0] == pytest.approx(5.0, abs=1e-5)
    assert contrastive_loss(za, zb, y) == pytest.approx(25.0, rel=1e-5)


def test_loss_gradient_matches_finite_differences() -> None:
    rng = np.random.default_rng(1)
    za = rng.standard_normal((6, 4)) * 0.5
    zb = rng.standard_normal((6, 4)) * 0.5
    y = np.array([0, 1, 0, 1, 0, 1], dtype=np.float64)
    _, dza, dzb = contrastive_loss_and_grad(za, zb, y, margin=1.0)
    eps = 1e-5
    for i in range(6):
        for j in range(4):
            for z, grad in ((za, dza), (zb, dzb)):
                old = z[i, j]
                z[i, j] = old + eps
                plus = contrastive_loss(za, zb, y)
                z[i, j] = old - eps
                minus = contrastive_loss(za, zb, y)
                z[i, j] = old
                numeric = (plus - minus) / (2 * eps)
                assert numeric == pytest.approx(grad[i, j], abs=1e-4)


def test_manual_backprop_matches_finite_differences() -> None:
    rng = np.random.default_rng(2)
    model = EmbeddingMLP(input_dim=10, hidden_dim=16, embedding_dim=3, seed=4)
    for name, value in model.params.as_dict().items():
        setattr(model.params, name, value.astype(np.float64))
    xa, xb = rng.random((5, 10)), rng.random((5, 10))
    y = np.array([0, 1, 1, 0, 1], dtype=np.float64)

    def loss_value() -> float:
        z, _ = model.forward(np.vstack([xa, xb]))
        return contrastive_loss(z[:5], z[5:], y)

    z, cache = model.forward(np.vstack([xa, xb]))
    _, dza, dzb = contrastive_loss_and_grad(z[:5], z[5:], y)
    grads = model.backward(np.vstack([dza, dzb]).astype(np.float64), cache)
    eps = 1e-6
    for name, param in model.params.as_dict().items():
        flat = param.reshape(-1)
        for idx in rng.choice(flat.size, size=min(10, flat.size), replace=False):
            old = flat[idx]
            flat[idx] = old + eps
            plus = loss_value()
            flat[idx] = old - eps
            minus = loss_value()
            flat[idx] = old
            numeric = (plus - minus) / (2 * eps)
            analytic = grads[name].reshape(-1)[idx]
            assert abs(numeric - analytic) <= 1e-6 + 1e-4 * max(abs(numeric), abs(analytic)), name
