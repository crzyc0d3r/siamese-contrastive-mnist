"""End-to-end NumPy training: the loss must go down and classes must separate."""

from __future__ import annotations

import numpy as np
import pytest

from siamese_numpy.data import load_digits_split
from siamese_numpy.evaluate import evaluate, main as evaluate_main
from siamese_numpy.model import EmbeddingMLP
from siamese_numpy.train import TrainConfig, main as train_main, train


@pytest.fixture(scope="module")
def trained() -> tuple[EmbeddingMLP, list[float]]:
    train_split, _ = load_digits_split(seed=0)
    model = EmbeddingMLP(64, 64, 8, seed=0)
    history = train(model, train_split, TrainConfig(steps=300, batch_size=64, log_every=1000), verbose=False)
    return model, history


def test_training_decreases_loss(trained: tuple[EmbeddingMLP, list[float]]) -> None:
    _, history = trained
    assert len(history) == 300
    assert np.mean(history[-50:]) < 0.5 * np.mean(history[:50])


def test_same_class_pairs_end_up_closer_than_different_class_pairs(trained: tuple[EmbeddingMLP, list[float]]) -> None:
    model, _ = trained
    train_split, test_split = load_digits_split(seed=0)
    metrics, _ = evaluate(model, train_split, test_split, n_pairs=400)
    assert metrics.mean_same_distance < 0.5 * metrics.mean_diff_distance
    assert metrics.accuracy > 0.85
    assert metrics.auc > 0.9
    assert metrics.knn_accuracy > 0.85


def test_untrained_model_is_worse(trained: tuple[EmbeddingMLP, list[float]]) -> None:
    model, _ = trained
    train_split, test_split = load_digits_split(seed=0)
    fresh = EmbeddingMLP(64, 64, 8, seed=0)
    untrained, _ = evaluate(fresh, train_split, test_split, n_pairs=400)
    trained_metrics, _ = evaluate(model, train_split, test_split, n_pairs=400)
    assert trained_metrics.auc > untrained.auc


def test_save_load_roundtrip(tmp_path, trained: tuple[EmbeddingMLP, list[float]]) -> None:
    model, _ = trained
    path = tmp_path / "weights.npz"
    model.save(str(path))
    restored = EmbeddingMLP.load(str(path))
    x = np.random.default_rng(0).random((5, 64)).astype(np.float32)
    assert np.allclose(model.embed(x), restored.embed(x))
    assert restored.embedding_dim == 8


def test_cli_train_then_evaluate(tmp_path, capsys) -> None:
    out = tmp_path / "w.npz"
    assert train_main(["--steps", "100", "--embedding-dim", "2", "--out", str(out)]) == 0
    assert evaluate_main(["--weights", str(out), "--pairs", "100", "--plot", str(tmp_path / "scatter.png")]) == 0
    captured = capsys.readouterr().out
    assert "pair accuracy at distance threshold" in captured
    assert "pair 4:" in captured
