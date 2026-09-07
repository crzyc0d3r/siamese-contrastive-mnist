"""Evaluate a trained NumPy Siamese network on held-out digit pairs.

Reports the mean distance of same-class vs different-class pairs, the pair
accuracy at a distance threshold, a threshold-free AUC, 1-NN accuracy in the
embedding space, prints four example pairs (same / different alternating) and
optionally saves a 2-D scatter plot of the test embeddings.

Example::

    python -m siamese_numpy.evaluate --weights artifacts/siamese_numpy.npz --plot artifacts/embeddings.png
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np

from .data import PairSampler, Split, load_digits_split
from .loss import pair_distance
from .model import EmbeddingMLP


@dataclass
class PairMetrics:
    """Summary statistics over a set of evaluation pairs."""

    n_pairs: int
    mean_same_distance: float
    mean_diff_distance: float
    threshold: float
    accuracy: float
    auc: float
    knn_accuracy: float


def sample_eval_pairs(split: Split, n_pairs: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic balanced index pairs ``(anchors, partners, labels)`` from ``split``."""
    sampler = PairSampler(split, seed=seed)
    anchors = sampler.rng.integers(len(split), size=n_pairs)
    same = np.arange(n_pairs) % 2 == 0  # alternate same / different
    partners = np.array([sampler.sample_partner(int(a), bool(s)) for a, s in zip(anchors, same)])
    labels = sampler.all_labels_for(anchors, partners)
    return anchors, partners, labels


def similarity_score(distance: np.ndarray) -> np.ndarray:
    """Map a distance to a similarity in (0, 1]: 1 means identical embeddings."""
    return 1.0 / (1.0 + distance)


def best_threshold(distances: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Pick the distance threshold that maximises pair accuracy (``d < t`` -> same)."""
    candidates = np.unique(distances)
    best_t, best_acc = float(candidates[0]), 0.0
    for t in candidates:
        acc = float(np.mean((distances < t) == (labels == 0)))
        if acc > best_acc:
            best_t, best_acc = float(t), acc
    return best_t, best_acc


def auc_score(distances: np.ndarray, labels: np.ndarray) -> float:
    """Probability that a random different-class pair is farther apart than a random same-class pair."""
    same, diff = distances[labels == 0], distances[labels == 1]
    if len(same) == 0 or len(diff) == 0:
        return float("nan")
    return float(np.mean(diff[None, :] > same[:, None]))


def knn_accuracy(train_emb: np.ndarray, train_y: np.ndarray, test_emb: np.ndarray, test_y: np.ndarray) -> float:
    """1-nearest-neighbour classification accuracy in embedding space."""
    d2 = (test_emb**2).sum(1)[:, None] + (train_emb**2).sum(1)[None, :] - 2 * test_emb @ train_emb.T
    predicted = train_y[np.argmin(d2, axis=1)]
    return float(np.mean(predicted == test_y))


def evaluate(
    model: EmbeddingMLP,
    train_split: Split,
    test_split: Split,
    n_pairs: int = 1000,
    seed: int = 1,
    threshold: float | None = None,
) -> tuple[PairMetrics, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Compute :class:`PairMetrics`; also return ``(anchors, partners, labels, distances)``."""
    anchors, partners, labels = sample_eval_pairs(test_split, n_pairs, seed)
    test_emb = model.embed(test_split.x)
    distances = pair_distance(test_emb[anchors], test_emb[partners])
    if threshold is None:
        # choose the threshold on *training* pairs so the test accuracy is honest
        tr_anchors, tr_partners, tr_labels = sample_eval_pairs(train_split, n_pairs, seed + 1)
        train_emb = model.embed(train_split.x)
        threshold, _ = best_threshold(pair_distance(train_emb[tr_anchors], train_emb[tr_partners]), tr_labels)
    else:
        train_emb = model.embed(train_split.x)
    accuracy = float(np.mean((distances < threshold) == (labels == 0)))
    metrics = PairMetrics(
        n_pairs=n_pairs,
        mean_same_distance=float(distances[labels == 0].mean()),
        mean_diff_distance=float(distances[labels == 1].mean()),
        threshold=float(threshold),
        accuracy=accuracy,
        auc=auc_score(distances, labels),
        knn_accuracy=knn_accuracy(train_emb, train_split.y, test_emb, test_split.y),
    )
    return metrics, (anchors, partners, labels, distances)


def format_examples(split: Split, anchors: np.ndarray, partners: np.ndarray, labels: np.ndarray, distances: np.ndarray, threshold: float, n: int = 4) -> str:
    """Four example pairs, same/different alternating, with score and verdict."""
    lines = []
    for i in range(min(n, len(anchors))):
        truth = "same" if labels[i] == 0 else "different"
        predicted = "same" if distances[i] < threshold else "different"
        mark = "correct" if truth == predicted else "WRONG"
        lines.append(
            f"pair {i + 1}: digit {split.y[anchors[i]]} vs digit {split.y[partners[i]]}  "
            f"distance={distances[i]:.3f}  similarity={similarity_score(distances[i]):.3f}  "
            f"truth={truth:9s} predicted={predicted:9s} [{mark}]"
        )
    return "\n".join(lines)


def project_2d(embeddings: np.ndarray) -> np.ndarray:
    """Return 2-D coordinates: identity for 2-D embeddings, otherwise PCA via SVD."""
    if embeddings.shape[1] == 2:
        return embeddings
    centred = embeddings - embeddings.mean(axis=0)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    return centred @ vt[:2].T


def save_scatter(embeddings: np.ndarray, labels: np.ndarray, path: str) -> bool:
    """Save a scatter plot; returns False (with a message) if matplotlib is unavailable."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping scatter plot (pip install matplotlib)")
        return False
    coords = project_2d(embeddings)
    fig, ax = plt.subplots(figsize=(6, 6))
    scatter = ax.scatter(coords[:, 0], coords[:, 1], c=labels, cmap="tab10", s=12, alpha=0.8)
    ax.legend(*scatter.legend_elements(), title="digit", loc="best", fontsize=7)
    ax.set_title("Siamese embeddings of test digits" + ("" if embeddings.shape[1] == 2 else " (PCA to 2-D)"))
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return True


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate a NumPy Siamese network.")
    parser.add_argument("--weights", default="artifacts/siamese_numpy.npz")
    parser.add_argument("--pairs", type=int, default=1000, help="Number of test pairs to score.")
    parser.add_argument("--threshold", type=float, default=None, help="Distance threshold (default: tuned on train pairs).")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--plot", default=None, help="Save a scatter plot of test embeddings to this PNG path.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    train_split, test_split = load_digits_split(seed=args.seed)
    model = EmbeddingMLP.load(args.weights)
    metrics, (anchors, partners, labels, distances) = evaluate(model, train_split, test_split, args.pairs, threshold=args.threshold)
    print(f"test pairs: {metrics.n_pairs} (balanced same/different), embedding_dim={model.embedding_dim}")
    print(f"mean distance  same-class: {metrics.mean_same_distance:.3f}   different-class: {metrics.mean_diff_distance:.3f}")
    print(f"pair accuracy at distance threshold {metrics.threshold:.3f}: {100 * metrics.accuracy:.1f}%   AUC: {metrics.auc:.3f}")
    print(f"1-NN classification accuracy in embedding space: {100 * metrics.knn_accuracy:.1f}%")
    print("\nexample pairs (same / different alternating):")
    print(format_examples(test_split, anchors, partners, labels, distances, metrics.threshold))
    if args.plot and save_scatter(model.embed(test_split.x), test_split.y, args.plot):
        print(f"\nsaved scatter plot to {args.plot}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
