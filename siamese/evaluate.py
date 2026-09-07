"""Evaluate a trained PyTorch Siamese network on test pairs.

Prints four example pairs (same / different alternating) with their distance
and similarity score, the pair accuracy at a distance threshold, and can save
a 2-D scatter plot of the test embeddings (PCA if the embedding is wider).

Example::

    python -m siamese.evaluate --weights artifacts/siamese_torch.pt --fallback-digits --plot artifacts/embeddings_torch.png
"""

from __future__ import annotations

import argparse

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .data import load_split
from .dataset import SiameseDataset
from .model import SiameseNetwork


def load_model(path: str, device: torch.device) -> SiameseNetwork:
    """Restore a model saved by ``siamese.train``."""
    checkpoint = torch.load(path, map_location=device)
    model = SiameseNetwork(int(checkpoint["embedding_dim"])).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


@torch.no_grad()
def pair_distances(model: SiameseNetwork, pairs: SiameseDataset, device: torch.device, n_pairs: int, batch_size: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """Embedding distances and pair labels (0 same, 1 different) for the first ``n_pairs`` pairs."""
    loader = DataLoader(pairs, batch_size=batch_size, shuffle=False)
    distances, labels = [], []
    seen = 0
    for img_a, img_b, label in loader:
        out_a, out_b = model(img_a.to(device), img_b.to(device))
        distances.append(F.pairwise_distance(out_a, out_b).cpu())
        labels.append(label.view(-1))
        seen += len(label)
        if seen >= n_pairs:
            break
    return torch.cat(distances)[:n_pairs].numpy(), torch.cat(labels)[:n_pairs].numpy()


def similarity_score(distance: np.ndarray) -> np.ndarray:
    """Distance -> similarity in (0, 1]; 1 means identical embeddings."""
    return 1.0 / (1.0 + distance)


def best_threshold(distances: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Distance threshold maximising pair accuracy (``d < t`` predicts "same")."""
    best_t, best_acc = 0.0, 0.0
    for t in np.unique(distances):
        acc = float(np.mean((distances < t) == (labels == 0)))
        if acc > best_acc:
            best_t, best_acc = float(t), acc
    return best_t, best_acc


@torch.no_grad()
def embed_dataset(model: SiameseNetwork, dataset: Dataset, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    loader = DataLoader(dataset, batch_size=512, shuffle=False)
    embeddings, labels = [], []
    for images, targets in loader:
        embeddings.append(model.embed(images.to(device)).cpu())
        labels.append(torch.as_tensor(targets))
    return torch.cat(embeddings).numpy(), torch.cat(labels).numpy()


def project_2d(embeddings: np.ndarray) -> np.ndarray:
    if embeddings.shape[1] == 2:
        return embeddings
    centred = embeddings - embeddings.mean(axis=0)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    return centred @ vt[:2].T


def save_scatter(embeddings: np.ndarray, labels: np.ndarray, path: str) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping scatter plot")
        return False
    coords = project_2d(embeddings)
    fig, ax = plt.subplots(figsize=(6, 6))
    sc = ax.scatter(coords[:, 0], coords[:, 1], c=labels, cmap="tab10", s=8, alpha=0.8)
    ax.legend(*sc.legend_elements(), title="digit", loc="best", fontsize=7)
    ax.set_title("Siamese embeddings" + ("" if embeddings.shape[1] == 2 else " (PCA to 2-D)"))
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return True


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate a Siamese network on test pairs.")
    parser.add_argument("--weights", default="artifacts/siamese_torch.pt")
    parser.add_argument("--pairs", type=int, default=1000)
    parser.add_argument("--threshold", type=float, default=None, help="Distance threshold (default: tuned on train pairs).")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--fallback-digits", action="store_true")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--plot", default=None, help="Save a scatter plot PNG of the test embeddings.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    device = torch.device(args.device)
    train_set, test_set = load_split(args.fallback_digits, args.data_root, None, args.seed)
    model = load_model(args.weights, device)

    test_pairs = SiameseDataset(test_set, seed=args.seed + 1)
    distances, labels = pair_distances(model, test_pairs, device, args.pairs)
    if args.threshold is None:
        train_pairs = SiameseDataset(train_set, seed=args.seed + 2)
        tr_d, tr_y = pair_distances(model, train_pairs, device, args.pairs)
        threshold, _ = best_threshold(tr_d, tr_y)
    else:
        threshold = args.threshold
    accuracy = float(np.mean((distances < threshold) == (labels == 0)))
    print(f"test pairs: {len(labels)}  mean distance same={distances[labels == 0].mean():.3f}  different={distances[labels == 1].mean():.3f}")
    print(f"pair accuracy at distance threshold {threshold:.3f}: {100 * accuracy:.1f}%")

    print("\nexample pairs (same / different alternating):")
    shown, want_same = 0, True
    for i, (d, y) in enumerate(zip(distances, labels)):
        if (y == 0) != want_same:
            continue
        truth = "same" if y == 0 else "different"
        predicted = "same" if d < threshold else "different"
        print(f"pair {shown + 1}: distance={d:.3f} similarity={similarity_score(d):.3f} truth={truth:9s} predicted={predicted:9s} [{'correct' if truth == predicted else 'WRONG'}]")
        shown += 1
        want_same = not want_same
        if shown == 4:
            break

    if args.plot:
        embeddings, targets = embed_dataset(model, test_set, device)
        if save_scatter(embeddings, targets, args.plot):
            print(f"\nsaved scatter plot to {args.plot}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
