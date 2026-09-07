"""Train the PyTorch Siamese network with contrastive loss.

Example::

    python -m siamese.train --epochs 2 --fallback-digits --subset 1000 --out artifacts/siamese_torch.pt
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch
from torch.utils.data import DataLoader

from .data import load_split
from .dataset import SiameseDataset
from .loss import ContrastiveLoss
from .model import SiameseNetwork


def resolve_device(name: str) -> torch.device:
    """``auto`` picks CUDA when available, otherwise CPU."""
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def train_one_epoch(model: SiameseNetwork, loader: DataLoader, criterion: ContrastiveLoss, optimiser: torch.optim.Optimizer, device: torch.device) -> float:
    """One pass over the pair loader; returns the mean loss."""
    model.train()
    total, batches = 0.0, 0
    for img_a, img_b, label in loader:
        img_a, img_b, label = img_a.to(device), img_b.to(device), label.to(device)
        optimiser.zero_grad(set_to_none=True)
        out_a, out_b = model(img_a, img_b)
        loss = criterion(out_a, out_b, label)
        loss.backward()
        optimiser.step()
        total += loss.item()
        batches += 1
    return total / max(batches, 1)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a Siamese network with contrastive loss.")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--margin", type=float, default=1.0)
    parser.add_argument("--embedding-dim", type=int, default=64, help="Use 2 for a directly plottable embedding.")
    parser.add_argument("--subset", type=int, default=None, help="Train on a random subset of this many images.")
    parser.add_argument("--device", default="auto", help="auto | cpu | cuda | mps")
    parser.add_argument("--fallback-digits", action="store_true", help="Use sklearn's 8x8 digits instead of MNIST.")
    parser.add_argument("--data-root", default="data", help="Where torchvision stores MNIST.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="artifacts/siamese_torch.pt", help="Weights output path.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    train_set, _ = load_split(args.fallback_digits, args.data_root, args.subset, args.seed)
    pairs = SiameseDataset(train_set, seed=args.seed)
    loader = DataLoader(pairs, batch_size=args.batch_size, shuffle=True, num_workers=0)
    print(f"training on {len(pairs)} anchors ({'sklearn digits' if args.fallback_digits else 'MNIST'}), device={device}")

    model = SiameseNetwork(args.embedding_dim).to(device)
    criterion = ContrastiveLoss(args.margin)
    optimiser = torch.optim.Adam(model.parameters(), lr=args.lr)
    history = []
    for epoch in range(1, args.epochs + 1):
        started = time.perf_counter()
        mean_loss = train_one_epoch(model, loader, criterion, optimiser, device)
        history.append(mean_loss)
        print(f"epoch {epoch}/{args.epochs}  contrastive loss {mean_loss:.4f}  ({time.perf_counter() - started:.1f}s)")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "embedding_dim": args.embedding_dim, "margin": args.margin}, args.out)
    with open(os.path.splitext(args.out)[0] + ".json", "w", encoding="utf-8") as fh:
        json.dump({"args": vars(args), "loss_history": history}, fh, indent=2)
    print(f"saved weights to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
