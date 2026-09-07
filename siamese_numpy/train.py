"""Train the NumPy Siamese MLP with contrastive loss on the sklearn digits.

Example::

    python -m siamese_numpy.train --steps 1500 --embedding-dim 16 --out artifacts/siamese_numpy.npz
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict, dataclass

import numpy as np

from .data import PairSampler, Split, load_digits_split
from .loss import contrastive_loss_and_grad
from .model import Adam, EmbeddingMLP


@dataclass
class TrainConfig:
    steps: int = 1500
    batch_size: int = 128
    lr: float = 1e-3
    margin: float = 1.0
    hidden_dim: int = 128
    embedding_dim: int = 16
    seed: int = 0
    log_every: int = 100


def train(model: EmbeddingMLP, split: Split, cfg: TrainConfig, verbose: bool = True) -> list[float]:
    """Run ``cfg.steps`` optimisation steps; return the per-step loss history."""
    sampler = PairSampler(split, seed=cfg.seed)
    optimiser = Adam(model.params, lr=cfg.lr)
    history: list[float] = []
    started = time.perf_counter()
    for step in range(1, cfg.steps + 1):
        xa, xb, y = sampler.sample(cfg.batch_size)
        za, zb, cache = model.forward_pair(xa, xb)
        loss, dza, dzb = contrastive_loss_and_grad(za, zb, y, cfg.margin)
        grads = model.backward(np.vstack([dza, dzb]), cache)  # shared weights: both branches in one batch
        optimiser.step(grads)
        history.append(loss)
        if verbose and (step % cfg.log_every == 0 or step == 1):
            window = history[-cfg.log_every :]
            print(f"step {step:5d}  loss {np.mean(window):.4f}  ({time.perf_counter() - started:.1f}s)")
    return history


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a NumPy Siamese network with contrastive loss.")
    parser.add_argument("--steps", type=int, default=1500, help="Optimisation steps (each on a fresh pair batch).")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--margin", type=float, default=1.0)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--embedding-dim", type=int, default=16, help="Use 2 for a directly plottable embedding.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="artifacts/siamese_numpy.npz", help="Where to save the weights (.npz).")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = TrainConfig(
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        margin=args.margin,
        hidden_dim=args.hidden_dim,
        embedding_dim=args.embedding_dim,
        seed=args.seed,
    )
    train_split, test_split = load_digits_split(seed=cfg.seed)
    print(f"digits: {len(train_split)} train / {len(test_split)} test images, {train_split.x.shape[1]} features")
    model = EmbeddingMLP(train_split.x.shape[1], cfg.hidden_dim, cfg.embedding_dim, seed=cfg.seed)
    history = train(model, train_split, cfg)
    print(f"loss: first 100 steps {np.mean(history[:100]):.4f} -> last 100 steps {np.mean(history[-100:]):.4f}")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    model.save(args.out)
    with open(os.path.splitext(args.out)[0] + ".json", "w", encoding="utf-8") as fh:
        json.dump({"config": asdict(cfg), "final_loss": float(np.mean(history[-100:]))}, fh, indent=2)
    print(f"saved weights to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
