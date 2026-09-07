"""Pure-NumPy Siamese network with contrastive loss (manual backprop) on sklearn's 8x8 digits."""

from .data import PairSampler, Split, load_digits_split
from .loss import contrastive_loss, contrastive_loss_and_grad, pair_distance
from .model import Adam, EmbeddingMLP

__all__ = [
    "Adam",
    "EmbeddingMLP",
    "PairSampler",
    "Split",
    "contrastive_loss",
    "contrastive_loss_and_grad",
    "load_digits_split",
    "pair_distance",
]
