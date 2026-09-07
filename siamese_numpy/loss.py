"""Contrastive loss (Hadsell, Chopra & LeCun, 2006) with its analytic gradient.

For a pair with embeddings ``za``, ``zb``, Euclidean distance ``D`` and label
``y`` (**``y = 0`` same class, ``y = 1`` different class**):

    L = (1 - y) * D^2 + y * max(margin - D, 0)^2

* Same-class pairs (``y = 0``) are pulled together: the loss is ``D^2`` and only
  vanishes when the embeddings coincide.
* Different-class pairs (``y = 1``) are pushed apart until they are at least
  ``margin`` away; beyond the margin they contribute nothing, so the network
  does not waste capacity separating pairs that are already far apart.

The batch loss is the mean over pairs.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-9


def pair_distance(za: np.ndarray, zb: np.ndarray) -> np.ndarray:
    """Euclidean distance per row, shape ``(n,)``."""
    return np.sqrt(np.sum((za - zb) ** 2, axis=1) + EPS)


def contrastive_loss(za: np.ndarray, zb: np.ndarray, y: np.ndarray, margin: float = 1.0) -> float:
    """Mean contrastive loss for a batch of pairs (``y = 1`` means different)."""
    d = pair_distance(za, zb)
    per_pair = (1.0 - y) * d**2 + y * np.maximum(margin - d, 0.0) ** 2
    return float(per_pair.mean())


def contrastive_loss_and_grad(
    za: np.ndarray, zb: np.ndarray, y: np.ndarray, margin: float = 1.0
) -> tuple[float, np.ndarray, np.ndarray]:
    """Return ``(loss, dL/dza, dL/dzb)`` for the mean loss over the batch.

    With ``diff = za - zb`` and ``D = ||diff||``:

    * same pairs:      dL/dza =  2 * diff
    * different pairs: dL/dza = -2 * (margin - D) * diff / D   if D < margin else 0

    and ``dL/dzb = -dL/dza``. Everything is divided by the batch size because
    the loss is a mean.
    """
    n = len(y)
    diff = za - zb
    d = pair_distance(za, zb)
    y = y.astype(np.float32)
    hinge = np.maximum(margin - d, 0.0)
    loss = float(np.mean((1.0 - y) * d**2 + y * hinge**2))
    active = (d < margin).astype(np.float32)
    coeff = 2.0 * ((1.0 - y) - y * active * hinge / d)  # per pair
    dza = (coeff[:, None] * diff) / n
    return loss, dza.astype(np.float32), (-dza).astype(np.float32)
