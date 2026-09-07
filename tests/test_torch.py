"""PyTorch package tests. Skipped automatically when torch is not installed."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from torch.utils.data import DataLoader  # noqa: E402

from siamese.data import load_sklearn_digits  # noqa: E402
from siamese.dataset import SiameseDataset  # noqa: E402
from siamese.loss import ContrastiveLoss  # noqa: E402
from siamese.model import SiameseNetwork  # noqa: E402
from siamese.train import train_one_epoch  # noqa: E402


@pytest.fixture(scope="module")
def digits():
    return load_sklearn_digits(seed=0)


def test_siamese_dataset_labels_follow_the_convention(digits) -> None:
    train, _ = digits
    pairs = SiameseDataset(train, seed=0)
    same_count = 0
    for index in range(100):
        img_a, img_b, label = pairs[index]
        assert img_a.shape == img_b.shape == (1, 8, 8)
        assert label.shape == (1,) and label.item() in (0.0, 1.0)
        # recover the partner's class by matching the image tensor against the base dataset
        matches = (train.images == img_b).flatten(1).all(1).nonzero().flatten().tolist()
        partner_labels = {int(train.targets[m]) for m in matches}
        anchor_label = int(train.targets[index])
        if label.item() == 0.0:
            assert anchor_label in partner_labels  # same class
            same_count += 1
        else:
            assert partner_labels - {anchor_label}  # different class
    assert 25 < same_count < 75


def test_contrastive_loss_zero_cases() -> None:
    criterion = ContrastiveLoss(margin=1.0)
    z = torch.randn(4, 8)
    assert criterion(z, z.clone(), torch.zeros(4, 1)).item() == pytest.approx(0.0, abs=1e-6)
    far = torch.zeros(4, 8), torch.full((4, 8), 10.0)
    assert criterion(*far, torch.ones(4, 1)).item() == 0.0
    close_different = criterion(torch.zeros(1, 2), torch.tensor([[0.3, 0.0]]), torch.ones(1, 1)).item()
    assert close_different == pytest.approx(0.49, abs=1e-5)


def test_model_shares_weights_between_branches() -> None:
    model = SiameseNetwork(embedding_dim=16)
    x = torch.rand(3, 1, 8, 8)
    out_a, out_b = model(x, x)
    assert out_a.shape == (3, 16)
    assert torch.allclose(out_a, out_b)


def test_short_training_decreases_loss(digits) -> None:
    train, _ = digits
    torch.manual_seed(0)
    pairs = SiameseDataset(train, seed=0)
    loader = DataLoader(pairs, batch_size=64, shuffle=True)
    model = SiameseNetwork(embedding_dim=16)
    criterion = ContrastiveLoss(1.0)
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
    first = train_one_epoch(model, loader, criterion, optimiser, torch.device("cpu"))
    second = train_one_epoch(model, loader, criterion, optimiser, torch.device("cpu"))
    assert second < first
