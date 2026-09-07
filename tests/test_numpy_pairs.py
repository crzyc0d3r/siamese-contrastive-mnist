"""Pair sampling: labels must match the class relationship of the two images."""

from __future__ import annotations

import numpy as np
import pytest

from siamese_numpy.data import PairSampler, Split, load_digits_split
from siamese_numpy.evaluate import sample_eval_pairs


@pytest.fixture(scope="module")
def splits() -> tuple[Split, Split]:
    return load_digits_split(seed=0)


def test_split_is_scaled_and_stratified(splits: tuple[Split, Split]) -> None:
    train, test = splits
    assert train.x.dtype == np.float32 and train.x.max() <= 1.0 and train.x.min() >= 0.0
    assert len(train) + len(test) == 1797
    assert set(np.unique(train.y)) == set(range(10)) == set(np.unique(test.y))


def test_pair_labels_match_class_relationship(splits: tuple[Split, Split]) -> None:
    train, _ = splits
    sampler = PairSampler(train, seed=3)
    anchors, partners, labels = sampler.sample_indices(256)
    assert set(np.unique(labels)) <= {0.0, 1.0}
    same = train.y[anchors] == train.y[partners]
    assert np.array_equal(labels == 0.0, same), "label 0 must mean same class, 1 different"
    assert (labels == 0.0).any() and (labels == 1.0).any()
    xa, xb, labels2 = PairSampler(train, seed=3).sample(256)
    assert xa.shape == xb.shape == (256, 64)
    assert np.array_equal(labels, labels2)  # same seed -> same pairs


def test_pairs_are_roughly_balanced(splits: tuple[Split, Split]) -> None:
    train, _ = splits
    _, _, labels = PairSampler(train, seed=1).sample(2000)
    assert 0.4 < labels.mean() < 0.6


def test_partner_is_never_the_anchor(splits: tuple[Split, Split]) -> None:
    train, _ = splits
    sampler = PairSampler(train, seed=5)
    for anchor in range(20):
        assert sampler.sample_partner(anchor, True) != anchor
        assert sampler.sample_partner(anchor, False) != anchor
        assert train.y[sampler.sample_partner(anchor, True)] == train.y[anchor]
        assert train.y[sampler.sample_partner(anchor, False)] != train.y[anchor]


def test_eval_pairs_alternate_same_and_different(splits: tuple[Split, Split]) -> None:
    _, test = splits
    anchors, partners, labels = sample_eval_pairs(test, 10, seed=0)
    assert labels.tolist() == [0.0, 1.0] * 5
    assert np.array_equal(labels, (test.y[anchors] != test.y[partners]).astype(np.float32))
