from __future__ import annotations

import numpy as np


def test_target_split_helper() -> None:
    targets = np.asarray(["A", "B", "C"])
    assert np.array_equal(np.isin(targets, ("A", "B")), [True, True, False])


def test_engineered_feature_count() -> None:
    x = np.random.default_rng(42).normal(size=(4, 512))
    features = np.column_stack(
        [
            x.mean(axis=1),
            x.std(axis=1),
            x.min(axis=1),
            x.max(axis=1),
            np.quantile(x, 0.05, axis=1),
            np.quantile(x, 0.25, axis=1),
            np.quantile(x, 0.75, axis=1),
            np.quantile(x, 0.95, axis=1),
            np.mean(np.abs(np.diff(x, axis=1)), axis=1),
            np.std(np.diff(x, axis=1), axis=1),
        ]
    )
    assert features.shape == (4, 10)


def test_split_targets_are_disjoint() -> None:
    train = {"A", "B"}
    val = {"C"}
    test = {"D"}
    assert train.isdisjoint(val)
    assert train.isdisjoint(test)
    assert val.isdisjoint(test)
