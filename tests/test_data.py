from __future__ import annotations

from pathlib import Path

import numpy as np

from exoplanet_finder.data import load_processed

ROOT = Path(__file__).resolve().parents[1]


def test_processed_windows_shape_and_labels() -> None:
    x, y, targets, metadata = load_processed(ROOT / "data" / "processed")
    assert x.shape[0] == y.shape[0] == targets.shape[0]
    assert x.shape[1] == metadata["bins"]
    assert set(np.unique(y).tolist()).issubset({0, 1})


def test_processed_has_hosts_and_controls() -> None:
    _, _, _, metadata = load_processed(ROOT / "data" / "processed")
    assert metadata["host_target_count"] > 0
    assert metadata["control_target_count"] > 0


def test_windows_are_finite_and_normalized() -> None:
    x, _, _, _ = load_processed(ROOT / "data" / "processed")
    assert np.isfinite(x).all()
    assert abs(float(x.mean())) < 1.0


def test_window_count_matches_metadata() -> None:
    x, y, _, metadata = load_processed(ROOT / "data" / "processed")
    assert len(y) == metadata["window_count"] == len(x)
