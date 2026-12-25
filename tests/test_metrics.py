from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def test_metrics_artifact_exists() -> None:
    assert (ROOT / "reports" / "metrics.json").exists()


def test_metrics_match_expected_schema() -> None:
    metrics = json.loads((ROOT / "reports" / "metrics.json").read_text())
    for name in ("BLS", "feature_logistic", "cnn"):
        row = metrics[name]
        for field in (
            "roc_auc",
            "pr_auc",
            "precision",
            "recall",
            "f1",
            "balanced_accuracy",
            "brier",
            "ece",
        ):
            assert 0.0 <= row[field] <= 1.0
        assert len(row["confusion_matrix"]) == 2


def test_test_split_disjoint() -> None:
    metrics = json.loads((ROOT / "reports" / "metrics.json").read_text())
    split = metrics["split"]
    assert set(split["train"]).isdisjoint(split["validation"])
    assert set(split["train"]).isdisjoint(split["test"])
    assert set(split["validation"]).isdisjoint(split["test"])


def test_confusion_matrix_counts_match_test_balance() -> None:
    metrics = json.loads((ROOT / "reports" / "metrics.json").read_text())
    for name in ("BLS", "feature_logistic", "cnn"):
        cm = np.asarray(metrics[name]["confusion_matrix"])
        assert (
            cm.sum()
            == metrics["class_balance"]["test_positive"] + metrics["class_balance"]["test_negative"]
        )


def test_positive_and_negative_counts_present() -> None:
    metrics = json.loads((ROOT / "reports" / "metrics.json").read_text())
    assert all(metrics["class_balance"][key] >= 0 for key in metrics["class_balance"])


def test_threshold_is_in_unit_interval() -> None:
    metrics = json.loads((ROOT / "reports" / "metrics.json").read_text())
    for name in ("BLS", "feature_logistic", "cnn"):
        assert 0.0 <= metrics[name]["threshold"] <= 1.0
