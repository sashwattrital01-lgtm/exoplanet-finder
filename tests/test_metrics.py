from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from exoplanet_finder.metrics import (
    aggregate_windows,
    binary_metrics,
    calibration_table,
    expected_calibration_error,
    permutation_auc_p_value,
    select_threshold,
    subgroup_metrics,
)

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
MODEL_KEYS = ("bls_baseline", "feature_logistic", "cnn_window")


@pytest.fixture(scope="module")
def metrics() -> dict:
    return json.loads((REPORTS / "metrics.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def predictions() -> pd.DataFrame:
    return pd.read_csv(REPORTS / "star_predictions.csv")


def test_select_threshold_separates_two_classes() -> None:
    y = np.array([1, 1, 1, 0, 0, 0])
    scores = np.array([0.9, 0.8, 0.7, 0.1, 0.2, 0.3])
    threshold = select_threshold(y, scores)
    assert 0.3 < threshold <= 0.7
    assert balanced_accuracy_score(y, (scores >= threshold).astype(int)) == 1.0


def test_select_threshold_handles_constant_scores() -> None:
    y = np.array([1, 1, 0, 0])
    scores = np.full(4, 0.5)
    threshold = select_threshold(y, scores)
    # Both all-positive and all-negative tie on balanced accuracy; the F1
    # tie-break selects the all-positive cut just below the constant score.
    assert threshold == pytest.approx(-0.5)
    assert (scores >= threshold).all()
    assert balanced_accuracy_score(y, (scores >= threshold).astype(int)) == 0.5


def test_expected_calibration_error_and_table() -> None:
    y = np.array([0, 0, 1, 1])
    assert expected_calibration_error(y, np.array([0.0, 0.0, 1.0, 1.0])) == 0.0
    bad = expected_calibration_error(y, np.array([0.9, 0.9, 0.9, 0.9]))
    assert bad == pytest.approx(0.4)
    rows = calibration_table(np.array([0, 1, 1, 0]), np.array([0.1, 0.8, 0.7, 0.4]), n_bins=2)
    assert rows and sum(row["count"] for row in rows) == 4
    assert all(0.0 <= row["low"] <= row["high"] <= 1.0 for row in rows)


def test_permutation_p_exact_perfect_separation() -> None:
    y = np.array([1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
    scores = np.array([12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1], dtype=float)
    p_value = permutation_auc_p_value(y, scores)
    assert p_value == pytest.approx(1.0 / 924.0, abs=1e-12)
    assert roc_auc_score(y, scores) == 1.0


def test_permutation_p_constant_and_monte_carlo_paths() -> None:
    y = np.array([1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
    assert permutation_auc_p_value(y, np.zeros(12)) == 1.0
    scores = np.linspace(0.0, 1.0, 12)
    first = permutation_auc_p_value(y, scores, n_resamples=99, seed=3, exact_limit=0)
    second = permutation_auc_p_value(y, scores, n_resamples=99, seed=3, exact_limit=0)
    assert first == second
    assert 0.0 < first <= 1.0
    assert permutation_auc_p_value(np.ones(4, dtype=int), np.arange(4.0)) is None


def test_binary_metrics_probability_and_uncalibrated_modes() -> None:
    y = np.array([1, 1, 0, 0])
    scores = np.array([0.8, 0.6, 0.4, 0.2])
    prob = binary_metrics(y, scores, 0.5, probabilities=True)
    raw = binary_metrics(y, scores * 100.0, 50.0, probabilities=False)
    assert prob["confusion_matrix"] == [[2, 0], [0, 2]]
    assert prob["roc_auc"] == raw["roc_auc"] == 1.0
    assert prob["brier"] == pytest.approx(np.mean((scores - y) ** 2))
    assert prob["ece"] is not None
    assert raw["brier"] is None and raw["log_loss"] is None and raw["ece"] is None


def test_subgroup_metrics_and_window_aggregation() -> None:
    y = np.array([1, 1, 0, 0, 0, 0])
    groups = np.array(["host", "host", "false_positive", "false_positive", "quiet", "quiet"])
    scores = np.array([0.9, 0.2, 0.8, 0.1, 0.3, 0.1])
    result = subgroup_metrics(y, groups, scores, 0.5)
    assert result["recall_host"] == 0.5
    assert result["false_positive_rate_on_koi_false_positives"] == 0.5
    assert result["false_positive_rate_on_quiet"] == 0.0
    assert result["host_vs_false_positive_roc_auc"] == pytest.approx(0.75)
    assert aggregate_windows(np.array([0.1, 0.3, 0.8, 0.8]), np.array([7, 7, 9, 9])) == {
        7: pytest.approx(0.2),
        9: pytest.approx(0.8),
    }


def test_metrics_schema_and_split_integrity(metrics: dict) -> None:
    assert metrics["schema_version"] == "0.2.0"
    assert metrics["dataset"]["targets"] == 48
    assert metrics["dataset"]["windows"] == 1014
    assert set(metrics["models"]) == {"bls_baseline", "feature_logistic", "cnn_window", "constant"}
    split = metrics["split"]
    assert len(split["train"]) == 24 and len(split["validation"]) == 12 and len(split["test"]) == 12
    assert set(split["train"]).isdisjoint(split["validation"])
    assert set(split["train"]).isdisjoint(split["test"])
    assert set(split["validation"]).isdisjoint(split["test"])
    assert len(set(split["train"]) | set(split["validation"]) | set(split["test"])) == 48
    assert metrics["models"]["feature_logistic"]["selected_C"] == 0.01
    assert metrics["models"]["cnn_window"]["parameters"] == 24529
    assert metrics["models"]["cnn_window"]["best_epoch"] == 24
    assert metrics["models"]["cnn_window"]["epochs_run"] == 39


def test_threshold_rule_is_reproduced_from_validation_stars(
    metrics: dict, predictions: pd.DataFrame
) -> None:
    validation = predictions[predictions["split"] == "validation"]
    y_val = validation["label"].to_numpy(dtype=int)
    for key in MODEL_KEYS:
        score_col = {
            "bls_baseline": "bls_power",
            "feature_logistic": "feature_logistic_prob",
            "cnn_window": "cnn_prob",
        }[key]
        recomputed = select_threshold(y_val, validation[score_col].to_numpy(dtype=float))
        assert recomputed == pytest.approx(metrics["models"][key]["threshold"], abs=1e-9)


def test_reported_test_metrics_match_committed_star_scores(
    metrics: dict, predictions: pd.DataFrame
) -> None:
    test = predictions[predictions["split"] == "test"]
    y_test = test["label"].to_numpy(dtype=int)
    for key, score_col, pred_col, probabilities in (
        ("bls_baseline", "bls_power", "bls_pred", False),
        ("feature_logistic", "feature_logistic_prob", "feature_logistic_pred", True),
        ("cnn_window", "cnn_prob", "cnn_pred", True),
    ):
        model = metrics["models"][key]
        threshold = float(model["threshold"])
        scores = test[score_col].to_numpy(dtype=float)
        expected_pred = (scores >= threshold).astype(int)
        assert np.array_equal(test[pred_col].to_numpy(dtype=int), expected_pred)
        recomputed = binary_metrics(y_test, scores, threshold, probabilities=probabilities)
        reported = model["test"]
        assert recomputed["confusion_matrix"] == reported["confusion_matrix"]
        for field in (
            "roc_auc",
            "pr_auc",
            "balanced_accuracy",
            "precision",
            "recall",
            "specificity",
            "f1",
            "roc_auc_permutation_p",
        ):
            assert recomputed[field] == pytest.approx(reported[field], abs=1e-9), (key, field)
        if probabilities:
            for field in ("brier", "log_loss", "ece"):
                assert recomputed[field] == pytest.approx(reported[field], abs=1e-9), (key, field)
        else:
            assert reported["brier"] is None and reported["ece"] is None


def test_test_split_headline_numbers(metrics: dict, predictions: pd.DataFrame) -> None:
    test = predictions[predictions["split"] == "test"]
    assert len(test) == 12
    assert int(test["label"].sum()) == 6
    logistic = metrics["models"]["feature_logistic"]["test"]
    assert logistic["roc_auc"] == pytest.approx(1.0)
    assert logistic["balanced_accuracy"] == pytest.approx(1.0)
    assert logistic["roc_auc_permutation_p"] == pytest.approx(1.0 / 924.0, abs=1e-12)
    cnn = metrics["models"]["cnn_window"]["test"]
    assert cnn["roc_auc"] == pytest.approx(1.0)
    assert cnn["balanced_accuracy"] == pytest.approx(2.0 / 3.0)
    assert cnn["confusion_matrix"] == [[2, 4], [0, 6]]
    validation = metrics["models"]["feature_logistic"]["validation"]
    assert validation["roc_auc"] == pytest.approx(7.0 / 12.0)
    constant = metrics["models"]["constant"]["test"]
    assert constant["balanced_accuracy"] == pytest.approx(0.5)
    assert constant["roc_auc_permutation_p"] == 1.0


def test_constant_reference_matches_definition(metrics: dict, predictions: pd.DataFrame) -> None:
    test = predictions[predictions["split"] == "test"]
    y = test["label"].to_numpy(dtype=int)
    constant = metrics["models"]["constant"]
    recomputed = binary_metrics(
        y, np.full(len(y), 0.5), float(constant["threshold"]), probabilities=True
    )
    assert constant["test"]["confusion_matrix"] == [[0, 6], [0, 6]]
    assert recomputed["balanced_accuracy"] == pytest.approx(constant["test"]["balanced_accuracy"])
    assert recomputed["brier"] == pytest.approx(0.25)
    assert recomputed["ece"] == pytest.approx(0.0)


def test_window_predictions_aggregate_to_star_cnn_scores(
    metrics: dict, predictions: pd.DataFrame
) -> None:
    windows = pd.read_csv(REPORTS / "window_predictions.csv")
    assert len(windows) == 1014
    assert windows["target"].nunique() == 48
    means = windows.groupby("target")["cnn_prob"].mean()
    merged = predictions.set_index("target")["cnn_prob"]
    assert (means - merged.loc[means.index]).abs().max() == pytest.approx(0.0, abs=1e-9)
    secondary = metrics["models"]["cnn_window"]["window_level_secondary"]["test"]
    assert secondary["roc_auc"] == pytest.approx(0.9565, abs=1e-3)
    assert secondary["n"] == 253
