"""Binary classification metrics, threshold selection and calibration."""

from __future__ import annotations

from itertools import combinations
from math import comb

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 5) -> float:
    """Equal-width-binned expected calibration error."""

    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        if high == 1.0:
            mask = (y_prob >= low) & (y_prob <= high)
        else:
            mask = (y_prob >= low) & (y_prob < high)
        if not mask.any():
            continue
        ece += mask.sum() / n * abs(y_true[mask].mean() - y_prob[mask].mean())
    return float(ece)


def calibration_table(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 5) -> list[dict]:
    """Per-bin counts and mean predicted/observed frequencies for a reliability plot."""

    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows: list[dict] = []
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        if high == 1.0:
            mask = (y_prob >= low) & (y_prob <= high)
        else:
            mask = (y_prob >= low) & (y_prob < high)
        if not mask.any():
            continue
        rows.append(
            {
                "low": round(float(low), 4),
                "high": round(float(high), 4),
                "count": int(mask.sum()),
                "mean_predicted": float(y_prob[mask].mean()),
                "observed_positive_rate": float(y_true[mask].mean()),
            }
        )
    return rows


def threshold_grid(scores: np.ndarray) -> np.ndarray:
    """Candidate thresholds including below-min (all positive) and above-max (all negative)."""

    scores = np.asarray(scores, dtype=float)
    unique = np.unique(scores)
    if len(unique) == 1:
        return np.array([unique[0] + 1.0, unique[0] - 1.0])
    mids = (unique[:-1] + unique[1:]) / 2.0
    return np.concatenate([[unique[0] - 1e-9], mids, [unique[-1] + 1e-9]])


def select_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Pick the threshold that maximises validation balanced accuracy.

    Ties are broken by higher F1, then by the median of the thresholds that
    achieve the winning (balanced accuracy, F1) pair, which places the cut near
    the middle of a separating gap instead of on its edge.  The same rule is
    applied to every model so no model receives a bespoke threshold rule.
    """

    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    grid = threshold_grid(scores)
    keys = np.empty((len(grid), 2), dtype=float)
    for i, threshold in enumerate(grid):
        pred = (scores >= threshold).astype(int)
        keys[i, 0] = balanced_accuracy_score(y_true, pred)
        keys[i, 1] = f1_score(y_true, pred, zero_division=0)
    best_bal = float(keys[:, 0].max())
    candidates = grid[keys[:, 0] == best_bal]
    candidate_keys = keys[keys[:, 0] == best_bal]
    best_f1 = float(candidate_keys[:, 1].max())
    winners = candidates[candidate_keys[:, 1] == best_f1]
    return float(np.median(winners))


def _safe_auc(metric, y_true: np.ndarray, scores: np.ndarray) -> float | None:
    if len(np.unique(y_true)) < 2:
        return None
    return float(metric(y_true, scores))


def permutation_auc_p_value(
    y_true: np.ndarray,
    scores: np.ndarray,
    *,
    n_resamples: int = 2000,
    seed: int = 42,
    exact_limit: int = 5000,
) -> float | None:
    """One-sided permutation test of ROC-AUC against random label assignment.

    Uses exact enumeration of every label assignment when the number of
    combinations is small enough, otherwise a fixed-seed Monte Carlo sample.
    Returns ``(1 + #{null >= observed}) / (1 + B)``; ``None`` if only one class is
    present or the observed AUC is undefined.
    """

    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    n = len(y_true)
    n_pos = int(y_true.sum())
    if n == 0 or n_pos in (0, n):
        return None
    observed = float(roc_auc_score(y_true, scores))
    total = comb(n, n_pos)
    tolerance = 1e-12
    if total <= exact_limit:
        count = 0
        null_labels = np.zeros(n, dtype=int)
        for positive in combinations(range(n), n_pos):
            null_labels[list(positive)] = 1
            if float(roc_auc_score(null_labels, scores)) >= observed - tolerance:
                count += 1
            null_labels[list(positive)] = 0
        return float(count / total)
    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(n_resamples):
        null_labels = rng.permutation(y_true)
        if float(roc_auc_score(null_labels, scores)) >= observed - tolerance:
            count += 1
    return float((1 + count) / (1 + n_resamples))


def binary_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    *,
    probabilities: bool = True,
) -> dict:
    """Compute discrimination, thresholded and (optionally) calibration metrics.

    ``scores`` may be uncalibrated detection statistics (``probabilities=False``),
    in which case Brier score, log loss and ECE are returned as ``None`` because
    they are not meaningful for an arbitrary score.
    """

    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    pred = (scores >= threshold).astype(int)
    labels = [0, 1]
    cm = confusion_matrix(y_true, pred, labels=labels)
    tn, fp, fn, tp = (int(value) for value in cm.ravel())
    result: dict = {
        "n": int(len(y_true)),
        "positives": int((y_true == 1).sum()),
        "negatives": int((y_true == 0).sum()),
        "threshold": float(threshold),
        "roc_auc": _safe_auc(roc_auc_score, y_true, scores),
        "pr_auc": _safe_auc(average_precision_score, y_true, scores),
        "accuracy": float((pred == y_true).mean()),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "roc_auc_permutation_p": permutation_auc_p_value(y_true, scores),
        "brier": None,
        "log_loss": None,
        "ece": None,
    }
    if probabilities:
        clipped = np.clip(scores, 1e-6, 1 - 1e-6)
        result["brier"] = float(brier_score_loss(y_true, clipped))
        result["log_loss"] = float(log_loss(y_true, clipped, labels=[0, 1]))
        result["ece"] = expected_calibration_error(y_true, clipped)
    return result


def subgroup_metrics(
    y_true: np.ndarray,
    groups: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> dict:
    """Positive-class recall per negative/positive subgroup on one split."""

    y_true = np.asarray(y_true, dtype=int)
    groups = np.asarray(groups).astype(str)
    pred = (np.asarray(scores, dtype=float) >= threshold).astype(int)

    def recall_for(mask: np.ndarray) -> float | None:
        if not mask.any():
            return None
        return float((pred[mask] == 1).mean())

    host = groups == "host"
    fp = groups == "false_positive"
    quiet = groups == "quiet"
    host_vs_fp = host | fp
    host_vs_quiet = host | quiet
    out: dict = {
        "recall_host": recall_for(host),
        "false_positive_rate_on_koi_false_positives": recall_for(fp),
        "false_positive_rate_on_quiet": recall_for(quiet),
        "host_vs_false_positive_roc_auc": _safe_auc(
            roc_auc_score, y_true[host_vs_fp], np.asarray(scores)[host_vs_fp]
        ),
        "host_vs_quiet_roc_auc": _safe_auc(
            roc_auc_score, y_true[host_vs_quiet], np.asarray(scores)[host_vs_quiet]
        ),
        "host_vs_false_positive_pr_auc": _safe_auc(
            average_precision_score, y_true[host_vs_fp], np.asarray(scores)[host_vs_fp]
        ),
        "host_vs_quiet_pr_auc": _safe_auc(
            average_precision_score, y_true[host_vs_quiet], np.asarray(scores)[host_vs_quiet]
        ),
    }
    return out


def aggregate_windows(window_scores: np.ndarray, star_ids: np.ndarray) -> dict[int, float]:
    """Aggregate window probabilities to stars with an unweighted mean."""

    window_scores = np.asarray(window_scores, dtype=float)
    star_ids = np.asarray(star_ids)
    return {
        int(star): float(window_scores[star_ids == star].mean()) for star in np.unique(star_ids)
    }
