"""Train and evaluate the three-rung Kepler host-vetting benchmark.

Primary evaluation unit: star (48 targets, split 24/12/12 by star).
Secondary evaluation unit: 8-day window for the CNN only.

Rungs:
1. BLS SNR baseline   - unsupervised blind periodogram statistic, no training.
2. Feature logistic   - L2 logistic regression on 22 star-level transit,
                        shape and variability features.
3. Window 1D CNN      - four-block 1D CNN on standardised 512-bin windows,
                        early-stopped on validation star ROC-AUC, with window
                        probabilities averaged per star.

A constant 0.5 score is included as a chance-level reference.  All decision
thresholds are selected on the validation split with one shared rule
(maximum balanced accuracy).  The test split is scored once at the end.
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from exoplanet_finder.config import CONFIG, Config  # noqa: E402
from exoplanet_finder.data import load_processed, load_stars, write_json  # noqa: E402
from exoplanet_finder.features import FEATURE_DESCRIPTIONS, FEATURE_NAMES  # noqa: E402
from exoplanet_finder.metrics import (  # noqa: E402
    aggregate_windows,
    binary_metrics,
    select_threshold,
    subgroup_metrics,
)
from exoplanet_finder.model import (  # noqa: E402
    TransitCNN,
    count_parameters,
    predict_windows,
    train_cnn,
)

C_GRID = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
DISPLAY_NAMES = {
    "bls_baseline": "BLS SNR baseline",
    "feature_logistic": "Engineered features + logistic",
    "cnn_window": "Window 1D CNN",
    "constant": "Constant 0.5 (chance)",
}


def _split_metrics(
    scores: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    threshold: float,
    names: list[str],
    probabilities: bool,
) -> tuple[dict, dict, np.ndarray]:
    metrics = binary_metrics(labels, scores, threshold, probabilities=probabilities)
    subgroups = subgroup_metrics(labels, groups, scores, threshold)
    predictions = (np.asarray(scores) >= threshold).astype(int)
    per_star = {
        name: {
            "target": name,
            "group": str(group),
            "label": int(label),
            "score": float(score),
            "prediction": int(pred),
            "correct": bool(int(pred) == int(label)),
        }
        for name, group, label, score, pred in zip(
            names, groups, labels, scores, predictions, strict=True
        )
    }
    return metrics, subgroups, per_star


def run(
    raw_processed_dir: Path, reports_dir: Path, models_dir: Path, config: Config = CONFIG
) -> dict:
    reports_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()

    processed = load_processed(raw_processed_dir)
    metadata = processed.metadata
    stars = load_stars(raw_processed_dir)
    if list(metadata["feature_names"]) != list(FEATURE_NAMES):
        raise ValueError(
            "Processed feature names do not match exoplanet_finder.features.FEATURE_NAMES"
        )
    if len(stars) != 48:
        raise ValueError(f"Expected 48 stars, found {len(stars)}")
    stars = stars.reset_index(drop=True)
    star_targets = stars["target"].astype(str).to_numpy()
    star_labels = stars["label"].to_numpy(dtype=int)
    star_groups = stars["group"].astype(str).to_numpy()
    star_splits = stars["split"].astype(str).to_numpy()

    # Validate window/star alignment before any fitting.
    for i in range(len(processed.target)):
        position = int(processed.star_index[i])
        if (
            processed.target[i] != star_targets[position]
            or processed.y[i] != star_labels[position]
            or processed.split[i] != star_splits[position]
            or processed.group[i] != star_groups[position]
        ):
            raise ValueError(f"Window {i} is inconsistent with its star row {position}")

    print("Split summary:", {k: metadata["splits"][k]["stars"] for k in metadata["splits"]})

    # ------------------------------------------------------------------ indices
    masks = {name: star_splits == name for name in ("train", "validation", "test")}
    train_idx = np.flatnonzero(masks["train"])
    val_idx = np.flatnonzero(masks["validation"])
    test_idx = np.flatnonzero(masks["test"])
    window_masks = {name: processed.split == name for name in ("train", "validation", "test")}
    print(
        f"Stars train/val/test = {len(train_idx)}/{len(val_idx)}/{len(test_idx)}; "
        f"windows = {window_masks['train'].sum()}/{window_masks['validation'].sum()}/"
        f"{window_masks['test'].sum()}"
    )

    models_out: dict = {}
    star_score_table: dict[str, np.ndarray] = {}
    thresholds: dict[str, float] = {}

    def add_model(
        key: str,
        scores: np.ndarray,
        probabilities: bool,
        extra: dict | None = None,
    ) -> None:
        threshold = select_threshold(star_labels[val_idx], scores[val_idx])
        thresholds[key] = float(threshold)
        val_metrics, val_subgroups, per_star_val = _split_metrics(
            scores[val_idx],
            star_labels[val_idx],
            star_groups[val_idx],
            threshold,
            star_targets[val_idx].tolist(),
            probabilities,
        )
        test_metrics, test_subgroups, per_star_test = _split_metrics(
            scores[test_idx],
            star_labels[test_idx],
            star_groups[test_idx],
            threshold,
            star_targets[test_idx].tolist(),
            probabilities,
        )
        entry = {
            "display_name": DISPLAY_NAMES[key],
            "uses_probabilities": probabilities,
            "threshold": float(threshold),
            "validation": val_metrics,
            "validation_subgroups": val_subgroups,
            "test": test_metrics,
            "test_subgroups": test_subgroups,
            **(extra or {}),
        }
        models_out[key] = entry
        star_score_table[key] = np.asarray(scores, dtype=float)
        print(
            f"{key:18s} thr={threshold:8.4f} | val ROC-AUC={val_metrics['roc_auc']:.3f} "
            f"bal_acc={val_metrics['balanced_accuracy']:.3f} | "
            f"test ROC-AUC={test_metrics['roc_auc']:.3f} "
            f"PR-AUC={test_metrics['pr_auc']:.3f} bal_acc={test_metrics['balanced_accuracy']:.3f} "
            f"F1={test_metrics['f1']:.3f}"
        )

    # ------------------------------------------------------------ 1. BLS baseline
    bls_scores = stars["bls_power"].to_numpy(dtype=float)
    add_model(
        "bls_baseline",
        bls_scores,
        probabilities=False,
        extra={
            "description": (
                "Blind BLS search over 0.8-10 d (15,466 trial periods, 7 durations; catalog "
                "periods not used). Score is the peak BLS SNR."
            ),
        },
    )

    # ------------------------------------------------------------ 2. Feature logistic
    x_stars = stars[list(FEATURE_NAMES)].to_numpy(dtype=float)
    trace: list[dict] = []
    best: dict | None = None
    for c_value in C_GRID:
        candidate = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "logisticregression",
                    LogisticRegression(
                        C=c_value,
                        class_weight="balanced",
                        max_iter=20000,
                        random_state=config.seed,
                    ),
                ),
            ]
        )
        candidate.fit(x_stars[train_idx], star_labels[train_idx])
        val_prob = candidate.predict_proba(x_stars[val_idx])[:, 1]
        val_auc = float(roc_auc_score(star_labels[val_idx], val_prob))
        val_log = float(log_loss(star_labels[val_idx], val_prob))
        record = {"C": float(c_value), "val_roc_auc": val_auc, "val_log_loss": val_log}
        trace.append(record)
        # Prefer higher validation AUC, then lower log loss, then smaller C.
        key = (round(val_auc, 6), -round(val_log, 6), -c_value)
        if best is None or key > best["key"]:
            best = {"key": key, "C": float(c_value), "pipeline": candidate}
    assert best is not None
    logistic = best["pipeline"]
    logistic_probs = logistic.predict_proba(x_stars)[:, 1]
    coefs = logistic.named_steps["logisticregression"].coef_[0]
    coef_table = pd.DataFrame(
        {
            "feature": list(FEATURE_NAMES),
            "coefficient": coefs.astype(float),
            "abs_coefficient": np.abs(coefs).astype(float),
            "description": [FEATURE_DESCRIPTIONS[name] for name in FEATURE_NAMES],
        }
    ).sort_values("abs_coefficient", ascending=False)
    coef_table.to_csv(reports_dir / "feature_coefficients.csv", index=False)
    joblib.dump(
        {
            "pipeline": logistic,
            "feature_names": list(FEATURE_NAMES),
            "selected_C": float(best["C"]),
            "trained_on": sorted(star_targets[train_idx].tolist()),
            "version": "0.2.0",
        },
        models_dir / "feature_logistic.joblib",
    )
    add_model(
        "feature_logistic",
        logistic_probs,
        probabilities=True,
        extra={
            "selected_C": float(best["C"]),
            "C_grid": list(C_GRID),
            "validation_trace": trace,
            "intercept": float(logistic.named_steps["logisticregression"].intercept_[0]),
            "coefficients": {
                str(name): float(value) for name, value in zip(FEATURE_NAMES, coefs, strict=True)
            },
            "description": (
                "StandardScaler + L2 logistic regression (class_weight=balanced) on 22 "
                "star-level BLS, transit-shape and variability features; C tuned on "
                "validation ROC-AUC. Scaler fitted on training stars only."
            ),
        },
    )

    # ------------------------------------------------------------ 3. Window 1D CNN
    x_windows = processed.x
    y_windows = processed.y
    star_windows = processed.star_index
    cnn_result = train_cnn(
        x_windows[window_masks["train"]],
        y_windows[window_masks["train"]],
        star_windows[window_masks["train"]],
        x_windows[window_masks["validation"]],
        y_windows[window_masks["validation"]],
        star_windows[window_masks["validation"]],
        seed=config.seed,
    )
    history = pd.DataFrame(cnn_result.history)
    history.to_csv(reports_dir / "cnn_training_history.csv", index=False)
    cnn_model: TransitCNN = cnn_result.model
    torch.save(
        {
            "state_dict": cnn_model.state_dict(),
            "channels": (16, 32, 48, 48),
            "bins": int(metadata["bins"]),
            "best_epoch": int(cnn_result.best_epoch),
            "seed": int(config.seed),
            "aggregation": "unweighted mean of window probabilities per star",
            "version": "0.2.0",
        },
        models_dir / "transit_cnn.pt",
    )
    window_probs = predict_windows(cnn_model, x_windows)
    by_star = aggregate_windows(window_probs, star_windows)
    cnn_star_probs = np.array([by_star[i] for i in range(len(stars))], dtype=float)

    def window_level_metrics(mask: np.ndarray) -> dict:
        return binary_metrics(
            y_windows[mask], window_probs[mask], threshold=0.5, probabilities=True
        )

    add_model(
        "cnn_window",
        cnn_star_probs,
        probabilities=True,
        extra={
            "description": (
                "Four-block 1D CNN on single 512-bin standardised 8-day windows "
                "(16/32/48/48 channels, dropout 0.3, "
                f"{count_parameters(cnn_model):,} parameters); star probability "
                "is the unweighted mean of its window probabilities."
            ),
            "parameters": count_parameters(cnn_model),
            "best_epoch": int(cnn_result.best_epoch),
            "epochs_run": int(cnn_result.epochs_run),
            "early_stopping": (
                "maximise validation star ROC-AUC, tie-break lower validation star BCE, "
                f"patience 15, max 80 epochs, seed {config.seed}"
            ),
            "best_val_star_auc": float(cnn_result.best_val_star_auc),
            "window_level_secondary": {
                "note": (
                    "Windows inherit their star's catalog label, so many windows from a "
                    "host contain no transit. Window-level numbers are secondary and are "
                    "not used for model selection; threshold fixed at 0.5."
                ),
                "validation": window_level_metrics(window_masks["validation"]),
                "test": window_level_metrics(window_masks["test"]),
            },
        },
    )

    # ------------------------------------------------------------ 4. Constant chance
    add_model(
        "constant",
        np.full(len(stars), 0.5, dtype=float),
        probabilities=True,
        extra={"description": "Constant 0.5 score; chance-level reference."},
    )

    # ------------------------------------------------------------ Predictions table
    prediction_rows: list[dict] = []
    for position in range(len(stars)):
        row = {
            "target": str(star_targets[position]),
            "kepid": int(stars.loc[position, "kepid"]),
            "group": str(star_groups[position]),
            "label": int(star_labels[position]),
            "split": str(star_splits[position]),
            "bls_power": float(bls_scores[position]),
            "feature_logistic_prob": float(logistic_probs[position]),
            "cnn_prob": float(cnn_star_probs[position]),
            "feature_logistic_pred": int(
                logistic_probs[position] >= thresholds["feature_logistic"]
            ),
            "cnn_pred": int(cnn_star_probs[position] >= thresholds["cnn_window"]),
            "bls_pred": int(bls_scores[position] >= thresholds["bls_baseline"]),
        }
        prediction_rows.append(row)
    predictions = pd.DataFrame(prediction_rows)
    predictions.to_csv(reports_dir / "star_predictions.csv", index=False)

    window_predictions = pd.DataFrame(
        {
            "target": processed.target.astype(str),
            "group": processed.group.astype(str),
            "label": processed.y.astype(int),
            "split": processed.split.astype(str),
            "window_start": processed.window_start.astype(float),
            "window_end": processed.window_start.astype(float) + float(metadata["window_days"]),
            "cnn_prob": window_probs.astype(float),
        }
    )
    window_predictions.to_csv(reports_dir / "window_predictions.csv", index=False)

    metrics = {
        "schema_version": "0.2.0",
        "generated_utc": datetime.now(UTC).isoformat(),
        "seed": int(config.seed),
        "benchmark": "Confirmed Kepler planet host vs KOI false-positive / no-KOI quiet star",
        "task": (
            "Binary star-level vetting: label 1 for a star hosting at least one CONFIRMED "
            "KOI, label 0 for a KOI FALSE POSITIVE or a quiet star with no KOI in the "
            "NASA Exoplanet Archive cumulative table."
        ),
        "evaluation_unit": (
            "Star (primary, n=12 test stars: 6 hosts, 3 KOI false positives, 3 quiet). "
            "8-day window metrics for the CNN are secondary."
        ),
        "threshold_rule": (
            "Maximum balanced accuracy on the 12 validation stars; ties broken by F1, "
            "then the median of the winning threshold interval. One rule for every model."
        ),
        "dataset": {
            "targets": int(len(stars)),
            "hosts": int(metadata["host_target_count"]),
            "false_positives": int(metadata["false_positive_target_count"]),
            "quiet": int(metadata["quiet_target_count"]),
            "windows": int(len(x_windows)),
            "positive_windows": int(y_windows.sum()),
            "negative_windows": int(len(y_windows) - y_windows.sum()),
            "bins": int(metadata["bins"]),
            "window_days": float(metadata["window_days"]),
            "stride_days": float(metadata["stride_days"]),
            "windows_per_target_min": int(min(metadata["per_target_windows"].values())),
            "windows_per_target_max": int(max(metadata["per_target_windows"].values())),
            "data_source": (
                "NASA Exoplanet Archive TAP (cumulative, keplerstellar) + MAST/Kepler "
                "long-cadence light curves (one full quarter per star, preferred Q6)"
            ),
        },
        "split": metadata["split"],
        "splits": metadata["splits"],
        "class_balance": metadata["class_balance"],
        "split_rule": metadata["split_rule"],
        "split_integrity": metadata["split_integrity"],
        "feature_names": list(FEATURE_NAMES),
        "models": models_out,
        "test_predictions": prediction_rows,
        "runtime_seconds": float(time.time() - started),
    }
    write_json(reports_dir / "metrics.json", metrics)
    print(f"Wrote {reports_dir / 'metrics.json'} in {time.time() - started:.1f}s")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--reports-dir", type=Path, default=ROOT / "reports")
    parser.add_argument("--models-dir", type=Path, default=ROOT / "models")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    config = CONFIG if args.seed is None else Config(seed=args.seed)
    run(args.processed_dir, args.reports_dir, args.models_dir, config)


if __name__ == "__main__":
    main()
