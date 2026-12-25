from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from exoplanet_finder.data import load_processed

TRAIN = (
    "Kepler-10",
    "KIC 757450",
)
VAL = ("Kepler-22", "KIC 6032981")
TEST = ("Kepler-1649", "KIC 10264660")


class TransitCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=15, padding=7),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(4),
            nn.Conv1d(16, 32, kernel_size=9, padding=4),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(16, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(1)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def split(mask_targets: np.ndarray, targets: tuple[str, ...]) -> np.ndarray:
    return np.isin(mask_targets, targets)


def engineered(x: np.ndarray) -> np.ndarray:
    return np.column_stack(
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


def threshold_fpr(y: np.ndarray, score: np.ndarray, target_fpr: float = 0.05) -> float:
    fpr, _, thresholds = roc_curve(y, score)
    candidates = np.flatnonzero(fpr <= target_fpr)
    if len(candidates) == 0:
        return float(thresholds[-1])
    index = candidates[np.argmax(fpr[candidates])]
    threshold = float(thresholds[index])
    return threshold if np.isfinite(threshold) else 1.0


def metrics(y: np.ndarray, score: np.ndarray, threshold: float) -> dict:
    pred = (score >= threshold).astype(int)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    ece = 0.0
    bins = np.linspace(0.0, 1.0, 11)
    probs = 1.0 / (1.0 + np.exp(-np.clip(score, -20, 20)))
    for low, high in zip(bins[:-1], bins[1:], strict=True):
        mask = (probs >= low) & (probs < high)
        if mask.any():
            ece += mask.mean() * abs(probs[mask].mean() - y[mask].mean())
    result = {
        "roc_auc": float(roc_auc_score(y, score)),
        "pr_auc": float(average_precision_score(y, score)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "brier": float(brier_score_loss(y, probs)),
        "ece": float(ece),
        "threshold": float(threshold),
        "confusion_matrix": cm.tolist(),
        "positive_count": int(y.sum()),
        "negative_count": int((1 - y).sum()),
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()
    args.models_dir.mkdir(parents=True, exist_ok=True)
    args.reports_dir.mkdir(parents=True, exist_ok=True)
    set_seed(42)

    x, y, targets, metadata = load_processed(args.processed_dir)
    train = split(targets, TRAIN)
    val = split(targets, VAL)
    test = split(targets, TEST)

    overlap = sorted(set(TRAIN) & set(VAL) | set(TRAIN) & set(TEST) | set(VAL) & set(TEST))
    if overlap:
        raise RuntimeError(f"Target leakage across splits: {overlap}")
    for split_name, mask in (("train", train), ("val", val), ("test", test)):
        if not mask.any():
            raise RuntimeError(f"{split_name} split is empty")

    xf = engineered(x)
    scaler = StandardScaler()
    xf_train = scaler.fit_transform(xf[train])
    xf_val = scaler.transform(xf[val])
    xf_test = scaler.transform(xf[test])

    feature_model = LogisticRegression(class_weight="balanced", max_iter=500, random_state=42)
    feature_model.fit(xf_train, y[train])
    feature_val = feature_model.predict_proba(xf_val)[:, 1]
    feature_test = feature_model.predict_proba(xf_test)[:, 1]
    feature_threshold = threshold_fpr(y[val], feature_val)

    model = TransitCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([(y[train] == 0).sum() / max((y[train] == 1).sum(), 1)])
    )
    loader = DataLoader(
        TensorDataset(
            torch.tensor(x[train][:, None, :], dtype=torch.float32),
            torch.tensor(y[train], dtype=torch.float32),
        ),
        batch_size=32,
        shuffle=True,
        generator=torch.Generator().manual_seed(42),
    )
    model.train()
    for _ in range(12):
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            loss = criterion(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        cnn_val = torch.sigmoid(
            model(torch.tensor(x[val][:, None, :], dtype=torch.float32))
        ).numpy()
        cnn_test = torch.sigmoid(
            model(torch.tensor(x[test][:, None, :], dtype=torch.float32))
        ).numpy()
    cnn_threshold = threshold_fpr(y[val], cnn_val)

    target_scores = metadata["target_scores"]
    bls_val = np.asarray([target_scores.get(name, 0.0) for name in targets[val]])
    bls_test = np.asarray([target_scores.get(name, 0.0) for name in targets[test]])
    bls_val = (bls_val - bls_val.min()) / (bls_val.max() - bls_val.min() + 1e-12)
    bls_test = (bls_test - bls_test.min()) / (bls_test.max() - bls_test.min() + 1e-12)
    bls_threshold = threshold_fpr(y[val], bls_val)

    output = {
        "seed": 42,
        "split": {"train": list(TRAIN), "validation": list(VAL), "test": list(TEST)},
        "threshold_rule": "Validation threshold at 5% false-positive rate",
        "class_balance": {
            "train_positive": int(y[train].sum()),
            "train_negative": int((1 - y[train]).sum()),
            "validation_positive": int(y[val].sum()),
            "validation_negative": int((1 - y[val]).sum()),
            "test_positive": int(y[test].sum()),
            "test_negative": int((1 - y[test]).sum()),
        },
        "window_count": len(y),
        "BLS": metrics(y[test], bls_test, bls_threshold),
        "feature_logistic": metrics(y[test], feature_test, feature_threshold),
        "cnn": metrics(y[test], cnn_test, cnn_threshold),
        "test_targets": sorted(set(targets[test].tolist())),
    }
    (args.reports_dir / "metrics.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    torch.save(model.state_dict(), args.models_dir / "transit_cnn.pt")
    import joblib

    joblib.dump(
        {"model": feature_model, "scaler": scaler},
        args.models_dir / "feature_logistic.joblib",
    )
    np.savez(
        args.models_dir / "test_predictions.npz",
        y=y[test],
        target=targets[test],
        bls=bls_test,
        feature=feature_test,
        cnn=cnn_test,
    )
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
