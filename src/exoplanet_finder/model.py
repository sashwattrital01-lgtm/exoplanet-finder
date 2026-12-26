"""Compact 1D CNN for 8-day Kepler light-curve windows."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn


class TransitCNN(nn.Module):
    """Small 1D convolutional classifier over one standardised 512-bin window.

    The network has four convolutional blocks with batch normalisation, pooling
    and global average pooling, followed by dropout and a single logit.  It is
    deliberately small (roughly 24.5k parameters) because the training split has
    only 24 stars and roughly 500 windows.
    """

    def __init__(self, channels: tuple[int, ...] = (16, 32, 48, 48)) -> None:
        super().__init__()
        c1, c2, c3, c4 = channels
        self.features = nn.Sequential(
            nn.Conv1d(1, c1, kernel_size=15, padding=7),
            nn.BatchNorm1d(c1),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(c1, c2, kernel_size=9, padding=4),
            nn.BatchNorm1d(c2),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(c2, c3, kernel_size=5, padding=2),
            nn.BatchNorm1d(c3),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(c3, c4, kernel_size=5, padding=2),
            nn.BatchNorm1d(c4),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.3),
            nn.Linear(c4, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return one logit per window; ``x`` has shape (batch, 1, bins)."""

        return self.head(self.features(x)).squeeze(-1)


def count_parameters(model: nn.Module) -> int:
    return int(
        sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    )


@dataclass
class CNNTrainResult:
    model: TransitCNN
    best_epoch: int
    epochs_run: int
    history: list[dict]
    best_val_star_auc: float


def evaluate_star_level(
    model: nn.Module,
    x: np.ndarray,
    y: np.ndarray,
    stars: np.ndarray,
    *,
    batch_size: int = 128,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return per-star ids, labels and mean window probabilities for a split."""

    model.eval()
    probabilities = np.empty(len(x), dtype=float)
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            batch = torch.from_numpy(x[start : start + batch_size]).unsqueeze(1)
            logits = model(batch)
            probabilities[start : start + batch_size] = torch.sigmoid(logits).numpy()
    unique = np.unique(stars)
    star_scores = np.array([probabilities[stars == star].mean() for star in unique], dtype=float)
    star_labels = np.array([int(y[stars == star][0]) for star in unique], dtype=int)
    return unique, star_labels, star_scores


def train_cnn(
    x_train: np.ndarray,
    y_train: np.ndarray,
    star_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    star_val: np.ndarray,
    *,
    seed: int = 42,
    epochs: int = 80,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-3,
    patience: int = 15,
) -> CNNTrainResult:
    """Train the window CNN with early stopping on validation star ROC-AUC.

    The validation split is used for model selection only (epoch choice); the
    test stars are not touched here.  Star scores are the unweighted mean of
    window probabilities for that star.
    """

    torch.manual_seed(seed)
    np.random.seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = TransitCNN()
    optimiser = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()

    x_train_t = torch.from_numpy(x_train.astype(np.float32)).unsqueeze(1)
    y_train_t = torch.from_numpy(y_train.astype(np.float32))
    x_val_t = torch.from_numpy(x_val.astype(np.float32))
    y_val_f = y_val.astype(np.float32)

    best_state: dict | None = None
    best_key: tuple[float, float] | None = None
    best_epoch = 0
    best_val_auc = 0.0
    epochs_without_improvement = 0
    history: list[dict] = []

    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(x_train_t), generator=generator).numpy()
        total_loss = 0.0
        for start in range(0, len(order), batch_size):
            batch_idx = order[start : start + batch_size]
            if len(batch_idx) < 2:  # BatchNorm needs at least two samples
                continue
            optimiser.zero_grad()
            logits = model(x_train_t[batch_idx])
            loss = loss_fn(logits, y_train_t[batch_idx])
            loss.backward()
            optimiser.step()
            total_loss += float(loss.item()) * len(batch_idx)

        model.eval()
        with torch.no_grad():
            val_logits = model(x_val_t.unsqueeze(1))
            val_prob = torch.sigmoid(val_logits).numpy()
            train_logits = model(x_train_t)
            train_prob = torch.sigmoid(train_logits).numpy()
        val_star_ids, val_star_labels, val_star_prob = evaluate_star_level(
            model, x_val, y_val, star_val
        )
        val_auc = float(roc_auc_score(val_star_labels, val_star_prob))
        val_bce = float(
            -np.mean(
                y_val_f * np.log(np.clip(val_prob, 1e-6, 1))
                + (1 - y_val_f) * np.log(np.clip(1 - val_prob, 1e-6, 1))
            )
        )
        val_star_bce = float(
            -np.mean(
                val_star_labels * np.log(np.clip(val_star_prob, 1e-6, 1))
                + (1 - val_star_labels) * np.log(np.clip(1 - val_star_prob, 1e-6, 1))
            )
        )
        train_star_ids, train_star_labels, train_star_prob = evaluate_star_level(
            model, x_train, y_train, star_train
        )
        train_star_auc = float(roc_auc_score(train_star_labels, train_star_prob))
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(total_loss / max(len(order), 1)),
                "window_train_bce": float(
                    -np.mean(
                        y_train.astype(float) * np.log(np.clip(train_prob, 1e-6, 1))
                        + (1 - y_train.astype(float)) * np.log(np.clip(1 - train_prob, 1e-6, 1))
                    )
                ),
                "train_star_auc": train_star_auc,
                "val_window_bce": val_bce,
                "val_star_bce": val_star_bce,
                "val_star_auc": val_auc,
            }
        )
        # Select on validation star ROC-AUC, tie-break on lower validation star BCE.
        key = (round(val_auc, 6), -round(val_star_bce, 6))
        if best_key is None or key > best_key:
            best_key = key
            best_epoch = epoch
            best_val_auc = val_auc
            best_state = {
                name: tensor.detach().clone() for name, tensor in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        del train_star_ids, val_star_ids
        if epochs_without_improvement >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return CNNTrainResult(
        model=model,
        best_epoch=best_epoch,
        epochs_run=len(history),
        history=history,
        best_val_star_auc=best_val_auc,
    )


def predict_windows(model: nn.Module, x: np.ndarray, batch_size: int = 128) -> np.ndarray:
    """Return window-level probabilities for a (n, bins) array."""

    model.eval()
    output = np.empty(len(x), dtype=float)
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            batch = torch.from_numpy(np.asarray(x[start : start + batch_size], dtype=np.float32))
            output[start : start + batch_size] = torch.sigmoid(model(batch.unsqueeze(1))).numpy()
    return output
