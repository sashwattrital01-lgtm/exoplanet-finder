"""Data loading, target splitting and processed-artifact helpers."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_CATALOG_COLUMNS = (
    "kepid",
    "target",
    "group",
    "label",
    "disposition",
    "kepmag",
)


def sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file."""

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def load_catalog(path: Path) -> pd.DataFrame:
    """Load the selected 48-target catalog and validate its core columns."""

    frame = pd.read_csv(path)
    missing = [column for column in REQUIRED_CATALOG_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Catalog {path} is missing columns: {missing}")
    if frame["kepid"].duplicated().any():
        raise ValueError("Catalog contains duplicate kepid values")
    if set(frame["group"].unique()) - {"host", "false_positive", "quiet"}:
        raise ValueError("Unexpected group value in catalog")
    expected_labels = {"host": 1, "false_positive": 0, "quiet": 0}
    for group, label in expected_labels.items():
        subset = frame.loc[frame["group"] == group, "label"]
        if len(subset) and not (subset == label).all():
            raise ValueError(f"Group {group} must carry label {label}")
    return frame


def load_lightcurve(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read a cleaned two-column light curve (time, flux), sorted and finite."""

    frame = pd.read_csv(path, usecols=["time", "flux"])
    time = frame["time"].to_numpy(dtype=float)
    flux = frame["flux"].to_numpy(dtype=float)
    valid = np.isfinite(time) & np.isfinite(flux)
    time, flux = time[valid], flux[valid]
    order = np.argsort(time, kind="mergesort")
    return time[order], flux[order]


def make_splits(catalog: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Assign star-level train/validation/test splits stratified by group.

    Each group is shuffled with a seeded RNG and split 50% train / 25% validation
    / 25% test (rounded to at least one star).  For the selected 48 stars this
    yields 24/12/12 stars overall and 12/6/6 hosts, 6/3/3 false positives and
    6/3/3 quiet stars.  Because the unit of assignment is the star, no star can
    appear in more than one split.
    """

    frame = catalog.copy().reset_index(drop=True)
    rng = np.random.default_rng(seed)
    split = np.full(len(frame), "train", dtype=object)
    for group, positions in frame.groupby("group").groups.items():
        idx = np.array(list(positions))
        # Sort by kepid first so the assignment does not depend on catalog row order.
        idx = idx[np.argsort(frame.loc[idx, "kepid"].to_numpy())]
        shuffled = idx[rng.permutation(len(idx))]
        n_total = len(shuffled)
        n_test = max(1, int(round(0.25 * n_total)))
        n_val = max(1, int(round(0.25 * n_total)))
        if n_test + n_val >= n_total:
            n_val = max(1, n_total - n_test - 1)
        split[shuffled[:n_test]] = "test"
        split[shuffled[n_test : n_test + n_val]] = "validation"
        split[shuffled[n_test + n_val :]] = "train"
        del group
    frame["split"] = split
    return frame


def split_summary(catalog: pd.DataFrame) -> dict:
    """Return nested star and label counts for the three splits."""

    summary: dict = {}
    for name in ("train", "validation", "test"):
        part = catalog[catalog["split"] == name]
        summary[name] = {
            "stars": int(len(part)),
            "positive": int(part["label"].sum()),
            "negative": int(len(part) - part["label"].sum()),
            "hosts": int((part["group"] == "host").sum()),
            "false_positives": int((part["group"] == "false_positive").sum()),
            "quiet": int((part["group"] == "quiet").sum()),
        }
    return summary


def check_split_disjoint(catalog: pd.DataFrame) -> dict:
    """Verify that no star appears in more than one split and report overlaps."""

    sets = {
        name: set(catalog.loc[catalog["split"] == name, "kepid"].astype(int))
        for name in ("train", "validation", "test")
    }
    overlaps = {
        "train_validation": len(sets["train"] & sets["validation"]),
        "train_test": len(sets["train"] & sets["test"]),
        "validation_test": len(sets["validation"] & sets["test"]),
    }
    if any(overlaps.values()) or sum(len(value) for value in sets.values()) != len(catalog):
        raise ValueError(f"Split leakage detected: {overlaps}")
    return overlaps


@dataclass
class ProcessedData:
    """Processed star-level and window-level benchmark arrays."""

    x: np.ndarray
    y: np.ndarray
    target: np.ndarray
    group: np.ndarray
    split: np.ndarray
    window_start: np.ndarray
    star_index: np.ndarray
    metadata: dict


def load_processed(processed_dir: Path) -> ProcessedData:
    """Load windows + metadata written by scripts/build_features.py."""

    archive = processed_dir / "windows.npz"
    meta_path = processed_dir / "metadata.json"
    if not archive.exists() or not meta_path.exists():
        raise FileNotFoundError(
            f"Missing processed artifacts in {processed_dir}. Run scripts/build_features.py first."
        )
    with np.load(archive, allow_pickle=True) as data:
        x = np.asarray(data["x"], dtype=np.float32)
        y = np.asarray(data["y"], dtype=np.int64)
        target = np.asarray(data["target"]).astype(str)
        group = np.asarray(data["group"]).astype(str)
        split = np.asarray(data["split"]).astype(str)
        window_start = np.asarray(data["window_start"], dtype=np.float32)
        star_index = np.asarray(data["star_index"], dtype=np.int64)
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    if not (len(x) == len(y) == len(target) == len(group) == len(split) == len(window_start)):
        raise ValueError("Processed arrays have inconsistent lengths")
    return ProcessedData(x, y, target, group, split, window_start, star_index, metadata)


def load_curves(processed_dir: Path) -> dict:
    """Load the concatenated cleaned quarter light curves for the explorer."""

    archive = processed_dir / "curves.npz"
    if not archive.exists():
        raise FileNotFoundError(f"Missing curve archive: {archive}")
    with np.load(archive, allow_pickle=True) as data:
        return {
            "time": np.asarray(data["time"], dtype=np.float32),
            "flux": np.asarray(data["flux"], dtype=np.float32),
            "star_index": np.asarray(data["star_index"], dtype=np.int32),
            "targets": np.asarray(data["targets"]).astype(str),
        }


def load_stars(processed_dir: Path) -> pd.DataFrame:
    """Load star-level features, splits and BLS ephemerides."""

    path = processed_dir / "stars.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing star feature table: {path}")
    return pd.read_csv(path)


def lightcurve_path(raw_dir: Path, kepid: int) -> Path:
    return raw_dir / "lc" / f"kic_{int(kepid):09d}.csv"
