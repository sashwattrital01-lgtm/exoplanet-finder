from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.timeseries import BoxLeastSquares

HOSTS = {
    "Kepler-10",
    "Kepler-22",
    "Kepler-1649",
}


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def target_name(path: Path) -> str:
    stem = path.stem
    if stem.startswith("Kepler"):
        return stem.replace("_", "-")
    return "KIC " + stem.replace("KIC_", "")


def make_windows(time: np.ndarray, flux: np.ndarray, bins: int, segment_days: float) -> np.ndarray:
    duration = time[-1] - time[0]
    if duration < segment_days:
        return np.empty((0, bins))
    starts = np.linspace(time[0], time[-1] - segment_days, num=min(12, max(2, int(duration / 20))))
    windows = []
    for start in starts:
        mask = (time >= start) & (time < start + segment_days)
        if mask.sum() < bins // 4:
            continue
        grid = np.linspace(start, start + segment_days, bins)
        values = np.interp(grid, time[mask], flux[mask])
        values = np.nan_to_num(values, nan=1.0)
        values = (values - np.median(values)) / (np.std(values) + 1e-6)
        windows.append(values)
    return np.asarray(windows)


def bls_score(time: np.ndarray, flux: np.ndarray) -> float:
    if len(time) < 100:
        return 0.0
    try:
        periods = np.linspace(max(0.5, np.ptp(time) / 100), min(20.0, np.ptp(time) / 3), 500)
        durations = np.linspace(0.05, 0.35, 8)
        bls = BoxLeastSquares(time, flux)
        power = bls.power(periods, durations).power
        return float(np.nanmax(power))
    except Exception:
        return 0.0


def engineer_features(windows: np.ndarray) -> np.ndarray:
    if len(windows) == 0:
        return np.empty((0, 10))
    return np.column_stack(
        [
            windows.mean(axis=1),
            windows.std(axis=1),
            np.min(windows, axis=1),
            np.max(windows, axis=1),
            np.quantile(windows, 0.05, axis=1),
            np.quantile(windows, 0.25, axis=1),
            np.quantile(windows, 0.75, axis=1),
            np.quantile(windows, 0.95, axis=1),
            np.mean(np.abs(np.diff(windows, axis=1)), axis=1),
            np.std(np.diff(windows, axis=1), axis=1),
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--bins", type=int, default=512)
    args = parser.parse_args()
    args.processed_dir.mkdir(parents=True, exist_ok=True)
    all_windows, all_labels, all_targets = [], [], []
    target_scores = {}

    for csv_path in sorted(args.raw_dir.glob("*_*.csv")):
        name = target_name(csv_path)
        try:
            frame = pd.read_csv(csv_path)
            time = frame.iloc[:, 0].to_numpy(dtype=float)
            flux = frame.iloc[:, 1].to_numpy(dtype=float)
        except Exception:
            continue
        windows = make_windows(time, flux, args.bins, segment_days=8.0)
        if len(windows) == 0:
            continue
        all_windows.append(windows)
        all_labels.append(np.full(len(windows), int(name in HOSTS), dtype=np.int64))
        all_targets.extend([name] * len(windows))
        target_scores[name] = bls_score(time, flux)

    if not all_windows:
        raise RuntimeError("No light curves were available to process")
    x = np.vstack(all_windows).astype(np.float32)
    y = np.concatenate(all_labels).astype(np.int64)
    targets = np.asarray(all_targets)
    np.savez_compressed(args.processed_dir / "windows.npz", x=x, y=y, target=targets)

    features = []
    for name in sorted(set(target_scores)):
        matched = [i for i, target in enumerate(targets) if target == name]
        if not matched:
            continue
        first = engineer_features(x[matched[:10]])
        row = np.concatenate([np.mean(first, axis=0), [target_scores[name]]])
        features.append({"target": name, "label": int(name in HOSTS), "features": row.tolist()})

    metadata = {
        "window_count": int(len(y)),
        "target_count": len(set(target_scores)),
        "host_target_count": len([name for name in target_scores if name in HOSTS]),
        "control_target_count": len([name for name in target_scores if name not in HOSTS]),
        "positive_windows": int(y.sum()),
        "negative_windows": int((1 - y).sum()),
        "bins": args.bins,
        "segment_days": 8.0,
        "target_scores": target_scores,
        "target_features": features,
        "data_license": "Public-domain US government NASA/MAST data",
    }
    (args.processed_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2)[:4000])


if __name__ == "__main__":
    main()
