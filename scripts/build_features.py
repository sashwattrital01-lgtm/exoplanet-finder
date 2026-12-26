"""Build star-level features, 8-day windows and split metadata from real light curves.

Inputs (produced by scripts/download_data.py):
    data/raw/catalog.csv            selected 48 targets with catalog labels
    data/raw/lc/kic_XXXXXXXXX.csv   cleaned, flattened Kepler long-cadence quarters
    data/raw/download_manifest.json

Outputs (committed, used by scripts/train_models.py and app.py):
    data/processed/catalog.csv      catalog + star-level split column
    data/processed/stars.csv        star features, BLS ephemerides and split
    data/processed/windows.npz      (n_windows, 512) standardised windows + labels
    data/processed/curves.npz       full-quarter time/flux arrays for the explorer
    data/processed/metadata.json    schema, split lists, settings and counts
"""

from __future__ import annotations

import argparse
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from exoplanet_finder.config import CONFIG, Config  # noqa: E402
from exoplanet_finder.data import (  # noqa: E402
    check_split_disjoint,
    lightcurve_path,
    load_catalog,
    load_lightcurve,
    make_splits,
    sha256,
    split_summary,
    write_json,
)
from exoplanet_finder.features import (  # noqa: E402
    FEATURE_DESCRIPTIONS,
    FEATURE_NAMES,
    bls_features,
    build_windows,
    star_feature_vector,
    variability_features,
)


def build(
    raw_dir: Path,
    processed_dir: Path,
    config: Config = CONFIG,
    seed: int = 42,
) -> dict:
    processed_dir.mkdir(parents=True, exist_ok=True)
    catalog = load_catalog(raw_dir / "catalog.csv")
    catalog = make_splits(catalog, seed=seed)
    overlaps = check_split_disjoint(catalog)

    star_rows: list[dict] = []
    window_rows: list[np.ndarray] = []
    target_rows: list[str] = []
    group_rows: list[str] = []
    split_rows: list[str] = []
    start_rows: list[float] = []
    index_rows: list[int] = []
    curve_time: list[np.ndarray] = []
    curve_flux: list[np.ndarray] = []
    curve_index: list[np.ndarray] = []
    per_target_windows: dict[str, int] = {}
    period_counts: dict[str, int] = {}

    total = len(catalog)
    for position, row in enumerate(catalog.itertuples(index=False)):
        kepid = int(row.kepid)
        target = str(row.target)
        time, flux = load_lightcurve(lightcurve_path(raw_dir, kepid))
        bls = bls_features(time, flux, config=config)
        period_counts[target] = bls.pop("n_periods")
        variability = variability_features(flux)
        features = {**bls, **variability}
        windows, starts = build_windows(time, flux, config=config)

        star_record = {
            "kepid": kepid,
            "target": target,
            "group": str(row.group),
            "label": int(row.label),
            "disposition": str(row.disposition),
            "split": str(row.split),
            "koi_name": "" if pd.isna(row.koi_name) else str(row.koi_name),
            "kepler_name": "" if pd.isna(row.kepler_name) else str(row.kepler_name),
            "period_days": float(row.period_days) if pd.notna(row.period_days) else np.nan,
            "depth_ppm": float(row.depth_ppm) if pd.notna(row.depth_ppm) else np.nan,
            "kepmag": float(row.kepmag),
            "cadences": int(len(time)),
            "time_start": float(time.min()),
            "time_end": float(time.max()),
            "window_count": int(len(windows)),
            **features,
        }
        star_record["feature_vector"] = [float(v) for v in star_feature_vector(features)]
        star_rows.append(star_record)
        per_target_windows[target] = int(len(windows))

        if len(windows):
            window_rows.append(windows)
            target_rows.extend([target] * len(windows))
            group_rows.extend([str(row.group)] * len(windows))
            split_rows.extend([str(row.split)] * len(windows))
            start_rows.extend([float(v) for v in starts])
            index_rows.extend([position] * len(windows))
        curve_time.append(time.astype(np.float32))
        curve_flux.append(flux.astype(np.float32))
        curve_index.append(np.full(len(time), position, dtype=np.int32))
        print(
            f"[{position + 1:02d}/{total}] {target:14s} {row.group:14s} {row.split:10s} "
            f"windows={len(windows):2d} bls_power={bls['bls_power']:8.2f} "
            f"depth={bls['bls_depth_ppm']:8.0f} ppm P={bls['bls_period']:.4f} d",
            flush=True,
        )

    stars = pd.DataFrame(star_rows)
    stars.to_csv(processed_dir / "stars.csv", index=False)
    catalog_out = catalog.copy()
    catalog_out.to_csv(processed_dir / "catalog.csv", index=False)

    x = np.concatenate(window_rows, axis=0).astype(np.float32)
    y = np.asarray([1 if group == "host" else 0 for group in group_rows], dtype=np.int64)
    np.savez_compressed(
        processed_dir / "windows.npz",
        x=x,
        y=y,
        target=np.asarray(target_rows),
        group=np.asarray(group_rows),
        split=np.asarray(split_rows),
        window_start=np.asarray(start_rows, dtype=np.float32),
        star_index=np.asarray(index_rows, dtype=np.int64),
    )
    np.savez_compressed(
        processed_dir / "curves.npz",
        time=np.concatenate(curve_time),
        flux=np.concatenate(curve_flux),
        star_index=np.concatenate(curve_index),
        targets=catalog["target"].to_numpy().astype(str),
    )

    splits = split_summary(catalog)
    raw_manifest_path = raw_dir / "download_manifest.json"
    metadata = {
        "schema_version": "0.3.0",
        "created_utc": datetime.now(UTC).isoformat(),
        "seed": int(seed),
        "bins": int(config.bins),
        "window_days": float(config.window_days),
        "stride_days": float(config.stride_days),
        "target_count": int(len(stars)),
        "host_target_count": int((stars["group"] == "host").sum()),
        "false_positive_target_count": int((stars["group"] == "false_positive").sum()),
        "quiet_target_count": int((stars["group"] == "quiet").sum()),
        "window_count": int(len(y)),
        "positive_windows": int(y.sum()),
        "negative_windows": int(len(y) - y.sum()),
        "splits": splits,
        "class_balance": {
            "train_positive": splits["train"]["positive"],
            "train_negative": splits["train"]["negative"],
            "validation_positive": splits["validation"]["positive"],
            "validation_negative": splits["validation"]["negative"],
            "test_positive": splits["test"]["positive"],
            "test_negative": splits["test"]["negative"],
        },
        "split": {
            name: sorted(catalog.loc[catalog["split"] == name, "target"].astype(str).tolist())
            for name in ("train", "validation", "test")
        },
        "split_rule": "star-level holdout stratified by group (50/25/25 per group, seed 42)",
        "split_integrity": overlaps,
        "per_target_windows": per_target_windows,
        "feature_names": list(FEATURE_NAMES),
        "feature_descriptions": FEATURE_DESCRIPTIONS,
        "bls": {
            "objective": "snr",
            "uses_catalog_period": False,
            "min_period_days": config.bls_min_period,
            "max_period_days": config.bls_max_period,
            "frequency_factor": config.bls_frequency_factor,
            "durations_days": list(config.bls_durations),
            "dy": "constant point-to-point scatter std(diff(flux))/sqrt(2)",
            "n_periods_by_target": period_counts,
        },
        "window_cleaning": (
            "Each 8-day window is binned to 512 uniform bins (mean per bin, empty bins "
            "linearly interpolated), then standardised with its own median and MAD "
            "(1.4826 * MAD). No cross-star statistics are used."
        ),
        "label_definition": {
            "host": "KOI with cumulative disposition CONFIRMED (label 1)",
            "false_positive": "KOI with cumulative disposition FALSE POSITIVE (label 0)",
            "quiet": "Kepler DR25 stellar star with no KOI in the cumulative table (label 0)",
        },
        "input_sha256": {
            "raw_catalog": sha256(raw_dir / "catalog.csv"),
            "raw_manifest": sha256(raw_manifest_path) if raw_manifest_path.exists() else None,
        },
    }
    write_json(processed_dir / "metadata.json", metadata)
    print(
        f"Wrote {len(stars)} stars, {len(y)} windows ({int(y.sum())} positive) to {processed_dir}",
        flush=True,
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--processed-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--seed", type=int, default=CONFIG.seed)
    args = parser.parse_args()
    build(args.raw_dir, args.processed_dir, CONFIG, args.seed)


if __name__ == "__main__":
    main()
