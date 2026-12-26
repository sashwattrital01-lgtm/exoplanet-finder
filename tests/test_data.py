from __future__ import annotations

from pathlib import Path

import numpy as np

from exoplanet_finder.data import (
    check_split_disjoint,
    load_catalog,
    load_curves,
    load_processed,
    load_stars,
    make_splits,
    split_summary,
)
from exoplanet_finder.features import FEATURE_NAMES

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"


def test_catalog_selection_and_labels() -> None:
    catalog = load_catalog(PROCESSED / "catalog.csv")
    assert len(catalog) == 48
    counts = catalog["group"].value_counts().to_dict()
    assert counts == {"host": 24, "false_positive": 12, "quiet": 12}
    assert (catalog.loc[catalog["group"] == "host", "label"] == 1).all()
    assert (catalog.loc[catalog["group"] != "host", "label"] == 0).all()
    assert catalog["kepid"].is_unique
    assert catalog["target"].nunique() == 48


def test_split_is_star_level_and_stratified() -> None:
    catalog = load_catalog(PROCESSED / "catalog.csv")
    summary = split_summary(catalog)
    assert summary["train"]["stars"] == 24
    assert summary["validation"]["stars"] == 12
    assert summary["test"]["stars"] == 12
    for name, expected in (
        ("train", (12, 6, 6)),
        ("validation", (6, 3, 3)),
        ("test", (6, 3, 3)),
    ):
        row = summary[name]
        assert (row["hosts"], row["false_positives"], row["quiet"]) == expected
        assert row["positive"] == row["hosts"]
        assert row["negative"] == row["false_positives"] + row["quiet"]
    assert check_split_disjoint(catalog) == {
        "train_validation": 0,
        "train_test": 0,
        "validation_test": 0,
    }


def test_make_splits_is_deterministic_and_matches_committed_snapshot() -> None:
    catalog = load_catalog(PROCESSED / "catalog.csv")
    recomputed = make_splits(catalog.drop(columns=["split"]), seed=42)
    assert recomputed["split"].tolist() == catalog["split"].tolist()
    other = make_splits(catalog.drop(columns=["split"]), seed=7)
    assert other["split"].tolist() != catalog["split"].tolist()
    assert split_summary(other) == split_summary(catalog)


def test_processed_windows_shape_and_labels() -> None:
    data = load_processed(PROCESSED)
    assert data.x.shape == (1014, 512)
    assert data.x.dtype == np.float32
    assert len(data.y) == len(data.target) == len(data.group) == len(data.split) == 1014
    assert set(np.unique(data.y).tolist()) == {0, 1}
    assert int(data.y.sum()) == 506
    assert data.metadata["window_count"] == 1014
    assert data.metadata["host_target_count"] == 24
    assert data.metadata["false_positive_target_count"] == 12
    assert data.metadata["quiet_target_count"] == 12


def test_windows_are_finite_and_self_standardised() -> None:
    data = load_processed(PROCESSED)
    assert np.isfinite(data.x).all()
    # Every 512-bin window is standardised by its own median and MAD.
    assert float(np.abs(np.median(data.x, axis=1)).max()) < 1e-6
    assert float(np.abs(data.x.mean(axis=1)).mean()) < 2.0
    # Labels and groups agree with the window table.
    assert set(data.split.tolist()) == {"train", "validation", "test"}
    assert int((data.split == "train").sum()) == 508
    assert int((data.split == "validation").sum()) == 253
    assert int((data.split == "test").sum()) == 253
    assert data.metadata["positive_windows"] == 506
    assert data.metadata["negative_windows"] == 508


def test_stars_have_all_twenty_two_finite_features() -> None:
    stars = load_stars(PROCESSED)
    assert len(stars) == 48
    assert stars["kepid"].is_unique
    assert set(FEATURE_NAMES) == set(stars.columns) & set(FEATURE_NAMES)
    assert len(FEATURE_NAMES) == 22
    assert np.isfinite(stars[list(FEATURE_NAMES)].to_numpy(dtype=float)).all()
    assert stars["frac_transits_positive"].between(0.0, 1.0).all()
    assert stars["v_shape"].between(0.0, 4.0).all()
    assert stars["bls_power"].gt(0).all()
    assert (stars["bls_period"] >= 0.8).all() and (stars["bls_period"] <= 10.0).all()


def test_window_table_matches_stars_and_curves() -> None:
    data = load_processed(PROCESSED)
    stars = load_stars(PROCESSED)
    assert len(data.window_start) == len(data.x)
    for index in np.unique(data.star_index):
        mask = data.star_index == index
        row = stars.iloc[int(index)]
        assert (data.target[mask] == row["target"]).all()
        assert (data.group[mask] == row["group"]).all()
        assert (data.y[mask] == int(row["label"])).all()
        assert int(mask.sum()) == int(row["window_count"])
    assert int(data.window_start.min()) > 0
    assert np.all(np.diff(data.window_start[data.star_index == 0]) > 0)

    curves = load_curves(PROCESSED)
    assert len(curves["targets"]) == 48
    assert set(np.unique(curves["star_index"]).tolist()) == set(range(48))
    assert len(curves["time"]) == len(curves["flux"]) == len(curves["star_index"])
    assert np.isfinite(curves["time"]).all() and np.isfinite(curves["flux"]).all()
    assert curves["time"].min() > 300 and curves["time"].max() < 900
    for index, row in stars.iterrows():
        mask = curves["star_index"] == index
        baseline = float(curves["time"][mask].max() - curves["time"][mask].min())
        assert 75.0 <= baseline <= 105.0
        assert int(mask.sum()) == int(row["cadences"]) >= 4100


def test_star_table_and_catalog_splits_agree() -> None:
    catalog = load_catalog(PROCESSED / "catalog.csv")
    stars = load_stars(PROCESSED)
    merged = catalog[["target", "split", "group", "label"]].merge(
        stars[["target", "split", "group", "label"]], on="target", suffixes=("_catalog", "_stars")
    )
    assert len(merged) == 48
    for column in ("split", "group", "label"):
        assert (merged[f"{column}_catalog"] == merged[f"{column}_stars"]).all()
