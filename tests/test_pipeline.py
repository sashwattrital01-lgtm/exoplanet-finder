from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from exoplanet_finder.config import Config
from exoplanet_finder.features import (
    FEATURE_NAMES,
    bls_features,
    build_windows,
    phase_profile_features,
    resample_window,
    robust_sigma,
    star_feature_vector,
    variability_features,
)
from exoplanet_finder.model import (
    TransitCNN,
    count_parameters,
    evaluate_star_level,
    predict_windows,
    train_cnn,
)

ROOT = Path(__file__).resolve().parents[1]


def test_robust_sigma_is_mad_based_and_safe() -> None:
    rng = np.random.default_rng(0)
    values = rng.normal(0.0, 2.0, size=50_000)
    assert robust_sigma(values) == pytest.approx(2.0, rel=0.05)
    assert robust_sigma(np.zeros(10)) == 1.0
    assert robust_sigma(np.array([1.0, 1.0, 1.0, 5.0])) > 0.0


def test_phase_profile_recovers_box_shape() -> None:
    time = np.arange(0.0, 20.0, 0.02)
    period, t0, duration = 2.0, 0.5, 0.2
    in_transit = ((time - t0) % period) < duration
    flux = -0.01 * in_transit.astype(float)
    shape = phase_profile_features(time, flux, period, duration, t0)
    assert shape["v_shape"] == pytest.approx(0.94, abs=0.25)
    assert shape["flat_ratio"] == pytest.approx(1.0, abs=0.1)
    assert shape["profile_secondary_rel"] < 0.1


def test_resample_window_standardises_and_skips_sparse_windows() -> None:
    time = np.arange(500.0, 530.0, 0.01)  # 30 days of synthetic cadence
    flux = 1.0 + 0.001 * np.sin(np.arange(len(time)) / 20.0)
    window = resample_window(time, flux, 505.0)
    assert window is not None
    assert window.shape == (512,)
    assert window.dtype == np.float32
    assert np.isfinite(window).all()
    assert abs(float(np.median(window))) < 1e-3
    sparse = resample_window(time[:100], flux[:100], 490.0)
    assert sparse is None


def test_build_windows_uses_four_day_stride() -> None:
    time = np.arange(500.0, 530.0, 0.005)
    flux = np.ones_like(time)
    windows, starts = build_windows(time, flux)
    assert windows.shape == (len(starts), 512)
    assert np.allclose(np.diff(starts), 4.0)
    assert starts[0] == pytest.approx(500.0)
    assert starts[-1] <= time.max() - 8.0 + 1e-6
    assert 5 <= len(starts) <= 6
    assert np.isfinite(windows).all()


def test_bls_features_finds_injected_transit_and_is_blind() -> None:
    rng = np.random.default_rng(3)
    time = np.arange(0.0, 20.0, 0.02)
    period, t0, duration, depth = 2.0, 0.5, 0.15, 0.01
    phase = ((time - t0 + 0.5 * period) % period) - 0.5 * period
    flux = 1.0 - depth * (np.abs(phase) < duration / 2).astype(float)
    flux = flux + rng.normal(0.0, 0.0005, size=len(time))
    config = Config(
        bls_min_period=1.5,
        bls_max_period=2.5,
        bls_frequency_factor=2.0,
        bls_durations=(0.1, 0.2),
    )
    features = bls_features(time, flux, config)
    assert "catalog_period" not in features
    assert abs(features["bls_period"] - period) < 0.02
    assert features["bls_power"] > 20.0
    assert features["bls_depth_ppm"] == pytest.approx(depth * 1e6, rel=0.15)
    assert 0.5 < features["flat_ratio"] <= 1.2
    assert 0.0 <= features["frac_transits_positive"] <= 1.0
    combined = {**features, **variability_features(flux)}
    vector = star_feature_vector(combined)
    assert vector.shape == (len(FEATURE_NAMES),)
    assert np.isfinite(vector).all()


def test_cnn_architecture_and_parameter_count() -> None:
    model = TransitCNN()
    assert count_parameters(model) == 24_529
    logits = model(torch.randn(4, 1, 512))
    assert logits.shape == (4,)
    probabilities = predict_windows(model, np.random.default_rng(0).normal(size=(6, 512)))
    assert probabilities.shape == (6,)
    assert np.all((probabilities > 0.0) & (probabilities < 1.0))


def test_evaluate_star_level_averages_window_probabilities() -> None:
    torch.manual_seed(0)
    model = TransitCNN()
    x = np.random.default_rng(1).normal(size=(6, 512)).astype(np.float32)
    y = np.array([1, 1, 1, 0, 0, 0], dtype=int)
    stars = np.array([10, 10, 10, 20, 20, 20])
    unique, labels, scores = evaluate_star_level(model, x, y, stars)
    window_prob = predict_windows(model, x)
    assert unique.tolist() == [10, 20]
    assert labels.tolist() == [1, 0]
    assert scores[0] == pytest.approx(window_prob[stars == 10].mean())
    assert scores[1] == pytest.approx(window_prob[stars == 20].mean())


def test_train_cnn_smoke_on_tiny_synthetic_split() -> None:
    rng = np.random.default_rng(5)

    def make_split(n_stars: int, per_star: int):
        x = rng.normal(size=(n_stars * per_star, 512)).astype(np.float32)
        y = np.repeat(np.arange(n_stars) % 2, per_star).astype(int)
        y = 1 - y
        stars = np.repeat(np.arange(n_stars), per_star)
        return x, y, stars

    x_train, y_train, star_train = make_split(6, 4)
    x_val, y_val, star_val = make_split(4, 3)
    result = train_cnn(
        x_train,
        y_train,
        star_train,
        x_val,
        y_val,
        star_val,
        epochs=3,
        batch_size=8,
        patience=10,
    )
    assert 1 <= result.best_epoch <= 3
    assert 1 <= result.epochs_run <= 3
    assert len(result.history) == result.epochs_run
    assert 0.0 <= result.best_val_star_auc <= 1.0
    for row in result.history:
        assert set(row) == {
            "epoch",
            "train_loss",
            "val_window_bce",
            "val_star_bce",
            "train_star_auc",
            "window_train_bce",
            "val_star_auc",
        }
        assert np.isfinite(row["val_star_auc"])
    probability = predict_windows(result.model, x_val[:2])
    assert np.all((probability >= 0.0) & (probability <= 1.0))


def test_feature_coefficients_artifact_matches_metrics() -> None:
    metrics = json.loads((ROOT / "reports" / "metrics.json").read_text(encoding="utf-8"))
    table = pd.read_csv(ROOT / "reports" / "feature_coefficients.csv")
    assert len(table) == 22
    assert set(table["feature"]) == set(FEATURE_NAMES)
    reported = metrics["models"]["feature_logistic"]["coefficients"]
    for row in table.itertuples(index=False):
        assert row.coefficient == pytest.approx(reported[row.feature], abs=1e-12)
        assert row.abs_coefficient == pytest.approx(abs(row.coefficient), abs=1e-12)


def test_cnn_training_history_artifact_selects_best_epoch() -> None:
    metrics = json.loads((ROOT / "reports" / "metrics.json").read_text(encoding="utf-8"))
    history = pd.read_csv(ROOT / "reports" / "cnn_training_history.csv")
    model = metrics["models"]["cnn_window"]
    assert len(history) == model["epochs_run"] == 39
    assert history["epoch"].tolist() == list(range(1, 40))
    best = history.loc[history["val_star_auc"].idxmax()]
    assert int(best["epoch"]) == model["best_epoch"] == 24
    assert float(best["val_star_auc"]) == pytest.approx(model["best_val_star_auc"])


def test_streamlit_app_loads_without_exception() -> None:
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90)
    app.run()
    assert not app.exception, [error.value for error in app.exception]
    assert not app.error
    assert [tab.label for tab in app.tabs] == [
        "Signals",
        "Recovery",
        "Scores",
        "Overview",
        "Method",
    ]
    assert app.selectbox(key="explorer_cohort").value == "All cohorts"
    for view, expected in [
        ("Overview", ("Separating real transits", "Where the separation comes from")),
        ("Method", ("From archive to verdict", "What this benchmark does not prove")),
    ]:
        alternate = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90)
        alternate.query_params["view"] = view
        alternate.run()
        assert not alternate.exception and not alternate.error
        text = "\n".join(item.value for item in alternate.markdown)
        for phrase in expected:
            assert phrase in text
