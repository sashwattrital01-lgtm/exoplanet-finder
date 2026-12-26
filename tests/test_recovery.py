"""Verify the controls, aliases and recovery on measured Kepler noise."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from astropy.timeseries import BoxLeastSquares

from exoplanet_finder.config import CONFIG
from exoplanet_finder.recovery import Transit, inject, overlap, scan, verdict

DATA = Path(__file__).resolve().parents[1] / "data" / "processed"


def test_subtracts_only_observed_in_transit_samples_and_keeps_input():
    t = np.array([0.0, 0.2, 1.95, 2.0, 4.12, 6.0])
    flux = np.ones_like(t)
    trial, inside = inject(t, flux, Transit(2, 0.2, 0), 500)
    np.testing.assert_array_equal(inside, [True, False, True, True, False, True])
    np.testing.assert_array_equal(flux, np.ones_like(t))
    np.testing.assert_allclose(trial[inside], 0.9995)
    np.testing.assert_array_equal(trial[~inside], flux[~inside])


def test_zero_depth_keeps_the_original_curve():
    t = np.arange(0, 10, 0.02)
    y = 1 + np.sin(t) * 1e-5
    transit = Transit(3, 0.2, 0.15)
    control, _ = inject(t, y, transit, 0)
    np.testing.assert_array_equal(control, y)
    assert verdict(t, transit, 0, transit, transit) == "Control only"


@pytest.mark.parametrize(
    ("period", "epoch", "expected"),
    [
        (1.5, 0.2, "Half-period peak"),
        (6, 0.2, "Double-period peak"),
        (3, 1, "Timing mismatch"),
        (4, 0, "Different peak"),
    ],
)
def test_a_wrong_period_or_phase_is_not_a_recovery(period, epoch, expected):
    time = np.arange(0, 36, 0.02)
    assert (
        verdict(time, Transit(3, 0.1, 0.2), 400, Transit(8, 0.12, 0), Transit(period, 0.1, epoch))
        == expected
    )


def test_existing_signal_flagged():
    time = np.arange(0, 36, 0.02)
    pattern = Transit(3, 0.2, 0.3)
    assert verdict(time, pattern, 250, pattern, pattern) == "Already present"
    assert overlap(time, pattern, pattern) == 1


@pytest.mark.parametrize(
    "settings", [(0.1, 0.05, 1, 50), (4, 5, 1, 50), (4, 0.05, np.nan, 50), (4, 0.2, 1, -50)]
)
def test_invalid_parameters(settings):
    with pytest.raises(ValueError, match="parameters"):
        inject(np.arange(5), np.ones(5), Transit(*settings[:3]), settings[3])


def test_rejects_missing_phase_and_unsorted_times():
    signal = Transit(2, 0.1, 0.5)
    with pytest.raises(ValueError, match="sample"):
        inject(np.arange(10), np.ones(10), signal, 100)
    with pytest.raises(ValueError, match="chronological"):
        inject(np.array([2, 1]), np.ones(2), signal, 100)


def test_recovery_on_actual_kepler_background():
    with np.load(DATA / "curves.npz", allow_pickle=False) as archive:
        mask = archive["star_index"] == archive["targets"].tolist().index("KIC 2422886")
        time = archive["time"][mask].astype(float)
        flux = archive["flux"][mask].astype(float)
    signal = Transit(3.2, 3 / 24, time[0] + 0.8)
    trial, _ = inject(time, flux, signal, 350)
    before, after = scan(time, flux), scan(time, trial)
    np.testing.assert_array_equal(before.periods, after.periods)
    assert after.best.period == pytest.approx(3.2, abs=0.002)
    assert after.snr > before.snr
    assert verdict(time, signal, 350, before.best, after.best) == "Recovered"


def test_grid_size_depends_on_target_observation_span():
    metadata = json.loads((DATA / "metadata.json").read_text(encoding="utf-8"))
    counts = metadata["bls"]["n_periods_by_target"]
    assert len(counts) == 48 and len(set(counts.values())) > 1
    for row in pd.read_csv(DATA / "stars.csv").itertuples():
        # The grid depends on the time span and duration list, not the measured flux.
        grid = BoxLeastSquares([row.time_start, row.time_end], [1.0, 1.0]).autoperiod(
            CONFIG.bls_durations,
            minimum_period=CONFIG.bls_min_period,
            maximum_period=CONFIG.bls_max_period,
            frequency_factor=CONFIG.bls_frequency_factor,
        )
        assert counts[row.target] == len(grid)
        assert np.min(np.abs(grid - row.bls_period)) < 1e-8
