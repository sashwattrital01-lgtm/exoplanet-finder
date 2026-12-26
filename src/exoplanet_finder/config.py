"""Shared experiment configuration for the Kepler benchmark."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    """Fixed, documented parameters used by feature building and training."""

    seed: int = 42
    # Windowed representation
    bins: int = 512
    window_days: float = 8.0
    stride_days: float = 4.0
    min_window_points: int = 120
    min_occupied_fraction: float = 0.30
    # Blind BLS period search (does NOT use catalog periods)
    bls_min_period: float = 0.8
    bls_max_period: float = 10.0
    bls_frequency_factor: float = 20.0
    bls_durations: tuple[float, ...] = (0.03, 0.05, 0.07, 0.09, 0.12, 0.16, 0.22)
    # Phase-folded profile
    phase_bins: int = 64
    # Validation-based decision threshold
    threshold_rule: str = "maximum balanced accuracy on validation stars"
    # Calibration
    calibration_bins: int = 5

    @property
    def target_quarter(self) -> int:
        return 6


CONFIG = Config()
