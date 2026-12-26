"""Controlled transit injections on copies of flattened Kepler data."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import CONFIG
from .features import blind_search


@dataclass(frozen=True)
class Transit:
    period: float
    duration: float
    epoch: float

    def offset(self, time: np.ndarray) -> np.ndarray:
        """Signed distance in days to the nearest transit center."""
        return (time - self.epoch + self.period / 2) % self.period - self.period / 2

    def mask(self, time: np.ndarray) -> np.ndarray:
        return np.abs(self.offset(time)) < self.duration / 2


@dataclass(frozen=True)
class Scan:
    best: Transit
    depth_ppm: float
    periods: np.ndarray
    scores: np.ndarray

    @property
    def snr(self) -> float:
        return float(self.scores.max())


def inject(time, flux, signal: Transit, depth_ppm: float) -> tuple[np.ndarray, np.ndarray]:
    """Subtract a known box in normalized flux at observed timestamps only."""
    time, flux = np.asarray(time, dtype=float), np.asarray(flux, dtype=float)
    if (
        time.ndim != 1
        or time.shape != flux.shape
        or len(time) < 2
        or not (np.isfinite(time).all() and np.isfinite(flux).all() and np.all(np.diff(time) > 0))
    ):
        raise ValueError("Supply aligned finite observations in chronological order.")
    if not (
        CONFIG.bls_min_period <= signal.period <= CONFIG.bls_max_period
        and 0 < signal.duration < signal.period
        and 0 <= depth_ppm < 1e6
        and np.isfinite(signal.epoch)
    ):
        raise ValueError("Invalid transit parameters.")
    mask = signal.mask(time)
    if not mask.any() or mask.all():
        raise ValueError("The observation times must sample both in and out of transit.")
    return flux - mask * (depth_ppm / 1e6), mask


def scan(time: np.ndarray, flux: np.ndarray) -> Scan:
    """Blind BLS search. The injected period, duration and epoch are unavailable here."""
    _, power, _ = blind_search(time, flux - 1.0)
    best = int(np.argmax(power.power))
    return Scan(
        Transit(
            float(power.period[best]), float(power.duration[best]), float(power.transit_time[best])
        ),
        float(power.depth[best]) * 1e6,
        np.asarray(power.period),
        np.asarray(power.power),
    )


def overlap(time: np.ndarray, signal: Transit, found: Transit) -> float:
    """F1 overlap of the sampled in-transit timestamps."""
    a, b = signal.mask(time), found.mask(time)
    total = int(a.sum() + b.sum())
    return 2 * float((a & b).sum()) / total if total else 0.0


def verdict(time, signal: Transit, depth_ppm: float, original: Transit, found: Transit) -> str:
    """Require the correct period and timing. Check for a pre-existing match."""

    def matches(candidate):
        return (
            abs(candidate.period / signal.period - 1) <= 0.01
            and overlap(time, signal, candidate) >= 0.5
        )

    if depth_ppm == 0:
        return "Control only"
    if matches(found):
        return "Already present" if matches(original) else "Recovered"
    if abs(found.period / (signal.period / 2) - 1) <= 0.01:
        return "Half-period peak"
    if abs(found.period / (2 * signal.period) - 1) <= 0.01:
        return "Double-period peak"
    if abs(found.period / signal.period - 1) <= 0.01:
        return "Timing mismatch"
    return "Different peak"
