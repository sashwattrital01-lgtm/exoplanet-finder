"""Feature extraction for star-level BLS vetting and windowed 1D CNN inputs."""

from __future__ import annotations

import numpy as np
from astropy.timeseries import BoxLeastSquares
from scipy import stats as scipy_stats

from exoplanet_finder.config import CONFIG, Config

FEATURE_NAMES: tuple[str, ...] = (
    "log10_bls_depth_ppm",
    "bls_depth_snr",
    "bls_period",
    "bls_duration",
    "bls_duty_cycle",
    "odd_even_sigma",
    "odd_even_rel",
    "secondary_sigma",
    "secondary_rel",
    "harmonic_dll_log",
    "harmonic_amp_ratio",
    "log1p_n_transits",
    "frac_transits_positive",
    "v_shape",
    "flat_ratio",
    "profile_secondary_rel",
    "flux_skew",
    "flux_kurtosis",
    "dip_fraction",
    "log10_flux_std",
    "log10_abs_q01",
    "log10_diff_rms",
)

FEATURE_DESCRIPTIONS: dict[str, str] = {
    "log10_bls_depth_ppm": "log10 of the BLS best-fit transit depth in ppm",
    "bls_depth_snr": "BLS depth divided by its point-to-point-scatter uncertainty",
    "bls_period": "BLS best-fit period in days (blind search, catalog period not used)",
    "bls_duration": "BLS best-fit transit duration in days",
    "bls_duty_cycle": "BLS duration divided by period",
    "odd_even_sigma": "|odd-even depth difference| / combined uncertainty",
    "odd_even_rel": "|odd-even depth difference| / (odd+even depth)",
    "secondary_sigma": "phase-0.5 depth divided by its uncertainty (signed)",
    "secondary_rel": "phase-0.5 depth divided by primary BLS depth",
    "harmonic_dll_log": "signed log10(1+|delta log-likelihood|) for sinusoid vs transit fit",
    "harmonic_amp_ratio": "best-fit sinusoidal amplitude divided by BLS depth",
    "log1p_n_transits": "log1p of transits with at least 3 cadences in transit",
    "frac_transits_positive": "fraction of individual transits with positive log-likelihood",
    "v_shape": "phase-profile width at half depth divided by BLS duration (box ~ 1)",
    "flat_ratio": "median in-transit phase-profile depth divided by its peak (box ~ 1)",
    "profile_secondary_rel": "phase-profile dip near phase +/-0.5 divided by primary peak",
    "flux_skew": "skewness of the full-quarter flattened flux",
    "flux_kurtosis": "excess kurtosis of the full-quarter flattened flux",
    "dip_fraction": "fraction of cadences below median - 5 robust sigma",
    "log10_flux_std": "log10 standard deviation of the full-quarter flux",
    "log10_abs_q01": "log10 of |1st percentile of flux - 1| (deepest dips)",
    "log10_diff_rms": "log10 RMS of first differences / sqrt(2) (point-to-point noise)",
}


def robust_sigma(values: np.ndarray) -> float:
    """MAD-based Gaussian-consistent sigma estimate."""

    values = np.asarray(values, dtype=float)
    median = np.median(values)
    mad = np.median(np.abs(values - median))
    sigma = 1.4826 * mad
    if sigma <= 0:
        sigma = float(np.std(values))
    return float(sigma) if sigma > 0 else 1.0


def _scalar(value) -> float:
    return float(np.asarray(value).ravel()[0])


def phase_profile(
    time: np.ndarray,
    y: np.ndarray,
    period: float,
    t0: float,
    bins: int = 64,
) -> dict:
    """Median phase-folded profile around phase 0 (positive values are dips)."""

    time = np.asarray(time, dtype=float)
    y = np.asarray(y, dtype=float)
    phase = ((time - t0 + 0.5 * period) % period) / period - 0.5
    idx = np.clip(((phase + 0.5) * bins).astype(int), 0, bins - 1)
    centers = (np.arange(bins) + 0.5) / bins - 0.5
    med = np.full(bins, np.nan, dtype=float)
    for b in range(bins):
        mask = idx == b
        if mask.any():
            med[b] = np.median(y[mask])
    finite = np.isfinite(med)
    empty = {
        "profile": np.zeros(bins),
        "centers": centers,
        "peak": 0.0,
        "width_phase": 0.0,
        "flat_ratio": 1.0,
        "secondary_rel": 0.0,
    }
    if finite.sum() < 4:
        return empty
    med = np.interp(centers, centers[finite], med[finite])
    out_of_transit = np.median(med[np.abs(centers) > 0.15])
    profile = out_of_transit - med  # positive = dip below baseline
    peak = float(np.max(profile))
    if peak <= 0:
        return {**empty, "profile": profile}
    # Width at half maximum near phase 0, expressed in phase units.
    near_primary = np.abs(centers) <= 0.25
    above_half = near_primary & (profile >= 0.5 * peak)
    width_phase = float(above_half.sum()) / bins
    secondary_mask = np.abs(np.abs(centers) - 0.5) <= 0.04
    secondary = float(np.max(profile[secondary_mask])) if secondary_mask.any() else 0.0
    return {
        "profile": profile,
        "centers": centers,
        "peak": peak,
        "width_phase": width_phase,
        "flat_ratio": float(np.median(profile[above_half]) / peak) if above_half.any() else 0.0,
        "secondary_rel": float(max(secondary, 0.0) / peak),
    }


def phase_profile_features(
    time: np.ndarray,
    y: np.ndarray,
    period: float,
    duration: float,
    t0: float,
    bins: int = 64,
) -> dict:
    """Return phase-profile shape features normalised by the BLS duration."""

    result = phase_profile(time, y, period, t0, bins=bins)
    if result["peak"] <= 0 or result["width_phase"] <= 0:
        return {"v_shape": 1.0, "flat_ratio": 1.0, "profile_secondary_rel": 0.0}
    expected_width = float(duration / period)
    v_shape = float(result["width_phase"] / expected_width) if expected_width > 0 else 1.0
    return {
        "v_shape": float(np.clip(v_shape, 0.0, 4.0)),
        "flat_ratio": float(np.clip(result["flat_ratio"], 0.0, 1.5)),
        "profile_secondary_rel": float(np.clip(result["secondary_rel"], 0.0, 2.0)),
    }


def blind_search(time: np.ndarray, y: np.ndarray, config: Config = CONFIG):
    """Scan the full period and duration grid on finite, baseline-subtracted flux."""
    durations = np.asarray(config.bls_durations, dtype=float)
    # Astropy's unweighted BLS assumes unit variance, which makes depth errors
    # and SNR depend on the flux units.  Supply a constant photometric error
    # equal to the point-to-point scatter so SNR is on a physical scale.
    point_sigma = max(float(np.std(np.diff(y)) / np.sqrt(2.0)), 1e-6)
    bls = BoxLeastSquares(time, y, dy=np.full_like(y, point_sigma))
    periods = bls.autoperiod(
        durations,
        minimum_period=config.bls_min_period,
        maximum_period=config.bls_max_period,
        frequency_factor=config.bls_frequency_factor,
    )
    power = bls.power(periods, durations, objective="snr")
    return bls, power, point_sigma


def bls_features(
    time: np.ndarray,
    flux: np.ndarray,
    config: Config = CONFIG,
) -> dict:
    """Run a blind BLS search and derive star-level transit and shape features.

    The blind grid follows the same rule for every star (0.8-10 days, frequency
    factor 20). The number of trials depends on each observing span.  ``flux`` should be the cleaned,
    flattened light curve around 1.0.
    """

    time = np.asarray(time, dtype=float)
    y = np.asarray(flux, dtype=float) - 1.0
    valid = np.isfinite(time) & np.isfinite(y)
    time, y = time[valid], y[valid]
    bls, power, point_sigma = blind_search(time, y, config)
    best = int(np.argmax(power.power))
    period = float(power.period[best])
    duration = float(power.duration[best])
    t0 = float(power.transit_time[best])
    best_power = float(power.power[best])
    stats = bls.compute_stats(period, duration, t0)

    depth_pair = np.asarray(stats["depth"]).ravel()
    depth = max(float(depth_pair[0]), 1e-9)
    depth_err = max(float(depth_pair[1]) if len(depth_pair) > 1 else 1e-9, 1e-9)
    depth_odd, depth_odd_err = (
        float(np.asarray(stats["depth_odd"]).ravel()[0]),
        float(np.asarray(stats["depth_odd"]).ravel()[1]),
    )
    depth_even, depth_even_err = (
        float(np.asarray(stats["depth_even"]).ravel()[0]),
        float(np.asarray(stats["depth_even"]).ravel()[1]),
    )
    depth_phased, depth_phased_err = (
        float(np.asarray(stats["depth_phased"]).ravel()[0]),
        float(np.asarray(stats["depth_phased"]).ravel()[1]),
    )
    harmonic_dll = _scalar(stats["harmonic_delta_log_likelihood"])
    harmonic_amp = _scalar(stats["harmonic_amplitude"])
    per_transit_count = np.asarray(stats["per_transit_count"]).ravel()
    per_transit_ll = np.asarray(stats["per_transit_log_likelihood"]).ravel()
    n_transits = int(np.sum(per_transit_count >= 3)) if per_transit_count.size else 0
    frac_positive = float(np.mean(per_transit_ll > 0)) if per_transit_ll.size else 0.0

    odd_even_sigma = abs(depth_odd - depth_even) / max(
        float(np.hypot(depth_odd_err, depth_even_err)), 1e-9
    )
    odd_even_rel = abs(depth_odd - depth_even) / max(abs(depth_odd) + abs(depth_even), 1e-9)
    secondary_sigma = depth_phased / max(depth_phased_err, 1e-9)
    secondary_rel = depth_phased / depth
    shape = phase_profile_features(time, y, period, duration, t0, bins=config.phase_bins)

    signed_log_dll = float(np.sign(harmonic_dll) * np.log10(1.0 + abs(harmonic_dll)))
    return {
        "bls_period": period,
        "n_periods": len(power.period),
        "bls_t0": t0,
        "bls_duration": duration,
        "bls_power": best_power,
        "bls_depth_ppm": depth * 1e6,
        "bls_depth_err_ppm": depth_err * 1e6,
        "point_sigma_ppm": point_sigma * 1e6,
        "log10_bls_depth_ppm": float(np.log10(depth * 1e6)),
        "bls_depth_snr": float(depth / depth_err),
        "bls_duty_cycle": float(duration / period),
        "odd_even_sigma": float(odd_even_sigma),
        "odd_even_rel": float(odd_even_rel),
        "secondary_sigma": float(np.clip(secondary_sigma, -100.0, 100.0)),
        "secondary_rel": float(np.clip(secondary_rel, -5.0, 5.0)),
        "harmonic_dll": float(np.clip(harmonic_dll, -1e6, 1e6)),
        "harmonic_dll_log": float(np.clip(signed_log_dll, -6.0, 6.0)),
        "harmonic_amp_ratio": float(np.clip(harmonic_amp / depth, 0.0, 10.0)),
        "log1p_n_transits": float(np.log1p(n_transits)),
        "frac_transits_positive": float(frac_positive),
        "v_shape": shape["v_shape"],
        "flat_ratio": shape["flat_ratio"],
        "profile_secondary_rel": shape["profile_secondary_rel"],
    }


def variability_features(flux: np.ndarray) -> dict:
    """Distribution and noise descriptors of the flattened light curve."""

    y = np.asarray(flux, dtype=float)
    y = y[np.isfinite(y)] - 1.0
    sigma = robust_sigma(y)
    q01 = float(np.quantile(y, 0.01))
    diff = np.diff(y)
    return {
        "flux_skew": float(scipy_stats.skew(y)) if len(y) > 2 else 0.0,
        "flux_kurtosis": float(scipy_stats.kurtosis(y)) if len(y) > 3 else 0.0,
        "dip_fraction": float(np.mean(y < -5.0 * sigma)),
        "log10_flux_std": float(np.log10(max(float(np.std(y)), 1e-12))),
        "log10_abs_q01": float(np.log10(max(abs(q01), 1e-12))),
        "log10_diff_rms": float(np.log10(max(float(np.std(diff) / np.sqrt(2.0)), 1e-12))),
    }


def star_feature_vector(features: dict, names: tuple[str, ...] = FEATURE_NAMES) -> np.ndarray:
    """Extract the canonical feature vector from a feature dictionary."""

    return np.array([float(features[name]) for name in names], dtype=float)


def resample_window(
    time: np.ndarray,
    flux: np.ndarray,
    start: float,
    config: Config = CONFIG,
) -> np.ndarray | None:
    """Bin one window to ``config.bins`` uniform samples and standardise robustly.

    Empty bins are linearly interpolated; windows with fewer than
    ``min_window_points`` cadences or too few occupied bins are skipped.
    Standardisation uses the window's own median and MAD only, so no
    cross-star or cross-split statistics leak into the inputs.
    """

    time = np.asarray(time, dtype=float)
    flux = np.asarray(flux, dtype=float)
    lo, hi = start, start + config.window_days
    mask = (time >= lo) & (time < hi) & np.isfinite(flux)
    if int(mask.sum()) < config.min_window_points:
        return None
    bins = config.bins
    idx = np.clip(((time[mask] - lo) / config.window_days * bins).astype(int), 0, bins - 1)
    sums = np.bincount(idx, weights=flux[mask], minlength=bins)
    counts = np.bincount(idx, minlength=bins)
    occupied = counts > 0
    if occupied.mean() < config.min_occupied_fraction:
        return None
    values = np.empty(bins, dtype=float)
    values[occupied] = sums[occupied] / counts[occupied]
    centers = (np.arange(bins) + 0.5) / bins * config.window_days
    values[~occupied] = np.interp(centers[~occupied], centers[occupied], values[occupied])
    median = float(np.median(values))
    sigma = robust_sigma(values)
    return ((values - median) / sigma).astype(np.float32)


def build_windows(
    time: np.ndarray,
    flux: np.ndarray,
    config: Config = CONFIG,
) -> tuple[np.ndarray, np.ndarray]:
    """Slice a quarter into overlapping 8-day windows with a 4-day stride."""

    time = np.asarray(time, dtype=float)
    if len(time) == 0:
        return np.zeros((0, config.bins), dtype=np.float32), np.zeros(0, dtype=np.float32)
    starts = np.arange(
        float(time.min()),
        float(time.max()) - config.window_days + 1e-9,
        config.stride_days,
    )
    rows: list[np.ndarray] = []
    kept_starts: list[float] = []
    for start in starts:
        window = resample_window(time, flux, float(start), config)
        if window is not None:
            rows.append(window)
            kept_starts.append(float(start))
    if not rows:
        return np.zeros((0, config.bins), dtype=np.float32), np.zeros(0, dtype=np.float32)
    return np.stack(rows).astype(np.float32), np.asarray(kept_starts, dtype=np.float32)
