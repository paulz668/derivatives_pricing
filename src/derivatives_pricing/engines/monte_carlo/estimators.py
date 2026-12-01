"""Monte Carlo estimators."""

from __future__ import annotations

import numpy as np


def _independent(samples: np.ndarray, antithetic: bool) -> np.ndarray:
    """Independent draws: with antithetic sampling the first and second halves are pairs,
    so the pair means are the independent samples."""
    if not antithetic:
        return samples
    half = samples.size // 2
    return 0.5 * (samples[:half] + samples[half:])


def mean_and_se(samples: np.ndarray, antithetic: bool) -> tuple[float, float]:
    """Sample mean and its standard error."""
    draws = _independent(np.asarray(samples, dtype=float), antithetic)
    return float(draws.mean()), float(draws.std(ddof=1) / np.sqrt(draws.size))


def control_variate_estimate(
    x: np.ndarray, y: np.ndarray, y_mean: float, antithetic: bool
) -> tuple[float, float]:
    """Control-variate estimate of ``E[x]`` using ``y`` with known mean ``y_mean``.

    Uses the sample-optimal coefficient ``beta = cov(x, y) / var(y)`` on the independent
    draws (pair means under antithetic sampling).
    """
    x_draws = _independent(np.asarray(x, dtype=float), antithetic)
    y_draws = _independent(np.asarray(y, dtype=float), antithetic)
    y_var = y_draws.var(ddof=1)
    beta = np.cov(x_draws, y_draws, ddof=1)[0, 1] / y_var if y_var > 0 else 0.0
    adjusted = x_draws - beta * (y_draws - y_mean)
    return float(adjusted.mean()), float(adjusted.std(ddof=1) / np.sqrt(adjusted.size))
