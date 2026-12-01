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
