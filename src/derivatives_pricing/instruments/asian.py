"""Asian (average-price and average-strike) options."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from .base import (
    Monitoring,
    PathDependentInstrument,
    _check_is_call,
    _check_monitoring,
    _check_positive,
    check_time_grid,
    observation_columns,
)


@dataclass(frozen=True)
class AsianOption(PathDependentInstrument):
    """Asian option on the arithmetic or geometric average of the underlying.

    ``strike`` set: fixed strike, pays ``max(±(A - K), 0)``.
    ``strike=None``: floating strike, pays ``max(±(S_T - A), 0)``.
    Continuous monitoring averages over ``[0, expiry]`` with the trapezoidal rule;
    an int ``n`` averages the ``n`` equally spaced fixings in ``(0, expiry]``.
    """

    expiry: float
    is_call: bool
    average: Literal["arithmetic", "geometric"] = "arithmetic"
    strike: float | None = None
    monitoring: Monitoring = "continuous"

    def __post_init__(self) -> None:
        _check_positive("expiry", self.expiry)
        object.__setattr__(self, "is_call", _check_is_call(self.is_call))
        if self.average not in ("arithmetic", "geometric"):
            raise ValueError(f"average must be 'arithmetic' or 'geometric', got {self.average!r}")
        if self.strike is not None:
            _check_positive("strike", self.strike)
        _check_monitoring(self.monitoring)

    def _average(self, paths: np.ndarray, times: np.ndarray) -> np.ndarray:
        if self.average == "arithmetic":
            values = paths
        else:
            # A path absorbed at 0 has log -inf and hence a geometric mean of exactly 0.
            with np.errstate(divide="ignore"):
                values = np.log(paths)
        if self.monitoring == "continuous":
            mean = np.trapezoid(values, times, axis=1) / self.expiry
        else:
            mean = values[:, observation_columns(times, self.expiry, self.monitoring)].mean(axis=1)
        return mean if self.average == "arithmetic" else np.exp(mean)

    def payoff(self, paths: np.ndarray, times: np.ndarray) -> np.ndarray:
        paths = np.asarray(paths, dtype=float)
        average = self._average(paths, check_time_grid(times, self.expiry))
        if self.strike is None:
            underlying, strike = paths[:, -1], average
        else:
            underlying, strike = average, self.strike
        sign = 1.0 if self.is_call else -1.0
        return np.maximum(sign * (underlying - strike), 0.0)
