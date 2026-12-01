"""Instrument base classes: contract terms and payoffs only, no market data."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Literal

import numpy as np

Monitoring = Literal["continuous"] | int


class Instrument(ABC):
    """A derivative contract. Every concrete instrument has a float field ``expiry > 0``."""

    expiry: float


class EuropeanInstrument(Instrument):
    """An instrument whose payoff depends only on the terminal underlying value."""

    @abstractmethod
    def payoff(self, s_T: np.ndarray) -> np.ndarray:
        """Payoff for terminal values ``s_T`` (any shape)."""


class PathDependentInstrument(Instrument):
    """An instrument whose payoff depends on the path of the underlying.

    Paths have shape ``(n_paths, n_times)`` with time on axis 1.
    """

    monitoring: Monitoring

    @abstractmethod
    def payoff(self, paths: np.ndarray, times: np.ndarray) -> np.ndarray:
        """Payoff per path, shape ``(n_paths,)``."""


def _check_is_call(value: object) -> bool:
    if not isinstance(value, bool | np.bool_):
        raise TypeError(f"is_call must be a bool, got {type(value).__name__}")
    return bool(value)


def _check_positive(name: str, value: float) -> None:
    if not value > 0:
        raise ValueError(f"{name} must be positive, got {value}")


def _check_non_negative(name: str, value: float) -> None:
    if not value >= 0:
        raise ValueError(f"{name} must be non-negative, got {value}")


def _check_monitoring(monitoring: object) -> None:
    if monitoring == "continuous":
        return
    if isinstance(monitoring, int | np.integer) and not isinstance(monitoring, bool):
        if monitoring >= 1:
            return
    raise ValueError(f"monitoring must be 'continuous' or an int >= 1, got {monitoring!r}")


def observation_columns(times: np.ndarray, expiry: float, monitoring: Monitoring) -> np.ndarray:
    """Column indices of ``times`` at which the underlying is observed.

    ``"continuous"`` observes every column. An int ``n`` observes the fixing dates
    ``expiry * k / n`` for ``k = 1..n``, each of which must lie on the time grid.
    """
    times = np.asarray(times)
    if monitoring == "continuous":
        return np.arange(times.size)
    fixings = expiry * np.arange(1, monitoring + 1) / monitoring
    columns = np.abs(times[None, :] - fixings[:, None]).argmin(axis=1)
    missing = ~np.isclose(times[columns], fixings, rtol=0.0, atol=1e-12)
    if missing.any():
        raise ValueError(f"fixing date {fixings[missing][0]} not on time grid")
    return columns


def check_time_grid(times: np.ndarray, expiry: float) -> np.ndarray:
    """Validate that ``times`` runs from 0 (valuation) to ``expiry``; return it as floats."""
    times = np.asarray(times, dtype=float)
    if not (np.isclose(times[0], 0.0, atol=1e-12) and np.isclose(times[-1], expiry, atol=1e-12)):
        raise ValueError(
            f"time grid must run from 0 to expiry={expiry}, got [{times[0]}, {times[-1]}]"
        )
    return times
