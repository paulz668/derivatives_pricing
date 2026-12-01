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
