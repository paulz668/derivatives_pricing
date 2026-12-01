"""Single-barrier knock-in and knock-out options."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from .base import (
    Monitoring,
    PathDependentInstrument,
    _check_is_call,
    _check_monitoring,
    _check_non_negative,
    _check_positive,
    check_time_grid,
    observation_columns,
)


@dataclass(frozen=True)
class BarrierOption(PathDependentInstrument):
    """European call/put that is knocked in or out when the underlying touches ``barrier``.

    The barrier is hit if ``max >= barrier`` (up) or ``min <= barrier`` (down) over the
    observation dates. ``rebate`` is paid at expiry when a knock-out option is knocked out
    or a knock-in option is never knocked in.
    """

    strike: float
    barrier: float
    expiry: float
    is_call: bool
    direction: Literal["up", "down"] = "up"
    knock: Literal["in", "out"] = "out"
    rebate: float = 0.0
    monitoring: Monitoring = "continuous"

    def __post_init__(self) -> None:
        _check_positive("strike", self.strike)
        _check_positive("barrier", self.barrier)
        _check_positive("expiry", self.expiry)
        _check_non_negative("rebate", self.rebate)
        object.__setattr__(self, "is_call", _check_is_call(self.is_call))
        if self.direction not in ("up", "down"):
            raise ValueError(f"direction must be 'up' or 'down', got {self.direction!r}")
        if self.knock not in ("in", "out"):
            raise ValueError(f"knock must be 'in' or 'out', got {self.knock!r}")
        _check_monitoring(self.monitoring)

    def payoff(self, paths: np.ndarray, times: np.ndarray) -> np.ndarray:
        paths = np.asarray(paths, dtype=float)
        times = check_time_grid(times, self.expiry)
        observed = paths[:, observation_columns(times, self.expiry, self.monitoring)]
        if self.direction == "up":
            hit = observed.max(axis=1) >= self.barrier
        else:
            hit = observed.min(axis=1) <= self.barrier
        s_T = paths[:, -1]
        vanilla = (
            np.maximum(s_T - self.strike, 0.0)
            if self.is_call
            else np.maximum(self.strike - s_T, 0.0)
        )
        alive = ~hit if self.knock == "out" else hit
        return np.where(alive, vanilla, self.rebate)
