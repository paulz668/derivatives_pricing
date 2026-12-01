"""Brownian-bridge correction for continuously monitored barriers.

Between two grid points the log-price is approximated by a Brownian bridge with the
local volatility at the start of the step. The chance that it crossed the barrier in
between, given both endpoints on the safe side, is

    up:   exp(-2 ln(B/x0) ln(B/x1) / (sigma^2 dt))
    down: exp(-2 ln(x0/B) ln(x1/B) / (sigma^2 dt))

and 1 if either endpoint is already at or beyond the barrier. A step ending at 0 (an
absorbed path) cannot have crossed an up barrier under this approximation.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

from ...processes.paths import Paths

Direction = Literal["up", "down"]


def crossing_probability(
    x0: np.ndarray,
    x1: np.ndarray,
    barrier: float,
    log_vol: np.ndarray,
    dt: float | np.ndarray,
    direction: Direction,
) -> np.ndarray:
    """Probability that the barrier was crossed within each step."""
    x0, x1, log_vol = (np.asarray(v, dtype=float) for v in (x0, x1, log_vol))
    if direction == "up":
        beyond = (x0 >= barrier) | (x1 >= barrier)
    else:
        beyond = (x0 <= barrier) | (x1 <= barrier)
    variance = np.broadcast_to(log_vol**2 * dt, x0.shape)
    # An endpoint at 0 (absorbed path) can only be beyond a down barrier; for an up barrier
    # the bridge to 0 crosses with probability exp(-inf) = 0, so leave p = 0 there.
    inside = ~beyond & (variance > 0) & (x0 > 0) & (x1 > 0)
    p = np.where(beyond, 1.0, 0.0)
    a, b = x0[inside], x1[inside]
    if direction == "up":
        distance = np.log(barrier / a) * np.log(barrier / b)
    else:
        distance = np.log(a / barrier) * np.log(b / barrier)
    p[inside] = np.exp(-2.0 * distance / variance[inside])
    return p


def survival_probability(paths: Paths, barrier: float, direction: Direction) -> np.ndarray:
    """Probability, per path, that the barrier was never touched over the whole grid."""
    dt = np.diff(paths.times)[None, :]
    p = crossing_probability(
        paths.spot[:, :-1], paths.spot[:, 1:], barrier, paths.log_vol[:, :-1], dt, direction
    )
    return np.prod(1.0 - p, axis=1)
