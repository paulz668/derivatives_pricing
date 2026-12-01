"""Heston stochastic volatility model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from ..market import Market
from ..processes.paths import Paths
from .base import Model


@dataclass(frozen=True)
class Heston(Model):
    """dS = (r - q) S dt + sqrt(v) S dW1,  dv = kappa (theta - v) dt + xi sqrt(v) dW2,
    d<W1, W2> = rho dt.

    Simulation uses full truncation (Lord, Koekkoek & van Dijk, 2010): the stored variance
    may go negative, but only ``v+ = max(v, 0)`` enters drift and diffusion. ``log S`` is
    stepped with Euler given ``v+``; the variance with Euler or Milstein.
    """

    v0: float
    kappa: float
    theta: float
    xi: float
    rho: float
    vol_param: ClassVar[str | None] = None
    n_factors: ClassVar[int] = 2
    schemes: ClassVar[tuple[str, ...]] = ("euler", "milstein")

    def __post_init__(self) -> None:
        if not self.v0 >= 0:
            raise ValueError(f"v0 must be non-negative, got {self.v0}")
        for name in ("kappa", "theta", "xi"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}")
        if not -1 <= self.rho <= 1:
            raise ValueError(f"rho must lie in [-1, 1], got {self.rho}")

    def simulate(
        self, market: Market, times: np.ndarray, normals: np.ndarray, scheme: str
    ) -> Paths:
        if scheme not in self.schemes:
            raise ValueError(f"Heston supports schemes {self.schemes}, got {scheme!r}")
        times = np.asarray(times, dtype=float)
        normals = np.asarray(normals, dtype=float)
        if normals.shape[1:] != (times.size - 1, 2):
            raise ValueError(
                f"normals must have shape (n_paths, {times.size - 1}, 2), got {normals.shape}"
            )
        n_paths = normals.shape[0]
        mu = market.rate - market.dividend_yield
        log_s = np.empty((n_paths, times.size))
        v_plus = np.empty((n_paths, times.size))
        log_s[:, 0] = np.log(market.spot)
        v = np.full(n_paths, float(self.v0))
        v_plus[:, 0] = v
        orthogonal = np.sqrt(1 - self.rho**2)
        for i, dt in enumerate(np.diff(times)):
            z_v = normals[:, i, 0]
            z_s = self.rho * z_v + orthogonal * normals[:, i, 1]
            vp = v_plus[:, i]
            log_s[:, i + 1] = log_s[:, i] + (mu - 0.5 * vp) * dt + np.sqrt(vp * dt) * z_s
            v = v + self.kappa * (self.theta - vp) * dt + self.xi * np.sqrt(vp * dt) * z_v
            if scheme == "milstein":
                v = v + 0.25 * self.xi**2 * dt * (z_v**2 - 1)
            v_plus[:, i + 1] = np.maximum(v, 0.0)
        return Paths(times=times, spot=np.exp(log_s), log_vol=np.sqrt(v_plus))
