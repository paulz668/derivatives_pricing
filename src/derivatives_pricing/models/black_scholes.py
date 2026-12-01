"""Black-Scholes model: dS = (r - q) S dt + sigma S dW."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from ..market import Market
from ..processes.ito_process import ItoProcess
from ..processes.paths import Paths
from .base import Model


@dataclass(frozen=True)
class BlackScholes(Model):
    """Geometric Brownian motion with constant volatility ``sigma``."""

    sigma: float
    vol_param: ClassVar[str | None] = "sigma"
    schemes: ClassVar[tuple[str, ...]] = ("exact", "euler", "milstein", "second_order")

    def __post_init__(self) -> None:
        if not self.sigma > 0:
            raise ValueError(f"sigma must be positive, got {self.sigma}")

    def pde_coefficients(self, market: Market):
        sigma, r, q = self.sigma, market.rate, market.dividend_yield
        return (
            lambda S: 0.5 * sigma**2 * np.asarray(S) ** 2,
            lambda S: (r - q) * np.asarray(S),
            lambda S: -r * np.ones_like(np.asarray(S, dtype=float)),
        )

    def process(self, market: Market) -> ItoProcess:
        """The risk-neutral SDE dS = (r - q) S dt + sigma S dW with its derivatives."""
        mu, sigma = market.rate - market.dividend_yield, self.sigma
        return ItoProcess(
            drift=lambda x: mu * x,
            diffusion=lambda x: sigma * x,
            drift_dx=lambda x: np.full_like(x, mu),
            drift_dxx=lambda x: np.zeros_like(x),
            diffusion_dx=lambda x: np.full_like(x, sigma),
            diffusion_dxx=lambda x: np.zeros_like(x),
        )

    def simulate(
        self, market: Market, times: np.ndarray, normals: np.ndarray, scheme: str
    ) -> Paths:
        times = np.asarray(times, dtype=float)
        z = np.asarray(normals, dtype=float)[:, :, 0]
        if scheme == "exact":
            if z.shape[1] != times.size - 1:
                raise ValueError(f"normals must have {times.size - 1} steps, got {z.shape[1]}")
            dt = np.diff(times)
            mu = market.rate - market.dividend_yield - 0.5 * self.sigma**2
            log_increments = mu * dt + self.sigma * np.sqrt(dt) * z
            log_paths = np.concatenate(
                [np.zeros((z.shape[0], 1)), np.cumsum(log_increments, axis=1)], axis=1
            )
            spot = market.spot * np.exp(log_paths)
        else:
            spot = self.process(market).simulate(market.spot, times, z, scheme)
        return Paths(times=times, spot=spot, log_vol=np.full_like(spot, self.sigma))
