"""Constant elasticity of variance (CEV) model: dS = (r - q) S dt + delta S^beta dW."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from ..market import Market
from ..processes.ito_process import ItoProcess
from ..processes.paths import Paths
from .base import Model


@dataclass(frozen=True)
class CEV(Model):
    """CEV model with scale ``delta > 0`` and elasticity ``beta`` in (-1, 1).

    The local volatility of log S is ``delta * S**(beta - 1)``; ``beta -> 1`` recovers
    Black-Scholes with ``sigma = delta``. Zero is attainable and absorbing.
    """

    scale: float
    elasticity: float
    vol_param: ClassVar[str | None] = "scale"
    schemes: ClassVar[tuple[str, ...]] = ("euler", "milstein", "second_order")

    def __post_init__(self) -> None:
        if not self.scale > 0:
            raise ValueError(f"scale must be positive, got {self.scale}")
        if not -1 < self.elasticity < 1:
            raise ValueError(f"elasticity must lie in (-1, 1), got {self.elasticity}")

    def process(self, market: Market) -> ItoProcess:
        """The risk-neutral SDE with its derivatives, absorbed at zero."""
        mu, delta, beta = market.rate - market.dividend_yield, self.scale, self.elasticity
        return ItoProcess(
            drift=lambda x: mu * x,
            diffusion=lambda x: delta * x**beta,
            drift_dx=lambda x: np.full_like(x, mu),
            drift_dxx=lambda x: np.zeros_like(x),
            diffusion_dx=lambda x: delta * beta * x ** (beta - 1),
            diffusion_dxx=lambda x: delta * beta * (beta - 1) * x ** (beta - 2),
            absorbing_zero=True,
        )

    def simulate(
        self, market: Market, times: np.ndarray, normals: np.ndarray, scheme: str
    ) -> Paths:
        times = np.asarray(times, dtype=float)
        spot = self.process(market).simulate(
            market.spot, times, np.asarray(normals, dtype=float)[:, :, 0], scheme
        )
        log_vol = np.zeros_like(spot)
        alive = spot > 0
        log_vol[alive] = self.scale * spot[alive] ** (self.elasticity - 1)
        return Paths(times=times, spot=spot, log_vol=log_vol)
