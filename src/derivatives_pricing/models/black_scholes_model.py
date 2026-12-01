"""Black-Scholes model: dS = (r - q) S dt + sigma S dW."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from ..market import Market
from .base import Model


@dataclass(frozen=True)
class BlackScholes(Model):
    """Geometric Brownian motion with constant volatility ``sigma``."""

    sigma: float
    vol_param: ClassVar[str | None] = "sigma"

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
