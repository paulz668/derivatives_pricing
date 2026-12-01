"""Finite-difference PDE pricing engine for one-factor models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..instruments.base import EuropeanInstrument, Instrument
from ..market import Market
from ..models.base import Model
from ..numerics.pde import theta_method_pde_solver
from .base import Engine, PricingResult, UnsupportedCombination


@dataclass(frozen=True)
class PDEEngine(Engine):
    """Solves the model's pricing PDE with the theta method on ``[0, s_max]``.

    ``s_max = s_max_mult * max(spot, strike or delivery price)``. Delta, gamma and theta
    are read off the solution grid; other greeks are bump-and-reprice (the grid does not
    depend on rates or model parameters, so bumps reuse an identical grid).
    """

    model: Model
    M: int = 400
    N: int = 400
    theta: float = 0.5
    s_max_mult: float = 4.0
    rannacher_steps: int = 2

    def _solve(self, instrument: Instrument, market: Market):
        coefficients = self.model.pde_coefficients(market)
        if coefficients is None:
            raise UnsupportedCombination(self, self.model, instrument, "model has no 1D PDE")
        if not isinstance(instrument, EuropeanInstrument):
            raise UnsupportedCombination(
                self, self.model, instrument, "only European payoffs are supported"
            )
        reference = max(
            market.spot,
            getattr(instrument, "strike", 0.0),
            getattr(instrument, "delivery_price", 0.0),
        )
        a, b, c = coefficients
        return theta_method_pde_solver(
            a,
            b,
            c,
            instrument.payoff,
            s_min=0.0,
            s_max=self.s_max_mult * reference,
            t_max=instrument.expiry,
            M=self.M,
            N=self.N,
            theta=self.theta,
            rannacher_steps=self.rannacher_steps,
            smooth_terminal=True,
        )

    def price(self, instrument: Instrument, market: Market) -> PricingResult:
        g, s_grid, _ = self._solve(instrument, market)
        return PricingResult(float(np.interp(market.spot, s_grid, g[:, 0])), method="pde")

    def _native_greek(self, name: str, instrument: Instrument, market: Market) -> float | None:
        if name not in ("delta", "gamma", "theta"):
            return None
        g, s_grid, t_grid = self._solve(instrument, market)
        if name == "theta":
            values = (g[:, 1] - g[:, 0]) / (t_grid[1] - t_grid[0])
        else:
            values = np.gradient(g[:, 0], s_grid)
            if name == "gamma":
                values = np.gradient(values, s_grid)
        return float(np.interp(market.spot, s_grid, values))
