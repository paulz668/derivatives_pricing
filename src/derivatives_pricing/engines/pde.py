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

    With ``ref = max(spot, strike or delivery price)``, the grid is ``[0, s_max]`` where
    ``s_max = min(s_max_mult * ref, ref * exp(|r - q| T + n_std * sigma_loc * sqrt(T)))``
    and ``sigma_loc`` is the model's local volatility at ``ref``. Delta, gamma and theta
    are read off the solution grid; other greeks are bump-and-reprice (the grid does not
    depend on rates or model parameters, so bumps reuse an identical grid).
    """

    model: Model
    M: int = 400
    N: int = 400
    theta: float = 0.5
    s_max_mult: float = 4.0
    rannacher_steps: int = 2
    n_std: float = 6.0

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
            s_max=self._s_max(a, reference, instrument.expiry, market),
            t_max=instrument.expiry,
            M=self.M,
            N=self.N,
            theta=self.theta,
            rannacher_steps=self.rannacher_steps,
            smooth_terminal=True,
            absorbing_lower=self.model.pde_absorbing_zero,
        )

    def _s_max(self, a, reference: float, expiry: float, market: Market) -> float:
        """Upper grid edge: ``n_std`` local-vol standard deviations above the reference
        level, capped at ``s_max_mult * reference``. Short expiries get a narrower, finer
        grid, which keeps grid greeks accurate."""
        local_vol = float(np.sqrt(2 * np.asarray(a(np.array([reference])))[0])) / reference
        drift = abs(market.rate - market.dividend_yield) * expiry
        width = reference * np.exp(drift + self.n_std * local_vol * np.sqrt(expiry))
        return float(min(self.s_max_mult * reference, width))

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
