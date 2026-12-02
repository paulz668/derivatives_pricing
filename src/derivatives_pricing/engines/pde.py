"""Finite-difference PDE pricing engine for one-factor models."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np

from ..instruments.base import EuropeanInstrument, Instrument
from ..market import Market
from ..models.base import Model
from ..numerics.pde import theta_method_pde_solver
from .base import Engine, PricingResult, UnsupportedCombination

#: Grid width (in units of the reference level) for models with bounded prices.
BOUNDED_DOMAIN_MULT = 10.0


@dataclass(frozen=True)
class PDEEngine(Engine):
    """Solves the model's pricing PDE with the theta method on ``[0, s_max]``.

    With ``ref = max(spot, strike or delivery price)``, the grid is ``[0, s_max]`` where
    ``s_max = min(s_max_mult * ref, ref * exp(|r - q| T + n_std * sigma_loc * sqrt(T)))``
    and ``sigma_loc`` is the model's local volatility at ``ref``. Delta, gamma and theta
    are read off the solution grid; other greeks are bump-and-reprice (the grid does not
    depend on rates or model parameters within a greek: bumps reuse the unbumped grid).
    """

    model: Model
    M: int = 400
    N: int = 400
    theta: float = 0.5
    s_max_mult: float = 4.0
    rannacher_steps: int = 2
    n_std: float = 6.0
    #: Grid ``(s_max, n_space)`` pinned for bump-and-reprice greeks (internal; ``None`` =
    #: choose per call).
    fixed_grid: tuple[float, int] | None = None

    def _linear_slope(self, instrument: EuropeanInstrument, reference: float) -> float:
        """Slope ``alpha`` of the payoff at infinity (1 for calls, forwards and asset-or-nothing
        calls, 0 for bounded payoffs)."""
        far = 1e6 * reference
        return float(
            (instrument.payoff(np.array([2 * far]))[0] - instrument.payoff(np.array([far]))[0])
            / far
        )

    def _solve(self, instrument: Instrument, market: Market):
        """Solve on the grid; returns ``(g, s_grid, t_grid, alpha)``.

        For models whose prices are bounded as S -> infinity (``pde_upper_boundary ==
        "neumann"``, e.g. CEV with positive elasticity, a strict local martingale), the PDE
        prices the bounded part ``f(S) - alpha S`` with a zero-slope upper boundary and the
        caller adds ``alpha e^{-rT} E[S_T]`` from the model's closed form. Pricing the
        unbounded payoff directly would converge to the put-call-parity value instead.
        """
        coefficients = self.model.pde_coefficients(market)
        if coefficients is None:
            raise UnsupportedCombination(self, self.model, instrument, "model has no 1D PDE")
        if not isinstance(instrument, EuropeanInstrument):
            raise UnsupportedCombination(
                self, self.model, instrument, "only European payoffs are supported"
            )
        reference = self._reference(instrument, market)
        upper = getattr(self.model, "pde_upper_boundary", "linear")
        alpha = self._linear_slope(instrument, reference) if upper == "neumann" else 0.0

        def terminal(S):
            return instrument.payoff(S) - alpha * np.asarray(S)

        a, b, c = coefficients
        s_max, n_space = self._grid(a, reference, instrument.expiry, market)
        g, s_grid, t_grid = theta_method_pde_solver(
            a,
            b,
            c,
            terminal,
            s_min=0.0,
            s_max=s_max,
            t_max=instrument.expiry,
            M=n_space,
            N=self.N,
            theta=self.theta,
            rannacher_steps=self.rannacher_steps,
            smooth_terminal=True,
            absorbing_lower=self.model.pde_absorbing_zero,
            upper=upper,
        )
        return g, s_grid, t_grid, alpha

    def _grid(self, a, reference: float, expiry: float, market: Market) -> tuple[float, int]:
        """Upper grid edge and number of space steps (pinned when ``fixed_grid`` is set)."""
        if self.fixed_grid is not None:
            return self.fixed_grid
        upper = getattr(self.model, "pde_upper_boundary", "linear")
        if upper == "neumann":
            # Bounded prices flatten slowly: a zero-slope edge at 4x the reference biases the
            # gamma by ~0.5%. Widen to BOUNDED_DOMAIN_MULT x and keep the grid spacing.
            s_max = BOUNDED_DOMAIN_MULT * reference
            n_space = int(np.ceil(self.M * BOUNDED_DOMAIN_MULT / self.s_max_mult))
        else:
            s_max, n_space = self._s_max(a, reference, expiry, market), self.M
        return s_max, n_space

    def _bumped_value(self, instrument: Instrument, market: Market, param: str, x: float) -> float:
        # The grid edge depends on volatility, rates and expiry: pin it at the unbumped value so
        # a bump moves the price, not the grid (otherwise vega and rho are off by up to ~10%).
        if self.fixed_grid is None:
            a = self.model.pde_coefficients(market)[0]
            grid = self._grid(a, self._reference(instrument, market), instrument.expiry, market)
            pinned = dataclasses.replace(self, fixed_grid=grid)
            return pinned._bumped_value(instrument, market, param, x)
        return super()._bumped_value(instrument, market, param, x)

    @staticmethod
    def _reference(instrument: Instrument, market: Market) -> float:
        return max(
            market.spot,
            getattr(instrument, "strike", 0.0),
            getattr(instrument, "delivery_price", 0.0),
        )

    def _s_max(self, a, reference: float, expiry: float, market: Market) -> float:
        """Upper grid edge: ``n_std`` local-vol standard deviations above the reference
        level, capped at ``s_max_mult * reference``. Short expiries get a narrower, finer
        grid, which keeps grid greeks accurate."""
        local_vol = float(np.sqrt(2 * np.asarray(a(np.array([reference])))[0])) / reference
        drift = abs(market.rate - market.dividend_yield) * expiry
        width = reference * np.exp(drift + self.n_std * local_vol * np.sqrt(expiry))
        return float(min(self.s_max_mult * reference, width))

    def _linear_part(self, market: Market, expiry: float) -> float:
        """``e^{-rT} E[S_T]``, the value of receiving the underlying at expiry."""
        return market.discount(expiry) * self.model.expected_terminal(market, expiry)

    def price(self, instrument: Instrument, market: Market) -> PricingResult:
        g, s_grid, _, alpha = self._solve(instrument, market)
        value = float(np.interp(market.spot, s_grid, g[:, 0]))
        if alpha:
            value += alpha * self._linear_part(market, instrument.expiry)
        return PricingResult(value, method="pde")

    def _native_greek(self, name: str, instrument: Instrument, market: Market) -> float | None:
        if name not in ("delta", "gamma", "theta"):
            return None
        g, s_grid, t_grid, alpha = self._solve(instrument, market)
        if name == "theta":
            values = (g[:, 1] - g[:, 0]) / (t_grid[1] - t_grid[0])
        else:
            values = np.gradient(g[:, 0], s_grid)
            if name == "gamma":
                values = np.gradient(values, s_grid)
        greek = float(np.interp(market.spot, s_grid, values))
        if alpha:
            greek += alpha * self._linear_part_greek(name, market, instrument.expiry)
        return greek

    def _linear_part_greek(self, name: str, market: Market, expiry: float) -> float:
        """Delta, gamma or theta of ``e^{-rT} E[S_T]`` by central differences of its closed form."""
        S = market.spot
        if name == "theta":
            h = 1e-5 * max(1.0, expiry)
            up = self._linear_part(market, expiry + h)
            down = self._linear_part(market, expiry - h)
            return -(up - down) / (2 * h)
        h = (1e-4 if name == "delta" else 1e-3) * S
        up = self._linear_part(market.bumped(spot=S + h), expiry)
        down = self._linear_part(market.bumped(spot=S - h), expiry)
        if name == "delta":
            return (up - down) / (2 * h)
        return (up - 2 * self._linear_part(market, expiry) + down) / h**2
