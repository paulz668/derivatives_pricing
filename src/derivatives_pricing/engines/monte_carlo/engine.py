"""Monte Carlo pricing engine."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np

from ...instruments.barrier import BarrierOption
from ...instruments.base import (
    EuropeanInstrument,
    Instrument,
    Monitoring,
    PathDependentInstrument,
)
from ...market import Market
from ...models.base import Model
from ...processes.paths import Paths
from ..base import Engine, PricingResult, UnsupportedCombination
from .bridge import survival_probability
from .estimators import control_variate_estimate, mean_and_se


def time_grid(expiry: float, n_steps: int, *monitorings: Monitoring) -> np.ndarray:
    """Uniform grid on ``[0, expiry]`` joined with the fixing dates of every int monitoring.

    Fixings are ``expiry * k / m`` exactly as ``observation_columns`` computes them; uniform
    points within 1e-12 of a fixing are dropped so no near-duplicate steps appear.
    """
    uniform = np.linspace(0.0, expiry, n_steps + 1)
    counts = [m for m in monitorings if m != "continuous"]
    if not counts:
        return uniform
    fixings = np.unique(np.concatenate([expiry * np.arange(1, m + 1) / m for m in counts]))
    # Different fixing schedules can produce the same date up to rounding: keep one.
    fixings = fixings[np.concatenate([[True], np.diff(fixings) > 1e-12])]
    near_fixing = np.isclose(uniform[:, None], fixings[None, :], rtol=0.0, atol=1e-12).any(axis=1)
    return np.union1d(uniform[~near_fixing], fixings)


@dataclass(frozen=True)
class MonteCarloEngine(Engine):
    """Prices by simulating the model on a time grid and averaging discounted payoffs.

    ``scheme=None`` uses the model's first (preferred) scheme: ``"exact"`` where the model
    has one. ``seed=None`` draws one seed at construction and keeps it, so repeated calls (and the
    bumped prices behind greeks) reuse the same random numbers. With ``antithetic=True``
    every normal draw is paired with its negation and the standard error is computed on
    the pair means. ``control_variate`` is an instrument with a closed-form price under the
    same model (e.g. a European option for an arithmetic Asian), evaluated on the same paths.
    """

    model: Model
    n_paths: int = 100_000
    n_steps: int = 100
    scheme: str | None = None
    seed: int | None = None
    antithetic: bool = True
    control_variate: Instrument | None = None

    def __post_init__(self) -> None:
        if self.seed is None:
            object.__setattr__(self, "seed", int(np.random.SeedSequence().entropy))
        if self.scheme is None:
            object.__setattr__(self, "scheme", self.model.schemes[0])
        if self.n_paths < 2 or self.n_steps < 1:
            raise ValueError("need n_paths >= 2 and n_steps >= 1")
        if self.antithetic and self.n_paths % 2:
            raise ValueError(f"antithetic sampling needs an even n_paths, got {self.n_paths}")
        if self.scheme not in self.model.schemes:
            note = getattr(self.model, "scheme_note", "")
            raise UnsupportedCombination(
                self,
                self.model,
                None,
                f"scheme {self.scheme!r} not in {self.model.schemes}"
                + (f"; {note}" if note else ""),
            )

    def _spot_bump(self, greek: str, spot: float) -> float:
        # With common random numbers, a discontinuous payoff (digital, barrier) only changes
        # on the few paths whose terminal value moves across the discontinuity; a 1% bump
        # keeps enough of them to make delta and gamma stable at a small O(h^2) bias.
        return 1e-2 * spot

    def _bumped_value(self, instrument: Instrument, market: Market, param: str, x: float) -> float:
        # Theta bumps the expiry: the control variate must mature with the instrument.
        if param == "expiry" and self.control_variate is not None:
            control = dataclasses.replace(self.control_variate, expiry=x)
            engine = dataclasses.replace(self, control_variate=control)
            return engine._value(dataclasses.replace(instrument, expiry=x), market)
        return super()._bumped_value(instrument, market, param, x)

    def _normals(self, n_steps: int) -> np.ndarray:
        rng = np.random.default_rng(self.seed)
        shape = (self.n_paths, n_steps, self.model.factors(self.scheme))
        if not self.antithetic:
            return rng.standard_normal(shape)
        half = rng.standard_normal((self.n_paths // 2, *shape[1:]))
        return np.concatenate([half, -half])

    def simulate(self, instrument: Instrument, market: Market) -> Paths:
        """Paths on the grid this engine uses for ``instrument``."""
        monitorings = [getattr(instrument, "monitoring", "continuous")]
        if self.control_variate is not None:
            monitorings.append(getattr(self.control_variate, "monitoring", "continuous"))
        times = time_grid(instrument.expiry, self.n_steps, *monitorings)
        return self.model.simulate(market, times, self._normals(times.size - 1), self.scheme)

    def _payoffs(self, instrument: Instrument, paths: Paths) -> np.ndarray:
        if isinstance(instrument, BarrierOption) and instrument.monitoring == "continuous":
            return self._bridged_barrier_payoffs(instrument, paths)
        if isinstance(instrument, EuropeanInstrument):
            return instrument.payoff(paths.spot[:, -1])
        if isinstance(instrument, PathDependentInstrument):
            return instrument.payoff(paths.spot, paths.times)
        raise UnsupportedCombination(self, self.model, instrument, "unknown payoff type")

    @staticmethod
    def _bridged_barrier_payoffs(option: BarrierOption, paths: Paths) -> np.ndarray:
        """Expected payoff given each path, with the Brownian-bridge survival probability
        accounting for crossings between grid points."""
        survival = survival_probability(paths, option.barrier, option.direction)
        s_T = paths.spot[:, -1]
        sign = 1.0 if option.is_call else -1.0
        vanilla = np.maximum(sign * (s_T - option.strike), 0.0)
        alive = survival if option.knock == "out" else 1.0 - survival
        return alive * vanilla + (1.0 - alive) * option.rebate

    def price(self, instrument: Instrument, market: Market) -> PricingResult:
        control = self.control_variate
        if control is not None and not np.isclose(
            control.expiry, instrument.expiry, rtol=0.0, atol=1e-12
        ):
            raise ValueError(
                f"control variate expiry {control.expiry} differs from "
                f"instrument expiry {instrument.expiry}"
            )
        paths = self.simulate(instrument, market)
        discount = market.discount(instrument.expiry)
        discounted = discount * self._payoffs(instrument, paths)
        if control is None:
            value, std_error = mean_and_se(discounted, self.antithetic)
            return PricingResult(value, std_error, method=f"mc-{self.scheme}")
        from ..analytic import AnalyticEngine  # local import: analytic is optional here

        control_price = AnalyticEngine(self.model).price(control, market).value
        control_payoffs = discount * self._payoffs(control, paths)
        value, std_error = control_variate_estimate(
            discounted, control_payoffs, control_price, self.antithetic
        )
        return PricingResult(value, std_error, method=f"mc-{self.scheme}-cv")
