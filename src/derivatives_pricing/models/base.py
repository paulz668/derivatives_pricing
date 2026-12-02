"""Model base class: a model holds dynamics parameters only (no market data)."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import ClassVar

import numpy as np

from ..market import Market
from ..processes.paths import Paths

Coefficient = Callable[..., object]


class Model:
    """Base class for pricing models. Concrete models are frozen dataclasses."""

    #: Name of the field that ``vega`` differentiates with respect to (``None``: no vega).
    vol_param: ClassVar[str | None] = None
    #: Whether the PDE's lower boundary (S = 0) is absorbing rather than degenerate.
    pde_absorbing_zero: ClassVar[bool] = False
    #: PDE upper boundary: "linear" (prices grow linearly in S) or "neumann" (bounded prices).
    pde_upper_boundary: ClassVar[str] = "linear"
    #: Number of independent Brownian drivers the model's simulation consumes.
    n_factors: ClassVar[int] = 1
    #: Discretisation schemes ``simulate`` supports.
    schemes: ClassVar[tuple[str, ...]] = ()

    def pde_coefficients(
        self, market: Market
    ) -> tuple[Coefficient, Coefficient, Coefficient] | None:
        """Coefficients ``(a, b, c)`` of ``g_t + a g_SS + b g_S + c g = 0``, or ``None``."""
        return None

    def default_bump(self, param: str) -> float | None:
        """Bump size for finite-difference sensitivities to ``param``, or ``None`` for the
        engine's default."""
        return None

    def expected_terminal(self, market: Market, T: float) -> float:
        """``E[S_T]`` under the risk-neutral measure: the forward, for martingale models."""
        return float(market.spot * np.exp((market.rate - market.dividend_yield) * T))

    def factors(self, scheme: str) -> int:
        """Independent standard normals per time step that ``simulate`` needs for ``scheme``."""
        return self.n_factors

    def simulate(
        self, market: Market, times: np.ndarray, normals: np.ndarray, scheme: str
    ) -> Paths:
        """Simulate paths on ``times`` from standard normals of shape
        ``(n_paths, len(times) - 1, factors(scheme))``."""
        raise NotImplementedError(f"{type(self).__name__} does not support simulation")

    def bumped(self, **changes: float) -> Model:
        """Return a copy with the given parameters replaced."""
        return dataclasses.replace(self, **changes)
