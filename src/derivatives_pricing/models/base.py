"""Model base class: a model holds dynamics parameters only (no market data)."""

from __future__ import annotations

import dataclasses
from abc import ABC
from collections.abc import Callable
from typing import ClassVar

from ..market import Market

Coefficient = Callable[..., object]


class Model(ABC):
    """Base class for pricing models. Concrete models are frozen dataclasses."""

    #: Name of the field that ``vega`` differentiates with respect to (``None``: no vega).
    vol_param: ClassVar[str | None] = None

    def pde_coefficients(
        self, market: Market
    ) -> tuple[Coefficient, Coefficient, Coefficient] | None:
        """Coefficients ``(a, b, c)`` of ``g_t + a g_SS + b g_S + c g = 0``, or ``None``."""
        return None

    def bumped(self, **changes: float) -> Model:
        """Return a copy with the given parameters replaced."""
        return dataclasses.replace(self, **changes)
