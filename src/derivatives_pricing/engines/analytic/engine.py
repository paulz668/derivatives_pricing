"""Closed-form pricing engine."""

from __future__ import annotations

from dataclasses import dataclass

from ...instruments.base import Instrument
from ...market import Market
from ...models.base import Model
from ..base import Engine, PricingResult, UnsupportedCombination
from .registry import lookup_greek, lookup_price


@dataclass(frozen=True)
class AnalyticEngine(Engine):
    """Prices with registered closed-form formulas; greeks fall back to bumping."""

    model: Model

    def price(self, instrument: Instrument, market: Market) -> PricingResult:
        fn = lookup_price(self.model, instrument)
        if fn is None:
            raise UnsupportedCombination(self, self.model, instrument, "no closed form registered")
        return PricingResult(float(fn(self.model, instrument, market)), method="analytic")

    def _native_greek(self, name: str, instrument: Instrument, market: Market) -> float | None:
        fn = lookup_greek(self.model, instrument, name)
        return None if fn is None else fn(self.model, instrument, market)
