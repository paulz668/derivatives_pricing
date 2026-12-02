"""Closed-form pricing engine."""

from __future__ import annotations

from dataclasses import dataclass

from ...instruments.base import Instrument
from ...market import Market
from ...models.base import Model
from ..base import Engine, PricingResult, UnsupportedCombination
from .registry import UnsupportedTerms, lookup_greek, lookup_price


@dataclass(frozen=True)
class AnalyticEngine(Engine):
    """Prices with registered closed-form formulas; greeks fall back to bumping."""

    model: Model

    def price(self, instrument: Instrument, market: Market) -> PricingResult:
        fn = lookup_price(self.model, instrument)
        if fn is None:
            raise UnsupportedCombination(self, self.model, instrument, "no closed form registered")
        try:
            value = fn(self.model, instrument, market)
        except UnsupportedTerms as error:
            raise UnsupportedCombination(self, self.model, instrument, str(error)) from None
        if isinstance(value, PricingResult):
            return value
        return PricingResult(float(value), method="analytic")

    def _native_greek(self, name: str, instrument: Instrument, market: Market) -> float | None:
        fn = lookup_greek(self.model, instrument, name)
        if fn is None:
            return None
        try:
            return fn(self.model, instrument, market)
        except UnsupportedTerms as error:
            raise UnsupportedCombination(self, self.model, instrument, str(error)) from None
