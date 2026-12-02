"""Engine base class with shared greeks and bump-and-reprice sensitivities."""

from __future__ import annotations

import dataclasses
from abc import ABC, abstractmethod
from dataclasses import dataclass

from ..instruments.base import Instrument
from ..market import Market
from ..models.base import Model

GREEKS = ("delta", "gamma", "vega", "theta", "rho", "epsilon")

_MARKET_FIELDS = {f.name for f in dataclasses.fields(Market)}


@dataclass(frozen=True)
class PricingResult:
    """A price, with its Monte Carlo standard error where applicable."""

    value: float
    std_error: float | None = None
    method: str = ""

    def __float__(self) -> float:
        return float(self.value)


class UnsupportedCombination(TypeError):
    """The engine cannot price this instrument under this model."""

    def __init__(self, engine: object, model: object, instrument: object, detail: str = ""):
        if instrument is None:
            message = f"{type(engine).__name__} cannot use {type(model).__name__}"
        else:
            message = (
                f"{type(engine).__name__} cannot price {type(instrument).__name__} "
                f"under {type(model).__name__}"
            )
        super().__init__(f"{message}: {detail}" if detail else message)


class Engine(ABC):
    """A pricing method. Concrete engines are frozen dataclasses with a ``model`` field."""

    model: Model

    @abstractmethod
    def price(self, instrument: Instrument, market: Market) -> PricingResult:
        """Price ``instrument`` today in ``market``."""

    def _native_greek(self, name: str, instrument: Instrument, market: Market) -> float | None:
        """Engine-specific greek, or ``None`` to fall back to bump-and-reprice."""
        return None

    def with_model(self, model: Model) -> Engine:
        return dataclasses.replace(self, model=model)

    def _value(self, instrument: Instrument, market: Market) -> float:
        return float(self.price(instrument, market).value)

    def _bumped_value(self, instrument: Instrument, market: Market, param: str, x: float) -> float:
        if param in _MARKET_FIELDS:
            return self._value(instrument, market.bumped(**{param: x}))
        if param == "expiry":
            return self._value(dataclasses.replace(instrument, expiry=x), market)
        return self.with_model(self.model.bumped(**{param: x}))._value(instrument, market)

    def _current(self, instrument: Instrument, market: Market, param: str) -> float:
        if param in _MARKET_FIELDS:
            return getattr(market, param)
        if param == "expiry":
            return instrument.expiry
        if dataclasses.is_dataclass(self.model) and param in {
            f.name for f in dataclasses.fields(self.model)
        }:
            return getattr(self.model, param)
        raise ValueError(
            f"unknown parameter {param!r}: not a Market field, 'expiry', "
            f"or a {type(self.model).__name__} parameter"
        )

    def sensitivity(
        self, instrument: Instrument, market: Market, param: str, h: float | None = None
    ) -> float:
        """Central-difference derivative of the price with respect to ``param``."""
        x = self._current(instrument, market, param)
        if h is None:
            h = self.model.default_bump(param)
        if h is None:
            h = self._spot_bump("delta", x) if param == "spot" else 1e-5 * max(1.0, abs(x))
        up = self._bumped_value(instrument, market, param, x + h)
        down = self._bumped_value(instrument, market, param, x - h)
        return (up - down) / (2 * h)

    def _spot_bump(self, greek: str, spot: float) -> float:
        """Spot bump size for bump-and-reprice delta and gamma."""
        return (1e-4 if greek == "delta" else 1e-3) * spot

    def _bumped_greek(self, name: str, instrument: Instrument, market: Market) -> float:
        if name == "delta":
            return self.sensitivity(instrument, market, "spot")
        if name == "gamma":
            S = market.spot
            h = self._spot_bump("gamma", S)
            up = self._value(instrument, market.bumped(spot=S + h))
            mid = self._value(instrument, market)
            down = self._value(instrument, market.bumped(spot=S - h))
            return (up - 2 * mid + down) / h**2
        if name == "vega":
            if self.model.vol_param is None:
                raise UnsupportedCombination(
                    self, self.model, instrument, "vega is undefined; use sensitivity()"
                )
            return self.sensitivity(instrument, market, self.model.vol_param)
        if name == "theta":
            return -self.sensitivity(instrument, market, "expiry")
        if name == "rho":
            return self.sensitivity(instrument, market, "rate")
        if name == "epsilon":
            return self.sensitivity(instrument, market, "dividend_yield")
        raise ValueError(f"unknown greek {name!r}; choose from {GREEKS}")

    def greeks(
        self, instrument: Instrument, market: Market, which: tuple[str, ...] | None = None
    ) -> dict[str, float]:
        """Greeks by name; theta is calendar-time dV/dt per year.

        ``which=None`` means every greek the model defines: vega is left out for models
        without a single volatility parameter (Heston); asking for it explicitly raises.
        """
        if which is None:
            which = tuple(g for g in GREEKS if g != "vega" or self.model.vol_param is not None)
        result = {}
        for name in which:
            native = self._native_greek(name, instrument, market)
            result[name] = (
                float(native)
                if native is not None
                else self._bumped_greek(name, instrument, market)
            )
        return result
