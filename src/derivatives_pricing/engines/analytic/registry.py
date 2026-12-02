"""Registry of closed-form prices and greeks keyed on (model type, instrument type)."""

from __future__ import annotations

from collections.abc import Callable

from ...instruments.base import Instrument
from ...market import Market
from ...models.base import Model

Formula = Callable[[Model, Instrument, Market], float]


class UnsupportedTerms(Exception):
    """Raised by a registered formula that does not cover these instrument terms
    (e.g. a floating-strike Asian); the engine reports it as UnsupportedCombination."""


_PRICES: dict[tuple[type, type], Formula] = {}
_GREEKS: dict[tuple[type, type, str], Formula] = {}


def register_price(model_type: type, instrument_type: type) -> Callable[[Formula], Formula]:
    def decorator(fn: Formula) -> Formula:
        _PRICES[(model_type, instrument_type)] = fn
        return fn

    return decorator


def register_greek(
    model_type: type, instrument_type: type, name: str
) -> Callable[[Formula], Formula]:
    def decorator(fn: Formula) -> Formula:
        _GREEKS[(model_type, instrument_type, name)] = fn
        return fn

    return decorator


def lookup_price(model: Model, instrument: Instrument) -> Formula | None:
    """Most specific registered price formula (walking the model's MRO), or ``None``."""
    for model_type in type(model).__mro__:
        fn = _PRICES.get((model_type, type(instrument)))
        if fn is not None:
            return fn
    return None


def lookup_greek(model: Model, instrument: Instrument, name: str) -> Formula | None:
    """Closed-form greek registered for the same model class that supplies the price, so a
    model that overrides a generic price formula never inherits the generic greeks."""
    for model_type in type(model).__mro__:
        if (model_type, type(instrument)) in _PRICES:
            return _GREEKS.get((model_type, type(instrument), name))
    return None
