"""Registry of closed-form prices and greeks keyed on (model type, instrument type)."""

from __future__ import annotations

from collections.abc import Callable

from ...instruments.base import Instrument
from ...market import Market
from ...models.base import Model

Formula = Callable[[Model, Instrument, Market], float]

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
    for model_type in type(model).__mro__:
        fn = _GREEKS.get((model_type, type(instrument), name))
        if fn is not None:
            return fn
    return None
