"""Model-independent closed forms for forward contracts (registered for every model)."""

from __future__ import annotations

import numpy as np

from ...instruments.vanilla import Forward
from ...market import Market
from ...models.base import Model
from .registry import register_greek, register_price


def _terms(forward: Forward, market: Market):
    T = forward.expiry
    S, F, r, q = market.spot, forward.delivery_price, market.rate, market.dividend_yield
    return S, F, T, r, q


@register_price(Model, Forward)
def forward_price(model: Model, forward: Forward, market: Market) -> float:
    S, F, T, r, q = _terms(forward, market)
    return S * np.exp(-q * T) - F * np.exp(-r * T)


@register_greek(Model, Forward, "delta")
def forward_delta(model: Model, forward: Forward, market: Market) -> float:
    S, F, T, r, q = _terms(forward, market)
    return np.exp(-q * T)


@register_greek(Model, Forward, "gamma")
@register_greek(Model, Forward, "vega")
def forward_zero(model: Model, forward: Forward, market: Market) -> float:
    return 0.0


@register_greek(Model, Forward, "theta")
def forward_theta(model: Model, forward: Forward, market: Market) -> float:
    S, F, T, r, q = _terms(forward, market)
    return q * S * np.exp(-q * T) - r * F * np.exp(-r * T)


@register_greek(Model, Forward, "rho")
def forward_rho(model: Model, forward: Forward, market: Market) -> float:
    S, F, T, r, q = _terms(forward, market)
    return T * F * np.exp(-r * T)


@register_greek(Model, Forward, "epsilon")
def forward_epsilon(model: Model, forward: Forward, market: Market) -> float:
    S, F, T, r, q = _terms(forward, market)
    return -T * S * np.exp(-q * T)
