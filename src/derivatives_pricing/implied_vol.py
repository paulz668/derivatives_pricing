"""Black-Scholes implied volatility."""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from .engines.analytic import AnalyticEngine
from .instruments.vanilla import EuropeanOption
from .market import Market
from .models.black_scholes import BlackScholes


def implied_volatility(
    price: float,
    option: EuropeanOption,
    market: Market,
    bounds: tuple[float, float] = (1e-6, 5.0),
) -> float:
    """The Black-Scholes volatility that reproduces ``price`` for ``option``.

    Raises ``ValueError`` when the price lies outside the no-arbitrage bounds
    ``(max(+-(S e^{-qT} - K e^{-rT}), 0), S e^{-qT} or K e^{-rT})``, when the volatility is
    outside ``bounds``, or when it is not identifiable because the price barely depends on
    volatility (vega below ``1e-8 * S``: deep in or out of the money, very short expiries).
    """
    S, K, T = market.spot, option.strike, option.expiry
    asset, cash = S * np.exp(-market.dividend_yield * T), K * np.exp(-market.rate * T)
    intrinsic = max(asset - cash if option.is_call else cash - asset, 0.0)
    upper = asset if option.is_call else cash
    tolerance = 1e-12 * max(S, K)
    if not (intrinsic - tolerance <= price <= upper + tolerance):
        raise ValueError(
            f"price {price} outside the no-arbitrage bounds ({intrinsic:.6g}, {upper:.6g})"
        )

    def bs_price(sigma: float) -> float:
        return AnalyticEngine(BlackScholes(sigma)).price(option, market).value

    def vega(sigma: float) -> float:
        greeks = AnalyticEngine(BlackScholes(sigma)).greeks(option, market, which=("vega",))
        return greeks["vega"]

    low, high = bounds
    below, above = bs_price(low) - price, bs_price(high) - price
    if above < 0:
        raise ValueError(f"implied volatility above {high}: outside the search bounds")
    if below > 0:
        raise ValueError(
            "implied volatility not identifiable: the price is indistinguishable from the "
            f"zero-volatility value (below {low})"
        )
    sigma = brentq(lambda s: bs_price(s) - price, low, high, xtol=1e-12, rtol=1e-12)
    if vega(sigma) < 1e-8 * S:
        raise ValueError(
            "implied volatility not identifiable: the price barely depends on volatility "
            f"(vega {vega(sigma):.2e})"
        )
    return float(sigma)
