"""CEV closed form for European options (Schroder, 1989), in Hull's notation.

For ``dS = (r - q) S dt + delta S^beta dW`` with ``beta < 1`` and absorption at zero::

    v = delta^2 / (2 (r - q)(1 - beta)) (exp(2 (r - q)(1 - beta) T) - 1)   (delta^2 T if r = q)
    a = K^{2(1-beta)} / ((1 - beta)^2 v)
    b = 1 / (1 - beta)
    c = (S e^{(r-q) T})^{2(1-beta)} / ((1 - beta)^2 v)
    call = S e^{-qT} (1 - chi2(a; b + 2, c)) - K e^{-rT} chi2(c; b, a)
    put  = K e^{-rT} (1 - chi2(c; b, a)) - S e^{-qT} chi2(a; b + 2, c)

where ``chi2(z; k, lam)`` is the noncentral chi-square CDF with ``k`` degrees of freedom
and noncentrality ``lam``. ``v`` is the variance scale of ``S^{2(1-beta)}`` measured at the
forward: the driftless process run for ``tau = (1 - e^{-2(r-q)(1-beta)T}) / (2(r-q)(1-beta))``
and scaled by ``e^{2(r-q)(1-beta)T}`` (see ``CEV._exact_step``).
"""

from __future__ import annotations

import numpy as np
from scipy.stats import ncx2

from ...instruments.vanilla import EuropeanOption
from ...market import Market
from ...models.cev import CEV
from .registry import register_price


@register_price(CEV, EuropeanOption)
def cev_european_price(model: CEV, option: EuropeanOption, market: Market) -> float:
    S, K, T = market.spot, option.strike, option.expiry
    r, q, delta, beta = market.rate, market.dividend_yield, model.scale, model.elasticity
    k = 1.0 - beta
    rate = 2.0 * (r - q) * k
    # (exp(rate T) - 1) / rate, stable as r - q -> 0
    v = delta**2 / 2.0 * (2.0 * T if abs(rate) < 1e-12 else 2.0 * np.expm1(rate * T) / rate)
    a = K ** (2 * k) / (k**2 * v)
    b = 1.0 / k
    c = (S * np.exp((r - q) * T)) ** (2 * k) / (k**2 * v)
    asset_term = S * np.exp(-q * T)
    cash_term = K * np.exp(-r * T)
    if option.is_call:
        return asset_term * ncx2.sf(a, b + 2, c) - cash_term * ncx2.cdf(c, b, a)
    return cash_term * ncx2.sf(c, b, a) - asset_term * ncx2.cdf(a, b + 2, c)
