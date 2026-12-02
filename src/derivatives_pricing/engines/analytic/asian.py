"""Black-Scholes closed form for fixed-strike geometric Asian options.

The log of the geometric average of a geometric Brownian motion is normal. With fixing
times ``t_i = i T / n`` (or the whole interval for continuous monitoring)::

    ln G ~ N(ln S + (r - q - sigma^2 / 2) m, v)
    continuous: m = T / 2,              v = sigma^2 T / 3
    n fixings:  m = T (n + 1) / (2 n),  v = sigma^2 T (n + 1)(2 n + 1) / (6 n^2)

and the option is a Black-type formula on ``G`` (Kemna & Vorst, 1990).
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from ...instruments.asian import AsianOption
from ...market import Market
from ...models.black_scholes import BlackScholes
from .registry import UnsupportedTerms, register_price


def geometric_average_moments(model: BlackScholes, option: AsianOption, market: Market):
    """Mean and variance of ``ln G`` under the risk-neutral measure."""
    T, sigma = option.expiry, model.sigma
    if option.monitoring == "continuous":
        mean_time, var_factor = T / 2, 1 / 3
    else:
        n = option.monitoring
        mean_time, var_factor = T * (n + 1) / (2 * n), (n + 1) * (2 * n + 1) / (6 * n**2)
    drift = market.rate - market.dividend_yield - 0.5 * sigma**2
    return np.log(market.spot) + drift * mean_time, sigma**2 * T * var_factor


@register_price(BlackScholes, AsianOption)
def geometric_asian_price(model: BlackScholes, option: AsianOption, market: Market) -> float:
    if option.average != "geometric":
        raise UnsupportedTerms("closed form covers geometric averages only, not arithmetic")
    if option.strike is None:
        raise UnsupportedTerms("closed form covers fixed strikes only, not floating")
    mean, variance = geometric_average_moments(model, option, market)
    forward = np.exp(mean + 0.5 * variance)
    K, std = option.strike, np.sqrt(variance)
    d1 = (np.log(forward / K) + 0.5 * variance) / std
    d2 = d1 - std
    s = 1.0 if option.is_call else -1.0
    discount = market.discount(option.expiry)
    return discount * s * (forward * norm.cdf(s * d1) - K * norm.cdf(s * d2))
