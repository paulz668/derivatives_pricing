"""Black-Scholes closed forms for single-barrier options (Reiner & Rubinstein, 1991).

Notation follows Haug (2007): cost of carry ``b = r - q``, ``phi = +1`` for calls and
``-1`` for puts, ``eta = +1`` for down and ``-1`` for up barriers. The knock-out value is
assembled from the terms ``A``-``D``; the knock-in value follows from in-out parity, so
parity holds by construction. The rebate is paid at expiry in both cases (the library's
``BarrierOption`` convention), so it is ``R e^{-rT}`` times the probability of being
knocked out (out) or never knocked in (in).

With discrete monitoring (``monitoring = m`` fixings) the continuous formula is applied to
the barrier shifted by the Broadie-Glasserman-Kou (1997) continuity correction,
``H exp(+-0.5826 sigma sqrt(T / m))`` — an approximation, reported as "analytic-bgk". Its
error shrinks as ``m`` grows; with few fixings it can be several percent when the payoff is
large near the barrier (up-and-out calls, down-and-out puts: ~5% at m = 12, ~1% at m = 250
in the test suite's example). It is also unreliable when spot is within about one step's
standard deviation of the barrier (~30% error one percent from it with 12 fixings), and
undefined when spot is already beyond it (raises).
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from ...instruments.barrier import BarrierOption
from ...instruments.vanilla import EuropeanOption
from ...market import Market
from ...models.black_scholes import BlackScholes
from ..base import PricingResult
from .black_scholes import european_price
from .registry import UnsupportedTerms, register_price

BGK_BETA = 0.5826  # -zeta(1/2) / sqrt(2 pi)


def _knock_out_without_rebate(S, K, H, T, r, b, sigma, is_call, direction):
    phi = 1.0 if is_call else -1.0
    eta = 1.0 if direction == "down" else -1.0
    s = sigma * np.sqrt(T)
    mu = (b - 0.5 * sigma**2) / sigma**2
    x1 = np.log(S / K) / s + (1 + mu) * s
    x2 = np.log(S / H) / s + (1 + mu) * s
    y1 = np.log(H**2 / (S * K)) / s + (1 + mu) * s
    y2 = np.log(H / S) / s + (1 + mu) * s
    carry, discount = np.exp((b - r) * T), np.exp(-r * T)

    def vanilla_term(x):
        return phi * S * carry * norm.cdf(phi * x) - phi * K * discount * norm.cdf(
            phi * x - phi * s
        )

    def reflected_term(y):
        return phi * S * carry * (H / S) ** (2 * (mu + 1)) * norm.cdf(
            eta * y
        ) - phi * K * discount * (H / S) ** (2 * mu) * norm.cdf(eta * y - eta * s)

    A, B, C, D = vanilla_term(x1), vanilla_term(x2), reflected_term(y1), reflected_term(y2)
    survival = norm.cdf(eta * x2 - eta * s) - (H / S) ** (2 * mu) * norm.cdf(eta * y2 - eta * s)
    high_strike = K >= H
    table = {
        ("down", True): A - C if high_strike else B - D,
        ("up", True): 0.0 if high_strike else A - B + C - D,
        ("down", False): A - B + C - D if high_strike else 0.0,
        ("up", False): B - D if high_strike else A - C,
    }
    return table[(direction, is_call)], survival


@register_price(BlackScholes, BarrierOption)
def barrier_price(model: BlackScholes, option: BarrierOption, market: Market) -> PricingResult:
    S, K, T = market.spot, option.strike, option.expiry
    r, q, sigma = market.rate, market.dividend_yield, model.sigma
    H, method = option.barrier, "analytic"
    if option.monitoring != "continuous":
        beyond = S >= H if option.direction == "up" else S <= H
        if beyond:
            raise UnsupportedTerms(
                "spot is beyond the barrier: with discrete fixings in (0, T] the option is not "
                "knocked yet, and the BGK approximation does not cover this case"
            )
        shift = BGK_BETA * sigma * np.sqrt(T / option.monitoring)
        H = H * np.exp(shift if option.direction == "up" else -shift)
        method = "analytic-bgk"
    vanilla = european_price(model, EuropeanOption(K, T, option.is_call), market)
    rebate = option.rebate * np.exp(-r * T)
    breached = S >= H if option.direction == "up" else S <= H
    if breached:
        value = rebate if option.knock == "out" else vanilla
        return PricingResult(float(value), method=method)
    knock_out, survival = _knock_out_without_rebate(
        S, K, H, T, r, r - q, sigma, option.is_call, option.direction
    )
    if option.knock == "out":
        value = knock_out + rebate * (1.0 - survival)
    else:
        value = vanilla - knock_out + rebate * survival
    # Knock-in = vanilla - knock-out can round to a tiny negative (e.g. -5e-181).
    return PricingResult(max(float(value), 0.0), method=method)
