"""Black-Scholes closed forms for European and binary options.

All greeks use the library conventions: theta is calendar-time dV/dt per year,
rho is dV/dr, epsilon is dV/dq, vega is dV/dsigma. ``s = +1`` for calls, ``-1`` for puts.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from ...instruments.binary import AssetOrNothingOption, CashOrNothingOption
from ...instruments.vanilla import EuropeanOption
from ...market import Market
from ...models.black_scholes import BlackScholes
from .registry import register_greek, register_price

N, phi = norm.cdf, norm.pdf


def d1_d2(S: float, K: float, T: float, r: float, q: float, sigma: float) -> tuple[float, float]:
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    return d1, d1 - sigma * np.sqrt(T)


def _terms(model: BlackScholes, option, market: Market):
    S, K, T = market.spot, option.strike, option.expiry
    r, q, sigma = market.rate, market.dividend_yield, model.sigma
    d1, d2 = d1_d2(S, K, T, r, q, sigma)
    s = 1.0 if option.is_call else -1.0
    return S, K, T, r, q, sigma, d1, d2, s


# European options -------------------------------------------------------------------------


@register_price(BlackScholes, EuropeanOption)
def european_price(model, option, market):
    S, K, T, r, q, sigma, d1, d2, s = _terms(model, option, market)
    return s * (S * np.exp(-q * T) * N(s * d1) - K * np.exp(-r * T) * N(s * d2))


@register_greek(BlackScholes, EuropeanOption, "delta")
def european_delta(model, option, market):
    S, K, T, r, q, sigma, d1, d2, s = _terms(model, option, market)
    return s * np.exp(-q * T) * N(s * d1)


@register_greek(BlackScholes, EuropeanOption, "gamma")
def european_gamma(model, option, market):
    S, K, T, r, q, sigma, d1, d2, s = _terms(model, option, market)
    return np.exp(-q * T) * phi(d1) / (S * sigma * np.sqrt(T))


@register_greek(BlackScholes, EuropeanOption, "vega")
def european_vega(model, option, market):
    S, K, T, r, q, sigma, d1, d2, s = _terms(model, option, market)
    return S * np.exp(-q * T) * phi(d1) * np.sqrt(T)


@register_greek(BlackScholes, EuropeanOption, "theta")
def european_theta(model, option, market):
    S, K, T, r, q, sigma, d1, d2, s = _terms(model, option, market)
    return (
        -S * np.exp(-q * T) * phi(d1) * sigma / (2 * np.sqrt(T))
        + s * q * S * np.exp(-q * T) * N(s * d1)
        - s * r * K * np.exp(-r * T) * N(s * d2)
    )


@register_greek(BlackScholes, EuropeanOption, "rho")
def european_rho(model, option, market):
    S, K, T, r, q, sigma, d1, d2, s = _terms(model, option, market)
    return s * K * T * np.exp(-r * T) * N(s * d2)


@register_greek(BlackScholes, EuropeanOption, "epsilon")
def european_epsilon(model, option, market):
    S, K, T, r, q, sigma, d1, d2, s = _terms(model, option, market)
    return -s * S * T * np.exp(-q * T) * N(s * d1)


# Cash-or-nothing binaries -----------------------------------------------------------------


@register_price(BlackScholes, CashOrNothingOption)
def cash_price(model, option, market):
    S, K, T, r, q, sigma, d1, d2, s = _terms(model, option, market)
    return option.payout * np.exp(-r * T) * N(s * d2)


@register_greek(BlackScholes, CashOrNothingOption, "delta")
def cash_delta(model, option, market):
    S, K, T, r, q, sigma, d1, d2, s = _terms(model, option, market)
    return s * option.payout * np.exp(-r * T) * phi(d2) / (S * sigma * np.sqrt(T))


@register_greek(BlackScholes, CashOrNothingOption, "gamma")
def cash_gamma(model, option, market):
    S, K, T, r, q, sigma, d1, d2, s = _terms(model, option, market)
    return -s * option.payout * np.exp(-r * T) * phi(d2) * d1 / (S**2 * sigma**2 * T)


@register_greek(BlackScholes, CashOrNothingOption, "vega")
def cash_vega(model, option, market):
    S, K, T, r, q, sigma, d1, d2, s = _terms(model, option, market)
    return -s * option.payout * np.exp(-r * T) * phi(d2) * d1 / sigma


@register_greek(BlackScholes, CashOrNothingOption, "theta")
def cash_theta(model, option, market):
    S, K, T, r, q, sigma, d1, d2, s = _terms(model, option, market)
    drift_term = np.log(S / K) - (r - q - 0.5 * sigma**2) * T
    return (
        option.payout
        * np.exp(-r * T)
        * (r * N(s * d2) + s * phi(d2) * drift_term / (2 * sigma * T**1.5))
    )


@register_greek(BlackScholes, CashOrNothingOption, "rho")
def cash_rho(model, option, market):
    S, K, T, r, q, sigma, d1, d2, s = _terms(model, option, market)
    return (
        option.payout * np.exp(-r * T) * (-T * N(s * d2) + s * phi(d2) * np.sqrt(T) / sigma)
    )


@register_greek(BlackScholes, CashOrNothingOption, "epsilon")
def cash_epsilon(model, option, market):
    S, K, T, r, q, sigma, d1, d2, s = _terms(model, option, market)
    return -s * option.payout * np.exp(-r * T) * phi(d2) * np.sqrt(T) / sigma


# Asset-or-nothing binaries ----------------------------------------------------------------


@register_price(BlackScholes, AssetOrNothingOption)
def asset_price(model, option, market):
    S, K, T, r, q, sigma, d1, d2, s = _terms(model, option, market)
    return S * np.exp(-q * T) * N(s * d1)


@register_greek(BlackScholes, AssetOrNothingOption, "delta")
def asset_delta(model, option, market):
    S, K, T, r, q, sigma, d1, d2, s = _terms(model, option, market)
    return np.exp(-q * T) * (N(s * d1) + s * phi(d1) / (sigma * np.sqrt(T)))


@register_greek(BlackScholes, AssetOrNothingOption, "gamma")
def asset_gamma(model, option, market):
    S, K, T, r, q, sigma, d1, d2, s = _terms(model, option, market)
    return -s * np.exp(-q * T) * phi(d1) * d2 / (S * sigma**2 * T)


@register_greek(BlackScholes, AssetOrNothingOption, "vega")
def asset_vega(model, option, market):
    S, K, T, r, q, sigma, d1, d2, s = _terms(model, option, market)
    return -s * S * np.exp(-q * T) * phi(d1) * d2 / sigma


@register_greek(BlackScholes, AssetOrNothingOption, "theta")
def asset_theta(model, option, market):
    S, K, T, r, q, sigma, d1, d2, s = _terms(model, option, market)
    drift_term = np.log(S / K) - (r - q + 0.5 * sigma**2) * T
    return (
        S * np.exp(-q * T) * (q * N(s * d1) + s * phi(d1) * drift_term / (2 * sigma * T**1.5))
    )


@register_greek(BlackScholes, AssetOrNothingOption, "rho")
def asset_rho(model, option, market):
    S, K, T, r, q, sigma, d1, d2, s = _terms(model, option, market)
    return s * S * np.exp(-q * T) * phi(d1) * np.sqrt(T) / sigma


@register_greek(BlackScholes, AssetOrNothingOption, "epsilon")
def asset_epsilon(model, option, market):
    S, K, T, r, q, sigma, d1, d2, s = _terms(model, option, market)
    return S * np.exp(-q * T) * (-s * phi(d1) * np.sqrt(T) / sigma - T * N(s * d1))
