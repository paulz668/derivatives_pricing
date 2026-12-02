"""Heston closed form for European options via the characteristic function.

The characteristic function of ``ln S_T`` uses the formulation of Albrecher, Mayer,
Schoutens & Tistaert (2007), "The little Heston trap", which stays continuous in ``u``
(no complex-logarithm branch jumps)::

    beta = kappa - rho xi i u
    d    = sqrt(beta^2 + xi^2 (i u + u^2))
    g    = (beta - d) / (beta + d)
    C    = kappa theta / xi^2 ((beta - d) T - 2 ln((1 - g e^{-dT}) / (1 - g)))
    D    = (beta - d) / xi^2 (1 - e^{-dT}) / (1 - g e^{-dT})
    phi  = exp(i u (ln S + (r - q) T) + C + D v0)

Prices follow from Gil-Pelaez inversion: ``call = S e^{-qT} P1 - K e^{-rT} P2`` with
``P1, P2`` the exercise probabilities under the share and money-market measures.
"""

from __future__ import annotations

import warnings

import numpy as np
from scipy.integrate import IntegrationWarning, quad

from ...instruments.vanilla import EuropeanOption
from ...market import Market
from ...models.heston import Heston
from .registry import register_price


def heston_characteristic_function(u, model: Heston, market: Market, T: float):
    """``E[exp(i u ln S_T)]`` under the risk-neutral measure."""
    u = np.asarray(u, dtype=complex)
    kappa, theta, xi, rho, v0 = model.kappa, model.theta, model.xi, model.rho, model.v0
    beta = kappa - rho * xi * 1j * u
    d = np.sqrt(beta**2 + xi**2 * (1j * u + u**2))
    g = (beta - d) / (beta + d)
    decay = np.exp(-d * T)
    C = kappa * theta / xi**2 * ((beta - d) * T - 2 * np.log((1 - g * decay) / (1 - g)))
    D = (beta - d) / xi**2 * (1 - decay) / (1 - g * decay)
    drift = np.log(market.spot) + (market.rate - market.dividend_yield) * T
    return np.exp(1j * u * drift + C + D * v0)


def _exercise_probability(integrand) -> float:
    # Tight tolerances first: the probability is multiplied by the strike, so quad's default
    # absolute tolerance (~1.5e-8) would allow price errors of ~1e-6. When round-off makes
    # them unreachable (e.g. vol-of-vol -> 0, where kappa theta / xi^2 is huge), fall back to
    # standard tolerances; any warning from that attempt is left visible.
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", IntegrationWarning)
            value, _ = quad(integrand, 0.0, np.inf, limit=500, epsabs=1e-13, epsrel=1e-11)
    except IntegrationWarning:
        value, _ = quad(integrand, 0.0, np.inf, limit=500, epsabs=1e-10, epsrel=1e-8)
    return 0.5 + value / np.pi


@register_price(Heston, EuropeanOption)
def heston_european_price(model: Heston, option: EuropeanOption, market: Market) -> float:
    S, K, T = market.spot, option.strike, option.expiry
    log_k = np.log(K)
    forward = S * np.exp((market.rate - market.dividend_yield) * T)  # phi(-i)

    def share_integrand(u):
        phi = heston_characteristic_function(u - 1j, model, market, T)
        return (np.exp(-1j * u * log_k) * phi / (1j * u * forward)).real

    def money_integrand(u):
        phi = heston_characteristic_function(u, model, market, T)
        return (np.exp(-1j * u * log_k) * phi / (1j * u)).real

    p1, p2 = _exercise_probability(share_integrand), _exercise_probability(money_integrand)
    call = S * np.exp(-market.dividend_yield * T) * p1 - K * np.exp(-market.rate * T) * p2
    if call < -1e-10:
        raise ValueError(f"negative Heston call price {call}: numerical integration failed")
    call = max(call, 0.0)
    if option.is_call:
        return call
    put = call - S * np.exp(-market.dividend_yield * T) + K * np.exp(-market.rate * T)
    return max(put, 0.0)
