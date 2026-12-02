"""CEV closed form for European options (Schroder, 1989), in Hull's notation.

Written in the diffusion exponent ``beta`` (= the model's ``1 + elasticity``):
for ``dS = (r - q) S dt + delta S^beta dW`` with ``beta < 1`` and absorption at zero::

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

import warnings

import numpy as np
from scipy.stats import ncx2

from ...instruments.vanilla import EuropeanOption
from ...market import Market
from ...models.cev import CEV
from .black_scholes import european_price
from .registry import UnsupportedTerms, register_price


def schroder_price(
    S: float, K: float, T: float, r: float, q: float, delta: float, exponent: float, is_call: bool
) -> float:
    """Schroder's formula for ``dS = (r - q) S dt + delta S^exponent dW``, ``exponent < 1``,
    absorbed at zero. Raises ``UnsupportedTerms`` when the noncentral chi-square evaluation
    fails (exponent -> 1 or T -> 0)."""
    k = 1.0 - exponent
    rate = 2.0 * (r - q) * k
    # (exp(rate T) - 1) / rate, stable as r - q -> 0
    v = delta**2 / 2.0 * (2.0 * T if abs(rate) < 1e-12 else 2.0 * np.expm1(rate * T) / rate)
    a = K ** (2 * k) / (k**2 * v)
    b = 1.0 / k
    c = (S * np.exp((r - q) * T)) ** (2 * k) / (k**2 * v)
    asset_term = S * np.exp(-q * T)
    cash_term = K * np.exp(-r * T)
    # scipy's noncentral chi-square loses accuracy (NaN, or values outside [0, 1]) when the
    # noncentrality is huge, i.e. exponent -> 1 or T -> 0: check the result instead of trusting it.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        if is_call:
            value = asset_term * ncx2.sf(a, b + 2, c) - cash_term * ncx2.cdf(c, b, a)
        else:
            value = cash_term * ncx2.sf(c, b, a) - asset_term * ncx2.cdf(a, b + 2, c)
    tolerance = 1e-9 * max(S, K)
    # No-arbitrage bounds also catch positive garbage.
    intrinsic = (asset_term - cash_term) if is_call else (cash_term - asset_term)
    upper = asset_term if is_call else cash_term
    if not np.isfinite(value) or not (
        max(intrinsic, 0.0) - tolerance <= value <= upper + tolerance
    ):
        raise UnsupportedTerms(
            f"noncentral chi-square evaluation failed (noncentrality {c:.3g}, value {value:.3g}); "
            "elasticity too close to 0 or expiry too short for the Schroder formula"
        )
    return max(float(value), 0.0)


@register_price(CEV, EuropeanOption)
def cev_european_price(model: CEV, option: EuropeanOption, market: Market) -> float:
    if model.elasticity == 0:
        return european_price(model.black_scholes, option, market)
    if model.elasticity > 0:
        raise UnsupportedTerms("closed form for elasticity > 0 is not implemented yet")
    return schroder_price(
        market.spot,
        option.strike,
        option.expiry,
        market.rate,
        market.dividend_yield,
        model.scale,
        model.exponent,
        option.is_call,
    )
