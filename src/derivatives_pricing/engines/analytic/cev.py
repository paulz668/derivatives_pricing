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

from ...instruments.vanilla import EuropeanOption, Forward
from ...market import Market
from ...models.black_scholes import BlackScholes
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
    v = _variance_scale(T, r, q, delta, k)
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


#: Above this noncentrality the noncentral chi-square is unreliable (errors reach ~80% from
#: ~1e10; accurate to ~1e-7 below 1e9). It happens only for elasticity very close to 0, where
#: Black-Scholes at the spot's local volatility is accurate to O(beta).
MAX_NONCENTRALITY = 1e9


def _noncentralities(model: CEV, option: EuropeanOption, market: Market) -> tuple[float, float]:
    """Hull's ``a`` (strike) and ``c`` (forward) noncentralities for this model and option."""
    S, K, T = market.spot, option.strike, option.expiry
    r, q = market.rate, market.dividend_yield
    k = 1.0 - model.exponent
    v = _variance_scale(T, r, q, model.scale, k)
    a = K ** (2 * k) / (k**2 * v)
    c = (S * np.exp((r - q) * T)) ** (2 * k) / (k**2 * v)
    return float(a), float(c)


def _variance_scale(T: float, r: float, q: float, delta: float, k: float) -> float:
    """``v = delta^2 (e^{2(r-q) k T} - 1) / (2 (r-q) k)`` (``delta^2 T`` if ``r = q``)."""
    rate = 2.0 * (r - q) * k
    return delta**2 / 2.0 * (2.0 * T if abs(rate) < 1e-12 else 2.0 * np.expm1(rate * T) / rate)


def positive_elasticity_put(
    S: float, K: float, T: float, r: float, q: float, delta: float, exponent: float
) -> float:
    """Put for ``exponent > 1`` (lecture-notes ``beta > 0``); Hull's form for ``alpha > 1``::

        put = K e^{-rT} (1 - chi2(a; 2 - b, c)) - S e^{-qT} chi2(c; -b, a)

    with ``a, b, c, v`` as in Schroder's formula (``b = 1/k < 0``). The put is a bounded payoff,
    so this is its risk-neutral expectation; verified against quadrature of the exact law.
    """
    k = 1.0 - exponent
    v = _variance_scale(T, r, q, delta, k)
    a = K ** (2 * k) / (k**2 * v)
    b = 1.0 / k
    c = (S * np.exp((r - q) * T)) ** (2 * k) / (k**2 * v)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        value = K * np.exp(-r * T) * ncx2.sf(a, 2 - b, c) - S * np.exp(-q * T) * ncx2.cdf(c, -b, a)
    tolerance = 1e-9 * max(S, K)
    if not np.isfinite(value) or not (-tolerance <= value <= K * np.exp(-r * T) + tolerance):
        raise UnsupportedTerms(
            f"noncentral chi-square evaluation failed (noncentrality {c:.3g}, value {value:.3g})"
        )
    return max(float(value), 0.0)


@register_price(CEV, EuropeanOption)
def cev_european_price(model: CEV, option: EuropeanOption, market: Market) -> float:
    if model.elasticity == 0:
        return european_price(model.black_scholes, option, market)
    if max(_noncentralities(model, option, market)) > MAX_NONCENTRALITY:
        # Too close to Black-Scholes for the noncentral chi-square: use Black-Scholes at the
        # spot's local volatility (error O(beta)).
        sigma = model.scale * market.spot**model.elasticity
        return european_price(BlackScholes(sigma), option, market)
    if model.elasticity > 0:
        # Strict local martingale: price by expectation. The put is bounded; the call follows
        # from E[(S - K)^+] - E[(K - S)^+] = E[S_T] - K, not from put-call parity.
        T, r = option.expiry, market.rate
        put = positive_elasticity_put(
            market.spot, option.strike, T, r, market.dividend_yield, model.scale, model.exponent
        )
        if not option.is_call:
            return put
        return max(put + np.exp(-r * T) * (model.expected_terminal(market, T) - option.strike), 0.0)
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


@register_price(CEV, Forward)
def cev_forward_price(model: CEV, forward: Forward, market: Market) -> float:
    """``e^{-rT}(E[S_T] - F)``: the model-free value for ``beta <= 0``, lower for ``beta > 0``
    where the discounted price is a strict local martingale."""
    T = forward.expiry
    return market.discount(T) * (model.expected_terminal(market, T) - forward.delivery_price)
