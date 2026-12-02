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

Prices follow from Lewis's (2001) single-integral formula. With ``psi`` the characteristic
function of ``ln(S_T / F)`` and ``k = ln(S / K) + (r - q) T``::

    I    = sqrt(S K) e^{-(r + q) T / 2} / pi * int_0^inf Re[e^{i u k} psi(u - i/2)] / (u^2 + 1/4) du
    call = S e^{-qT} - I,    put = K e^{-rT} - I

The integrand decays like ``1/u^2`` even when ``psi`` barely decays (little total variance,
short expiries), where the Gil-Pelaez integrals ``int Re[...] / u`` are slowly decaying and
oscillatory and quadrature silently fails. The quadrature error estimate is checked against a
price tolerance. When adaptive quadrature cannot meet it (very little total variance: ``psi``
then decays only like ``exp(-c u)`` with tiny ``c`` and the integrand oscillates for tens of
thousands of periods), a vectorised composite Gauss-Legendre rule on unit panels integrates
out to where ``|psi| < 1e-12``; ``|psi(u - i/2)| <= E[(S_T / F)^(1/2)] <= 1`` bounds the
remaining tail. Two node counts must agree, otherwise the price raises instead of being
returned.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import quad

from ...instruments.vanilla import EuropeanOption
from ...market import Market
from ...models.heston import Heston
from .registry import UnsupportedTerms, register_price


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


def _dense_lewis_integral(integrand, psi_abs) -> float:
    """Composite Gauss-Legendre on unit panels of ``[0, U]``, ``U`` grown until ``|psi|`` is
    negligible; computed with 16 and 24 nodes, which must agree."""
    upper = 1024.0
    while psi_abs(np.linspace(upper - 1.0, upper, 32)).max() > 1e-12:
        upper *= 2.0
        if upper > 2**19:
            raise UnsupportedTerms("Heston characteristic function decays too slowly to invert")
    estimates = []
    for n_nodes in (16, 24):
        nodes, weights = np.polynomial.legendre.leggauss(n_nodes)
        total = 0.0
        for start in np.arange(0.0, upper, 65536.0):  # chunks bound the memory use
            left = np.arange(start, min(start + 65536.0, upper))[:, None]
            points = left + 0.5 * (nodes[None, :] + 1.0)
            total += 0.5 * float((integrand(points) * weights[None, :]).sum())
        estimates.append(total)
    return estimates[1], abs(estimates[1] - estimates[0])


@register_price(Heston, EuropeanOption)
def heston_european_price(model: Heston, option: EuropeanOption, market: Market) -> float:
    S, K, T = market.spot, option.strike, option.expiry
    r, q = market.rate, market.dividend_yield
    log_forward = np.log(S) + (r - q) * T
    k = log_forward - np.log(K)

    def psi(z):
        return heston_characteristic_function(z, model, market, T) * np.exp(-1j * z * log_forward)

    def integrand(u):
        return (np.exp(1j * u * k) * psi(u - 0.5j)).real / (u**2 + 0.25)

    prefactor = np.sqrt(S * K) * np.exp(-0.5 * (r + q) * T) / np.pi
    tolerance = 1e-9 * max(S, K)
    integral, abserr, *_ = quad(
        integrand, 0.0, np.inf, limit=1000, epsabs=1e-12, epsrel=1e-12, full_output=1
    )
    if not np.isfinite(integral) or prefactor * abserr > tolerance:
        integral, abserr = _dense_lewis_integral(integrand, lambda u: np.abs(psi(u - 0.5j)))
        if not np.isfinite(integral) or prefactor * abserr > tolerance:
            raise UnsupportedTerms(
                f"Heston quadrature did not converge (error estimate {prefactor * abserr:.2e})"
            )
    value = (S * np.exp(-q * T) if option.is_call else K * np.exp(-r * T)) - prefactor * integral
    if value < -tolerance:
        raise UnsupportedTerms(f"Heston quadrature gave a negative price {value:.2e}")
    return max(value, 0.0)
