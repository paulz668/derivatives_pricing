"""Constant elasticity of variance (CEV) model, parametrised as in the author's lecture notes:
local volatility ``sigma(S) = delta S^beta``, i.e. ``dS = (r - q) S dt + delta S^(1 + beta) dW``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from scipy.special import gammainc, gammaincinv, ndtr

from ..market import Market
from ..processes.ito_process import ItoProcess
from ..processes.paths import Paths
from .base import Model
from .black_scholes import BlackScholes


def _uniform(z: np.ndarray) -> np.ndarray:
    """Standard normals to uniforms on (0, 1), kept away from the endpoints."""
    tiny = np.finfo(float).eps
    return np.clip(ndtr(z), tiny, 1 - tiny)


@dataclass(frozen=True)
class CEV(Model):
    """CEV model with scale ``delta > 0`` and elasticity ``beta`` in (-1, 1).

    The local volatility is ``delta * S**beta`` and the diffusion exponent is
    ``exponent = 1 + beta``. Three regimes:

    - ``beta < 0``: volatility falls as the price rises; 0 is attainable and absorbing.
    - ``beta = 0``: Black-Scholes with ``sigma = delta`` (every engine delegates).
    - ``beta > 0``: 0 is unattainable; the discounted price is a strict local martingale.

    Schemes: ``"exact"`` samples the transition exactly (squared Bessel / gamma-Poisson
    representation, see ``_exact_step``). For ``beta < 0`` also ``"euler"``, ``"milstein"``
    (``beta >= -1/2``) and ``"second_order"`` (``beta >= -1/3``): below those the correction
    terms are unbounded near the absorbing zero. Discretisation schemes are biased when
    absorption is likely; prefer ``"exact"`` there.
    """

    scale: float
    elasticity: float
    vol_param: ClassVar[str | None] = "scale"
    pde_absorbing_zero: ClassVar[bool] = True

    def __post_init__(self) -> None:
        if not self.scale > 0:
            raise ValueError(f"scale must be positive, got {self.scale}")
        if not -1 < self.elasticity < 1:
            raise ValueError(f"elasticity must lie in (-1, 1), got {self.elasticity}")

    @property
    def exponent(self) -> float:
        """Diffusion exponent ``1 + beta`` in ``dS = ... + delta S^exponent dW``."""
        return 1.0 + self.elasticity

    @property
    def black_scholes(self) -> BlackScholes:
        """The Black-Scholes model this CEV reduces to when ``beta = 0``."""
        return BlackScholes(self.scale)

    @property
    def schemes(self) -> tuple[str, ...]:  # type: ignore[override]
        if self.elasticity == 0:
            return BlackScholes.schemes
        if self.elasticity > 0:
            return ("exact",)
        available = ("exact", "euler")
        if self.elasticity >= -0.5:
            available += ("milstein",)
        if self.elasticity >= -1 / 3:
            available += ("second_order",)
        return available

    @property
    def pde_upper_boundary(self) -> str:  # type: ignore[override]
        """Bounded prices as S -> infinity for ``beta > 0`` (infinity is an entrance boundary)."""
        return "neumann" if self.elasticity > 0 else "linear"

    @property
    def scheme_note(self) -> str:
        """Why discretisation schemes are restricted, for error messages."""
        if self.elasticity > 0:
            return (
                "discretisation schemes are not offered for elasticity > 0: the diffusion grows "
                "superlinearly and Euler-type schemes have diverging moments; use 'exact'"
            )
        return "Milstein needs elasticity >= -1/2 and second_order >= -1/3"

    def _time_change(self, mu: float, dt: float) -> float:
        """``tau = (1 - e^{-2 mu k dt}) / (2 mu k)`` with ``k = 1 - exponent``."""
        rate = 2.0 * mu * (1.0 - self.exponent)
        return dt if abs(rate) < 1e-12 else -np.expm1(-rate * dt) / rate

    def expected_terminal(self, market: Market, T: float) -> float:
        """``E[S_T]`` under the risk-neutral measure.

        The forward ``S e^{(r-q)T}`` for ``beta <= 0``. For ``beta > 0`` the discounted price is a
        strict local martingale: by the h-transform between BESQ(d) and absorbed BESQ(4 - d),
        ``E[S_T] = S e^{(r-q)T} P(1 / (2 beta), Z_0 / (2 tau))`` with ``P`` the regularised lower
        incomplete gamma function and ``Z_0 = S^{-2 beta} / (delta beta)^2``.
        """
        mu = market.rate - market.dividend_yield
        forward = market.spot * np.exp(mu * T)
        if self.elasticity <= 0:
            return float(forward)
        beta, tau = self.elasticity, self._time_change(mu, T)
        z0 = market.spot ** (-2 * beta) / (self.scale * beta) ** 2
        return float(forward * gammainc(1.0 / (2 * beta), z0 / (2 * tau)))

    def default_bump(self, param: str) -> float | None:
        # Elasticity bumps must step well clear of 0, where the closed form switches to the
        # Black-Scholes limit: 1e-3 keeps the O(h^2) error small and the noncentrality moderate.
        return 1e-3 if param == "elasticity" else None

    def factors(self, scheme: str) -> int:
        if self.elasticity == 0:
            return 1
        return 3 if scheme == "exact" else 1

    def pde_coefficients(self, market: Market):
        """``a = delta^2 S^{2 exponent} / 2``, ``b = (r - q) S``, ``c = -r``; ``a`` may be
        infinite at ``S = 0`` for small exponents, so the PDE treats 0 as absorbing."""
        if self.elasticity == 0:
            return self.black_scholes.pde_coefficients(market)
        delta, g = self.scale, self.exponent
        mu, r = market.rate - market.dividend_yield, market.rate

        def a(S):
            with np.errstate(divide="ignore"):
                return 0.5 * delta**2 * np.asarray(S, dtype=float) ** (2 * g)

        return (
            a,
            lambda S: mu * np.asarray(S, dtype=float),
            lambda S: -r * np.ones_like(np.asarray(S, dtype=float)),
        )

    def process(self, market: Market) -> ItoProcess:
        """The risk-neutral SDE with its derivatives, absorbed at zero."""
        mu, delta, g = market.rate - market.dividend_yield, self.scale, self.exponent
        return ItoProcess(
            drift=lambda x: mu * x,
            diffusion=lambda x: delta * x**g,
            drift_dx=lambda x: np.full_like(x, mu),
            drift_dxx=lambda x: np.zeros_like(x),
            diffusion_dx=lambda x: delta * g * x ** (g - 1),
            diffusion_dxx=lambda x: delta * g * (g - 1) * x ** (g - 2),
            absorbing_zero=True,
        )

    def _exact_step(self, x: np.ndarray, dt: float, mu: float, z: np.ndarray) -> np.ndarray:
        """Exact transition of the absorbed CEV process (``beta < 0``) over ``dt`` from live
        values ``x``. Below, ``g = exponent = 1 + beta < 1``.

        ``S_t = e^{mu t} X_{tau(t)}`` with ``X`` driftless CEV and
        ``tau(t) = (1 - e^{-2 mu (1 - g) t}) / (2 mu (1 - g))``.
        ``Z = X^{2(1-g)} / (delta^2 (1-g)^2)`` is a squared Bessel process of dimension
        ``d = (1 - 2 g) / (1 - g) < 2`` absorbed at 0. By duality with BESQ(4 - d),
        with ``m = 1 / (2 (1 - g))`` and ``lam = Z_0 / (2 tau)``:
        draw ``G ~ Gamma(m)``; the path is absorbed if ``G > lam`` (probability
        ``Q(m, lam)``), otherwise ``Z_tau / tau`` is noncentral chi-square with 2 degrees of
        freedom and noncentrality ``2 (lam - G)`` (the Poisson(lam - G) mixture of
        ``2 Gamma(N + 1)``), sampled as ``(Z1 + sqrt(nc))^2 + Z2^2``. ``z`` holds three standard
        normals per path: ``G`` by inverse transform from the first, ``Z1, Z2`` directly. No
        Poisson inversion, so the step is continuous in the parameters (stable bumped greeks)
        and stays finite when ``lam`` is huge (elasticity near 0).
        """
        k = 1.0 - self.exponent
        tau = self._time_change(mu, dt)
        c = self.scale**2 * k**2
        lam = x ** (2 * k) / c / (2 * tau)
        g = gammaincinv(1.0 / (2 * k), _uniform(z[:, 0]))
        survived = g <= lam
        result = np.zeros_like(x)
        noncentrality = 2.0 * (lam[survived] - g[survived])
        chi2 = (z[survived, 1] + np.sqrt(noncentrality)) ** 2 + z[survived, 2] ** 2
        result[survived] = np.exp(mu * dt) * (c * tau * chi2) ** (1.0 / (2 * k))
        return result

    def _exact_step_positive(
        self, x: np.ndarray, dt: float, mu: float, z: np.ndarray
    ) -> np.ndarray:
        """Exact transition for ``beta > 0`` (exponent ``g = 1 + beta > 1``, ``k = -beta``).

        ``Z = X^{2k} / (delta^2 k^2)`` is a squared Bessel process of dimension
        ``d = 2 + 1 / beta > 2``: it never reaches 0 (S never explodes) and S never reaches 0.
        Its transition is noncentral chi-square, ``Z_tau / tau ~ chi2'(d, Z_0 / tau)``, sampled
        as ``(Z1 + sqrt(nc))^2 + chi2_{d-1}`` with ``chi2_{d-1} = 2 Gamma((d - 1) / 2)`` by inverse
        transform: continuous in the parameters and finite for any noncentrality. Uses two of
        the three normals per path.
        """
        beta = self.elasticity
        k = -beta
        tau = self._time_change(mu, dt)
        c = self.scale**2 * k**2
        lam = x ** (2 * k) / c / (2 * tau)
        d = 2.0 + 1.0 / beta
        central = 2.0 * gammaincinv(0.5 * (d - 1.0), _uniform(z[:, 1]))
        z_tau = tau * ((z[:, 0] + np.sqrt(2.0 * lam)) ** 2 + central)
        return np.exp(mu * dt) * (c * z_tau) ** (1.0 / (2 * k))

    def simulate(
        self, market: Market, times: np.ndarray, normals: np.ndarray, scheme: str
    ) -> Paths:
        if scheme not in self.schemes:
            raise ValueError(
                f"CEV with elasticity {self.elasticity} supports {self.schemes}, got {scheme!r}"
            )
        if self.elasticity == 0:
            return self.black_scholes.simulate(market, times, normals, scheme)
        times = np.asarray(times, dtype=float)
        normals = np.asarray(normals, dtype=float)
        if scheme == "exact":
            if normals.shape[1:] != (times.size - 1, 3):
                raise ValueError(
                    f"exact CEV needs normals of shape (n_paths, {times.size - 1}, 3), "
                    f"got {normals.shape}"
                )
            mu = market.rate - market.dividend_yield
            spot = np.empty((normals.shape[0], times.size))
            spot[:, 0] = market.spot
            for i, dt in enumerate(np.diff(times)):
                x = spot[:, i]
                alive = x > 0
                spot[:, i + 1] = 0.0
                step = self._exact_step_positive if self.elasticity > 0 else self._exact_step
                spot[alive, i + 1] = step(x[alive], dt, mu, normals[alive, i, :])
        else:
            spot = self.process(market).simulate(market.spot, times, normals[:, :, 0], scheme)
        log_vol = np.zeros_like(spot)
        alive = spot > 0
        log_vol[alive] = self.scale * spot[alive] ** self.elasticity
        return Paths(times=times, spot=spot, log_vol=log_vol)
