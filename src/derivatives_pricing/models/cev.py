"""Constant elasticity of variance (CEV) model: dS = (r - q) S dt + delta S^beta dW."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from scipy.special import gammaincinv, ndtr
from scipy.stats import poisson

from ..market import Market
from ..processes.ito_process import ItoProcess
from ..processes.paths import Paths
from .base import Model


@dataclass(frozen=True)
class CEV(Model):
    """CEV model with scale ``delta > 0`` and elasticity ``beta`` in (-1, 1).

    The local volatility of log S is ``delta * S**(beta - 1)``; ``beta -> 1`` recovers
    Black-Scholes with ``sigma = delta``. Zero is attainable and absorbing.

    Schemes: ``"exact"`` samples the absorbed transition exactly (squared Bessel /
    gamma-Poisson representation, see ``_exact_step``); ``"euler"`` always; ``"milstein"``
    only for ``beta >= 1/2`` and ``"second_order"`` only for ``beta >= 2/3`` — below those
    the schemes' correction terms (~ S**(2 beta - 1), ~ S**(3 beta - 2)) are unbounded near
    the absorbing zero and the estimates become heavy-tailed. Discretisation schemes are
    biased when absorption is likely; prefer ``"exact"`` there.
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
    def schemes(self) -> tuple[str, ...]:  # type: ignore[override]
        available = ("exact", "euler")
        if self.elasticity >= 0.5:
            available += ("milstein",)
        if self.elasticity >= 2 / 3:
            available += ("second_order",)
        return available

    def factors(self, scheme: str) -> int:
        return 3 if scheme == "exact" else 1

    def pde_coefficients(self, market: Market):
        """``a = delta^2 S^{2 beta} / 2``, ``b = (r - q) S``, ``c = -r``; ``a`` may be infinite at
        ``S = 0`` for ``beta < 0``, so the PDE treats 0 as an absorbing boundary instead."""
        delta, beta = self.scale, self.elasticity
        mu, r = market.rate - market.dividend_yield, market.rate

        def a(S):
            with np.errstate(divide="ignore"):
                return 0.5 * delta**2 * np.asarray(S, dtype=float) ** (2 * beta)

        return (
            a,
            lambda S: mu * np.asarray(S, dtype=float),
            lambda S: -r * np.ones_like(np.asarray(S, dtype=float)),
        )

    def process(self, market: Market) -> ItoProcess:
        """The risk-neutral SDE with its derivatives, absorbed at zero."""
        mu, delta, beta = market.rate - market.dividend_yield, self.scale, self.elasticity
        return ItoProcess(
            drift=lambda x: mu * x,
            diffusion=lambda x: delta * x**beta,
            drift_dx=lambda x: np.full_like(x, mu),
            drift_dxx=lambda x: np.zeros_like(x),
            diffusion_dx=lambda x: delta * beta * x ** (beta - 1),
            diffusion_dxx=lambda x: delta * beta * (beta - 1) * x ** (beta - 2),
            absorbing_zero=True,
        )

    def _exact_step(self, x: np.ndarray, dt: float, mu: float, u: np.ndarray) -> np.ndarray:
        """Exact transition of the absorbed CEV process over ``dt`` from live values ``x``.

        ``S_t = e^{mu t} X_{tau(t)}`` with ``X`` driftless CEV and
        ``tau(t) = (1 - e^{-2 mu (1 - beta) t}) / (2 mu (1 - beta))``.
        ``Z = X^{2(1-beta)} / (delta^2 (1-beta)^2)`` is a squared Bessel process of dimension
        ``d = (1 - 2 beta) / (1 - beta) < 2`` absorbed at 0. By duality with BESQ(4 - d),
        with ``m = 1 / (2 (1 - beta))`` and ``lam = Z_0 / (2 tau)``:
        draw ``G ~ Gamma(m)``; the path is absorbed if ``G > lam`` (probability
        ``Q(m, lam)``), otherwise ``N ~ Poisson(lam - G)`` and ``Z_tau ~ 2 tau Gamma(N + 1)``.
        ``u`` holds three independent uniforms per path (inverse-transform sampling).
        """
        k = 1.0 - self.elasticity
        rate = 2.0 * mu * k
        tau = dt if abs(rate) < 1e-12 else -np.expm1(-rate * dt) / rate
        c = self.scale**2 * k**2
        lam = x ** (2 * k) / c / (2 * tau)
        g = gammaincinv(1.0 / (2 * k), u[:, 0])
        survived = g <= lam
        result = np.zeros_like(x)
        n = poisson.ppf(u[survived, 1], lam[survived] - g[survived])
        z_tau = 2 * tau * gammaincinv(n + 1.0, u[survived, 2])
        result[survived] = np.exp(mu * dt) * (c * z_tau) ** (1.0 / (2 * k))
        return result

    def simulate(
        self, market: Market, times: np.ndarray, normals: np.ndarray, scheme: str
    ) -> Paths:
        if scheme not in self.schemes:
            raise ValueError(
                f"CEV with elasticity {self.elasticity} supports {self.schemes}, got {scheme!r}"
            )
        times = np.asarray(times, dtype=float)
        normals = np.asarray(normals, dtype=float)
        if scheme == "exact":
            if normals.shape[1:] != (times.size - 1, 3):
                raise ValueError(
                    f"exact CEV needs normals of shape (n_paths, {times.size - 1}, 3), "
                    f"got {normals.shape}"
                )
            tiny = np.finfo(float).eps
            uniforms = np.clip(ndtr(normals), tiny, 1 - tiny)
            mu = market.rate - market.dividend_yield
            spot = np.empty((normals.shape[0], times.size))
            spot[:, 0] = market.spot
            for i, dt in enumerate(np.diff(times)):
                x = spot[:, i]
                alive = x > 0
                spot[:, i + 1] = 0.0
                spot[alive, i + 1] = self._exact_step(x[alive], dt, mu, uniforms[alive, i, :])
        else:
            spot = self.process(market).simulate(market.spot, times, normals[:, :, 0], scheme)
        log_vol = np.zeros_like(spot)
        alive = spot > 0
        log_vol[alive] = self.scale * spot[alive] ** (self.elasticity - 1)
        return Paths(times=times, spot=spot, log_vol=log_vol)
