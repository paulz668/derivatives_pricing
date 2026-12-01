"""Generic one-dimensional autonomous Itô process ``dX = a(X) dt + b(X) dW``."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

Coefficient = Callable[[np.ndarray], np.ndarray]

#: Discretisation schemes and the coefficient derivatives each one needs.
SCHEME_REQUIREMENTS: dict[str, tuple[str, ...]] = {
    "euler": (),
    "milstein": ("diffusion_dx",),
    "second_order": ("drift_dx", "drift_dxx", "diffusion_dx", "diffusion_dxx"),
}


@dataclass(frozen=True)
class ItoProcess:
    """SDE stepper with Euler, Milstein and simplified weak order-2.0 schemes.

    Coefficients are functions of ``x`` only. ``"second_order"`` is the simplified weak
    order-2.0 Taylor scheme of Kloeden & Platen (1992, §14.2) in autonomous form. With
    ``absorbing_zero``, a path that reaches ``x <= 0`` is set to 0 and never stepped again.
    """

    drift: Coefficient
    diffusion: Coefficient
    drift_dx: Coefficient | None = None
    drift_dxx: Coefficient | None = None
    diffusion_dx: Coefficient | None = None
    diffusion_dxx: Coefficient | None = None
    absorbing_zero: bool = False

    def _check_scheme(self, scheme: str) -> None:
        if scheme not in SCHEME_REQUIREMENTS:
            raise ValueError(
                f"unknown scheme {scheme!r} for ItoProcess; "
                f"choose from {tuple(SCHEME_REQUIREMENTS)}"
            )
        missing = [name for name in SCHEME_REQUIREMENTS[scheme] if getattr(self, name) is None]
        if missing:
            raise ValueError(f"scheme {scheme!r} needs {', '.join(missing)}")

    def step(self, x: np.ndarray, dt: float, z: np.ndarray, scheme: str) -> np.ndarray:
        """One step of size ``dt`` driven by standard normals ``z``."""
        dW = np.sqrt(dt) * z
        a, b = self.drift(x), self.diffusion(x)
        x_new = x + a * dt + b * dW
        if scheme == "euler":
            return x_new
        b1 = self.diffusion_dx(x)
        x_new = x_new + 0.5 * b * b1 * (dW**2 - dt)
        if scheme == "milstein":
            return x_new
        a1, a2, b2 = self.drift_dx(x), self.drift_dxx(x), self.diffusion_dxx(x)
        return (
            x_new
            + 0.5 * (a1 * b + a * b1 + 0.5 * b**2 * b2) * dW * dt
            + 0.5 * (a * a1 + 0.5 * a2 * b**2) * dt**2
        )

    def simulate(
        self, x0: float, times: np.ndarray, normals: np.ndarray, scheme: str
    ) -> np.ndarray:
        """Paths of shape ``(n_paths, len(times))`` from normals of shape ``(n_paths, n_steps)``."""
        self._check_scheme(scheme)
        times = np.asarray(times, dtype=float)
        normals = np.asarray(normals, dtype=float)
        if normals.ndim != 2 or normals.shape[1] != times.size - 1:
            raise ValueError(
                f"normals must have shape (n_paths, {times.size - 1}), got {normals.shape}"
            )
        paths = np.empty((normals.shape[0], times.size))
        paths[:, 0] = x0
        alive = np.full(normals.shape[0], True)
        for i, dt in enumerate(np.diff(times)):
            x = paths[:, i]
            if self.absorbing_zero:
                alive &= x > 0
                x_next = np.zeros_like(x)
                x_next[alive] = self.step(x[alive], dt, normals[alive, i], scheme)
                paths[:, i + 1] = np.maximum(x_next, 0.0)
            else:
                paths[:, i + 1] = self.step(x, dt, normals[:, i], scheme)
        return paths
