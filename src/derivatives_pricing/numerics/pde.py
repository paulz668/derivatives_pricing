"""Theta-method finite-difference solver for degenerate linear parabolic PDEs."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

ArrayFn = Callable[[np.ndarray], np.ndarray]


def _evaluate(fn: ArrayFn, S: np.ndarray) -> np.ndarray:
    return np.broadcast_to(np.asarray(fn(S), dtype=float), S.shape).copy()


def _cell_average(fn: ArrayFn, S: np.ndarray, samples: int = 32) -> np.ndarray:
    """Average of ``fn`` over each interior cell ``[S_j - h/2, S_j + h/2]``.

    Boundary nodes keep their exact values: their cells would extend past the grid, and the
    degenerate lower boundary row carries its terminal value straight through to t = 0.
    """
    h = S[1] - S[0]
    offsets = (np.arange(samples) + 0.5) / samples - 0.5
    points = S[1:-1, None] + h * offsets[None, :]
    averaged = _evaluate(fn, S)
    averaged[1:-1] = _evaluate(fn, points).mean(axis=1)
    return averaged


def _operator(a: np.ndarray, b: np.ndarray, c: np.ndarray, h: float) -> sp.csr_matrix:
    """Spatial operator L g = a g_SS + b g_S + c g on the grid (last row left empty)."""
    M = a.size - 1
    lower = a[1:M] / h**2 - b[1:M] / (2 * h)
    diag = -2 * a[1:M] / h**2 + c[1:M]
    upper = a[1:M] / h**2 + b[1:M] / (2 * h)
    rows = np.concatenate([np.arange(1, M)] * 3 + [[0, 0, 0]])
    cols = np.concatenate([np.arange(0, M - 1), np.arange(1, M), np.arange(2, M + 1), [0, 1, 2]])
    # Row 0: a(s_min) = 0, so only the first-order term remains; one-sided 2nd-order difference.
    row0 = [-3 * b[0] / (2 * h) + c[0], 4 * b[0] / (2 * h), -b[0] / (2 * h)]
    vals = np.concatenate([lower, diag, upper, row0])
    return sp.csr_matrix((vals, (rows, cols)), shape=(M + 1, M + 1))


def _with_upper_row(matrix: sp.spmatrix, rhs: bool, upper: str) -> sp.csc_matrix:
    """Replace the last row by the upper boundary condition: ``"linear"``,
    g_M - 2 g_{M-1} + g_{M-2} = 0, or ``"neumann"``, g_M - g_{M-1} = 0."""
    matrix = matrix.tolil()
    M = matrix.shape[0] - 1
    matrix.rows[M], matrix.data[M] = [], []
    if not rhs:
        if upper == "linear":
            matrix[M, M - 2], matrix[M, M - 1], matrix[M, M] = 1.0, -2.0, 1.0
        else:
            matrix[M, M - 1], matrix[M, M] = -1.0, 1.0
    return matrix.tocsc()


def theta_method_pde_solver(
    a: ArrayFn,
    b: ArrayFn,
    c: ArrayFn,
    terminal: ArrayFn,
    s_min: float,
    s_max: float,
    t_max: float,
    M: int,
    N: int,
    theta: float = 0.5,
    rannacher_steps: int = 0,
    smooth_terminal: bool = False,
    absorbing_lower: bool = False,
    upper: str = "linear",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve ``g_t + a(S) g_SS + b(S) g_S + c(S) g = 0`` backwards from ``g(S, t_max)``.

    One spatial variable plus time, on a uniform grid of ``M`` space and ``N`` time steps.
    The lower boundary must be degenerate: ``a(s_min) = 0`` and ``b(s_min) >= 0`` (no
    inflow, so no boundary data is needed — Fichera condition), discretised with a
    one-sided second-order difference. The upper boundary assumes linearity, ``g_SS = 0``.

    ``theta`` = 0 explicit, 1 fully implicit, 0.5 Crank-Nicolson. The first
    ``rannacher_steps`` steps from the terminal date are fully implicit, which damps
    oscillations from payoff kinks and discontinuities. ``smooth_terminal`` replaces each
    terminal value by its average over the surrounding grid cell, which restores
    second-order convergence for discontinuous payoffs (e.g. binaries).

    With ``absorbing_lower`` the lower boundary is absorbing instead (e.g. CEV, whose
    diffusion may blow up at 0): ``a`` and ``b`` are not evaluated at ``s_min`` and row 0
    becomes ``g_t + c(s_min) g = 0``, i.e. the discounted terminal value at ``s_min``.

    ``upper="neumann"`` replaces the linearity condition at ``s_max`` by a zero slope, for
    prices that are bounded as S -> infinity (e.g. CEV with positive elasticity).

    Returns ``(g, s_grid, t_grid)`` with ``g`` of shape ``(M + 1, N + 1)``,
    ``g[:, -1] = terminal(s_grid)`` and ``g[:, 0]`` the solution at ``t = 0``.
    """
    if upper not in ("linear", "neumann"):
        raise ValueError(f"upper must be 'linear' or 'neumann', got {upper!r}")
    if M < 3 or N < 1:
        raise ValueError("need M >= 3 space steps and N >= 1 time steps")
    s_grid = np.linspace(s_min, s_max, M + 1)
    t_grid = np.linspace(0.0, t_max, N + 1)
    h, dt = s_grid[1] - s_grid[0], t_grid[1] - t_grid[0]

    c_vals = _evaluate(c, s_grid)
    if absorbing_lower:
        a_vals, b_vals = np.zeros_like(s_grid), np.zeros_like(s_grid)
        a_vals[1:], b_vals[1:] = _evaluate(a, s_grid[1:]), _evaluate(b, s_grid[1:])
    else:
        a_vals, b_vals = _evaluate(a, s_grid), _evaluate(b, s_grid)
        if not np.isclose(a_vals[0], 0.0, atol=1e-12):
            raise ValueError(f"lower boundary is not degenerate: a(s_min) = {a_vals[0]}")
        if b_vals[0] < 0:
            raise ValueError(f"inflow at lower boundary: b(s_min) = {b_vals[0]} < 0")

    L = _operator(a_vals, b_vals, c_vals, h)
    identity = sp.identity(M + 1, format="csr")

    def step_matrices(th: float):
        lhs = splu(_with_upper_row(identity - th * dt * L, rhs=False, upper=upper))
        rhs = _with_upper_row(identity + (1 - th) * dt * L, rhs=True, upper=upper)
        return lhs, rhs

    schemes = {theta: step_matrices(theta)}
    if rannacher_steps > 0 and theta != 1.0:
        schemes[1.0] = step_matrices(1.0)

    g = np.empty((M + 1, N + 1))
    g[:, -1] = _cell_average(terminal, s_grid) if smooth_terminal else _evaluate(terminal, s_grid)
    for n in range(N - 1, -1, -1):
        th = 1.0 if (N - 1 - n) < rannacher_steps else theta
        lhs, rhs = schemes[th]
        g[:, n] = lhs.solve(rhs @ g[:, n + 1])
    return g, s_grid, t_grid
