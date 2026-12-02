import numpy as np
import pytest

from derivatives_pricing.numerics.pde import theta_method_pde_solver

R = 0.05


def bs_coefficients(sigma=0.25, r=R, q=0.02):
    return (
        lambda S: 0.5 * sigma**2 * S**2,
        lambda S: (r - q) * S,
        lambda S: -r * np.ones_like(S),
    )


def test_solver_shapes_and_terminal():
    a, b, c = bs_coefficients()
    terminal = lambda S: np.maximum(S - 100, 0)  # noqa: E731
    g, s_grid, t_grid = theta_method_pde_solver(a, b, c, terminal, 0, 400, 1.0, M=50, N=20)
    assert g.shape == (51, 21)
    assert s_grid[0] == 0
    assert t_grid[0] == 0 and t_grid[-1] == 1.0
    np.testing.assert_array_equal(g[:, -1], terminal(s_grid))


def test_solver_rejects_nondegenerate_boundary():
    _, b, c = bs_coefficients()
    with pytest.raises(ValueError):
        theta_method_pde_solver(lambda S: 1 + 0 * S, b, c, lambda S: S, 0, 400, 1.0, 50, 20)


def test_solver_rejects_inflow_boundary():
    a, _, c = bs_coefficients()
    with pytest.raises(ValueError):
        theta_method_pde_solver(a, lambda S: -1 + 0 * S, c, lambda S: S, 0, 400, 1.0, 50, 20)


def test_solver_constant_solution():
    zero = lambda S: 0 * S  # noqa: E731
    g, _, _ = theta_method_pde_solver(
        zero,
        zero,
        lambda S: -R * np.ones_like(S),
        lambda S: np.ones_like(S),
        0,
        400,
        2.0,
        M=50,
        N=2000,
        theta=1.0,
    )
    np.testing.assert_allclose(g[:, 0], np.exp(-R * 2.0), rtol=1e-4)


def test_smooth_terminal_averages_over_cells():
    a, b, c = bs_coefficients()
    step = lambda S: (S >= 100).astype(float)  # noqa: E731
    g, s_grid, _ = theta_method_pde_solver(
        a, b, c, step, 0, 400, 1.0, M=400, N=10, smooth_terminal=True
    )
    node = np.searchsorted(s_grid, 100)
    assert g[node, -1] == pytest.approx(0.5)
    assert g[node + 1, -1] == 1.0 and g[node - 1, -1] == 0.0


def test_smooth_terminal_keeps_boundary_nodes_exact():
    a, b, c = bs_coefficients()
    put = lambda S: np.maximum(100 - S, 0)  # noqa: E731
    g, s_grid, _ = theta_method_pde_solver(a, b, c, put, 0, 400, 1.0, 400, 10, smooth_terminal=True)
    assert g[0, -1] == 100.0
    assert g[-1, -1] == 0.0


def test_absorbing_lower_row_is_discounted_terminal():
    a, b, c = bs_coefficients()
    put = lambda S: np.maximum(100 - S, 0)  # noqa: E731
    g, _, _ = theta_method_pde_solver(a, b, c, put, 0, 400, 1.0, 200, 100, absorbing_lower=True)
    # Crank-Nicolson integrates g' = r g with an O(dt^2) error (~1e-9 here), not exactly.
    assert g[0, 0] == pytest.approx(100 * np.exp(-R * 1.0), rel=1e-8)


def test_absorbing_lower_skips_degeneracy_check():
    _, b, c = bs_coefficients()
    g, _, _ = theta_method_pde_solver(
        lambda S: 1 + 0 * S, b, c, lambda S: S, 0, 400, 1.0, 50, 20, absorbing_lower=True
    )
    assert np.isfinite(g).all()


def test_neumann_upper_row():
    a, b, c = bs_coefficients()
    put = lambda S: np.maximum(100 - S, 0)  # noqa: E731
    g, _, _ = theta_method_pde_solver(a, b, c, put, 0, 400, 1.0, 200, 50, upper="neumann")
    np.testing.assert_allclose(g[-1, :-1], g[-2, :-1], rtol=0, atol=1e-14)


def test_unknown_upper_boundary_raises():
    a, b, c = bs_coefficients()
    with pytest.raises(ValueError):
        theta_method_pde_solver(a, b, c, lambda S: S, 0, 400, 1.0, 50, 20, upper="dirichlet")
