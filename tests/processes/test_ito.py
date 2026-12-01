import numpy as np
import pytest

from derivatives_pricing.processes.ito_process import ItoProcess

MU, SIGMA, X0, DT, Z = 0.1, 0.3, 2.0, 0.25, 0.7


def gbm(**overrides):
    params = dict(
        drift=lambda x: MU * x,
        diffusion=lambda x: SIGMA * x,
        drift_dx=lambda x: MU + 0 * x,
        drift_dxx=lambda x: 0 * x,
        diffusion_dx=lambda x: SIGMA + 0 * x,
        diffusion_dxx=lambda x: 0 * x,
    )
    return ItoProcess(**(params | overrides))


def one_step(scheme):
    return gbm().simulate(X0, np.array([0.0, DT]), np.array([[Z]]), scheme)[0, 1]


# Hand-computed coefficients at x0 for a = mu x, b = sigma x.
a, b, a1, b1 = MU * X0, SIGMA * X0, MU, SIGMA
dW = np.sqrt(DT) * Z
EULER = X0 + a * DT + b * dW
MILSTEIN = EULER + 0.5 * b * b1 * (dW**2 - DT)
SECOND = MILSTEIN + 0.5 * (a1 * b + a * b1) * dW * DT + 0.5 * (a * a1) * DT**2


def test_euler_one_step():
    assert one_step("euler") == pytest.approx(EULER, rel=1e-14)


def test_milstein_one_step():
    assert one_step("milstein") == pytest.approx(MILSTEIN, rel=1e-14)


def test_second_order_one_step():
    assert one_step("second_order") == pytest.approx(SECOND, rel=1e-14)


def test_simulate_shape_and_start():
    paths = gbm().simulate(X0, np.linspace(0, 1, 11), np.zeros((7, 10)), "euler")
    assert paths.shape == (7, 11)
    np.testing.assert_array_equal(paths[:, 0], X0)


def test_non_uniform_steps_use_step_size():
    times = np.array([0.0, 0.1, 0.5])
    z = np.array([[0.3, -1.2]])
    x1 = X0 + MU * X0 * 0.1 + SIGMA * X0 * np.sqrt(0.1) * 0.3
    x2 = x1 + MU * x1 * 0.4 + SIGMA * x1 * np.sqrt(0.4) * -1.2
    np.testing.assert_allclose(gbm().simulate(X0, times, z, "euler")[0], [X0, x1, x2], rtol=1e-14)


def test_missing_derivative_raises():
    with pytest.raises(ValueError, match="diffusion_dx"):
        gbm(diffusion_dx=None).simulate(X0, np.array([0.0, DT]), np.array([[Z]]), "milstein")


@pytest.mark.parametrize("scheme", ["exact", "runge"])
def test_unknown_or_exact_scheme_raises(scheme):
    with pytest.raises(ValueError):
        gbm().simulate(X0, np.array([0.0, DT]), np.array([[Z]]), scheme)


def test_normals_shape_mismatch_raises():
    with pytest.raises(ValueError):
        gbm().simulate(X0, np.linspace(0, 1, 11), np.zeros((7, 9)), "euler")


def test_absorbing_zero():
    process = ItoProcess(
        drift=lambda x: 0.0 * x,
        diffusion=lambda x: 2.0 * x**-0.5,
        diffusion_dx=lambda x: -1.0 * x**-1.5,
        absorbing_zero=True,
    )
    rng = np.random.default_rng(0)
    with np.errstate(all="raise"):
        for scheme in ("euler", "milstein"):
            paths = process.simulate(
                0.05, np.linspace(0, 1, 51), rng.standard_normal((1000, 50)), scheme
            )
            assert not np.isnan(paths).any()
            hit = np.cumsum(paths <= 0, axis=1) > 0
            assert hit[:, -1].any()
            assert (paths[hit] == 0).all()
