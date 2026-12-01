import warnings

import numpy as np
import pytest

from derivatives_pricing.engines.analytic import AnalyticEngine
from derivatives_pricing.instruments import EuropeanOption
from derivatives_pricing.market import Market
from derivatives_pricing.models import BlackScholes, Heston

MARKET = Market(100, 0.05, 0.02)
PARAMS = {"v0": 0.04, "kappa": 2.0, "theta": 0.04, "xi": 0.5, "rho": -0.7}


def normals(n_paths, n_steps, seed=0):
    return np.random.default_rng(seed).standard_normal((n_paths, n_steps, 2))


@pytest.mark.parametrize(
    "kwargs",
    [{"v0": -0.01}, {"kappa": 0}, {"theta": 0}, {"xi": 0}, {"rho": -1.01}, {"rho": 1.01}],
)
def test_validation(kwargs):
    with pytest.raises(ValueError):
        Heston(**(PARAMS | kwargs))


def test_class_attributes():
    assert Heston.vol_param is None
    assert Heston.n_factors == 2
    assert Heston.schemes == ("euler", "milstein")


@pytest.mark.parametrize("scheme", Heston.schemes)
def test_martingale(scheme):
    T = 1.0
    paths = Heston(**PARAMS).simulate(MARKET, np.linspace(0, T, 101), normals(100_000, 100), scheme)
    discounted = np.exp(-(0.05 - 0.02) * T) * paths.spot[:, -1]
    se = discounted.std(ddof=1) / np.sqrt(discounted.size)
    assert abs(discounted.mean() - 100) < 3 * se


def test_small_vol_of_vol_matches_black_scholes():
    T = 1.0
    model = Heston(**(PARAMS | {"xi": 1e-4}))
    spot = model.simulate(MARKET, np.linspace(0, T, 51), normals(100_000, 50), "euler").spot
    payoff = np.exp(-0.05 * T) * np.maximum(spot[:, -1] - 100, 0)
    se = payoff.std(ddof=1) / np.sqrt(payoff.size)
    exact = AnalyticEngine(BlackScholes(0.2)).price(EuropeanOption(100, T, True), MARKET).value
    assert abs(payoff.mean() - exact) < 3 * se


@pytest.mark.parametrize("scheme", Heston.schemes)
def test_feller_violation_no_nan(scheme):
    model = Heston(**(PARAMS | {"kappa": 0.5, "xi": 1.0}))
    assert 2 * model.kappa * model.theta < model.xi**2
    with np.errstate(all="raise"), warnings.catch_warnings():
        warnings.simplefilter("error")
        paths = model.simulate(MARKET, np.linspace(0, 2, 101), normals(20_000, 100), scheme)
    assert not np.isnan(paths.spot).any()
    assert (paths.log_vol >= 0).all()
    assert (paths.log_vol == 0).any()  # the variance did hit zero (truncated)


def test_correlation():
    dt = 1e-3
    model = Heston(**PARAMS)
    z = normals(200_000, 1)
    paths = model.simulate(MARKET, np.array([0.0, dt]), z, "euler")
    log_return = np.log(paths.spot[:, 1] / paths.spot[:, 0])
    variance_change = paths.log_vol[:, 1] ** 2 - paths.log_vol[:, 0] ** 2
    assert np.corrcoef(log_return, variance_change)[0, 1] == pytest.approx(-0.7, abs=0.02)


def test_unsupported_scheme():
    with pytest.raises(ValueError):
        Heston(**PARAMS).simulate(MARKET, np.array([0.0, 1.0]), normals(2, 1), "exact")
