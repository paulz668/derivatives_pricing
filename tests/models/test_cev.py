import warnings

import numpy as np
import pytest

from derivatives_pricing.engines.analytic import AnalyticEngine
from derivatives_pricing.instruments import EuropeanOption
from derivatives_pricing.market import Market
from derivatives_pricing.models import CEV, BlackScholes

MARKET = Market(100, 0.05, 0.02)


def normals(n_paths, n_steps, seed=0):
    return np.random.default_rng(seed).standard_normal((n_paths, n_steps, 1))


def atm_scale(vol, beta, spot=100.0):
    """Scale giving local volatility ``vol`` at ``spot``: delta * spot**(beta - 1) = vol."""
    return vol * spot ** (1 - beta)


@pytest.mark.parametrize(
    "kwargs", [{"scale": 0}, {"elasticity": -1}, {"elasticity": 1}, {"elasticity": 1.5}]
)
def test_validation(kwargs):
    with pytest.raises(ValueError):
        CEV(**({"scale": 1.0, "elasticity": 0.5} | kwargs))


def test_parameters():
    model = CEV(scale=2.0, elasticity=0.5)
    assert (model.scale, model.elasticity, CEV.vol_param) == (2.0, 0.5, "scale")
    assert CEV.schemes == ("euler", "milstein", "second_order")


@pytest.mark.parametrize("beta", [-0.5, 0.5])
@pytest.mark.parametrize("scheme", ["euler", "milstein", "second_order"])
def test_martingale(scheme, beta):
    T = 1.0
    model = CEV(atm_scale(0.2, beta), beta)
    spot = model.simulate(MARKET, np.linspace(0, T, 101), normals(100_000, 100), scheme).spot
    discounted = np.exp(-(0.05 - 0.02) * T) * spot[:, -1]
    se = discounted.std(ddof=1) / np.sqrt(discounted.size)
    assert abs(discounted.mean() - 100) < 3 * se


def test_absorption_no_nan():
    model = CEV(atm_scale(0.6, -0.5), -0.5)
    with np.errstate(all="raise"), warnings.catch_warnings():
        warnings.simplefilter("error")
        for scheme in CEV.schemes:
            paths = model.simulate(MARKET, np.linspace(0, 2, 101), normals(20_000, 100), scheme)
            spot = paths.spot
            assert not np.isnan(spot).any() and not np.isnan(paths.log_vol).any()
            hit = np.cumsum(spot <= 0, axis=1) > 0
            assert hit[:, -1].any(), scheme
            assert (spot[hit] == 0).all()
            assert (paths.log_vol[hit] == 0).all()


def test_log_vol_is_local_vol():
    model = CEV(2.0, 0.5)
    paths = model.simulate(MARKET, np.linspace(0, 1, 5), normals(10, 4), "euler")
    np.testing.assert_allclose(paths.log_vol, 2.0 * paths.spot**-0.5)


def test_near_one_matches_black_scholes():
    T, beta = 1.0, 0.999
    model = CEV(atm_scale(0.25, beta), beta)
    spot = model.simulate(MARKET, np.linspace(0, T, 201), normals(100_000, 200), "euler").spot
    payoff = np.exp(-0.05 * T) * np.maximum(spot[:, -1] - 100, 0)
    se = payoff.std(ddof=1) / np.sqrt(payoff.size)
    exact = AnalyticEngine(BlackScholes(0.25)).price(EuropeanOption(100, T, True), MARKET).value
    assert abs(payoff.mean() - exact) < 3 * se + 0.005 * exact
