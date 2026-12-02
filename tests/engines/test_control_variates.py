import numpy as np
import pytest

from derivatives_pricing.engines.base import UnsupportedCombination
from derivatives_pricing.engines.monte_carlo import MonteCarloEngine
from derivatives_pricing.engines.monte_carlo.estimators import control_variate_estimate
from derivatives_pricing.instruments import AsianOption, CashOrNothingOption, EuropeanOption
from derivatives_pricing.models import CEV, BlackScholes

BS = BlackScholes(0.25)


@pytest.mark.parametrize("antithetic", [False, True])
def test_cv_estimator_exact_linear(antithetic):
    # Pair means of y must vary under antithetic sampling, so draw y freely.
    y = np.random.default_rng(0).standard_normal(1000)
    value, se = control_variate_estimate(2 * y + 1, y, y_mean=0.0, antithetic=antithetic)
    assert value == pytest.approx(1.0, abs=1e-12)
    assert se == pytest.approx(0.0, abs=1e-12)


def test_cv_estimator_uncorrelated_matches_plain():
    rng = np.random.default_rng(1)
    x, y = rng.standard_normal(100_000), rng.standard_normal(100_000)
    value, se = control_variate_estimate(x, y, y_mean=0.0, antithetic=False)
    assert se == pytest.approx(x.std(ddof=1) / np.sqrt(x.size), rel=1e-2)


def test_arithmetic_asian_with_european_cv(market):
    asian = AsianOption(1, True, strike=100, monitoring=12)
    kwargs = dict(n_paths=100_000, n_steps=12, scheme="exact", seed=7)
    plain = MonteCarloEngine(BS, **kwargs).price(asian, market)
    with_cv = MonteCarloEngine(BS, control_variate=EuropeanOption(100, 1, True), **kwargs).price(
        asian, market
    )
    assert with_cv.std_error < 0.75 * plain.std_error
    assert abs(with_cv.value - plain.value) < 3 * np.hypot(with_cv.std_error, plain.std_error)


def test_cv_without_closed_form_raises(market):
    # No closed form for a CEV digital, so it cannot serve as a control variate.
    engine = MonteCarloEngine(
        CEV(2.0, -0.5), n_paths=1000, n_steps=5, control_variate=CashOrNothingOption(100, 1, True)
    )
    with pytest.raises(UnsupportedCombination):
        engine.price(AsianOption(1, True, strike=100), market)


def test_cv_expiry_mismatch_raises(market):
    engine = MonteCarloEngine(
        BS, n_paths=1000, n_steps=5, control_variate=EuropeanOption(100, 2, True)
    )
    with pytest.raises(ValueError, match="expiry"):
        engine.price(AsianOption(1, True, strike=100), market)


@pytest.mark.parametrize("expiry", [0.5, 1.5])
def test_theta_with_control_variate(market, expiry):
    from derivatives_pricing.engines.analytic import AnalyticEngine

    option = EuropeanOption(100, expiry, True)
    engine = MonteCarloEngine(
        BS, n_paths=100_000, n_steps=1, scheme="exact", seed=8, control_variate=option
    )
    theta = engine.greeks(option, market, which=("theta",))["theta"]
    exact = AnalyticEngine(BS).greeks(option, market, which=("theta",))["theta"]
    assert theta == pytest.approx(exact, rel=1e-2)


def test_grid_includes_control_variate_fixings(market):
    control = AsianOption(1, True, average="geometric", strike=100, monitoring=12)
    engine = MonteCarloEngine(BS, n_paths=1000, n_steps=10, seed=0, control_variate=control)
    times = engine.simulate(AsianOption(1, True, strike=100), market).times
    fixings = np.arange(1, 13) / 12
    assert np.isclose(times[:, None], fixings[None, :], rtol=0, atol=1e-12).any(axis=0).all()
