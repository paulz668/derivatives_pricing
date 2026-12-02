import numpy as np
import pytest

from derivatives_pricing.engines.analytic import AnalyticEngine
from derivatives_pricing.engines.base import UnsupportedCombination
from derivatives_pricing.engines.monte_carlo import MonteCarloEngine
from derivatives_pricing.instruments import AsianOption, EuropeanOption
from derivatives_pricing.models import BlackScholes

BS = BlackScholes(0.25)
ENGINE = AnalyticEngine(BS)


def geometric(is_call, monitoring="continuous", strike=100, expiry=1.0):
    return AsianOption(expiry, is_call, average="geometric", strike=strike, monitoring=monitoring)


@pytest.mark.parametrize("is_call", [True, False])
def test_single_fixing_equals_european(market, is_call):
    asian = ENGINE.price(geometric(is_call, monitoring=1), market).value
    european = ENGINE.price(EuropeanOption(100, 1.0, is_call), market).value
    assert asian == pytest.approx(european, rel=1e-12)


@pytest.mark.parametrize("is_call", [True, False])
def test_many_fixings_approach_continuous(market, is_call):
    discrete = ENGINE.price(geometric(is_call, monitoring=10_000), market).value
    continuous = ENGINE.price(geometric(is_call), market).value
    assert discrete == pytest.approx(continuous, rel=1e-4)


@pytest.mark.parametrize(
    "monitoring,mean_time,var_factor",
    [("continuous", 0.5, 1 / 3), (12, 13 / 24, 13 * 25 / (6 * 144))],
)
def test_put_call_parity(market, monitoring, mean_time, var_factor):
    T, sigma = 1.0, 0.25
    log_mean = np.log(100) + (0.05 - 0.02 - 0.5 * sigma**2) * mean_time * T
    forward_g = np.exp(log_mean + 0.5 * sigma**2 * T * var_factor)
    call = ENGINE.price(geometric(True, monitoring), market).value
    put = ENGINE.price(geometric(False, monitoring), market).value
    assert call - put == pytest.approx(np.exp(-0.05 * T) * (forward_g - 100), rel=1e-12)


@pytest.mark.parametrize("monitoring", ["continuous", 12])
@pytest.mark.parametrize("is_call", [True, False])
def test_matches_monte_carlo(market, monitoring, is_call):
    option = geometric(is_call, monitoring)
    mc = MonteCarloEngine(BS, n_paths=100_000, n_steps=48, scheme="exact", seed=0).price(
        option, market
    )
    assert abs(mc.value - ENGINE.price(option, market).value) < 3 * mc.std_error


@pytest.mark.parametrize(
    "option",
    [
        AsianOption(1.0, True, average="arithmetic", strike=100),
        AsianOption(1.0, True, average="geometric", strike=None),
    ],
)
def test_unsupported_terms(market, option):
    with pytest.raises(UnsupportedCombination, match="arithmetic|floating"):
        ENGINE.price(option, market)


def test_geometric_control_variate_for_arithmetic(market):
    arithmetic = AsianOption(1.0, True, strike=100, monitoring=12)
    kwargs = dict(n_paths=100_000, n_steps=12, scheme="exact", seed=1)
    plain = MonteCarloEngine(BS, **kwargs).price(arithmetic, market)
    with_cv = MonteCarloEngine(BS, control_variate=geometric(True, 12), **kwargs).price(
        arithmetic, market
    )
    assert with_cv.std_error < 0.1 * plain.std_error
    assert abs(with_cv.value - plain.value) < 3 * np.hypot(with_cv.std_error, plain.std_error)
