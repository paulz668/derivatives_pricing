import numpy as np
import pytest

from derivatives_pricing.engines.analytic import AnalyticEngine
from derivatives_pricing.engines.analytic.heston import heston_characteristic_function
from derivatives_pricing.engines.base import UnsupportedCombination
from derivatives_pricing.engines.monte_carlo import MonteCarloEngine
from derivatives_pricing.instruments import EuropeanOption
from derivatives_pricing.market import Market
from derivatives_pricing.models import BlackScholes, Heston

MODEL = Heston(v0=0.04, kappa=2.0, theta=0.04, xi=0.5, rho=-0.7)


def price(model, option, market):
    return AnalyticEngine(model).price(option, market).value


def test_published_benchmark():
    # Fang & Oosterlee (2008), "A novel pricing method for European options based on
    # Fourier-cosine series expansions", SIAM J. Sci. Comput. 31(2), Heston test case.
    model = Heston(v0=0.0175, kappa=1.5768, theta=0.0398, xi=0.5751, rho=-0.5711)
    call = price(model, EuropeanOption(100, 1.0, True), Market(100, 0.0, 0.0))
    assert call == pytest.approx(5.785155450, rel=1e-7)


def test_characteristic_function_at_minus_i(market):
    value = heston_characteristic_function(-1j, MODEL, market, 1.5)
    assert value == pytest.approx(100 * np.exp((0.05 - 0.02) * 1.5), rel=1e-12)


def test_small_vol_of_vol_matches_black_scholes(market):
    model = Heston(v0=0.04, kappa=2.0, theta=0.04, xi=1e-4, rho=-0.7)
    option = EuropeanOption(100, 1.0, True)
    assert price(model, option, market) == pytest.approx(
        price(BlackScholes(0.2), option, market), rel=1e-5
    )


@pytest.mark.parametrize("strike", [60.0, 100.0, 200.0])
@pytest.mark.parametrize("expiry", [0.02, 1.0, 5.0])
def test_put_call_parity(market, strike, expiry):
    call = price(MODEL, EuropeanOption(strike, expiry, True), market)
    put = price(MODEL, EuropeanOption(strike, expiry, False), market)
    assert np.isfinite(call) and np.isfinite(put) and call >= 0 and put >= 0
    forward = 100 * np.exp(-0.02 * expiry) - strike * np.exp(-0.05 * expiry)
    assert call - put == pytest.approx(forward, abs=1e-8)


@pytest.mark.parametrize("strike", [90.0, 110.0])
@pytest.mark.parametrize("is_call", [True, False])
def test_matches_monte_carlo(market, strike, is_call):
    option = EuropeanOption(strike, 1.0, is_call)
    mc = MonteCarloEngine(MODEL, n_paths=100_000, n_steps=200, scheme="euler", seed=3).price(
        option, market
    )
    assert abs(mc.value - price(MODEL, option, market)) < 3 * mc.std_error


def test_greeks_default_skips_vega(market):
    greeks = AnalyticEngine(MODEL).greeks(EuropeanOption(100, 1.0, True), market)
    assert set(greeks) == {"delta", "gamma", "theta", "rho", "epsilon"}
    with pytest.raises(UnsupportedCombination):
        AnalyticEngine(MODEL).greeks(EuropeanOption(100, 1.0, True), market, which=("vega",))


def test_v0_sensitivity(market):
    assert AnalyticEngine(MODEL).sensitivity(EuropeanOption(100, 1.0, True), market, "v0") > 0
