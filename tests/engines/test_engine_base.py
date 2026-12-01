import numpy as np
import pytest

from derivatives_pricing.engines.analytic import AnalyticEngine
from derivatives_pricing.engines.base import GREEKS, PricingResult, UnsupportedCombination
from derivatives_pricing.instruments import AsianOption
from derivatives_pricing.market import Market
from derivatives_pricing.models.black_scholes_model import BlackScholes


def test_pricing_result_float():
    assert float(PricingResult(1.5)) == 1.5


def test_greeks_constant():
    assert GREEKS == ("delta", "gamma", "vega", "theta", "rho", "epsilon")


def test_unsupported_combination():
    engine = AnalyticEngine(BlackScholes(0.2))
    with pytest.raises(UnsupportedCombination) as excinfo:
        engine.price(AsianOption(1, True, strike=100), Market(100, 0.05))
    assert "BlackScholes" in str(excinfo.value)
    assert "AsianOption" in str(excinfo.value)


@pytest.mark.parametrize("sigma", [0, -0.1])
def test_black_scholes_validation(sigma):
    with pytest.raises(ValueError):
        BlackScholes(sigma)


def test_black_scholes_pde_coefficients():
    a, b, c = BlackScholes(0.25).pde_coefficients(Market(100, 0.05, 0.02))
    S = np.array([0.0, 100.0])
    np.testing.assert_allclose(a(S), [0, 0.5 * 0.0625 * 1e4])
    np.testing.assert_allclose(b(S), [0, 3])
    np.testing.assert_allclose(c(S), [-0.05, -0.05])


def test_with_model_returns_new_engine():
    engine = AnalyticEngine(BlackScholes(0.2))
    other = engine.with_model(BlackScholes(0.3))
    assert other.model.sigma == 0.3
    assert engine.model.sigma == 0.2


def test_sensitivity_unknown_param_raises(market):
    from derivatives_pricing.instruments import Forward

    with pytest.raises(ValueError):
        AnalyticEngine(BlackScholes(0.2)).sensitivity(Forward(100, 1), market, "kappa")
