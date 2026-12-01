import numpy as np
import pytest

from derivatives_pricing.engines.analytic import AnalyticEngine
from derivatives_pricing.engines.base import GREEKS
from derivatives_pricing.instruments import Forward
from derivatives_pricing.models.black_scholes_model import BlackScholes

F, T = 104.6027859908717, 1.5


@pytest.fixture
def forward():
    return Forward(F, T)


def test_forward_price(market, forward):
    expected = 100 * np.exp(-0.02 * T) - F * np.exp(-0.05 * T)
    result = AnalyticEngine(BlackScholes(0.25)).price(forward, market)
    assert result.value == pytest.approx(expected, rel=1e-12)


def test_forward_greeks_reference(market, forward):
    greeks = AnalyticEngine(BlackScholes(0.25)).greeks(forward, market)
    np.testing.assert_allclose(greeks["delta"], 0.970445533548508, rtol=1e-10)
    np.testing.assert_allclose(greeks["theta"], -2.911336600645525, rtol=1e-10)
    np.testing.assert_allclose(greeks["rho"], 145.5668300322762, rtol=1e-10)
    assert greeks["gamma"] == 0
    assert greeks["vega"] == 0


def test_bump_fallback_matches_native(market, forward, bump_only):
    native = AnalyticEngine(BlackScholes(0.25)).greeks(forward, market)
    bumped = bump_only(BlackScholes(0.25)).greeks(forward, market)
    for name in GREEKS:
        np.testing.assert_allclose(bumped[name], native[name], rtol=1e-5, atol=1e-8, err_msg=name)
