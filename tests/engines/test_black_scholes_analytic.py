import numpy as np
import pytest

from derivatives_pricing.engines.analytic import AnalyticEngine
from derivatives_pricing.engines.base import GREEKS
from derivatives_pricing.instruments import (
    AssetOrNothingOption,
    CashOrNothingOption,
    EuropeanOption,
)
from derivatives_pricing.market import Market
from derivatives_pricing.models.black_scholes import BlackScholes

K, T, PAYOUT = 100, 1.5, 100
MODEL = BlackScholes(0.25)


def make(kind, is_call, strike=K, expiry=T):
    if kind == "european":
        return EuropeanOption(strike, expiry, is_call)
    if kind == "cash":
        return CashOrNothingOption(strike, expiry, is_call, payout=PAYOUT)
    return AssetOrNothingOption(strike, expiry, is_call)


# (price, delta, vega, theta) at S=100, K=100, T=1.5, r=0.05, q=0.02, sigma=0.25.
# Price/delta/vega from the original test suite; thetas recomputed with mpmath as
# -dV/dT (calendar theta). The old suite had the binary theta signs flipped.
REFERENCE = {
    ("european", True): (
        13.806724108166861,
        0.599672509422313,
        45.32892985676749,
        -4.886092144255886,
    ),
    ("european", False): (
        9.536519386171328,
        -0.37077302412619517,
        45.32892985676749,
        -2.188265779710138,
    ),
    ("cash", True): (46.16052683406444, 1.2087714628471327, -44.42235125963212, 2.383574558131168),
    ("cash", False): (46.61382179879085, -1.2087714628471327, 44.42235125963212, 2.255142873511597),
    ("asset", True): (59.9672509422313, 1.808443972269446, 0.9065785971353437, -2.502517586124718),
    ("asset", False): (
        37.07730241261952,
        -0.8379984387209378,
        -0.9065785971353437,
        4.443408653221734,
    ),
}


@pytest.mark.parametrize("kind,is_call", list(REFERENCE))
def test_reference_values(market, kind, is_call):
    engine = AnalyticEngine(MODEL)
    option = make(kind, is_call)
    price, delta, vega, theta = REFERENCE[(kind, is_call)]
    greeks = engine.greeks(option, market, which=("delta", "vega", "theta"))
    np.testing.assert_allclose(engine.price(option, market).value, price, rtol=1e-9)
    np.testing.assert_allclose(greeks["delta"], delta, rtol=1e-9)
    np.testing.assert_allclose(greeks["vega"], vega, rtol=1e-9)
    np.testing.assert_allclose(greeks["theta"], theta, rtol=1e-9)


@pytest.mark.parametrize("spot", [80, 100, 125])
@pytest.mark.parametrize("kind", ["european", "cash", "asset"])
@pytest.mark.parametrize("is_call", [True, False])
def test_analytic_greeks_match_bumped(bump_only, kind, is_call, spot):
    market = Market(spot, 0.05, 0.02)
    option = make(kind, is_call)
    native = AnalyticEngine(MODEL).greeks(option, market)
    bumped = bump_only(MODEL).greeks(option, market)
    for name in GREEKS:
        np.testing.assert_allclose(bumped[name], native[name], rtol=1e-4, atol=1e-6, err_msg=name)


def test_every_greek_is_native(market):
    engine = AnalyticEngine(MODEL)
    for kind in ("european", "cash", "asset"):
        for name in GREEKS:
            assert engine._native_greek(name, make(kind, True), market) is not None, (kind, name)


def test_put_call_parity(market):
    engine = AnalyticEngine(MODEL)
    S, r, q = market.spot, market.rate, market.dividend_yield

    def price(kind, is_call):
        return engine.price(make(kind, is_call), market).value

    np.testing.assert_allclose(
        price("european", True) - price("european", False),
        S * np.exp(-q * T) - K * np.exp(-r * T),
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        price("cash", True) + price("cash", False), PAYOUT * np.exp(-r * T), rtol=1e-12
    )
    unit_cash_call = engine.price(CashOrNothingOption(K, T, True), market).value
    np.testing.assert_allclose(
        price("asset", True) - K * unit_cash_call, price("european", True), rtol=1e-12
    )


def test_near_expiry_is_intrinsic():
    engine = AnalyticEngine(MODEL)
    market = Market(120, 0.05, 0.02)
    with np.errstate(all="raise"):
        call = engine.price(EuropeanOption(100, 1e-8, True), market).value
        put = engine.price(EuropeanOption(100, 1e-8, False), market).value
    assert call == pytest.approx(20, rel=1e-6)
    assert put == pytest.approx(0, abs=1e-12)
