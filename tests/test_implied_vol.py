import numpy as np
import pytest

from derivatives_pricing import (
    AnalyticEngine,
    BlackScholes,
    EuropeanOption,
    Heston,
    Market,
    implied_volatility,
)

MARKET = Market(100, 0.05, 0.02)


def bs_price(sigma, option, market=MARKET):
    return AnalyticEngine(BlackScholes(sigma)).price(option, market).value


@pytest.mark.parametrize("sigma", [0.05, 0.2, 0.8])
@pytest.mark.parametrize("strike", [60.0, 100.0, 160.0])
@pytest.mark.parametrize("is_call", [True, False])
@pytest.mark.parametrize("expiry", [0.05, 1.0, 5.0])
def test_round_trip(sigma, strike, is_call, expiry):
    option = EuropeanOption(strike, expiry, is_call)
    price = bs_price(sigma, option)
    vega = AnalyticEngine(BlackScholes(sigma)).greeks(option, MARKET, which=("vega",))["vega"]
    if vega > 1e-8 * MARKET.spot:
        assert implied_volatility(price, option, MARKET) == pytest.approx(sigma, abs=1e-6)
    else:
        with pytest.raises(ValueError, match="not identifiable"):
            implied_volatility(price, option, MARKET)


@pytest.mark.parametrize("is_call", [True, False])
def test_price_below_intrinsic_raises(is_call):
    option = EuropeanOption(80.0 if is_call else 120.0, 1.0, is_call)
    intrinsic = abs(100 * np.exp(-0.02) - option.strike * np.exp(-0.05))
    with pytest.raises(ValueError, match="bounds"):
        implied_volatility(intrinsic * 0.99, option, MARKET)


@pytest.mark.parametrize("is_call", [True, False])
def test_price_above_upper_bound_raises(is_call):
    option = EuropeanOption(100.0, 1.0, is_call)
    upper = 100 * np.exp(-0.02) if is_call else 100 * np.exp(-0.05)
    with pytest.raises(ValueError, match="bounds"):
        implied_volatility(upper * 1.01, option, MARKET)


def test_heston_small_vol_of_vol_is_flat():
    model = Heston(v0=0.04, kappa=2.0, theta=0.04, xi=1e-4, rho=-0.7)
    for strike in (80.0, 100.0, 120.0):
        option = EuropeanOption(strike, 1.0, True)
        price = AnalyticEngine(model).price(option, MARKET).value
        assert implied_volatility(price, option, MARKET) == pytest.approx(0.2, abs=1e-4)
