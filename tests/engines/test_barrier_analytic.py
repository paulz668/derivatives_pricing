import itertools

import numpy as np
import pytest

from derivatives_pricing.engines.analytic import AnalyticEngine
from derivatives_pricing.engines.monte_carlo import MonteCarloEngine
from derivatives_pricing.instruments import BarrierOption, EuropeanOption
from derivatives_pricing.market import Market
from derivatives_pricing.models import BlackScholes

BS = BlackScholes(0.25)
ENGINE = AnalyticEngine(BS)
T = 1.0
TYPES = list(itertools.product(("up", "down"), ("in", "out"), (True, False)))
BARRIER = {"up": 120.0, "down": 80.0}


def barrier(
    direction, knock, is_call, strike=100.0, level=None, rebate=0.0, monitoring="continuous"
):
    level = BARRIER[direction] if level is None else level
    return BarrierOption(
        strike,
        level,
        T,
        is_call,
        direction=direction,
        knock=knock,
        rebate=rebate,
        monitoring=monitoring,
    )


def price(option, market):
    return ENGINE.price(option, market).value


def vanilla(strike, is_call, market):
    return price(EuropeanOption(strike, T, is_call), market)


def test_reference_down_and_out_call(market):
    option = BarrierOption(100, 90, T, True, direction="down", knock="out")
    assert price(option, market) == pytest.approx(8.138810547624576, rel=1e-10)


@pytest.mark.parametrize("direction", ["up", "down"])
@pytest.mark.parametrize("is_call", [True, False])
@pytest.mark.parametrize("strike", [90.0, 100.0, 110.0])
@pytest.mark.parametrize("rebate", [0.0, 3.0])
def test_in_out_parity(market, direction, is_call, strike, rebate):
    knock_in = price(barrier(direction, "in", is_call, strike, rebate=rebate), market)
    knock_out = price(barrier(direction, "out", is_call, strike, rebate=rebate), market)
    expected = vanilla(strike, is_call, market) + rebate * np.exp(-0.05 * T)
    assert knock_in + knock_out == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("direction,knock,is_call", TYPES)
def test_matches_monte_carlo_bridge(market, direction, knock, is_call):
    option = barrier(direction, knock, is_call, rebate=2.0)
    mc = MonteCarloEngine(BS, n_paths=100_000, n_steps=50, scheme="exact", seed=1).price(
        option, market
    )
    assert abs(mc.value - price(option, market)) < 3 * mc.std_error


@pytest.mark.parametrize(
    "option",
    [
        BarrierOption(100, 130, T, True, direction="up", knock="out", monitoring=250),
        BarrierOption(100, 80, T, False, direction="down", knock="out", monitoring=250),
    ],
)
def test_bgk_matches_discrete_monte_carlo(market, option):
    # Daily monitoring: BGK's intended use. With few fixings it is only asymptotically
    # accurate (see test_bgk_error_shrinks_with_fixings).
    result = ENGINE.price(option, market)
    assert result.method == "analytic-bgk"
    mc = MonteCarloEngine(BS, n_paths=100_000, n_steps=250, scheme="exact", seed=2).price(
        option, market
    )
    assert abs(mc.value - result.value) < 3 * mc.std_error + 0.005 * result.value


def test_bgk_error_shrinks_with_fixings(market):
    errors = []
    for fixings in (12, 250):
        option = BarrierOption(100, 130, T, True, direction="up", knock="out", monitoring=fixings)
        mc = MonteCarloEngine(BS, n_paths=100_000, n_steps=fixings, scheme="exact", seed=3)
        errors.append(abs(price(option, market) / mc.price(option, market).value - 1))
    assert errors[1] < 0.5 * errors[0]


def test_far_barrier_equals_vanilla(market):
    option = BarrierOption(100, 1e4, T, True, direction="up", knock="out")
    assert price(option, market) == pytest.approx(vanilla(100, True, market), rel=1e-10)


@pytest.mark.parametrize("direction,spot", [("up", 125.0), ("down", 75.0)])
@pytest.mark.parametrize("is_call", [True, False])
def test_already_breached(direction, spot, is_call):
    market = Market(spot, 0.05, 0.02)
    with np.errstate(all="raise"):
        out = price(barrier(direction, "out", is_call, rebate=3.0), market)
        knock_in = price(barrier(direction, "in", is_call, rebate=3.0), market)
    assert out == pytest.approx(3.0 * np.exp(-0.05 * T), rel=1e-14)
    assert knock_in == pytest.approx(vanilla(100, is_call, market), rel=1e-14)


@pytest.mark.parametrize("direction,knock,is_call", TYPES)
def test_strike_equal_barrier_continuous(market, direction, knock, is_call):
    level = BARRIER[direction]
    at = price(barrier(direction, knock, is_call, strike=level), market)
    for strike in (level * (1 - 1e-6), level * (1 + 1e-6)):
        near = price(barrier(direction, knock, is_call, strike=strike), market)
        assert near == pytest.approx(at, rel=1e-5, abs=1e-9)


def test_greeks_fall_back_to_bump(market):
    option = barrier("down", "out", True)
    greeks = ENGINE.greeks(option, market)
    assert set(greeks) == {"delta", "gamma", "vega", "theta", "rho", "epsilon"}
    h = 1e-4 * 100
    bumped = (
        price(option, market.bumped(spot=100 + h)) - price(option, market.bumped(spot=100 - h))
    ) / (2 * h)
    assert greeks["delta"] == pytest.approx(bumped, rel=1e-8)


@pytest.mark.parametrize("direction,spot,level", [("up", 105.0, 100.0), ("down", 95.0, 100.0)])
@pytest.mark.parametrize("knock", ["in", "out"])
def test_bgk_rejects_spot_beyond_barrier(direction, spot, level, knock):
    # With discrete fixings in (0, T], spot beyond the barrier today is not a knock-out yet,
    # and BGK has no formula for it: refuse instead of returning the breached value.
    from derivatives_pricing.engines.base import UnsupportedCombination

    option = BarrierOption(110, level, T, False, direction=direction, knock=knock, monitoring=12)
    with pytest.raises(UnsupportedCombination, match="beyond the barrier"):
        price(option, Market(spot, 0.05, 0.02))


def test_barrier_prices_never_negative(market):
    cases = itertools.product(
        ("up", "down"), ("in", "out"), (True, False), (50, 100, 150), (0.01, 1.0)
    )
    for direction, knock, is_call, strike, expiry in cases:
        level = 120.0 if direction == "up" else 80.0
        option = BarrierOption(strike, level, expiry, is_call, direction=direction, knock=knock)
        assert price(option, market) >= 0, (direction, knock, is_call, strike, expiry)
