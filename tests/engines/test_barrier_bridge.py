import numpy as np
import pytest

from derivatives_pricing.engines.monte_carlo import MonteCarloEngine
from derivatives_pricing.engines.monte_carlo.bridge import (
    crossing_probability,
    survival_probability,
)
from derivatives_pricing.instruments import BarrierOption, EuropeanOption
from derivatives_pricing.market import Market
from derivatives_pricing.models import CEV, BlackScholes, Heston
from derivatives_pricing.processes.paths import Paths


def test_crossing_probability_up():
    p = crossing_probability(np.array([100.0]), np.array([105.0]), 110, np.array([0.2]), 0.1, "up")
    expected = np.exp(-2 * np.log(110 / 100) * np.log(110 / 105) / (0.04 * 0.1))
    assert p[0] == pytest.approx(expected, rel=1e-14)


def test_crossing_probability_down():
    p = crossing_probability(np.array([100.0]), np.array([95.0]), 90, np.array([0.2]), 0.1, "down")
    expected = np.exp(-2 * np.log(100 / 90) * np.log(95 / 90) / (0.04 * 0.1))
    assert p[0] == pytest.approx(expected, rel=1e-14)


def test_crossing_probability_edge_cases():
    x0 = np.array([100.0, 111.0, 100.0, 0.0])
    x1 = np.array([111.0, 100.0, 105.0, 0.0])
    vol = np.array([0.2, 0.2, 0.0, 0.0])
    with np.errstate(all="raise"):
        up = crossing_probability(x0, x1, 110, vol, 0.1, "up")
        down = crossing_probability(x0, x1, 90, vol, 0.1, "down")
    np.testing.assert_array_equal(up, [1.0, 1.0, 0.0, 0.0])
    assert down[3] == 1.0  # absorbed at zero is beyond a down barrier


def test_survival_probability_is_product():
    paths = Paths(
        times=np.array([0.0, 0.5, 1.0]),
        spot=np.array([[100.0, 104.0, 106.0]]),
        log_vol=np.full((1, 3), 0.2),
    )
    p1 = crossing_probability(np.array([100.0]), np.array([104.0]), 110, np.array([0.2]), 0.5, "up")
    p2 = crossing_probability(np.array([104.0]), np.array([106.0]), 110, np.array([0.2]), 0.5, "up")
    expected = (1 - p1) * (1 - p2)
    np.testing.assert_allclose(survival_probability(paths, 110, "up"), expected, rtol=1e-14)


def test_bridge_converges():
    market = Market(100, 0.05, 0.02)
    model = BlackScholes(0.25)

    def price(n_steps, monitoring):
        option = BarrierOption(
            100, 90, 1.0, True, direction="down", knock="out", monitoring=monitoring
        )
        engine = MonteCarloEngine(
            model, n_paths=50_000, n_steps=n_steps, scheme="exact", seed=n_steps
        )
        return engine.price(option, market)

    coarse, fine, discrete = price(25, "continuous"), price(200, "continuous"), price(25, 25)
    assert abs(coarse.value - fine.value) < 3 * np.hypot(coarse.std_error, fine.std_error)
    assert discrete.value - fine.value > 5 * np.hypot(discrete.std_error, fine.std_error)


@pytest.mark.parametrize(
    "model",
    [BlackScholes(0.25), CEV(0.25 * 100**0.5, -0.5), Heston(0.04, 2.0, 0.04, 0.5, -0.7)],
)
@pytest.mark.parametrize("direction,barrier", [("up", 130), ("down", 80)])
def test_in_out_parity_continuous(model, direction, barrier):
    market = Market(100, 0.05, 0.02)
    # Parity is algebraic (same paths), so a small sample suffices.
    engine = MonteCarloEngine(model, n_paths=2000, n_steps=50, seed=11)
    knock_in, knock_out = (
        engine.price(BarrierOption(100, barrier, 1.0, True, direction=direction, knock=k), market)
        for k in ("in", "out")
    )
    vanilla = engine.price(EuropeanOption(100, 1.0, True), market)
    assert knock_in.value + knock_out.value == pytest.approx(vanilla.value, abs=1e-10)
