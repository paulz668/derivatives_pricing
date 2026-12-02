import itertools

import numpy as np
import pytest

import derivatives_pricing as dp

MARKET = dp.Market(100, 0.05, 0.02)
MODELS = {
    "black_scholes": dp.BlackScholes(0.25),
    "cev": dp.CEV(0.25 * 100**0.5, -0.5),
    "heston": dp.Heston(0.04, 2.0, 0.04, 0.5, -0.7),
}
T = 1.0


def instruments():
    yield dp.Forward(100, T)
    for is_call in (True, False):
        yield dp.EuropeanOption(100, T, is_call)
        yield dp.CashOrNothingOption(100, T, is_call)
        yield dp.AssetOrNothingOption(100, T, is_call)
    for average, strike, monitoring in itertools.product(
        ("arithmetic", "geometric"), (100, None), ("continuous", 12)
    ):
        yield dp.AsianOption(T, True, average=average, strike=strike, monitoring=monitoring)
    for (direction, barrier), knock, monitoring in itertools.product(
        (("up", 130), ("down", 80)), ("in", "out"), ("continuous", 12)
    ):
        yield dp.BarrierOption(
            100, barrier, T, True, direction=direction, knock=knock, monitoring=monitoring
        )


@pytest.mark.parametrize("model", MODELS.values(), ids=MODELS.keys())
def test_every_instrument_prices(model):
    engine = dp.MonteCarloEngine(model, n_paths=4000, n_steps=24, seed=0)
    for instrument in instruments():
        result = engine.price(instrument, MARKET)
        assert np.isfinite(result.value), instrument
        assert result.std_error > 0, instrument
        if not isinstance(instrument, dp.Forward):
            assert result.value >= 0, instrument


@pytest.mark.parametrize("model", MODELS.values(), ids=MODELS.keys())
def test_forward_is_model_free(model):
    forward = dp.Forward(100, T)
    mc = dp.MonteCarloEngine(model, n_paths=100_000, n_steps=5, seed=1).price(forward, MARKET)
    exact = dp.AnalyticEngine(model).price(forward, MARKET).value
    assert abs(mc.value - exact) < 3 * mc.std_error


@pytest.mark.parametrize("model", MODELS.values(), ids=MODELS.keys())
def test_far_barrier_equals_vanilla(model):
    engine = dp.MonteCarloEngine(model, n_paths=4000, n_steps=24, seed=2)
    barrier = engine.price(dp.BarrierOption(100, 10_000, T, True, direction="up"), MARKET)
    vanilla = engine.price(dp.EuropeanOption(100, T, True), MARKET)
    assert barrier.value == pytest.approx(vanilla.value, abs=1e-10)


@pytest.mark.parametrize("model", MODELS.values(), ids=MODELS.keys())
def test_geometric_below_arithmetic(model):
    engine = dp.MonteCarloEngine(model, n_paths=4000, n_steps=24, seed=3)
    arithmetic, geometric = (
        engine.price(dp.AsianOption(T, True, average=a, strike=100, monitoring=12), MARKET)
        for a in ("arithmetic", "geometric")
    )
    assert geometric.value <= arithmetic.value


@pytest.mark.parametrize("scheme", ["exact", "euler"])
def test_absorbed_cev_paths_raise_no_warnings(scheme):
    import warnings

    model = dp.CEV(0.6 * 100**0.9, -0.9)  # absorption is likely
    engine = dp.MonteCarloEngine(model, n_paths=4000, n_steps=12, scheme=scheme, seed=4)
    options = [
        dp.BarrierOption(100, 130, 2.0, True, direction="up", knock="out"),
        dp.AsianOption(2.0, True, average="geometric", strike=100),
        dp.AsianOption(2.0, True, average="geometric", strike=None, monitoring=12),
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for option in options:
            assert np.isfinite(engine.price(option, MARKET).value)
