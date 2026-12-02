import numpy as np
import pytest

from derivatives_pricing.engines.analytic import AnalyticEngine
from derivatives_pricing.engines.base import UnsupportedCombination
from derivatives_pricing.engines.monte_carlo import MonteCarloEngine
from derivatives_pricing.engines.monte_carlo.engine import time_grid
from derivatives_pricing.engines.monte_carlo.estimators import mean_and_se
from derivatives_pricing.instruments import (
    AsianOption,
    AssetOrNothingOption,
    CashOrNothingOption,
    EuropeanOption,
    Forward,
)
from derivatives_pricing.instruments.base import observation_columns
from derivatives_pricing.models import BlackScholes, Heston

BS = BlackScholes(0.25)
T = 1.0


def within(result, exact, n_se=3.0):
    return abs(result.value - exact) < n_se * result.std_error


def test_mean_and_se_plain():
    samples = np.array([1.0, 2, 3, 5, 4, 3])
    mean, se = mean_and_se(samples, antithetic=False)
    assert mean == pytest.approx(3.0)
    assert se == pytest.approx(samples.std(ddof=1) / np.sqrt(6))


def test_mean_and_se_antithetic():
    mean, se = mean_and_se(np.array([1.0, 2, 3, 5, 4, 3]), antithetic=True)
    assert mean == pytest.approx(3.0)
    assert se == pytest.approx(0.0)


def test_time_grid_includes_fixings():
    times = time_grid(1.0, 50, 3)
    columns = observation_columns(times, 1.0, 3)
    np.testing.assert_array_equal(times[columns], [1 / 3, 2 / 3, 1.0])
    assert times[0] == 0.0 and times[-1] == 1.0
    assert np.all(np.diff(times) > 1e-9)


def test_time_grid_continuous_is_uniform():
    np.testing.assert_array_equal(time_grid(2.0, 4, "continuous"), [0, 0.5, 1, 1.5, 2])


@pytest.mark.parametrize("scheme", BlackScholes.schemes)
@pytest.mark.parametrize("is_call", [True, False])
def test_european_matches_analytic(market, scheme, is_call):
    option = EuropeanOption(100, T, is_call)
    result = MonteCarloEngine(BS, n_paths=100_000, n_steps=50, scheme=scheme, seed=1).price(
        option, market
    )
    assert result.method == f"mc-{scheme}"
    assert within(result, AnalyticEngine(BS).price(option, market).value)


@pytest.mark.parametrize(
    "option",
    [
        CashOrNothingOption(100, T, True, payout=10),
        CashOrNothingOption(100, T, False, payout=10),
        AssetOrNothingOption(100, T, True),
        AssetOrNothingOption(100, T, False),
        Forward(95, T),
    ],
)
def test_binaries_and_forward_match_analytic(market, option):
    engine = MonteCarloEngine(BS, n_paths=100_000, n_steps=1, scheme="exact", seed=2)
    assert within(engine.price(option, market), AnalyticEngine(BS).price(option, market).value)


def test_asian_single_fixing_equals_european(market):
    engine = MonteCarloEngine(BS, n_paths=10_000, n_steps=20, seed=3)
    asian = engine.price(AsianOption(T, True, strike=100, monitoring=1), market)
    european = engine.price(EuropeanOption(100, T, True), market)
    assert asian.value == european.value
    assert asian.std_error == european.std_error


def test_odd_paths_antithetic_raises():
    with pytest.raises(ValueError):
        MonteCarloEngine(BS, n_paths=1001)


def test_odd_paths_allowed_without_antithetic(market):
    engine = MonteCarloEngine(BS, n_paths=1001, antithetic=False, seed=0, n_steps=2)
    assert engine.price(EuropeanOption(100, T, True), market).std_error > 0


def test_unsupported_scheme_raises():
    with pytest.raises(UnsupportedCombination):
        MonteCarloEngine(Heston(0.04, 2, 0.04, 0.5, -0.7), scheme="exact")


def test_seed_none_is_reproducible(market):
    engine = MonteCarloEngine(BS, n_paths=2000, n_steps=5)
    assert engine.seed is not None
    option = EuropeanOption(100, T, True)
    assert engine.price(option, market).value == engine.price(option, market).value


def test_mc_greeks_with_crn(market):
    option = EuropeanOption(100, T, True)
    engine = MonteCarloEngine(BS, n_paths=200_000, n_steps=1, scheme="exact")
    mc = engine.greeks(option, market, which=("delta", "vega"))
    exact = AnalyticEngine(BS).greeks(option, market, which=("delta", "vega"))
    for name in mc:
        np.testing.assert_allclose(mc[name], exact[name], rtol=2e-2, err_msg=name)


def test_discrete_monitoring_non_divisible(market):
    engine = MonteCarloEngine(BS, n_paths=2000, n_steps=50, seed=4)
    result = engine.price(AsianOption(1, True, strike=100, monitoring=3), market)
    assert np.isfinite(result.value) and result.std_error > 0


def test_antithetic_reduces_error(market):
    option = EuropeanOption(100, T, True)
    kwargs = dict(n_paths=50_000, n_steps=1, scheme="exact", seed=5)
    with_av = MonteCarloEngine(BS, antithetic=True, **kwargs).price(option, market)
    without = MonteCarloEngine(BS, antithetic=False, **kwargs).price(option, market)
    assert with_av.std_error < without.std_error


def test_default_scheme_is_models_first():
    from derivatives_pricing.models import CEV

    assert MonteCarloEngine(BS, n_paths=2).scheme == "exact"
    assert MonteCarloEngine(CEV(2.0, -0.5), n_paths=2).scheme == "exact"
    assert MonteCarloEngine(Heston(0.04, 2, 0.04, 0.5, -0.7), n_paths=2).scheme == "euler"


def test_cev_milstein_rejected_for_low_elasticity():
    from derivatives_pricing.models import CEV

    with pytest.raises(UnsupportedCombination):
        MonteCarloEngine(CEV(2.0, -0.7), scheme="milstein")


@pytest.mark.parametrize("seed", [10, 11, 12])
def test_mc_digital_delta_is_stable(market, seed):
    option = CashOrNothingOption(100, T, True)
    engine = MonteCarloEngine(BS, n_paths=100_000, n_steps=1, scheme="exact", seed=seed)
    mc = engine.greeks(option, market, which=("delta",))["delta"]
    exact = AnalyticEngine(BS).greeks(option, market, which=("delta",))["delta"]
    assert mc == pytest.approx(exact, rel=0.08)
