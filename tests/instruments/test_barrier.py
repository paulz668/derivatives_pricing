import numpy as np
import pytest

from derivatives_pricing.instruments import BarrierOption, EuropeanOption


def test_up_and_out_call(grid):
    paths, times = grid
    option = BarrierOption(100, 135, 1, True, direction="up", knock="out")
    np.testing.assert_allclose(option.payoff(paths, times), [0, 0])


def test_up_and_in_call(grid):
    paths, times = grid
    option = BarrierOption(100, 135, 1, True, direction="up", knock="in")
    np.testing.assert_allclose(option.payoff(paths, times), [40, 0])


@pytest.mark.parametrize("direction,barrier", [("up", 135), ("down", 75)])
@pytest.mark.parametrize("is_call", [True, False])
def test_in_plus_out_equals_vanilla(grid, direction, barrier, is_call):
    paths, times = grid
    knock_in = BarrierOption(100, barrier, 1, is_call, direction=direction, knock="in")
    knock_out = BarrierOption(100, barrier, 1, is_call, direction=direction, knock="out")
    vanilla = EuropeanOption(100, 1, is_call).payoff(paths[:, -1])
    np.testing.assert_allclose(
        knock_in.payoff(paths, times) + knock_out.payoff(paths, times), vanilla
    )


def test_rebate_paid_when_knocked_out(grid):
    paths, times = grid
    option = BarrierOption(100, 135, 1, True, direction="up", knock="out", rebate=3)
    np.testing.assert_allclose(option.payoff(paths, times), [3, 0])


def test_discrete_monitoring_misses_between_fixings(grid):
    paths, times = grid
    # fixings at t=0.5 and t=1.0: path 2 min over fixings is 60 -> hits 75 either way,
    # path 1 max over fixings is 140 -> hits 135
    option = BarrierOption(100, 135, 1, True, direction="up", knock="out", monitoring=2)
    np.testing.assert_allclose(option.payoff(paths, times), [0, 0])
    option = BarrierOption(100, 145, 1, True, direction="up", knock="out", monitoring=2)
    np.testing.assert_allclose(option.payoff(paths, times), [40, 0])


@pytest.mark.parametrize(
    "kwargs",
    [{"direction": "sideways"}, {"knock": "maybe"}, {"monitoring": 0}, {"rebate": -1}],
)
def test_invalid_barrier_terms_raise(kwargs):
    with pytest.raises(ValueError):
        BarrierOption(100, 120, 1, True, **kwargs)


@pytest.mark.parametrize("times", [np.linspace(0, 0.5, 5), np.linspace(0, 2.0, 5)])
def test_barrier_grid_must_span_zero_to_expiry(times):
    paths = np.full((2, 5), 100.0)
    with pytest.raises(ValueError, match="time grid"):
        BarrierOption(100, 120, 1.0, True).payoff(paths, times)
