import numpy as np
import pytest

from derivatives_pricing.instruments import AsianOption


def test_arithmetic_fixed_discrete(grid):
    paths, times = grid
    option = AsianOption(1, True, strike=100, monitoring=4)
    np.testing.assert_allclose(option.payoff(paths, times), [25, 0])


def test_arithmetic_floating_discrete_put(grid):
    paths, times = grid
    option = AsianOption(1, False, strike=None, monitoring=4)
    np.testing.assert_allclose(option.payoff(paths, times), [0, 15])


def test_geometric_discrete_matches_numpy(grid):
    paths, times = grid
    option = AsianOption(1, True, average="geometric", strike=100, monitoring=4)
    expected = np.maximum(np.exp(np.log(paths[:, 1:]).mean(axis=1)) - 100, 0)
    np.testing.assert_allclose(option.payoff(paths, times), expected)


def test_continuous_uses_trapezoid(grid):
    paths, times = grid
    option = AsianOption(1, True, strike=100)
    expected = np.maximum(np.trapezoid(paths, times, axis=1) / 1.0 - 100, 0)
    np.testing.assert_allclose(option.payoff(paths, times), expected)


def test_missing_fixing_raises(grid):
    paths, times = grid
    with pytest.raises(ValueError, match="not on time grid"):
        AsianOption(1, True, strike=100, monitoring=3).payoff(paths, times)


@pytest.mark.parametrize(
    "kwargs",
    [{"average": "harmonic"}, {"monitoring": 0}, {"monitoring": "daily"}, {"strike": -1}],
)
def test_invalid_asian_terms_raise(kwargs):
    with pytest.raises(ValueError):
        AsianOption(1, True, **kwargs)
