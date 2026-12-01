import dataclasses

import numpy as np
import pytest

from derivatives_pricing.instruments import EuropeanOption, Forward


def test_european_call_put_payoff():
    s = np.array([80.0, 100.0, 120.0])
    np.testing.assert_array_equal(EuropeanOption(100, 1, True).payoff(s), [0, 0, 20])
    np.testing.assert_array_equal(EuropeanOption(100, 1, False).payoff(s), [20, 0, 0])


def test_forward_payoff():
    np.testing.assert_array_equal(Forward(100, 1).payoff(np.array([90.0, 110.0])), [-10, 10])


def test_is_call_accepts_numpy_bool():
    assert EuropeanOption(100, 1, np.True_).is_call is True


def test_is_call_rejects_non_bool():
    with pytest.raises(TypeError):
        EuropeanOption(100, 1, 1)


def test_numpy_float_strike_accepted():
    assert EuropeanOption(np.float64(100), 1, True).strike == 100


@pytest.mark.parametrize(
    "make",
    [
        lambda: EuropeanOption(0, 1, True),
        lambda: EuropeanOption(-5, 1, True),
        lambda: EuropeanOption(100, 0, True),
        lambda: EuropeanOption(100, -1, True),
        lambda: Forward(-1, 1),
        lambda: Forward(100, 0),
    ],
)
def test_invalid_terms_raise(make):
    with pytest.raises(ValueError):
        make()


def test_instruments_are_frozen():
    option = EuropeanOption(100, 1, True)
    with pytest.raises(dataclasses.FrozenInstanceError):
        option.strike = 1
