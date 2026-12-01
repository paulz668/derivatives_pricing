import numpy as np
import pytest

from derivatives_pricing.instruments import AssetOrNothingOption, CashOrNothingOption

S = np.array([99.0, 100.0, 101.0])


def test_cash_or_nothing_payoff():
    np.testing.assert_array_equal(CashOrNothingOption(100, 1, True, payout=5).payoff(S), [0, 5, 5])
    np.testing.assert_array_equal(CashOrNothingOption(100, 1, False, payout=5).payoff(S), [5, 0, 0])


def test_cash_or_nothing_default_payout_one():
    assert CashOrNothingOption(100, 1, True).payout == 1.0


def test_asset_or_nothing_payoff():
    np.testing.assert_array_equal(AssetOrNothingOption(100, 1, True).payoff(S), [0, 100, 101])
    np.testing.assert_array_equal(AssetOrNothingOption(100, 1, False).payoff(S), [99, 0, 0])


@pytest.mark.parametrize(
    "make",
    [
        lambda: CashOrNothingOption(100, 1, True, payout=-1),
        lambda: CashOrNothingOption(0, 1, True),
        lambda: AssetOrNothingOption(100, 0, True),
    ],
)
def test_invalid_terms_raise(make):
    with pytest.raises(ValueError):
        make()


def test_is_call_rejects_non_bool():
    with pytest.raises(TypeError):
        AssetOrNothingOption(100, 1, "yes")
