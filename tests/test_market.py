import numpy as np
import pytest

from derivatives_pricing.market import Market


def test_market_fields():
    m = Market(100, 0.05, 0.02)
    assert (m.spot, m.rate, m.dividend_yield) == (100, 0.05, 0.02)


def test_dividend_default_zero():
    assert Market(100, 0.05).dividend_yield == 0.0


@pytest.mark.parametrize("spot", [0, -1])
def test_spot_must_be_positive(spot):
    with pytest.raises(ValueError):
        Market(spot, 0.05)


def test_negative_rate_allowed():
    assert Market(100, -0.01).rate == -0.01


def test_discount():
    assert Market(100, 0.05).discount(2.0) == pytest.approx(np.exp(-0.1))


def test_bumped_returns_new_market():
    m = Market(100, 0.05)
    assert m.bumped(spot=101).spot == 101
    assert m.spot == 100
