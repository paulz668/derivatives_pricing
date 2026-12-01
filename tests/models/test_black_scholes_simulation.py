import numpy as np
import pytest

from derivatives_pricing.market import Market
from derivatives_pricing.models import BlackScholes

MARKET = Market(100, 0.05, 0.02)
MODEL = BlackScholes(0.25)


def normals(n_paths, n_steps, seed=0):
    return np.random.default_rng(seed).standard_normal((n_paths, n_steps, 1))


def test_exact_matches_closed_form_path():
    T, z = 1.5, 0.5
    paths = MODEL.simulate(MARKET, np.array([0.0, T]), np.full((1, 1, 1), z), "exact")
    expected = 100 * np.exp((0.05 - 0.02 - 0.5 * 0.25**2) * T + 0.25 * np.sqrt(T) * z)
    assert paths.spot[0, -1] == pytest.approx(expected, rel=1e-14)
    np.testing.assert_array_equal(paths.times, [0.0, T])


def test_schemes_share_brownian_increments():
    times = np.linspace(0, 1, 65)
    z = normals(5000, 64)
    exact = MODEL.simulate(MARKET, times, z, "exact").spot[:, -1]
    milstein = MODEL.simulate(MARKET, times, z, "milstein").spot[:, -1]
    assert np.corrcoef(exact, milstein)[0, 1] > 0.999


@pytest.mark.parametrize("scheme", BlackScholes.schemes)
def test_martingale_all_schemes(scheme):
    T = 1.0
    spot = MODEL.simulate(MARKET, np.linspace(0, T, 51), normals(100_000, 50), scheme).spot
    discounted = np.exp(-(0.05 - 0.02) * T) * spot[:, -1]
    se = discounted.std(ddof=1) / np.sqrt(discounted.size)
    assert abs(discounted.mean() - 100) < 3 * se


def test_log_vol_is_sigma():
    paths = MODEL.simulate(MARKET, np.linspace(0, 1, 5), normals(3, 4), "euler")
    np.testing.assert_array_equal(paths.log_vol, 0.25)
    assert paths.log_vol.shape == paths.spot.shape


def test_unknown_scheme_raises():
    with pytest.raises(ValueError):
        MODEL.simulate(MARKET, np.linspace(0, 1, 5), normals(3, 4), "runge")
