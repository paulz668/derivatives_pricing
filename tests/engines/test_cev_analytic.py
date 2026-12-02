import numpy as np
import pytest
from scipy.stats import norm

from derivatives_pricing.engines.analytic import AnalyticEngine
from derivatives_pricing.engines.analytic.cev import schroder_price
from derivatives_pricing.engines.monte_carlo import MonteCarloEngine
from derivatives_pricing.instruments import EuropeanOption
from derivatives_pricing.market import Market
from derivatives_pricing.models import CEV, BlackScholes


def atm_scale(vol, beta, spot=100.0):
    """Scale giving local volatility ``vol`` at ``spot``: delta * spot**beta = vol."""
    return vol * spot ** (-beta)


def price(model, option, market):
    return AnalyticEngine(model).price(option, market).value


@pytest.mark.parametrize("strike", [80.0, 100.0, 120.0])
@pytest.mark.parametrize("expiry", [0.5, 2.0])
def test_beta_zero_matches_method_of_images(strike, expiry):
    # beta = 0 and r = q: S is a driftless Brownian motion absorbed at 0, whose density on
    # (0, inf) is the free density minus its image; so call = e^{-rT}[Bach(S) - Bach(-S)].
    delta, spot, r = 20.0, 100.0, 0.03
    std = delta * np.sqrt(expiry)

    def bachelier(s):
        d = (s - strike) / std
        return (s - strike) * norm.cdf(d) + std * norm.pdf(d)

    expected = np.exp(-r * expiry) * (bachelier(spot) - bachelier(-spot))
    # Exponent 0 is the notes' beta = -1, outside the model's range, so test the formula.
    call = schroder_price(spot, strike, expiry, r, r, delta, 0.0, True)
    assert call == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("beta", [-0.95, -0.5, -0.05])
@pytest.mark.parametrize("strike", [80.0, 100.0, 125.0])
def test_put_call_parity(market, beta, strike):
    model, T = CEV(atm_scale(0.25, beta), beta), 1.0
    call = price(model, EuropeanOption(strike, T, True), market)
    put = price(model, EuropeanOption(strike, T, False), market)
    assert call - put == pytest.approx(
        100 * np.exp(-0.02 * T) - strike * np.exp(-0.05 * T), rel=1e-10
    )


@pytest.mark.parametrize("beta", [-0.9, -0.5])
@pytest.mark.parametrize("is_call", [True, False])
def test_matches_exact_monte_carlo(market, beta, is_call):
    model, option = CEV(atm_scale(0.25, beta), beta), EuropeanOption(100, 1.0, is_call)
    mc = MonteCarloEngine(model, n_paths=100_000, n_steps=1, scheme="exact", seed=2).price(
        option, market
    )
    assert abs(mc.value - price(model, option, market)) < 3 * mc.std_error


def test_absorption_likely_matches_exact_monte_carlo(market):
    model, option = CEV(atm_scale(0.6, -0.9), -0.9), EuropeanOption(100, 2.0, False)
    mc = MonteCarloEngine(model, n_paths=100_000, n_steps=1, scheme="exact", seed=3).price(
        option, market
    )
    assert abs(mc.value - price(model, option, market)) < 3 * mc.std_error


def test_near_zero_approaches_black_scholes(market):
    option = EuropeanOption(100, 1.0, True)
    cev = price(CEV(atm_scale(0.25, -0.001), -0.001), option, market)
    assert cev == pytest.approx(price(BlackScholes(0.25), option, market), rel=5e-3)


@pytest.mark.parametrize("beta", [-0.95, -0.05])
@pytest.mark.parametrize("is_call", [True, False])
def test_finite_for_extreme_elasticity(market, beta, is_call):
    value = price(CEV(atm_scale(0.25, beta), beta), EuropeanOption(100, 1.0, is_call), market)
    assert np.isfinite(value) and value >= 0


def test_greeks_fall_back_to_bump(market):
    greeks = AnalyticEngine(CEV(atm_scale(0.25, -0.5), -0.5)).greeks(
        EuropeanOption(100, 1.0, True), market
    )
    assert set(greeks) == {"delta", "gamma", "vega", "theta", "rho", "epsilon"}
    assert 0 < greeks["delta"] < 1 and greeks["gamma"] > 0 and greeks["vega"] > 0


@pytest.mark.parametrize("strike", [80.0, 100.0, 120.0])
def test_beta_zero_with_drift_matches_time_changed_images(strike):
    # With drift mu = r - q, S_T = e^{mu T} X_tau for X a driftless absorbed Brownian motion
    # (volatility delta) run for tau = (1 - e^{-2 mu T}) / (2 mu).
    delta, spot, r, q, T = 20.0, 100.0, 0.05, 0.01, 1.5
    mu = r - q
    tau = -np.expm1(-2 * mu * T) / (2 * mu)
    std, k = delta * np.sqrt(tau), strike * np.exp(-mu * T)

    def bachelier(s):
        d = (s - k) / std
        return (s - k) * norm.cdf(d) + std * norm.pdf(d)

    expected = np.exp(-r * T) * np.exp(mu * T) * (bachelier(spot) - bachelier(-spot))
    call = schroder_price(spot, strike, T, r, q, delta, 0.0, True)
    assert call == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize(
    "beta,expiry,strike", [(-0.01, 1e-6, 100.0), (-0.001, 1e-4, 100.0), (-0.0001, 0.01, 110.0)]
)
def test_noncentral_chi_square_failure_raises(beta, expiry, strike):
    # scipy's noncentral chi-square breaks down for huge noncentrality: never return NaN or a
    # negative price, raise instead.
    import warnings

    from derivatives_pricing.engines.base import UnsupportedCombination

    model, market = CEV(atm_scale(0.25, beta), beta), Market(100, 0.05, 0.01)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        try:
            value = price(model, EuropeanOption(strike, expiry, True), market)
        except UnsupportedCombination:
            return
    assert np.isfinite(value) and value >= 0


def test_beta_zero_is_black_scholes(market):
    for is_call in (True, False):
        option = EuropeanOption(100, 1.0, is_call)
        assert price(CEV(0.25, 0.0), option, market) == pytest.approx(
            price(BlackScholes(0.25), option, market), rel=1e-12
        )


def test_continuous_across_zero_from_below(market):
    option = EuropeanOption(100, 1.0, True)
    below = price(CEV(atm_scale(0.25, -1e-3), -1e-3), option, market)
    assert below == pytest.approx(price(CEV(0.25, 0.0), option, market), rel=1e-3)
