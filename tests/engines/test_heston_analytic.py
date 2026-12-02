import numpy as np
import pytest

from derivatives_pricing.engines.analytic import AnalyticEngine
from derivatives_pricing.engines.analytic.heston import heston_characteristic_function
from derivatives_pricing.engines.base import UnsupportedCombination
from derivatives_pricing.engines.monte_carlo import MonteCarloEngine
from derivatives_pricing.instruments import EuropeanOption
from derivatives_pricing.market import Market
from derivatives_pricing.models import BlackScholes, Heston

MODEL = Heston(v0=0.04, kappa=2.0, theta=0.04, xi=0.5, rho=-0.7)


def price(model, option, market):
    return AnalyticEngine(model).price(option, market).value


def test_published_benchmark():
    # Fang & Oosterlee (2008), "A novel pricing method for European options based on
    # Fourier-cosine series expansions", SIAM J. Sci. Comput. 31(2), Heston test case.
    model = Heston(v0=0.0175, kappa=1.5768, theta=0.0398, xi=0.5751, rho=-0.5711)
    call = price(model, EuropeanOption(100, 1.0, True), Market(100, 0.0, 0.0))
    assert call == pytest.approx(5.785155450, rel=5e-9)  # README: relative error 3e-9


def test_characteristic_function_at_minus_i(market):
    value = heston_characteristic_function(-1j, MODEL, market, 1.5)
    assert value == pytest.approx(100 * np.exp((0.05 - 0.02) * 1.5), rel=1e-12)


def test_small_vol_of_vol_matches_black_scholes(market):
    model = Heston(v0=0.04, kappa=2.0, theta=0.04, xi=1e-4, rho=-0.7)
    option = EuropeanOption(100, 1.0, True)
    assert price(model, option, market) == pytest.approx(
        price(BlackScholes(0.2), option, market), rel=1e-5
    )


@pytest.mark.parametrize("strike", [60.0, 100.0, 200.0])
@pytest.mark.parametrize("expiry", [0.02, 1.0, 5.0])
def test_put_call_parity(market, strike, expiry):
    call = price(MODEL, EuropeanOption(strike, expiry, True), market)
    put = price(MODEL, EuropeanOption(strike, expiry, False), market)
    assert np.isfinite(call) and np.isfinite(put) and call >= 0 and put >= 0
    forward = 100 * np.exp(-0.02 * expiry) - strike * np.exp(-0.05 * expiry)
    assert call - put == pytest.approx(forward, abs=1e-8)


@pytest.mark.parametrize("strike", [90.0, 110.0])
@pytest.mark.parametrize("is_call", [True, False])
def test_matches_monte_carlo(market, strike, is_call):
    option = EuropeanOption(strike, 1.0, is_call)
    mc = MonteCarloEngine(MODEL, n_paths=100_000, n_steps=200, scheme="euler", seed=3).price(
        option, market
    )
    assert abs(mc.value - price(MODEL, option, market)) < 3 * mc.std_error


def test_greeks_default_skips_vega(market):
    greeks = AnalyticEngine(MODEL).greeks(EuropeanOption(100, 1.0, True), market)
    assert set(greeks) == {"delta", "gamma", "theta", "rho", "epsilon"}
    with pytest.raises(UnsupportedCombination):
        AnalyticEngine(MODEL).greeks(EuropeanOption(100, 1.0, True), market, which=("vega",))


def test_v0_sensitivity(market):
    assert AnalyticEngine(MODEL).sensitivity(EuropeanOption(100, 1.0, True), market, "v0") > 0


@pytest.mark.parametrize(
    "v0,expiry",
    [(0.0, 0.01), (1e-3, 0.03)],
)
def test_small_total_variance_is_not_garbage(v0, expiry):
    # With little variance to accumulate, a K = 250 call on S = 100 is worth (almost) nothing,
    # and the put is (almost exactly) its intrinsic forward value.
    model = Heston(v0=v0, kappa=2.0, theta=0.04, xi=1.0, rho=-0.9)
    market = Market(100, 0.03)
    call = price(model, EuropeanOption(250, expiry, True), market)
    put = price(model, EuropeanOption(250, expiry, False), market)
    assert 0 <= call < 1e-4
    assert put == pytest.approx(250 * np.exp(-0.03 * expiry) - 100, abs=1e-4)


@pytest.mark.parametrize("rho", [-1.0, 1.0])
@pytest.mark.parametrize("strike", [40.0, 160.0])
def test_deep_out_of_the_money_short_dated(market, rho, strike):
    model = Heston(v0=0.04, kappa=2.0, theta=0.04, xi=0.5, rho=rho)
    for is_call in (True, False):
        value = price(model, EuropeanOption(strike, 0.02, is_call), market)
        assert np.isfinite(value) and value >= 0


@pytest.mark.parametrize("strike", [80.0, 100.0, 125.0])
def test_matches_gil_pelaez_on_standard_parameters(market, strike):
    # Independent inversion (Gil-Pelaez) with the same characteristic function.
    from scipy.integrate import quad

    from derivatives_pricing.engines.analytic.heston import heston_characteristic_function

    T, log_k = 1.0, np.log(strike)
    forward = 100 * np.exp((0.05 - 0.02) * T)

    def probability(shift, scale):
        def integrand(u):
            phi = heston_characteristic_function(u - shift, MODEL, market, T)
            return (np.exp(-1j * u * log_k) * phi / (1j * u * scale)).real

        return 0.5 + quad(integrand, 0, np.inf, limit=500, epsabs=1e-13, epsrel=1e-11)[0] / np.pi

    expected = 100 * np.exp(-0.02 * T) * probability(1j, forward) - strike * np.exp(
        -0.05 * T
    ) * probability(0, 1)
    assert price(MODEL, EuropeanOption(strike, T, True), market) == pytest.approx(
        expected, rel=1e-8
    )


def test_degenerate_variance_raises_instead_of_guessing():
    # v0 = 0 and T = 0.001: almost no variance accrues, the characteristic function barely
    # decays and cannot be inverted reliably, so pricing must fail loudly.
    model = Heston(v0=0.0, kappa=2.0, theta=0.04, xi=1.0, rho=-0.9)
    with pytest.raises(UnsupportedCombination, match="decays too slowly"):
        price(model, EuropeanOption(110, 0.001, True), Market(100, 0.03))


def test_deep_out_of_the_money_put_is_accurate(market):
    # Priced directly by Lewis's formula (not by parity from a deep-ITM call), so a tiny put
    # carries no cancellation noise; reference: independent Gil-Pelaez inversion.
    from scipy.integrate import quad

    from derivatives_pricing.engines.analytic.heston import heston_characteristic_function

    K, T = 40.0, 0.25
    log_k, forward = np.log(K), 100 * np.exp((0.05 - 0.02) * T)

    def probability(shift, scale):
        def integrand(u):
            phi = heston_characteristic_function(u - shift, MODEL, market, T)
            return (np.exp(-1j * u * log_k) * phi / (1j * u * scale)).real

        value = quad(integrand, 0, np.inf, limit=1000, epsabs=1e-14, epsrel=1e-13)[0]
        return 0.5 + value / np.pi

    expected = K * np.exp(-0.05 * T) * (1 - probability(0, 1)) - 100 * np.exp(-0.02 * T) * (
        1 - probability(1j, forward)
    )
    put = price(MODEL, EuropeanOption(K, T, False), market)
    assert put >= 0
    assert put == pytest.approx(expected, abs=1e-11)
