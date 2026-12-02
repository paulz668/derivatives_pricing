import warnings

import numpy as np
import pytest

from derivatives_pricing.engines.analytic import AnalyticEngine
from derivatives_pricing.instruments import EuropeanOption
from derivatives_pricing.market import Market
from derivatives_pricing.models import CEV, BlackScholes

MARKET = Market(100, 0.05, 0.02)


def normals(n_paths, n_steps, seed=0, factors=1):
    return np.random.default_rng(seed).standard_normal((n_paths, n_steps, factors))


def atm_scale(vol, beta, spot=100.0):
    """Scale giving local volatility ``vol`` at ``spot``: delta * spot**beta = vol."""
    return vol * spot ** (-beta)


@pytest.mark.parametrize(
    "kwargs", [{"scale": 0}, {"elasticity": -1}, {"elasticity": 1}, {"elasticity": 1.5}]
)
def test_validation(kwargs):
    with pytest.raises(ValueError):
        CEV(**({"scale": 1.0, "elasticity": -0.5} | kwargs))


def test_parameters():
    model = CEV(scale=2.0, elasticity=-0.5)
    assert (model.scale, model.elasticity, CEV.vol_param) == (2.0, -0.5, "scale")
    assert model.exponent == 0.5


@pytest.mark.parametrize(
    "beta,schemes",
    [
        (-0.7, ("exact", "euler")),
        (-0.5, ("exact", "euler", "milstein")),
        (-0.3, ("exact", "euler", "milstein", "second_order")),
        (0.0, ("exact", "euler", "milstein", "second_order")),
        (0.4, ("exact",)),
    ],
)
def test_schemes_depend_on_elasticity(beta, schemes):
    # With diffusion delta S^(1+beta), Milstein's correction ~ S^(2 beta + 1) / S and the
    # second-order terms are unbounded near the absorbing zero unless beta >= -1/2
    # (resp. -1/3); for beta > 0 the diffusion is superlinear and only exact sampling is safe.
    assert CEV(1.0, beta).schemes == schemes


@pytest.mark.parametrize(
    "beta,scheme",
    [(b, s) for b in (-0.9, -0.5, -0.3) for s in CEV(1.0, b).schemes],
)
def test_martingale(scheme, beta):
    T = 1.0
    model = CEV(atm_scale(0.2, beta), beta)
    n_steps = 1 if scheme == "exact" else 100  # exact needs no time stepping
    z = normals(100_000, n_steps, factors=model.factors(scheme))
    spot = model.simulate(MARKET, np.linspace(0, T, n_steps + 1), z, scheme).spot
    discounted = np.exp(-(0.05 - 0.02) * T) * spot[:, -1]
    se = discounted.std(ddof=1) / np.sqrt(discounted.size)
    assert abs(discounted.mean() - 100) < 3 * se


def test_absorption_no_nan():
    model = CEV(atm_scale(0.6, -0.5), -0.5)
    with np.errstate(all="raise"), warnings.catch_warnings():
        warnings.simplefilter("error")
        for scheme in model.schemes:
            z = normals(20_000, 25, factors=model.factors(scheme))
            paths = model.simulate(MARKET, np.linspace(0, 2, 26), z, scheme)
            spot = paths.spot
            assert not np.isnan(spot).any() and not np.isnan(paths.log_vol).any()
            hit = np.cumsum(spot <= 0, axis=1) > 0
            assert hit[:, -1].any(), scheme
            assert (spot[hit] == 0).all()
            assert (paths.log_vol[hit] == 0).all()


def test_log_vol_is_local_vol():
    model = CEV(2.0, -0.5)
    paths = model.simulate(MARKET, np.linspace(0, 1, 5), normals(10, 4), "euler")
    np.testing.assert_allclose(paths.log_vol, 2.0 * paths.spot**-0.5)  # delta S^beta


def test_near_zero_matches_black_scholes():
    T, beta = 1.0, -0.001
    model = CEV(atm_scale(0.25, beta), beta)
    spot = model.simulate(MARKET, np.linspace(0, T, 201), normals(100_000, 200), "euler").spot
    payoff = np.exp(-0.05 * T) * np.maximum(spot[:, -1] - 100, 0)
    se = payoff.std(ddof=1) / np.sqrt(payoff.size)
    exact = AnalyticEngine(BlackScholes(0.25)).price(EuropeanOption(100, T, True), MARKET).value
    assert abs(payoff.mean() - exact) < 3 * se + 0.005 * exact


HARSH = CEV(atm_scale(0.6, -0.9), -0.9)  # absorption is likely: local vol 60%, T = 2


def test_exact_absorption_probability():
    from scipy.special import gammaincc

    T, beta = 2.0, -0.9
    market = Market(100, 0.03, 0.03)  # no drift: tau = T
    z = np.random.default_rng(3).standard_normal((200_000, 1, 3))
    spot = HARSH.simulate(market, np.array([0.0, T]), z, "exact").spot
    k = -beta  # 1 - exponent
    lam = 100 ** (2 * k) / (HARSH.scale**2 * k**2) / (2 * T)
    expected = gammaincc(1 / (2 * k), lam)
    absorbed = (spot[:, -1] == 0).mean()
    assert abs(absorbed - expected) < 3 * np.sqrt(expected * (1 - expected) / 200_000)
    assert 0.01 < expected < 0.99


@pytest.mark.parametrize("n_steps", [1, 20])
def test_exact_martingale_when_absorption_likely(n_steps):
    T = 2.0
    n_paths = 200_000 if n_steps == 1 else 40_000  # the exact sampler's Poisson inverse is slow
    z = np.random.default_rng(4).standard_normal((n_paths, n_steps, 3))
    spot = HARSH.simulate(MARKET, np.linspace(0, T, n_steps + 1), z, "exact").spot
    discounted = np.exp(-(0.05 - 0.02) * T) * spot[:, -1]
    se = discounted.std(ddof=1) / np.sqrt(discounted.size)
    assert abs(discounted.mean() - 100) < 3 * se


def test_exact_agrees_with_fine_euler():
    T, beta = 1.0, -0.5
    model = CEV(atm_scale(0.25, beta), beta)
    exact = model.simulate(
        MARKET,
        np.array([0.0, T]),
        np.random.default_rng(5).standard_normal((100_000, 1, 3)),
        "exact",
    ).spot[:, -1]
    euler = model.simulate(
        MARKET, np.linspace(0, T, 401), normals(100_000, 400, seed=6), "euler"
    ).spot[:, -1]
    a, b = (np.exp(-0.05 * T) * np.maximum(x - 100, 0) for x in (exact, euler))
    se = np.hypot(a.std(ddof=1), b.std(ddof=1)) / np.sqrt(100_000)
    assert abs(a.mean() - b.mean()) < 3 * se


def test_exact_uses_three_factors():
    assert HARSH.factors("exact") == 3
    assert HARSH.factors("euler") == 1


def test_beta_zero_is_black_scholes():
    cev, bs = CEV(0.25, 0.0), BlackScholes(0.25)
    assert cev.schemes == bs.schemes
    times, z = np.linspace(0, 1, 5), normals(100, 4)
    for scheme in bs.schemes:
        np.testing.assert_array_equal(
            cev.simulate(MARKET, times, z, scheme).spot, bs.simulate(MARKET, times, z, scheme).spot
        )


def positive_beta_cdf(model, market, T):
    """P(S_T <= s) for beta > 0, from the noncentral chi-square law of
    Z = S^{-2 beta} / (delta beta)^2."""
    from scipy.stats import ncx2

    beta, delta = model.elasticity, model.scale
    mu = market.rate - market.dividend_yield
    k = -beta
    tau = -np.expm1(-2 * mu * k * T) / (2 * mu * k) if mu else T
    c = delta**2 * k**2
    z0 = market.spot ** (2 * k) / c
    d = 2 + 1 / beta

    def cdf(s):
        x = np.asarray(s) * np.exp(-mu * T)
        return ncx2.sf(x ** (2 * k) / c / tau, d, z0 / tau)

    return cdf


@pytest.mark.parametrize("beta", [0.3, 0.7])
def test_positive_beta_transition_matches_density(beta):
    from scipy.stats import kstest

    model, T = CEV(atm_scale(0.4, beta), beta), 1.0
    z = np.random.default_rng(7).standard_normal((200_000, 1, 3))
    spot = model.simulate(MARKET, np.array([0.0, T]), z, "exact").spot[:, -1]
    assert kstest(spot, positive_beta_cdf(model, MARKET, T)).pvalue > 1e-3


def test_positive_beta_is_strict_local_martingale():
    model, T = CEV(atm_scale(1.0, 0.7), 0.7), 1.0
    z = np.random.default_rng(8).standard_normal((200_000, 1, 3))
    terminal = model.simulate(MARKET, np.array([0.0, T]), z, "exact").spot[:, -1]
    se = terminal.std(ddof=1) / np.sqrt(terminal.size)
    expected = model.expected_terminal(MARKET, T)
    assert abs(terminal.mean() - expected) < 3 * se
    assert 100 * np.exp((0.05 - 0.02) * T) - expected > 10 * se


def test_expected_terminal_is_forward_when_not_positive():
    for beta in (-0.5, 0.0):
        assert CEV(1.0, beta).expected_terminal(MARKET, 2.0) == pytest.approx(
            100 * np.exp(0.03 * 2.0), rel=1e-14
        )


def test_positive_beta_rejects_discretisation():
    from derivatives_pricing.engines.base import UnsupportedCombination
    from derivatives_pricing.engines.monte_carlo import MonteCarloEngine

    model = CEV(atm_scale(0.25, 0.5), 0.5)
    assert model.schemes == ("exact",)
    for scheme in ("euler", "milstein", "second_order"):
        with pytest.raises(UnsupportedCombination, match="superlinear"):
            MonteCarloEngine(model, scheme=scheme)


def test_positive_beta_no_nan():
    model = CEV(atm_scale(0.8, 0.5), 0.5)
    z = np.random.default_rng(9).standard_normal((20_000, 12, 3))
    with np.errstate(all="raise"), warnings.catch_warnings():
        warnings.simplefilter("error")
        spot = model.simulate(MARKET, np.linspace(0, 2, 13), z, "exact").spot
    assert np.isfinite(spot).all() and (spot > 0).all()


@pytest.mark.parametrize("beta", [-1e-5, 1e-5, -1e-3, 1e-3])
def test_exact_sampler_near_zero_is_finite_and_black_scholes(beta):
    # The Poisson mean grows like 1/beta^2 near zero; the sampler must stay finite and
    # converge to geometric Brownian motion.
    from derivatives_pricing.engines.analytic import AnalyticEngine
    from derivatives_pricing.engines.monte_carlo import MonteCarloEngine
    from derivatives_pricing.instruments import EuropeanOption

    model, option = CEV(atm_scale(0.3, beta), beta), EuropeanOption(100, 2.0, True)
    mc = MonteCarloEngine(model, n_paths=40_000, n_steps=1, seed=10).price(option, MARKET)
    exact = AnalyticEngine(BlackScholes(0.3)).price(option, MARKET).value
    assert np.isfinite(mc.value) and np.isfinite(mc.std_error)
    assert abs(mc.value - exact) < 3 * mc.std_error + 0.01 * exact


def test_exact_mc_greeks_are_stable_for_positive_beta():
    from derivatives_pricing.engines.analytic import AnalyticEngine
    from derivatives_pricing.engines.monte_carlo import MonteCarloEngine
    from derivatives_pricing.instruments import EuropeanOption

    model, option = CEV(atm_scale(0.3, 0.5), 0.5), EuropeanOption(100, 1.0, True)
    which = ("delta", "gamma", "theta", "vega")
    exact = AnalyticEngine(model).greeks(option, MARKET, which=which)
    for seed in (1, 2, 3):
        mc = MonteCarloEngine(model, n_paths=200_000, n_steps=1, seed=seed).greeks(
            option, MARKET, which=which
        )
        for name in which:
            assert mc[name] == pytest.approx(exact[name], rel=0.05), (seed, name)
