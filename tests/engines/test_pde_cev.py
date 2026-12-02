import numpy as np
import pytest

from derivatives_pricing.engines.analytic import AnalyticEngine
from derivatives_pricing.engines.monte_carlo import MonteCarloEngine
from derivatives_pricing.engines.pde import PDEEngine
from derivatives_pricing.instruments import (
    AssetOrNothingOption,
    CashOrNothingOption,
    EuropeanOption,
)
from derivatives_pricing.market import Market
from derivatives_pricing.models import CEV


def model(beta, vol=0.25):
    return CEV(vol * 100 ** (-beta), beta)  # local vol at 100 equals vol


@pytest.mark.parametrize("beta", [-0.9, -0.5])
@pytest.mark.parametrize("is_call", [True, False])
@pytest.mark.parametrize("spot", [90.0, 100.0, 110.0])
def test_cev_pde_matches_schroder(beta, is_call, spot):
    market, option = Market(spot, 0.05, 0.02), EuropeanOption(100, 1.0, is_call)
    pde = PDEEngine(model(beta)).price(option, market).value
    exact = AnalyticEngine(model(beta)).price(option, market).value
    assert pde == pytest.approx(exact, rel=1e-3)


@pytest.mark.parametrize(
    "option", [CashOrNothingOption(100, 1.0, True), AssetOrNothingOption(100, 1.0, True)]
)
def test_cev_pde_binaries_match_monte_carlo(market, option):
    cev = model(-0.9)
    pde = PDEEngine(cev).price(option, market).value
    mc = MonteCarloEngine(cev, n_paths=100_000, n_steps=1, scheme="exact", seed=4).price(
        option, market
    )
    assert abs(pde - mc.value) < 3 * mc.std_error


def test_cev_pde_greeks(market):
    option = EuropeanOption(100, 1.0, True)
    which = ("delta", "gamma")
    pde = PDEEngine(model(-0.5)).greeks(option, market, which=which)
    exact = AnalyticEngine(model(-0.5)).greeks(option, market, which=which)
    for name in which:
        assert pde[name] == pytest.approx(exact[name], rel=1e-2), name


def test_cev_pde_coefficients_finite_away_from_zero(market):
    a, b, c = model(-0.9).pde_coefficients(market)
    S = np.array([1e-3, 1.0, 100.0])
    assert np.isfinite(a(S)).all() and np.isfinite(b(S)).all() and np.isfinite(c(S)).all()


@pytest.mark.parametrize("beta", [0.3, 0.7])
@pytest.mark.parametrize("is_call", [True, False])
@pytest.mark.parametrize("spot", [90.0, 100.0, 110.0])
def test_cev_pde_positive_beta_matches_closed_form(beta, is_call, spot):
    cev, market = CEV(0.4 * 100 ** (-beta), beta), Market(spot, 0.05, 0.02)
    option = EuropeanOption(100, 1.0, is_call)
    pde = PDEEngine(cev).price(option, market).value
    assert pde == pytest.approx(AnalyticEngine(cev).price(option, market).value, rel=1e-3)


def test_cev_pde_positive_beta_forward_and_digital(market):
    from derivatives_pricing.instruments import Forward

    cev = CEV(0.6 * 100**-0.6, 0.6)
    forward = Forward(100, 1.0)
    assert PDEEngine(cev).price(forward, market).value == pytest.approx(
        AnalyticEngine(cev).price(forward, market).value, rel=1e-3
    )
    digital = AssetOrNothingOption(100, 1.0, True)
    mc = MonteCarloEngine(cev, n_paths=100_000, n_steps=1, seed=7).price(digital, market)
    assert abs(PDEEngine(cev).price(digital, market).value - mc.value) < 3 * mc.std_error


def test_cev_pde_positive_beta_greeks(market):
    cev, option = CEV(0.6 * 100**-0.7, 0.7), EuropeanOption(100, 1.0, True)
    which = ("delta", "gamma", "theta")
    pde = PDEEngine(cev).greeks(option, market, which=which)
    exact = AnalyticEngine(cev).greeks(option, market, which=which)
    for name in which:
        assert pde[name] == pytest.approx(exact[name], rel=1e-2), name


def test_elasticity_sensitivity_at_zero_does_not_cross_regimes(market):
    option = EuropeanOption(100, 1.0, True)
    at_zero = PDEEngine(CEV(0.25, 0.0)).sensitivity(option, market, "elasticity")
    below = AnalyticEngine(CEV(0.25 * 100**1e-3, -1e-3)).sensitivity(option, market, "elasticity")
    assert at_zero == pytest.approx(below, rel=0.02)


SMALL_BETAS = [s * b for b in (1e-7, 1e-6, 5e-6, 1e-5, 3e-5, 1e-4, 1e-3) for s in (-1, 1)]


@pytest.mark.parametrize("beta", SMALL_BETAS)
def test_closed_form_near_zero_elasticity_matches_pde(beta):
    # The noncentral chi-square loses accuracy for huge noncentrality (|beta| small): the closed
    # form must never be silently wrong there.
    model, market = CEV(0.25 * 100 ** (-beta), beta), Market(100, 0.05, 0.02)
    for strike, expiry in ((60.0, 1.0), (70.0, 5.0), (100.0, 1.0), (120.0, 0.25)):
        for is_call in (True, False):
            option = EuropeanOption(strike, expiry, is_call)
            closed = AnalyticEngine(model).price(option, market).value
            pde = PDEEngine(model, M=800, N=800).price(option, market).value
            assert closed == pytest.approx(pde, rel=2e-3, abs=2e-4), (strike, expiry, is_call)


@pytest.mark.parametrize("strike,is_call", [(70.0, False), (100.0, True)])
def test_analytic_elasticity_sensitivity_at_zero(market, strike, is_call):
    option = EuropeanOption(strike, 1.0, is_call)
    analytic = AnalyticEngine(CEV(0.25, 0.0)).sensitivity(option, market, "elasticity")
    pde = PDEEngine(CEV(0.25, 0.0), M=800, N=800).sensitivity(option, market, "elasticity", h=1e-3)
    assert analytic == pytest.approx(pde, rel=2e-2)
