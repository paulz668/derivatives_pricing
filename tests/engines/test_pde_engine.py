import numpy as np
import pytest

from derivatives_pricing.engines.analytic import AnalyticEngine
from derivatives_pricing.engines.base import UnsupportedCombination
from derivatives_pricing.engines.pde import PDEEngine
from derivatives_pricing.instruments import (
    AsianOption,
    AssetOrNothingOption,
    CashOrNothingOption,
    EuropeanOption,
)
from derivatives_pricing.market import Market
from derivatives_pricing.models import BlackScholes

BS = BlackScholes(0.25)


def rel_error(instrument, market):
    pde = PDEEngine(BS).price(instrument, market).value
    exact = AnalyticEngine(BS).price(instrument, market).value
    return abs(pde - exact) / abs(exact)


@pytest.mark.parametrize("spot", [80, 100, 125])
@pytest.mark.parametrize("is_call", [True, False])
def test_pde_matches_analytic_european(spot, is_call):
    assert rel_error(EuropeanOption(100, 1.5, is_call), Market(spot, 0.05, 0.02)) < 1e-3


def test_pde_deep_itm():
    assert rel_error(EuropeanOption(100, 1.5, True), Market(300, 0.05, 0.02)) < 1e-3


@pytest.mark.parametrize("cls", [CashOrNothingOption, AssetOrNothingOption])
@pytest.mark.parametrize("is_call", [True, False])
def test_pde_matches_analytic_binaries(cls, is_call, market):
    assert rel_error(cls(100, 1.5, is_call), market) < 5e-3


def test_pde_native_greeks(market):
    option = EuropeanOption(100, 1.5, True)
    engine = PDEEngine(BS)
    for name in ("delta", "gamma", "theta"):
        assert engine._native_greek(name, option, market) is not None, name
    pde = engine.greeks(option, market, which=("delta", "gamma", "theta"))
    exact = AnalyticEngine(BS).greeks(option, market, which=("delta", "gamma", "theta"))
    np.testing.assert_allclose(pde["delta"], exact["delta"], rtol=1e-3)
    np.testing.assert_allclose(pde["gamma"], exact["gamma"], rtol=1e-2)
    np.testing.assert_allclose(pde["theta"], exact["theta"], rtol=1e-2)


def test_pde_bumped_greeks(market):
    option = EuropeanOption(100, 1.5, False)
    pde = PDEEngine(BS).greeks(option, market, which=("vega", "rho", "epsilon"))
    exact = AnalyticEngine(BS).greeks(option, market, which=("vega", "rho", "epsilon"))
    for name in pde:
        np.testing.assert_allclose(pde[name], exact[name], rtol=1e-2, err_msg=name)


def test_pde_rejects_path_dependent(market):
    with pytest.raises(UnsupportedCombination):
        PDEEngine(BS).price(AsianOption(1, True, strike=100), market)


@pytest.mark.parametrize("spot", [0.001, 0.5])
def test_pde_put_near_zero_spot(spot):
    market = Market(spot, 0.05, 0.02)
    option = EuropeanOption(100, 1.0, False)
    pde = PDEEngine(BS)
    exact = AnalyticEngine(BS)
    assert pde.price(option, market).value == pytest.approx(
        exact.price(option, market).value, rel=1e-4
    )
    assert pde.greeks(option, market, which=("delta",))["delta"] == pytest.approx(
        exact.greeks(option, market, which=("delta",))["delta"], rel=1e-3
    )


@pytest.mark.parametrize("expiry", [1 / 52, 0.01])
@pytest.mark.parametrize("cls", [EuropeanOption, CashOrNothingOption])
def test_pde_short_expiry_greeks(cls, expiry):
    model = BlackScholes(0.2)
    market = Market(100, 0.05, 0.0)
    option = cls(100, expiry, True)
    which = ("delta", "gamma", "theta")
    pde = PDEEngine(model).greeks(option, market, which=which)
    exact = AnalyticEngine(model).greeks(option, market, which=which)
    # At-the-money binary greeks sit on the payoff discontinuity, where grid greeks converge
    # slowly; 6% is still far tighter than the 16-30% errors of a grid not scaled to T.
    rtol = 2e-2 if cls is EuropeanOption else 6e-2
    for name in which:
        np.testing.assert_allclose(pde[name], exact[name], rtol=rtol, err_msg=name)


@pytest.mark.parametrize("model", [BlackScholes(0.2), BlackScholes(0.25)])
def test_pde_vega_and_rho_with_grid_pinned(market, model):
    # The grid width depends on volatility and rates; bumping them must not move the grid.
    option = EuropeanOption(100, 1.0, True)
    which = ("vega", "rho", "epsilon")
    pde = PDEEngine(model).greeks(option, market, which=which)
    exact = AnalyticEngine(model).greeks(option, market, which=which)
    for name in which:
        np.testing.assert_allclose(pde[name], exact[name], rtol=5e-3, err_msg=name)
