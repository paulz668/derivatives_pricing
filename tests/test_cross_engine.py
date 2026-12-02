"""Every model x instrument pair with a closed form, priced three ways.

Monte Carlo must land within 3 standard errors of the closed form, and the PDE (where the
model has one) within 1e-3 relative (5e-3 for discontinuous payoffs).
"""

import pytest

import derivatives_pricing as dp

MARKET = dp.Market(100, 0.05, 0.02)
T = 1.0
BS = dp.BlackScholes(0.25)
CEV = dp.CEV(0.25 * 100**0.5, -0.5)  # notes' beta: local vol delta S^beta, 25% at the money
CEV_ZERO = dp.CEV(0.25, 0.0)
CEV_POS = dp.CEV(0.25 * 100**-0.5, 0.5)
HESTON = dp.Heston(0.04, 2.0, 0.04, 0.5, -0.7)

# (case id, model, instrument, MC scheme, MC steps, PDE relative tolerance or None)
CASES = [
    ("bs-forward", BS, dp.Forward(100, T), "exact", 1, 1e-3),
    ("bs-call", BS, dp.EuropeanOption(100, T, True), "exact", 1, 1e-3),
    ("bs-put", BS, dp.EuropeanOption(100, T, False), "exact", 1, 1e-3),
    ("bs-cash-digital", BS, dp.CashOrNothingOption(100, T, True), "exact", 1, 5e-3),
    ("bs-asset-digital", BS, dp.AssetOrNothingOption(100, T, False), "exact", 1, 5e-3),
    (
        "bs-geometric-asian-continuous",
        BS,
        dp.AsianOption(T, True, average="geometric", strike=100),
        "exact",
        48,
        None,
    ),
    (
        "bs-geometric-asian-12",
        BS,
        dp.AsianOption(T, False, average="geometric", strike=100, monitoring=12),
        "exact",
        48,
        None,
    ),
    (
        "bs-down-out-call",
        BS,
        dp.BarrierOption(100, 90, T, True, direction="down", knock="out"),
        "exact",
        50,
        None,
    ),
    (
        "bs-up-in-put",
        BS,
        dp.BarrierOption(100, 120, T, False, direction="up", knock="in"),
        "exact",
        50,
        None,
    ),
    ("cev-neg-forward", CEV, dp.Forward(100, T), "exact", 1, None),
    ("cev-neg-call", CEV, dp.EuropeanOption(100, T, True), "exact", 1, 1e-3),
    ("cev-neg-put", CEV, dp.EuropeanOption(100, T, False), "exact", 1, 1e-3),
    ("cev-zero-call", CEV_ZERO, dp.EuropeanOption(100, T, True), "exact", 1, 1e-3),
    ("cev-zero-put", CEV_ZERO, dp.EuropeanOption(100, T, False), "exact", 1, 1e-3),
    ("cev-pos-forward", CEV_POS, dp.Forward(100, T), "exact", 1, 1e-3),
    ("cev-pos-call", CEV_POS, dp.EuropeanOption(100, T, True), "exact", 1, 1e-3),
    ("cev-pos-put", CEV_POS, dp.EuropeanOption(100, T, False), "exact", 1, 1e-3),
    ("heston-forward", HESTON, dp.Forward(100, T), "euler", 100, None),
    ("heston-call", HESTON, dp.EuropeanOption(100, T, True), "euler", 100, None),
    ("heston-put", HESTON, dp.EuropeanOption(100, T, False), "euler", 100, None),
]


@pytest.mark.parametrize(
    "model,instrument,scheme,n_steps,pde_rtol",
    [case[1:] for case in CASES],
    ids=[case[0] for case in CASES],
)
def test_engines_agree(model, instrument, scheme, n_steps, pde_rtol):
    exact = dp.AnalyticEngine(model).price(instrument, MARKET).value
    mc = dp.MonteCarloEngine(model, n_paths=100_000, n_steps=n_steps, scheme=scheme, seed=0)
    result = mc.price(instrument, MARKET)
    assert abs(result.value - exact) < 3 * result.std_error, (result, exact)
    if pde_rtol is not None:
        pde = dp.PDEEngine(model).price(instrument, MARKET).value
        assert pde == pytest.approx(exact, rel=pde_rtol)
