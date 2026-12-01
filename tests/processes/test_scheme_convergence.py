"""Empirical convergence orders of the discretisation schemes on geometric Brownian motion.

The exact solution is built from the same Brownian increments as each scheme (fine-grid
increments summed onto coarser grids), so the error estimates carry little noise.
"""

import numpy as np
import pytest

from derivatives_pricing.market import Market
from derivatives_pricing.models import BlackScholes

SIGMA, T, N_PATHS = 0.4, 1.0, 200_000
STEPS = (4, 8, 16, 32)


def errors(scheme, mu):
    rng = np.random.default_rng(0)
    fine = rng.standard_normal((N_PATHS, STEPS[-1])) * np.sqrt(T / STEPS[-1])
    w_T = fine.sum(axis=1)
    exact = np.exp((mu - 0.5 * SIGMA**2) * T + SIGMA * w_T)
    model, market = BlackScholes(SIGMA), Market(1.0, mu)
    strong, weak = [], []
    for m in STEPS:
        dt = T / m
        increments = fine.reshape(N_PATHS, m, -1).sum(axis=2)
        z = (increments / np.sqrt(dt))[:, :, None]
        approx = model.simulate(market, np.linspace(0, T, m + 1), z, scheme).spot[:, -1]
        strong.append(np.mean(np.abs(approx - exact)))
        weak.append(abs(np.mean(approx - exact)))
    return np.array(strong), np.array(weak)


def order(errs):
    return np.polyfit(np.log(T / np.array(STEPS)), np.log(errs), 1)[0]


@pytest.mark.parametrize(
    "scheme,kind,mu,band",
    [
        ("euler", "strong", 0.1, (0.40, 0.65)),
        ("milstein", "strong", 0.1, (0.85, 1.15)),
        # Weak error of E[X] for GBM is driven by the drift; mu = 1 keeps it far above MC noise.
        ("euler", "weak", 1.0, (0.80, 1.20)),
        ("second_order", "weak", 1.0, (1.60, 2.40)),
    ],
)
def test_convergence_orders(scheme, kind, mu, band):
    strong, weak = errors(scheme, mu)
    slope = order(strong if kind == "strong" else weak)
    assert band[0] <= slope <= band[1], f"{scheme} {kind} order {slope:.3f}"
