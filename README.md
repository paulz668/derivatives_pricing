# Derivatives Pricing Library

[![CI](https://github.com/paulz668/derivatives_pricing/actions/workflows/ci.yml/badge.svg)](https://github.com/paulz668/derivatives_pricing/actions/workflows/ci.yml)

A Python library for pricing vanilla and exotic derivatives. Contracts, market data,
models and pricing methods are kept separate: an **instrument** only knows its contract
terms and payoff, a **model** only knows its dynamics, and an **engine** (closed form,
finite-difference PDE, Monte Carlo) prices any instrument it supports under any model.
Every pricing method is cross-checked against a second one in the test suite.

<p align="center">
  <img src="docs/images/scheme_orders.png" alt="Strong and weak error against step size for the Euler, Milstein and second-order schemes, with fitted convergence orders" width="860">
</p>

**Simulation schemes converge at their theoretical rates**, measured on geometric Brownian
motion against the exact solution: Euler at strong order ½ and weak order 1, Milstein at
strong order 1, the simplified second-order scheme at weak order 2.

<p align="center">
  <img src="docs/images/heston_smile.png" alt="Implied volatility against strike for Heston prices with three correlations, against a flat Black-Scholes line" width="560">
</p>

**The Heston smile from the characteristic-function closed form**: the correlation between
price and variance turns the smile into a skew.

More in the [pricing tour notebook](examples/pricing_tour.ipynb): the three engines agreeing
under every model, Monte Carlo variance reduction, PDE convergence, CEV regimes (including the
β > 0 bubble) and barrier options.

## Usage

```python
from derivatives_pricing import (
    AnalyticEngine,
    BlackScholes,
    EuropeanOption,
    Market,
    MonteCarloEngine,
    PDEEngine,
)

market = Market(spot=100, rate=0.05, dividend_yield=0.02)
model = BlackScholes(sigma=0.25)
call = EuropeanOption(strike=100, expiry=1.5, is_call=True)

analytic = AnalyticEngine(model).price(call, market).value
pde = PDEEngine(model).price(call, market).value
mc = MonteCarloEngine(model, scheme="milstein", seed=0).price(call, market)  # value ± std_error
greeks = AnalyticEngine(model).greeks(call, market)  # delta, gamma, vega, theta, rho, epsilon

print(f"closed form {analytic:.4f} | PDE {pde:.4f} | MC {mc.value:.4f} ± {mc.std_error:.4f}")
print(f"delta {greeks['delta']:.4f}")
```

## Currently supported

| Instrument | Closed form | PDE (Crank-Nicolson) | Monte Carlo |
|---|---|---|---|
| Forward | all models | BS, CEV | BS, CEV, Heston |
| European call / put | BS; CEV (noncentral χ², all β); Heston (characteristic function) | BS, CEV | BS, CEV, Heston |
| Cash-or-nothing, asset-or-nothing | BS | BS, CEV | BS, CEV, Heston |
| Asian (arithmetic / geometric, fixed / floating) | BS geometric fixed-strike (continuous or n fixings) | — | BS, CEV, Heston |
| Barrier (up / down, in / out, rebate) | BS (Reiner–Rubinstein; n fixings via the Broadie–Glasserman–Kou correction) | — | BS, CEV, Heston |

Models: Black-Scholes; CEV with local volatility `δ S^β`, i.e.
`dS = (r − q)S dt + δ S^(1+β) dW` with β ∈ (−1, 1) (absorbed at zero for β < 0, Black-Scholes
at β = 0); Heston stochastic volatility. Asian and barrier options support continuous or
discrete (n fixings) monitoring.

**CEV regimes.** CEV is parametrised as in the author's lecture notes (local volatility
`δ S^β`, β ∈ (−1, 1)):

| β | Behaviour | Pricing |
|---|---|---|
| β < 0 | volatility falls as the price rises (leverage); 0 is reached and absorbing | Schroder's formula, absorbing PDE boundary, exact absorbed sampler |
| β = 0 | Black-Scholes with σ = δ | delegates to Black-Scholes |
| β > 0 | 0 is never reached; the discounted price is a **strict local martingale**, E[S_T] < S e^{(r−q)T} | risk-neutral expectation: put–call parity fails by the "bubble" S e^{−qT} − e^{−rT} E[S_T]; the PDE prices the bounded part of the payoff and adds the closed-form E[S_T]; exact sampling only (Euler-type schemes diverge for superlinear diffusions) |

Greeks: closed-form where available, otherwise central bump-and-reprice (Monte Carlo
bumps reuse the same random numbers); the PDE engine reads delta, gamma and theta
directly off its grid. Theta is calendar-time ∂V/∂t per year.

## Monte Carlo

`MonteCarloEngine` supports antithetic variates, control variates (any instrument with
a closed form under the same model, e.g. a European option for an arithmetic Asian) and
a Brownian-bridge correction for continuously monitored barriers. A fixed seed makes
prices reproducible and bumped greeks use common random numbers, with 1% spot bumps for
delta and gamma (greeks of discontinuous payoffs such as digitals and barriers remain
noisier than prices; gamma especially).

Simulation schemes, with the convergence orders measured in the pricing-tour notebook on geometric
Brownian motion:

| Scheme | Strong order | Weak order | Models |
|---|---|---|---|
| `exact` | — | — | Black-Scholes; CEV (squared-Bessel / noncentral χ² sampling, exact absorption for β < 0) |
| `euler` | 0.5 (measured 0.48) | 1 (measured 0.92) | all |
| `milstein` | 1 (measured 0.92) | 1 | Black-Scholes, CEV with −½ ≤ β ≤ 0, Heston (on the variance) |
| `second_order` (simplified weak order-2.0 Taylor) | 1 | 2 (measured 1.92) | Black-Scholes, CEV with −⅓ ≤ β ≤ 0 |

Each model's default scheme is its first: `exact` for Black-Scholes and CEV, `euler`
for Heston. For CEV, Milstein's and the second-order scheme's correction terms are
unbounded near the absorbing zero below those elasticities, and every discretisation
scheme is biased when absorption is likely — the exact sampler is the reference there
(it is exact for any step size, so use few steps).
Heston uses full truncation, so the variance stays usable when the Feller condition fails.

## Verification

Every pricing method is checked against an independent one in the test suite (`pytest`,
about 2 minutes), over the parameter ranges the tests cover:

- **Cross-engine matrix** (`tests/test_cross_engine.py`): every model × instrument pair
  with a closed form is priced by Monte Carlo (within 3 standard errors) and, where the
  model has a PDE, by finite differences (within 0.1%).
- **Published benchmark:** Heston call of Fang & Oosterlee (2008), 5.785155450,
  reproduced to a relative error of 3·10⁻⁹.
- **Independent closed forms:** Schroder's formula at diffusion exponent 0 against the method-of-images solution
  for absorbed Brownian motion (with and without drift); a Reiner–Rubinstein
  down-and-out call computed independently.
- **No-arbitrage identities:** put–call parity (all models), in–out barrier parity,
  digital decompositions.
- **Limits:** CEV with β → 0 and Heston with vol-of-vol → 0 recover Black-Scholes; far
  barriers recover the vanilla price.
- **Discretisation:** measured strong and weak convergence orders of every scheme (see
  above); analytic greeks against finite differences.

Known limits, by design rather than by accident: the barrier BGK correction is an
approximation (about 1% off at daily monitoring, several percent with few fixings, and
unreliable within about a step's standard deviation of the barrier; it refuses spot
already beyond a discretely monitored barrier). Where a closed form cannot be evaluated
reliably — Heston with almost no accrued variance (v0 ≈ 0 and a few days to expiry), CEV
with a vanishing expiry — the engine raises an error instead of returning a number. CEV with
|β| < 10⁻⁶ is priced as Black-Scholes at the local volatility δ S^β (error O(β)).

## PDE solver

`numerics.pde.theta_method_pde_solver` solves
`g_t + a(S) g_SS + b(S) g_S + c(S) g = 0` with the θ-method on a uniform grid. The
lower boundary is degenerate (`a = 0`, no inflow), so it needs no boundary data; the
upper boundary assumes linearity. For CEV the lower boundary is absorbing instead (its
local volatility blows up at zero for β < 0); for β > 0 the engine prices the bounded part of
the payoff with a zero-slope upper boundary and adds the closed-form E[S_T]. Rannacher
time-stepping and cell-averaged terminal conditions keep second-order convergence for kinked
and discontinuous payoffs (`docs/images/pde_convergence.png` shows second-order convergence
for the at-the-money call; the digital cases are checked in the test suite).

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check . && ruff format --check .

pip install -e ".[examples]" && python examples/build_pricing_tour.py   # regenerate the notebook
pip install -e ".[docs]" && sphinx-build -W -b html docs/_source docs/_build/html   # API docs
```
