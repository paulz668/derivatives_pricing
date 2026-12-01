# Derivatives Pricing Library

[![CI](https://github.com/paulz668/derivatives_pricing/actions/workflows/ci.yml/badge.svg)](https://github.com/paulz668/derivatives_pricing/actions/workflows/ci.yml)

A Python library for pricing vanilla and exotic derivatives. Contracts, market data,
models and pricing methods are kept separate: an **instrument** only knows its contract
terms and payoff, a **model** only knows its dynamics, and an **engine** (closed form,
finite-difference PDE, Monte Carlo) prices any instrument it supports under any model.
Every price is cross-checked against a second method in the test suite.

## Usage

```python
from derivatives_pricing import AnalyticEngine, BlackScholes, EuropeanOption, Market, PDEEngine

market = Market(spot=100, rate=0.05, dividend_yield=0.02)
model = BlackScholes(sigma=0.25)
call = EuropeanOption(strike=100, expiry=1.5, is_call=True)

analytic = AnalyticEngine(model).price(call, market).value
pde = PDEEngine(model).price(call, market).value
greeks = AnalyticEngine(model).greeks(call, market)  # delta, gamma, vega, theta, rho, epsilon

print(f"closed form {analytic:.4f} | PDE {pde:.4f} | delta {greeks['delta']:.4f}")
```

## Currently supported

| Instrument | Closed form | PDE (Crank-Nicolson) |
|---|---|---|
| Forward | all models | Black-Scholes |
| European call / put | Black-Scholes | Black-Scholes |
| Cash-or-nothing, asset-or-nothing | Black-Scholes | Black-Scholes |
| Asian (arithmetic / geometric, fixed / floating) | — | — |
| Barrier (up / down, in / out) | — | — |

Greeks: closed-form where available, otherwise central bump-and-reprice; the PDE engine
reads delta, gamma and theta directly off its grid. Theta is calendar-time ∂V/∂t per year.

Asian and barrier payoffs (continuous or discrete monitoring) are defined and tested;
their pricing arrives with the Monte Carlo engine.

**In progress:** Monte Carlo engine with exact, Euler, Milstein and second-order schemes;
CEV and Heston models with closed forms (noncentral χ², characteristic function).

## PDE solver

`numerics.pde.theta_method_pde_solver` solves
`g_t + a(S) g_SS + b(S) g_S + c(S) g = 0` with the θ-method on a uniform grid. The
lower boundary is degenerate (`a = 0`, no inflow), so it needs no boundary data; the
upper boundary assumes linearity. Rannacher time-stepping and cell-averaged terminal
conditions keep second-order convergence for kinked and discontinuous payoffs.

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check . && ruff format --check .
```
