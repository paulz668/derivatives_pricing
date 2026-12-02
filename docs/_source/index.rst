Derivatives Pricing
===================

A Python library for pricing vanilla and exotic derivatives with three engines — closed form,
finite-difference PDE and Monte Carlo — under three models: Black-Scholes, CEV (local
volatility :math:`\delta S^\beta`) and Heston.

The design separates four concerns:

- **market** — spot, rate and dividend yield (:mod:`derivatives_pricing.market`);
- **instruments** — contract terms and payoffs only (:mod:`derivatives_pricing.instruments`);
- **models** — dynamics only: SDEs for simulation, PDE coefficients
  (:mod:`derivatives_pricing.models`);
- **engines** — pricing methods that combine the three (:mod:`derivatives_pricing.engines`).

.. code-block:: python

   from derivatives_pricing import AnalyticEngine, BlackScholes, EuropeanOption, Market

   market = Market(spot=100, rate=0.05, dividend_yield=0.02)
   call = EuropeanOption(strike=100, expiry=1.0, is_call=True)
   AnalyticEngine(BlackScholes(sigma=0.25)).price(call, market).value

See the README and the pricing-tour notebook (``examples/pricing_tour.ipynb``) for figures and
the verification strategy.

.. toctree::
   :maxdepth: 2
   :caption: Contents

   api
