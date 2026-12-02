"""Build and execute ``examples/pricing_tour.ipynb``; figures are saved to ``docs/images``.

Run from the repository root (with the ``examples`` extra installed)::

    python examples/build_pricing_tour.py

The notebook's cells are defined here so the committed notebook can be regenerated, and a test
checks that the two never drift apart.
"""

from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE / "pricing_tour.ipynb"

CELLS: list[tuple[str, str]] = [
    (
        "markdown",
        r"""# A tour of the derivatives pricing library

Every number and figure below is computed by the library when this notebook runs: three
pricing engines (closed form, finite-difference PDE, Monte Carlo) under three models
(Black-Scholes, CEV, Heston). Regenerate it with `python examples/build_pricing_tour.py`.""",
    ),
    (
        "code",
        r"""from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import derivatives_pricing as dp

IMAGES = Path("../docs/images")
IMAGES.mkdir(parents=True, exist_ok=True)

# One colour per entity, used consistently (reference palette, first three slots).
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, MUTED, GRID = "#191919", "#666666", "#e0e0e0"
plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": MUTED,
        "axes.labelcolor": TEXT,
        "axes.titlecolor": TEXT,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "font.size": 10,
        "lines.linewidth": 2,
        "legend.frameon": False,
        "savefig.dpi": 150,
        "savefig.facecolor": "white",
    }
)


def save(fig, name):
    fig.savefig(IMAGES / name, bbox_inches="tight", pad_inches=0.15)


market = dp.Market(spot=100, rate=0.05, dividend_yield=0.02)
call = dp.EuropeanOption(strike=100, expiry=1.0, is_call=True)""",
    ),
    (
        "markdown",
        r"""## 1. Three engines, one price

A one-year at-the-money call under each model. CEV is parametrised as in the lecture notes
(local volatility $\delta S^\beta$) and scaled to 25% local volatility at the money; Heston
has no one-dimensional PDE. The two CEV prices coincide at the money (the elasticity enters
there only at second order); away from it their skews differ, as section 6 shows.""",
    ),
    (
        "code",
        r"""models = {
    "Black-Scholes": dp.BlackScholes(0.25),
    "CEV beta=-0.5": dp.CEV(0.25 * 100**0.5, -0.5),
    "CEV beta=+0.5": dp.CEV(0.25 * 100**-0.5, 0.5),
    "Heston": dp.Heston(v0=0.04, kappa=2.0, theta=0.04, xi=0.5, rho=-0.7),
}
print(f"{'model':<15}{'closed form':>13}{'PDE':>11}{'Monte Carlo':>23}")
for name, model in models.items():
    closed = dp.AnalyticEngine(model).price(call, market).value
    try:
        pde = f"{dp.PDEEngine(model).price(call, market).value:11.4f}"
    except dp.UnsupportedCombination:
        pde = f"{'-':>11}"
    steps = 100 if isinstance(model, dp.Heston) else 1  # exact samplers need no time steps
    mc = dp.MonteCarloEngine(model, n_paths=200_000, n_steps=steps, seed=0).price(call, market)
    print(f"{name:<15}{closed:13.4f}{pde}{mc.value:13.4f} +- {mc.std_error:.4f}")""",
    ),
    (
        "markdown",
        r"""Greeks of the Black-Scholes call: closed form against Monte Carlo bump-and-reprice with
common random numbers (theta is calendar-time $\partial V/\partial t$ per year).""",
    ),
    (
        "code",
        r"""bs = models["Black-Scholes"]
closed = dp.AnalyticEngine(bs).greeks(call, market)
mc = dp.MonteCarloEngine(bs, n_paths=400_000, n_steps=1, seed=1).greeks(call, market)
print(f"{'greek':<9}{'closed form':>13}{'Monte Carlo':>13}")
for name in closed:
    print(f"{name:<9}{closed[name]:13.4f}{mc[name]:13.4f}")""",
    ),
    (
        "markdown",
        r"""## 2. Monte Carlo: variance reduction

Standard error of an arithmetic Asian call (12 monthly fixings) against the number of paths.
All three estimators fall like $1/\sqrt{n}$; antithetic variates and, far more, the
geometric-Asian control variate (which has a closed form) lower the constant.""",
    ),
    (
        "code",
        r"""asian = dp.AsianOption(1.0, True, strike=100, monitoring=12)
geometric = dp.AsianOption(1.0, True, average="geometric", strike=100, monitoring=12)
paths = np.array([1_000, 4_000, 16_000, 64_000, 256_000])
estimators = {
    "plain": dict(antithetic=False),
    "antithetic": dict(antithetic=True),
    "antithetic + control variate": dict(antithetic=True, control_variate=geometric),
}
errors = {}
for label, options in estimators.items():
    engines = [dp.MonteCarloEngine(bs, n_paths=n, n_steps=12, seed=2, **options) for n in paths]
    errors[label] = [engine.price(asian, market).std_error for engine in engines]

fig, ax = plt.subplots(figsize=(6.4, 4.2))
for (label, se), colour in zip(errors.items(), (BLUE, ORANGE, AQUA), strict=True):
    ax.loglog(paths, se, marker="o", markersize=5, color=colour, label=label)
    ax.annotate(
        label,
        (paths[-1], se[-1]),
        xytext=(6, 0),
        textcoords="offset points",
        va="center",
        color=TEXT,
        fontsize=9,
    )
guide = 0.5 * errors["antithetic + control variate"][0] * np.sqrt(paths[0] / paths)
ax.loglog(paths, guide, color=MUTED, linewidth=1, label="reference slope -1/2")
ax.set_xlabel("number of paths")
ax.set_ylabel("standard error of the price")
ax.set_title("Monte Carlo error falls like 1/sqrt(n) for every estimator")
ax.legend(loc="lower left", fontsize=9)
ax.set_xlim(paths[0] * 0.7, paths[-1] * 6)
save(fig, "mc_convergence.png")
plt.show()
ratio = errors["plain"][-1] / errors["antithetic + control variate"][-1]
print(f"plain / control-variate standard error at {paths[-1]:,} paths: {ratio:.1f}x")""",
    ),
    (
        "markdown",
        r"""## 3. Discretisation schemes

Strong error $E|\hat X_T - X_T|$ and weak error $|E[\hat X_T - X_T]|$ against the step size on
geometric Brownian motion, where the exact solution is known. Each scheme and the exact
solution share the same Brownian increments, so the error estimates carry little noise. The
fitted slopes are the empirical convergence orders.""",
    ),
    (
        "code",
        r"""def scheme_errors(scheme, mu, sigma=0.4, T=1.0, n_paths=200_000, steps=(4, 8, 16, 32)):
    rng = np.random.default_rng(0)
    fine = rng.standard_normal((n_paths, steps[-1])) * np.sqrt(T / steps[-1])
    exact = np.exp((mu - 0.5 * sigma**2) * T + sigma * fine.sum(axis=1))
    model, gbm_market = dp.BlackScholes(sigma), dp.Market(1.0, mu)
    strong, weak = [], []
    for m in steps:
        increments = fine.reshape(n_paths, m, -1).sum(axis=2)
        z = (increments / np.sqrt(T / m))[:, :, None]
        approx = model.simulate(gbm_market, np.linspace(0, T, m + 1), z, scheme).spot[:, -1]
        strong.append(np.mean(np.abs(approx - exact)))
        weak.append(abs(np.mean(approx - exact)))
    return T / np.array(steps), np.array(strong), np.array(weak)


def order(dt, err):
    return np.polyfit(np.log(dt), np.log(err), 1)[0]


fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.2))
colours = {"euler": BLUE, "milstein": ORANGE, "second_order": AQUA}
names = {"euler": "Euler", "milstein": "Milstein", "second_order": "second-order (weak 2.0)"}
for scheme in ("euler", "milstein"):
    dt, strong, _ = scheme_errors(scheme, mu=0.1)
    print(f"{scheme} strong order: {order(dt, strong):.2f}")
    left.loglog(
        dt,
        strong,
        marker="o",
        markersize=5,
        color=colours[scheme],
        label=f"{names[scheme]}: order {order(dt, strong):.2f}",
    )
for scheme in ("euler", "second_order"):
    # The weak error of E[X] is driven by the drift: mu = 1 keeps it above the Monte Carlo noise.
    dt, _, weak = scheme_errors(scheme, mu=1.0)
    print(f"{scheme} weak order: {order(dt, weak):.2f}")
    right.loglog(
        dt,
        weak,
        marker="o",
        markersize=5,
        color=colours[scheme],
        label=f"{names[scheme]}: order {order(dt, weak):.2f}",
    )
left.set_title("Strong error (theory: Euler 0.5, Milstein 1)")
right.set_title("Weak error (theory: Euler 1, second-order 2)")
for ax in (left, right):
    ax.set_xlabel("step size dt (years)")
    ax.legend(loc="lower right", fontsize=9)
left.set_ylabel("error at T = 1")
for ax in (left, right):
    ax.set_xticks(dt, ["1/4", "1/8", "1/16", "1/32"])  # dt = T / steps, T = 1
    ax.xaxis.set_minor_locator(plt.matplotlib.ticker.NullLocator())
fig.tight_layout()
save(fig, "scheme_orders.png")
plt.show()""",
    ),
    (
        "markdown",
        r"""## 4. PDE convergence

Crank-Nicolson with Rannacher start-up steps and cell-averaged payoffs: the error of the
at-the-money call against the closed form falls like $1/M^2$ on an $M \times M$ grid, once the
grid resolves the payoff (coarser grids than shown here are pre-asymptotic).""",
    ),
    (
        "code",
        r"""exact = dp.AnalyticEngine(bs).price(call, market).value
grid = np.array([100, 200, 400, 800, 1600])
pde_error = [abs(dp.PDEEngine(bs, M=m, N=m).price(call, market).value - exact) for m in grid]

fig, ax = plt.subplots(figsize=(6.4, 4.2))
ax.loglog(
    grid,
    pde_error,
    marker="o",
    markersize=5,
    color=AQUA,
    label=f"PDE error: order {-np.polyfit(np.log(grid), np.log(pde_error), 1)[0]:.2f}",
)
ax.loglog(
    grid,
    0.5 * pde_error[0] * (grid[0] / grid) ** 2,
    color=MUTED,
    linewidth=1,
    label="reference slope -2",
)
ax.set_xticks(grid, [str(m) for m in grid])
ax.xaxis.set_minor_locator(plt.matplotlib.ticker.NullLocator())
ax.set_xlabel("grid size M = N")
ax.set_ylabel("absolute price error")
ax.set_title("Finite-difference error falls like 1/M^2")
ax.legend(loc="lower left", fontsize=9)
save(fig, "pde_convergence.png")
plt.show()""",
    ),
    (
        "markdown",
        r"""## 5. The Heston smile

Black-Scholes implied volatilities of Heston prices (characteristic-function closed form)
across strikes. With long-run variance 0.04 a flat 20% would be the Black-Scholes answer; the
correlation between price and variance tilts the smile into a skew.""",
    ),
    (
        "code",
        r"""strikes = np.linspace(70, 130, 25)
fig, ax = plt.subplots(figsize=(6.4, 4.2))
ax.axhline(0.2, color=MUTED, linewidth=1)
ax.annotate(
    "Black-Scholes, 20%",
    (strikes[0], 0.2),
    xytext=(2, -4),
    textcoords="offset points",
    va="top",
    color=MUTED,
    fontsize=9,
)
for rho, colour in zip((-0.7, 0.0, 0.7), (BLUE, ORANGE, AQUA), strict=True):
    model = dp.Heston(v0=0.04, kappa=2.0, theta=0.04, xi=0.5, rho=rho)
    vols = []
    for k in strikes:
        option = dp.EuropeanOption(k, 1.0, True)
        vols.append(
            dp.implied_volatility(
                dp.AnalyticEngine(model).price(option, market).value, option, market
            )
        )
    ax.plot(strikes, vols, color=colour, label=f"Heston, rho = {rho:+.1f}")
ax.set_xlabel("strike (spot = 100)")
ax.set_ylabel("implied volatility")
ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0, decimals=0))
ax.set_title("Price-variance correlation turns the smile into a skew")
ax.legend(loc="upper center", fontsize=9)
save(fig, "heston_smile.png")
plt.show()""",
    ),
    (
        "markdown",
        r"""## 6. CEV regimes

Left: implied-volatility skews for three elasticities with the same 25% local volatility at
the money. Right: for $\beta > 0$ the discounted price is a strict local martingale, so the
call (priced as the risk-neutral expectation) is worth less than put-call parity implies; the
gap is the "bubble" $S e^{-qT} - e^{-rT} E[S_T]$.""",
    ),
    (
        "code",
        r"""fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.2))
for beta, colour in zip((-0.5, 0.0, 0.5), (BLUE, ORANGE, AQUA), strict=True):
    model = dp.CEV(0.25 * 100 ** (-beta), beta)
    vols = []
    for k in strikes:
        option = dp.EuropeanOption(k, 1.0, True)
        vols.append(
            dp.implied_volatility(
                dp.AnalyticEngine(model).price(option, market).value, option, market
            )
        )
    label = "beta = 0 (Black-Scholes)" if beta == 0 else f"beta = {beta:+.1f}"
    left.plot(strikes, vols, color=colour, label=label)
left.set_xlabel("strike (spot = 100)")
left.set_ylabel("implied volatility")
left.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0, decimals=0))
left.set_title("Elasticity sets the skew")
left.legend(loc="upper right", fontsize=9)

bubble_model = dp.CEV(0.8 * 100**-0.5, 0.5)  # 80% local volatility at S = 100
spots = np.linspace(50, 600, 40)
expectation, parity = [], []
for s in spots:
    m = market.bumped(spot=s)
    c = dp.AnalyticEngine(bubble_model).price(call, m).value
    p = dp.AnalyticEngine(bubble_model).price(dp.EuropeanOption(100, 1.0, False), m).value
    expectation.append(c)
    parity.append(p + s * np.exp(-0.02) - 100 * np.exp(-0.05))
right.plot(spots, parity, color=MUTED, linewidth=1, label="put + forward (parity value)")
right.plot(spots, expectation, color=AQUA, label="call, risk-neutral expectation")
right.fill_between(spots, expectation, parity, color=AQUA, alpha=0.12, linewidth=0)
right.set_xlabel("spot")
right.set_ylabel("price of the strike-100 call")
right.set_title("beta = +0.5: put-call parity fails by the bubble")
right.legend(loc="upper left", fontsize=9)
fig.tight_layout()
save(fig, "cev_regimes.png")
plt.show()""",
    ),
    (
        "markdown",
        r"""## 7. Barrier options

A one-year down-and-out call (strike 100) against the barrier level. Left, continuous
monitoring: the Reiner-Rubinstein closed form against Monte Carlo with the Brownian-bridge
correction (error bars: two standard errors). Right, 12 monthly fixings: Monte Carlo on the
fixing dates against the Broadie-Glasserman-Kou approximation, which is less accurate when the
barrier is close to spot.""",
    ),
    (
        "code",
        r"""levels = np.linspace(60, 98, 20)
points = levels[::3]
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
for ax, monitoring, label in (
    (left, "continuous", "closed form (exact)"),
    (right, 12, "closed form (BGK approximation)"),
):
    closed = [
        dp.AnalyticEngine(bs)
        .price(
            dp.BarrierOption(
                100, h, 1.0, True, direction="down", knock="out", monitoring=monitoring
            ),
            market,
        )
        .value
        for h in levels
    ]
    ax.plot(levels, closed, color=BLUE, label=label)
    steps = 50 if monitoring == "continuous" else 12
    mc = [
        dp.MonteCarloEngine(bs, n_paths=100_000, n_steps=steps, seed=3).price(
            dp.BarrierOption(
                100, h, 1.0, True, direction="down", knock="out", monitoring=monitoring
            ),
            market,
        )
        for h in points
    ]
    ax.errorbar(
        points,
        [r.value for r in mc],
        yerr=[2 * r.std_error for r in mc],
        fmt="o",
        markersize=6,
        color=ORANGE,
        capsize=3,
        linewidth=1.5,
        label="Monte Carlo" + (" + bridge" if monitoring == "continuous" else ""),
    )
    ax.set_xlabel("barrier level (spot = 100)")
    ax.legend(loc="lower left", fontsize=9)
left.set_title("Continuous monitoring")
right.set_title("12 monthly fixings")
left.set_ylabel("down-and-out call price")
fig.tight_layout()
save(fig, "barrier_distance.png")
plt.show()""",
    ),
]


def build_cells() -> list[tuple[str, str]]:
    """The notebook's cells as ``(cell_type, source)`` pairs."""
    return list(CELLS)


def build_notebook():
    import nbformat

    notebook = nbformat.v4.new_notebook()
    notebook.metadata["kernelspec"] = {
        "name": "python3",
        "display_name": "Python 3",
        "language": "python",
    }
    for index, (kind, source) in enumerate(build_cells()):
        make = nbformat.v4.new_markdown_cell if kind == "markdown" else nbformat.v4.new_code_cell
        # Deterministic cell ids, so regenerating the notebook does not churn the diff.
        notebook.cells.append(make(source, id=f"cell-{index:02d}"))
    return notebook


def main() -> None:
    import nbformat
    from nbclient import NotebookClient

    notebook = build_notebook()
    NotebookClient(
        notebook,
        timeout=600,
        kernel_name="python3",
        resources={"metadata": {"path": str(HERE)}},
        record_timing=False,  # no timestamps: rebuilds are byte-identical
    ).execute()
    nbformat.write(notebook, NOTEBOOK)
    print(f"wrote {NOTEBOOK}")


if __name__ == "__main__":
    main()
