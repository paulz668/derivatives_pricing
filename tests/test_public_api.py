import re
from pathlib import Path

import pytest

import derivatives_pricing as dp

README = Path(__file__).resolve().parents[1] / "README.md"


def test_readme_example_runs(capsys):
    snippet = re.search(r"```python\n(.*?)```", README.read_text(), re.DOTALL)
    assert snippet, "README needs a ```python usage example"
    namespace: dict = {}
    exec(snippet.group(1), namespace)
    assert namespace["pde"] == pytest.approx(namespace["analytic"], rel=1e-3)
    assert capsys.readouterr().out.strip()


def test_public_names_exported():
    for name in [
        "Market",
        "BlackScholes",
        "AnalyticEngine",
        "PDEEngine",
        "MonteCarloEngine",
        "CEV",
        "Heston",
        "PricingResult",
        "UnsupportedCombination",
        "Forward",
        "EuropeanOption",
        "CashOrNothingOption",
        "AssetOrNothingOption",
        "AsianOption",
        "BarrierOption",
    ]:
        assert name in dp.__all__ and hasattr(dp, name), name
