from dataclasses import dataclass

import pytest

from derivatives_pricing.engines.analytic import AnalyticEngine
from derivatives_pricing.market import Market


@dataclass(frozen=True)
class BumpOnlyEngine(AnalyticEngine):
    """Analytic prices, but every greek forced through bump-and-reprice."""

    def _native_greek(self, name, instrument, market):
        return None


@pytest.fixture
def market():
    return Market(100, 0.05, 0.02)


@pytest.fixture
def bump_only():
    return BumpOnlyEngine
