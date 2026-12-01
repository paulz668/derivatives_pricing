"""Market data shared by all pricing engines."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Market:
    """Spot price plus constant, continuously compounded rate and dividend yield."""

    spot: float
    rate: float
    dividend_yield: float = 0.0

    def __post_init__(self) -> None:
        if not self.spot > 0:
            raise ValueError(f"spot must be positive, got {self.spot}")

    def discount(self, t: float) -> float:
        """Discount factor exp(-rate * t)."""
        return float(np.exp(-self.rate * t))

    def bumped(self, **changes: float) -> Market:
        """Return a copy with the given fields replaced."""
        return dataclasses.replace(self, **changes)
