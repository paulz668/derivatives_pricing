"""Cash-or-nothing and asset-or-nothing binary options."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .base import EuropeanInstrument, _check_is_call, _check_non_negative, _check_positive


def _in_the_money(s_T: np.ndarray, strike: float, is_call: bool) -> np.ndarray:
    return s_T >= strike if is_call else s_T < strike


@dataclass(frozen=True)
class CashOrNothingOption(EuropeanInstrument):
    """Pays ``payout`` if ``S_T >= strike`` (call) or ``S_T < strike`` (put)."""

    strike: float
    expiry: float
    is_call: bool
    payout: float = 1.0

    def __post_init__(self) -> None:
        _check_positive("strike", self.strike)
        _check_positive("expiry", self.expiry)
        _check_non_negative("payout", self.payout)
        object.__setattr__(self, "is_call", _check_is_call(self.is_call))

    def payoff(self, s_T: np.ndarray) -> np.ndarray:
        s_T = np.asarray(s_T)
        return np.where(_in_the_money(s_T, self.strike, self.is_call), self.payout, 0.0)


@dataclass(frozen=True)
class AssetOrNothingOption(EuropeanInstrument):
    """Pays ``S_T`` if ``S_T >= strike`` (call) or ``S_T < strike`` (put)."""

    strike: float
    expiry: float
    is_call: bool

    def __post_init__(self) -> None:
        _check_positive("strike", self.strike)
        _check_positive("expiry", self.expiry)
        object.__setattr__(self, "is_call", _check_is_call(self.is_call))

    def payoff(self, s_T: np.ndarray) -> np.ndarray:
        s_T = np.asarray(s_T)
        return np.where(_in_the_money(s_T, self.strike, self.is_call), s_T, 0.0)
