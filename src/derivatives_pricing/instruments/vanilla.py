"""Forwards and European options."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .base import EuropeanInstrument, _check_is_call, _check_non_negative, _check_positive


@dataclass(frozen=True)
class Forward(EuropeanInstrument):
    """Long forward contract: pays ``S_T - delivery_price`` at expiry."""

    delivery_price: float
    expiry: float

    def __post_init__(self) -> None:
        _check_non_negative("delivery_price", self.delivery_price)
        _check_positive("expiry", self.expiry)

    def payoff(self, s_T: np.ndarray) -> np.ndarray:
        return np.asarray(s_T) - self.delivery_price


@dataclass(frozen=True)
class EuropeanOption(EuropeanInstrument):
    """European call or put."""

    strike: float
    expiry: float
    is_call: bool

    def __post_init__(self) -> None:
        _check_positive("strike", self.strike)
        _check_positive("expiry", self.expiry)
        object.__setattr__(self, "is_call", _check_is_call(self.is_call))

    def payoff(self, s_T: np.ndarray) -> np.ndarray:
        s_T = np.asarray(s_T)
        if self.is_call:
            return np.maximum(s_T - self.strike, 0.0)
        return np.maximum(self.strike - s_T, 0.0)
