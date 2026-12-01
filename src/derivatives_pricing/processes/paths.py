"""Container for simulated paths."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Paths:
    """Simulated underlying paths on a time grid.

    ``spot`` and ``log_vol`` have shape ``(n_paths, n_times)``. ``log_vol[:, i]`` is the
    instantaneous volatility of ``log S`` used on the step starting at ``times[i]``
    (needed for Brownian-bridge barrier corrections).
    """

    times: np.ndarray
    spot: np.ndarray
    log_vol: np.ndarray
