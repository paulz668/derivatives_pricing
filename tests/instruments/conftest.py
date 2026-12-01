import numpy as np
import pytest


@pytest.fixture
def grid():
    times = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    paths = np.array([[100.0, 110, 120, 130, 140], [100.0, 90, 80, 70, 60]])
    return paths, times
