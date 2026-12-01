import pytest

from derivatives_pricing.processes.ornstein_uhlenbeck_process import OrnsteinUhlenbeckProcess


def test_ou_reverts_to_zeta():
    ou = OrnsteinUhlenbeckProcess(k=2, zeta=5, sigma=0.1, initial_value=1)
    assert ou.simulate(2000, 200, 0.05, seed=0)[:, -1].mean() == pytest.approx(5, abs=0.02)


@pytest.mark.parametrize("kwargs", [{"k": 0}, {"sigma": 0}])
def test_ou_validates(kwargs):
    params = {"k": 1.0, "zeta": 0.0, "sigma": 0.1} | kwargs
    with pytest.raises(ValueError):
        OrnsteinUhlenbeckProcess(**params)
