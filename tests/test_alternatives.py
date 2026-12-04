import numpy as np
import pytest

from src.alternatives import models
from src.calibration import historical
from src.experiments import CONTRACT
from src.pricing import price_range_accrual
from src.simulation import hw_shifts, simulate_daily


@pytest.fixture
def cases():
    return models(*historical())


@pytest.mark.parametrize("name", ["Vasicek", "Hull-White", "Heston"])
def test_pricer(cases, name):
    result = price_range_accrual(*CONTRACT, cases[name], n_paths=200)
    assert 0 < result["price"] < CONTRACT[2]
    assert result == price_range_accrual(*CONTRACT, cases[name], n_paths=200)


def test_heston_constant_limit(cases):
    h = cases["Heston"]
    h["variance"]["sigma"] = 0
    for a, b in zip(simulate_daily(h, 100, 20, 2), simulate_daily(cases["CIR"], 100, 20, 2)):
        np.testing.assert_allclose(a, b, rtol=1e-13)


def test_vasicek_no_floor(cases):
    assert any((usd < 0).any() for _, usd, _, _ in simulate_daily(cases["Vasicek"], 100, 5))


@pytest.mark.parametrize("power", [1, 2])
def test_hw_discount(cases, power):
    p = cases["Hull-White"]
    tenor, y, _ = p["curve"]
    p["curve"] = tenor, y, power
    r = p["rub"]
    dt = 1 / 730
    # Independent recursion for covariance of OU state and integrated state.
    A = np.array([[1 - r["kappa"] * dt, 0], [dt, 1]])
    cov = np.zeros((2, 2))
    total = 0
    for i, shift in enumerate(hw_shifts(p, 180, dt)[:-1], 1):
        cov = A @ cov @ A.T + np.diag([r["sigma"] ** 2 * dt, 0])
        total += shift * dt
        t = i * dt
        w = max(0, t - 1 / 365) / (tenor - 1 / 365)
        assert total - cov[1, 1] / 2 == pytest.approx(t * (r["r0"] + (y - r["r0"]) * w**power), abs=1e-13)


def test_reused_paths_match_separate_pricing(cases):
    from src.alternatives import compare_models
    from src.pricing import path_values

    seed = 17
    contract = (*CONTRACT[:4], "2021-12-17")

    def baseline(n, step, fine):
        return path_values(*contract, cases["CIR"], n, seed, step, fine)

    results = compare_models(cases, contract, seed, n=100, grid_n=50, baseline=baseline)
    for row in results["models"].itertuples():
        direct = price_range_accrual(*contract, cases[row.model], n_paths=100, seed=seed)
        assert row.price == direct["price"]
