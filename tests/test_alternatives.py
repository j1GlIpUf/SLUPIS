from copy import deepcopy

import numpy as np
import pytest

from src.alternatives import calibrated_models
from src.calibration import DATA, historical, observations
from src.experiments import CONTRACT
from src.heston import DAY, WINDOW, return_moments, simulated_moments
from src.pricing import price_range_accrual
from src.simulation import hw_shifts, simulate_daily


@pytest.fixture(scope="module")
def calibrated():
    return calibrated_models(*historical())


@pytest.fixture
def cases(calibrated):
    return deepcopy(calibrated[0])


@pytest.mark.parametrize("name", ["Vasicek", "Hull-White", "Heston", "Heston SMM"])
def test_pricer(cases, name):
    result = price_range_accrual(*CONTRACT, cases[name], n_paths=200)
    assert 0 < result["price"] < CONTRACT[2]
    assert result == price_range_accrual(*CONTRACT, cases[name], n_paths=200)


def test_heston_constant_limit(cases):
    h = cases["Heston"]
    h["variance"]["sigma"] = 0
    for a, b in zip(simulate_daily(h, 100, 20, 2), simulate_daily(cases["CIR"], 100, 20, 2)):
        np.testing.assert_allclose(a, b, rtol=1e-13)


def test_heston_price_uses_recent_variance(cases):
    smm = cases["Heston SMM"]
    matched = dict(cases["CIR"], fx_vol=np.sqrt(smm["variance"]["v0"]))
    a = list(simulate_daily(smm, 100, 1))[-1][2]
    b = list(simulate_daily(matched, 100, 1))[-1][2]
    np.testing.assert_allclose(a, b, rtol=1e-13)


def test_smm_diagnostics(calibrated):
    cases, tables = calibrated
    fx = observations("usd_rub", DATA)
    returns = np.diff(np.log(fx))
    dt = np.diff(fx.index).astype("timedelta64[D]").astype(int) / 365
    shocks = (returns - returns.sum() / dt.sum() * dt) / np.sqrt(dt)
    assert cases["Heston SMM"]["variance"]["v0"] == pytest.approx(np.mean(shocks[-WINDOW:] ** 2))
    starts = tables["heston_starts"]
    assert len(starts) == 4 and starts.selected.sum() == 1
    selected = starts.loc[starts.selected].iloc[0]
    assert selected.converged and selected.loss == starts.loc[starts.converged, "loss"].min()
    moments = tables["heston_moments"]
    np.testing.assert_allclose(moments.historical, return_moments(shocks[WINDOW:]))
    errors = moments[["scenario_check", "smm_check"]].sub(moments.historical, axis=0)
    scores = (errors.div(moments.scale, axis=0) ** 2).sum()
    assert scores.smm_check < scores.scenario_check


def test_smm_aggregates_calendar_days_on_observation_grid():
    days, seed, paths = np.array([1, 3, 1, 2, 4]), 37, 12
    v = 0.03
    simulate = simulated_moments(days, 0.02, 0.02 + v / 2, v, paths, seed)
    params = dict(kappa=2, theta=v, sigma=0, rho=0.5)
    normals = np.random.default_rng(seed).standard_normal((2, days.sum(), paths))[0]
    blocks = np.split(normals, days.cumsum()[:-1])
    expected = return_moments(np.stack([np.sqrt(v / len(block)) * block.sum(axis=0) for block in blocks]))
    np.testing.assert_allclose(simulate(params), expected, rtol=1e-13, atol=1e-14)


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
