import numpy as np
import pandas as pd
import pytest

from src.calibration import historical, observations
from src.pricing import path_values, price_range_accrual
from src.simulation import demo_params, simulate_daily


def constant(rub=0.03, usd=0.03):
    p = demo_params()
    for name, rate in (("rub", rub), ("usd", usd)):
        p[name].update(r0=rate, theta=rate, sigma=0)
    p["fx_vol"] = 0
    return p


def price(low, high, p, **kwargs):
    return price_range_accrual(low, high, 1000, "2021-12-10", "2022-01-09", p, n_paths=60, **kwargs)


def test_simulation():
    p = demo_params()
    a = np.array(list(simulate_daily(p, 200, 25, seed=131)))
    b = np.array(list(simulate_daily(p, 200, 25, seed=131)))
    np.testing.assert_array_equal(a, b)
    assert (a[:, :2] >= 0).all() and (a[:, 2:] > 0).all()
    for j, value in enumerate([p["rub"]["r0"], p["usd"]["r0"], p["spot"], 1]):
        assert (a[0, j] == value).all()


def test_actual_correlated_shocks():
    p = demo_params()
    p["usd"]["r0"] = 0.03  # Далеко от нуля: положительная часть не меняет шаг.
    rub, usd, spot, _ = list(simulate_daily(p, 80000, 1, seed=9))[-1]
    assert min(rub.min(), usd.min()) > 0
    actual = np.corrcoef([rub, usd, np.log(spot)])
    np.testing.assert_allclose(actual, p["corr"], atol=0.013)


def test_full_nominal_and_discount():
    result = price(None, None, constant(), steps_per_day=4)
    assert result["mean_payoff"] == 1000
    assert result["price"] == pytest.approx(1000 * np.exp(-0.03 * 30 / 365))


@pytest.mark.parametrize("low, high, expected", [(75, 80, 0), (74, None, 1000), (None, 74, 1000), (74, 74, 1000)])
def test_closed_and_missing_bounds(low, high, expected):
    assert price(low, high, constant())["mean_payoff"] == expected


def test_only_day_ends_count():
    # Детерминированный рост: только первая из двух вечерних фиксаций попадает в коридор.
    p = constant(0.10, 0)
    upper = p["spot"] * np.exp(0.1 * 1.5 / 365)
    for steps in [1, 2, 4]:
        result = price_range_accrual(
            p["spot"] + 0.001, upper, 1000, "2021-12-10", "2021-12-12", p, 10, steps_per_day=steps
        )
        assert result["mean_payoff"] == 500


def test_pv_bounds_and_monotonicity():
    narrow = price(73, 75, demo_params())
    wide = price(70, 79, demo_params())
    assert 0 <= narrow["price"] <= wide["price"] <= 1000
    assert narrow["ci_low"] < narrow["price"] < narrow["ci_high"]


def test_invalid_contracts():
    for low, high, nominal, end in [(75, 65, 1, "2021-12-11"), (0, 75, 0, "2021-12-11"), (0, 75, 1, "2021-12-10")]:
        with pytest.raises(ValueError):
            price_range_accrual(low, high, nominal, "2021-12-10", end, demo_params())


def test_coupled_increments():
    # При постоянных ставках логарифм курса зависит только от суммы dW.
    p = constant()
    p["fx_vol"] = 0.20
    for steps in (1, 2, 4):
        a = np.array(list(simulate_daily(p, 80, 12, steps, 8, fine_steps=4)))
        b = np.array(list(simulate_daily(p, 80, 12, 4, 8, fine_steps=4)))
        np.testing.assert_allclose(a, b, rtol=1e-12)


def test_discount_on_each_path():
    p = demo_params()
    states = list(simulate_daily(p, 55, 12, seed=77))
    expected = np.exp(-np.sum([s[0] for s in states[:-1]], axis=0) / 365)
    payoff, pv = path_values(72, 76, 1000, "2021-12-10", "2021-12-22", p, 55, 77)
    np.testing.assert_allclose(pv, payoff * expected)


def test_asof_and_units(tmp_path):
    pd.DataFrame(
        [["2021-12-09", "2021-12-10", 7.49], ["2021-12-10", "2021-12-13", 7.45], ["2021-12-13", "2021-12-14", 8]],
        columns=["date", "available", "value"],
    ).to_csv(tmp_path / "ruonia.csv", index=False)
    rates = observations("ruonia", tmp_path)
    assert len(rates) == 1 and rates.iloc[0] == pytest.approx(0.0749)
    with pytest.raises(FileNotFoundError, match="download.py"):
        historical(tmp_path)


def test_invalid_correlation():
    p = demo_params()
    p["corr"] = np.ones((3, 3))
    with pytest.raises(ValueError, match="определенной"):
        next(simulate_daily(p, 10, 1))


def test_fx_forward_is_martingale_under_constant_rates():
    # При постоянных ставках E[S_T] = S0·exp((r_RUB − r_USD)T): проверка дрейфа и поправки Ито.
    p = constant(0.08, 0.02)
    p["fx_vol"] = 0.15
    days = 90
    spot = list(simulate_daily(p, 200000, days, seed=5))[-1][2]
    forward = p["spot"] * np.exp((0.08 - 0.02) * days / 365)
    se = spot.std(ddof=1) / np.sqrt(len(spot))
    assert abs(spot.mean() - forward) < 4 * se


def test_weekdays_only_counts_fixings():
    p = constant()
    p["spot"] = 74.0
    # Без границ выплата полная при любом календаре.
    for flag in (False, True):
        payoff, _ = path_values(None, None, 1000, "2021-12-10", "2022-01-09", p, 5, 1, weekdays_only=flag)
        np.testing.assert_allclose(payoff, 1000)
