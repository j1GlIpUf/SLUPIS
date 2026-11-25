"""Ежедневный Range Accrual с единственной выплатой в рублях в конце."""
from datetime import date

import numpy as np

from .simulation import simulate_daily


def path_values(lower_bound, upper_bound, nominal, start_date, end_date, model_params,
                n_paths, seed, steps_per_day=1, fine_steps=None):
    lower = -np.inf if lower_bound is None else lower_bound
    upper = np.inf if upper_bound is None else upper_bound
    if any(x is not None and not np.isfinite(x) for x in (lower_bound, upper_bound)):
        raise ValueError("Для отсутствующей границы используйте None.")
    if lower > upper:
        raise ValueError("Нижняя граница выше верхней.")
    if not np.isfinite(nominal) or nominal <= 0:
        raise ValueError("Номинал должен быть положительным.")
    start = date.fromisoformat(str(start_date))
    end = date.fromisoformat(str(end_date))
    days = (end - start).days
    if days <= 0:
        raise ValueError("Окончание должно быть позже начала контракта.")
    if model_params.get("as_of", start.isoformat()) != start.isoformat():
        raise ValueError("Дата исторической калибровки должна совпадать с началом сделки.")
    paths = simulate_daily(model_params, n_paths, days, steps_per_day, seed, fine_steps)
    next(paths)  # День заключения не входит в число фиксаций.
    hits = np.zeros(n_paths, dtype=int)
    for _, _, spot, discount in paths:
        hits += (lower <= spot) & (spot <= upper)
    payoff = nominal * (hits / days)
    return payoff, payoff * discount


def estimate(pv):
    if len(pv) < 2:
        raise ValueError("Для стандартной ошибки нужны минимум две траектории.")
    price = float(np.mean(pv))
    se = float(np.std(pv, ddof=1) / np.sqrt(len(pv)))
    return dict(price=price, se=se, ci_low=price - 1.96 * se, ci_high=price + 1.96 * se)


def price_range_accrual(lower_bound, upper_bound, nominal, start_date, end_date, model_params,
                        n_paths=10000, seed=42, steps_per_day=1):
    payoff, pv = path_values(lower_bound, upper_bound, nominal, start_date, end_date,
                             model_params, n_paths, seed, steps_per_day)
    return dict(**estimate(pv), mean_payoff=float(np.mean(payoff)))
