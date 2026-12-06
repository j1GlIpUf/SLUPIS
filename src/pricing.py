"""Ежедневный Range Accrual с единственной выплатой в рублях в конце."""

from datetime import date, timedelta

import numpy as np

from .simulation import simulate_daily


def path_values(
    lower_bound,
    upper_bound,
    nominal,
    start_date,
    end_date,
    model_params,
    n_paths,
    seed,
    steps_per_day=1,
    fine_steps=None,
    weekdays_only=False,
    *,
    observe=None,
):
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
    # weekdays_only=True: фиксации только по будним дням (выходные не считаются).
    observed = [not weekdays_only or (start + timedelta(days=k)).weekday() < 5 for k in range(1, days + 1)]
    fixings = sum(observed)
    if fixings == 0:
        raise ValueError("В периоде нет дат фиксации.")
    hits = np.zeros(n_paths, dtype=int)
    initial = next(paths)  # День заключения не входит в число фиксаций.
    if observe is not None:
        observe(0, initial)
    for day, (watch, state) in enumerate(zip(observed, paths), 1):
        _, _, spot, discount = state
        if observe is not None:
            observe(day, state)
        if watch:
            hits += (lower <= spot) & (spot <= upper)
    payoff = nominal * (hits / fixings)
    return payoff, payoff * discount


def estimate(pv):
    if len(pv) < 2:
        raise ValueError("Для стандартной ошибки нужны минимум две траектории.")
    price = float(np.mean(pv))
    se = float(np.std(pv, ddof=1) / np.sqrt(len(pv)))
    return {"price": price, "se": se, "ci_low": price - 1.96 * se, "ci_high": price + 1.96 * se}


def summarize(payoff, pv):
    return dict(**estimate(pv), mean_payoff=float(np.mean(payoff)))


def price_range_accrual(
    lower_bound,
    upper_bound,
    nominal,
    start_date,
    end_date,
    model_params,
    n_paths=50000,
    seed=42,
    steps_per_day=1,
    weekdays_only=False,
):
    payoff, pv = path_values(
        lower_bound,
        upper_bound,
        nominal,
        start_date,
        end_date,
        model_params,
        n_paths,
        seed,
        steps_per_day,
        weekdays_only=weekdays_only,
    )
    return summarize(payoff, pv)
