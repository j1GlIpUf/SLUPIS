"""Историческая калибровка дисперсии Хестона по USD/RUB."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .calibration import AS_OF, DATA, observations
from .simulation import heston_step

WINDOW = 30
FIT_PATHS, CHECK_PATHS = 512, 1024
FIT_SEED, CHECK_SEED = 20211210, 20211211
DAY = 1 / 365
PARAMETERS = ("kappa", "theta", "sigma", "rho")
MOMENTS = ("variance", "skewness", "excess_kurtosis", "acf_squared_lag1")


def return_moments(shocks):
    """Моменты по времени отдельно для каждой траектории (столбца)."""
    centered = shocks - shocks.mean(axis=0)
    squared = centered**2
    variance = squared.mean(axis=0)
    skew = (centered * squared).mean(axis=0) / variance**1.5
    excess = (squared**2).mean(axis=0) / variance**2 - 3
    squares = shocks**2
    left = squares[:-1] - squares[:-1].mean(axis=0)
    right = squares[1:] - squares[1:].mean(axis=0)
    acf = (left * right).sum(axis=0) / np.sqrt((left**2).sum(axis=0) * (right**2).sum(axis=0))
    return np.array([variance, skew, excess, acf])


def simulated_moments(days, mu, drift, v_start, path_count, seed):
    """Фиксирует шум на дневной сетке и возвращает функцию моментов."""
    offsets = np.r_[0, np.cumsum(days[:-1])]
    dt = (days * DAY)[:, None]
    dw_fx, dw_independent = np.random.default_rng(seed).standard_normal((2, days.sum(), path_count)) * np.sqrt(DAY)

    def evaluate(params):
        v = np.full(path_count, v_start)
        increments = np.empty_like(dw_fx)
        for i, (dw, dz) in enumerate(zip(dw_fx, dw_independent)):
            v, increments[i] = heston_step(v, params, DAY, dw, dz, drift)
        returns = np.add.reduceat(increments, offsets, axis=0)
        return return_moments((returns - mu * dt) / np.sqrt(dt))

    return evaluate


def fit_heston(scenario, directory=DATA):
    """Возвращает параметры для оценки сделки и таблицы диагностики SMM."""
    fx = observations("usd_rub", directory)
    if fx.index[-1] != pd.Timestamp(AS_OF) or len(fx) < 2 * WINDOW + 1:
        raise ValueError("Для SMM нужны курс на дату оценки и достаточная история USD/RUB.")
    days = np.diff(fx.index).astype("timedelta64[D]").astype(int)
    dt = days * DAY
    returns = np.diff(np.log(fx.to_numpy()))
    mu = returns.sum() / dt.sum()
    shocks = (returns - mu * dt) / np.sqrt(dt)
    rolling = pd.Series(shocks**2, index=fx.index[1:]).rolling(WINDOW).mean().dropna()
    v_start, v0 = rolling.iloc[[0, -1]]
    sample = shocks[WINDOW:]
    if np.ptp(sample) == 0 or np.ptp(sample**2) == 0:
        raise ValueError("Недостаточно вариации доходностей USD/RUB для SMM.")
    target = return_moments(sample)
    if not np.isfinite(target).all():
        raise ValueError("Недостаточно вариации доходностей USD/RUB для SMM.")
    scale = np.maximum(np.abs(target), [0, 0.25, 1.0, 0.05])
    # Исторический дрейф курса фиксирован. Поправка v/2 входит в общий шаг Хестона.
    drift = mu + target[0] / 2
    train = simulated_moments(days[WINDOW:], mu, drift, v_start, FIT_PATHS, FIT_SEED)
    check = simulated_moments(days[WINDOW:], mu, drift, v_start, CHECK_PATHS, CHECK_SEED)

    def decode(x):
        kappa, theta, relative_variance = np.exp(x[:3])
        sigma = np.sqrt(2 * kappa * theta * relative_variance)
        return dict(zip(PARAMETERS, [kappa, theta, sigma, np.sin(x[3])]))

    def loss(moments):
        residual = (moments - target) / scale
        return residual @ residual

    lower = np.r_[np.log([0.15, 0.0005, 0.01]), -np.pi / 2]
    upper = np.r_[np.log([45, 0.25, 8]), np.pi / 2]
    bounds = list(zip(lower, upper))
    initial_theta = rolling.median()
    starts = [(0.75, 0.65, 0.7, -0.45), (3, 1, 1, 0), (10, 1.35, 1.25, 0.45), (24, 1.7, 0.8, 0.75)]
    rows, checks = [], []
    for kappa, level, vol, rho in starts:
        # При малом dt смесь нормалей дает эксцесс около 3 xi² / (2 kappa theta).
        relative_variance = vol**2 * max(target[2], 1) / 3
        start = np.clip(np.r_[np.log([kappa, initial_theta * level, relative_variance]), np.arcsin(rho)], lower, upper)
        fit = minimize(
            lambda x: loss(train(decode(x)).mean(axis=1)), start, method="Powell", bounds=bounds,
            options={"maxfev": 600, "xtol": 0.002, "ftol": 0.0005},
        )
        final = decode(fit.x)
        checks.append(check(final))
        rows.append({
            **{f"start_{key}": value for key, value in decode(start).items()},
            **final,
            "start_loss": loss(train(decode(start)).mean(axis=1)),
            "loss": fit.fun,
            "check_loss": loss(checks[-1].mean(axis=1)),
            "converged": fit.success,
            "evaluations": fit.nfev,
        })
    successful = [i for i, row in enumerate(rows) if row["converged"]]
    if not successful:
        raise RuntimeError("Оптимизация SMM не сошлась ни из одной начальной точки.")
    best = min(successful, key=lambda i: rows[i]["loss"])
    params = {key: rows[best][key] for key in PARAMETERS} | {"v0": v0}
    fitted_check = checks[best]
    scenario_check = check(scenario)
    diagnostics = {
        "heston_parameters": pd.DataFrame([dict(model="Heston", **scenario), dict(model="Heston SMM", **params)]),
        "heston_moments": pd.DataFrame({
            "moment": MOMENTS,
            "historical": target,
            "scale": scale,
            "scenario_check": scenario_check.mean(axis=1),
            "scenario_mc_se": scenario_check.std(axis=1, ddof=1) / np.sqrt(CHECK_PATHS),
            "smm_fit": train(params).mean(axis=1),
            "smm_check": fitted_check.mean(axis=1),
            "smm_mc_se": fitted_check.std(axis=1, ddof=1) / np.sqrt(CHECK_PATHS),
        }),
        "heston_starts": pd.DataFrame(rows).assign(selected=lambda table: table.index == best),
        "heston_rolling": rolling.rename("variance").reset_index(),
    }
    return params, diagnostics
