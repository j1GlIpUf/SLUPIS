"""Совместная симуляция RUONIA, SOFR и USD/RUB на сетке ACT/365."""
import numpy as np


def correlation_factor(corr):
    matrix = np.asarray(corr, dtype=float)
    if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
            or not np.allclose(matrix, matrix.T, rtol=0, atol=1e-12)
            or not np.allclose(np.diag(matrix), 1, rtol=0, atol=1e-12)):
        raise ValueError("Ожидается симметричная корреляционная матрица 3×3 с единичной диагональю.")
    try:
        return np.linalg.cholesky(matrix)
    except np.linalg.LinAlgError as error:
        raise ValueError("Корреляционная матрица должна быть положительно определённой.") from error


def cir_step(state, rate, params, dt, dw):
    # В full truncation латентное состояние может быть отрицательным.
    # В обоих коэффициентах СДУ используем его положительную часть.
    return (state + params["kappa"] * (params["theta"] - rate) * dt
            + params["sigma"] * np.sqrt(rate) * dw)


def simulate_daily(model_params, n_paths, days, steps_per_day=1, seed=42, fine_steps=None):
    """Возвращает по дням (r_RUB, r_USD, S, D), включая начальную точку.

    fine_steps задаёт общую мелкую сетку шума для парных экспериментов.
    Внутри дня ставки, курс и дисконт обновляются на каждом подшаге.
    """
    fine_steps = steps_per_day if fine_steps is None else fine_steps
    for number in (n_paths, days, steps_per_day, fine_steps):
        if not isinstance(number, (int, np.integer)) or number < 1:
            raise ValueError("Число путей, дней и шагов должно быть целым и положительным.")
    if fine_steps % steps_per_day:
        raise ValueError("Мелкая сетка должна быть кратна числу подшагов.")
    p = model_params
    for currency in ("rub", "usd"):
        values = [p[currency][key] for key in ("r0", "theta", "kappa", "sigma")]
        if not np.isfinite(values).all() or min(values) < 0:
            raise ValueError("Параметры CIR должны быть конечными и неотрицательными.")
    if not np.isfinite([p["spot"], p["fx_vol"]]).all() or p["spot"] <= 0 or p["fx_vol"] < 0:
        raise ValueError("Требуются положительный курс и неотрицательная волатильность.")
    factor = correlation_factor(p["corr"])
    rng = np.random.default_rng(seed)
    rub_state = rub = np.full(n_paths, float(p["rub"]["r0"]))
    usd_state = usd = np.full(n_paths, float(p["usd"]["r0"]))
    spot = np.full(n_paths, float(p["spot"]))
    integral = np.zeros(n_paths)
    yield rub, usd, spot, np.exp(-integral)

    dt = 1 / (365 * steps_per_day)
    fine_dt = 1 / (365 * fine_steps)
    group = fine_steps // steps_per_day
    for _ in range(days):
        for _ in range(steps_per_day):
            normals = rng.standard_normal((group, n_paths, 3))
            # Сумма независимых мелких dW имеет дисперсию крупного шага.
            independent = normals[0] if group == 1 else normals.sum(axis=0)
            dw = (independent @ factor.T) * np.sqrt(fine_dt)
            integral += rub * dt
            spot = spot * np.exp((rub - usd - 0.5 * p["fx_vol"]**2) * dt
                                 + p["fx_vol"] * dw[:, 2])
            rub_state = cir_step(rub_state, rub, p["rub"], dt, dw[:, 0])
            usd_state = cir_step(usd_state, usd, p["usd"], dt, dw[:, 1])
            rub, usd = np.maximum(rub_state, 0), np.maximum(usd_state, 0)
        yield rub, usd, spot, np.exp(-integral)


def demo_params():
    """Условные значения для демонстрации, ставки в долях единицы."""
    return dict(rub=dict(r0=.075, kappa=1.4, theta=.065, sigma=.07),
                usd=dict(r0=.001, kappa=.7, theta=.012, sigma=.035),
                spot=74., fx_vol=.14,
                corr=[[1, .10, .20], [.10, 1, -.15], [.20, -.15, 1]])
