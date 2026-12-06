"""Совместная симуляция RUONIA, SOFR и USD/RUB на сетке ACT/365."""

import numpy as np


def correlation_factor(corr):
    matrix = np.asarray(corr, dtype=float)
    if (
        matrix.shape != (3, 3)
        or not np.isfinite(matrix).all()
        or not np.allclose(matrix, matrix.T, rtol=0, atol=1e-12)
        or not np.allclose(np.diag(matrix), 1, rtol=0, atol=1e-12)
    ):
        raise ValueError("Ожидается симметричная корреляционная матрица 3×3 с единичной диагональю.")
    try:
        return np.linalg.cholesky(matrix)
    except np.linalg.LinAlgError as error:
        raise ValueError("Корреляционная матрица должна быть положительно определенной.") from error


def cir_step(state, rate, params, dt, dw):
    # В full truncation латентное состояние может быть отрицательным.
    # В обоих коэффициентах СДУ используем его положительную часть.
    return state + params["kappa"] * (params["theta"] - rate) * dt + params["sigma"] * np.sqrt(rate) * dw


def heston_step(state, params, dt, dw_fx, dw_independent, drift):
    """Шаг дисперсии и логарифма курса с коэффициентами в начале шага."""
    positive = np.maximum(state, 0)
    vol = np.sqrt(positive)
    rho = params["rho"]
    dw_v = rho * dw_fx + np.sqrt(1 - rho**2) * dw_independent
    next_state = cir_step(state, positive, params, dt, dw_v)
    return next_state, (drift - 0.5 * vol**2) * dt + vol * dw_fx


def validate_model(p):
    for currency in ("rub", "usd"):
        values = [p[currency][key] for key in ("r0", "theta", "kappa", "sigma")]
        gaussian = (currency, p.get("model")) in (("usd", "Vasicek"), ("rub", "Hull-White"))
        if not np.isfinite(values).all() or min(values[2:] if gaussian else values) < 0:
            raise ValueError("Недопустимые параметры процентной ставки.")
    if not np.isfinite([p["spot"], p["fx_vol"]]).all() or p["spot"] <= 0 or p["fx_vol"] < 0:
        raise ValueError("Требуются положительный курс и неотрицательная волатильность.")
    model = p.get("model", "CIR")
    if model not in ("CIR", "Vasicek", "Hull-White", "Heston"):
        raise ValueError("Неизвестная модель")
    if model == "Heston":
        h = p["variance"]
        nonnegative = [h["sigma"], h["kappa"], h["theta"], h.get("v0", p["fx_vol"] ** 2)]
        if not np.isfinite([h["rho"], *nonnegative]).all() or abs(h["rho"]) > 1 or min(nonnegative) < 0:
            raise ValueError("Проверьте параметры дисперсии")
    return model


def simulate_daily(
    model_params, n_paths, days, steps_per_day=1, seed=42, fine_steps=None, *, include_variance=False
):
    """Возвращает по дням (r_RUB, r_USD, S, D), включая начальную точку.

    fine_steps задает общую мелкую сетку шума для парных экспериментов.
    Внутри дня ставки, курс и дисконт обновляются на каждом подшаге.
    include_variance добавляет дисперсию, используемую моделью Хестона.
    """
    fine_steps = steps_per_day if fine_steps is None else fine_steps
    for number in (n_paths, days, steps_per_day, fine_steps):
        if not isinstance(number, (int, np.integer)) or number < 1:
            raise ValueError("Число путей, дней и шагов должно быть целым и положительным.")
    if fine_steps % steps_per_day:
        raise ValueError("Мелкая сетка должна быть кратна числу подшагов.")
    p = model_params
    model = validate_model(p)
    factor = correlation_factor(p["corr"])
    rng = np.random.default_rng(seed)
    rub_state = rub = np.full(n_paths, float(p["rub"]["r0"]))
    usd_state = usd = np.full(n_paths, float(p["usd"]["r0"]))
    spot = np.full(n_paths, float(p["spot"]))
    integral = np.zeros(n_paths)
    dt = 1 / (365 * steps_per_day)
    noise_scale = np.sqrt(1 / (365 * fine_steps))
    group = fine_steps // steps_per_day
    vol = p["fx_vol"]
    if model == "Heston":
        h = p["variance"]
        v = np.full(n_paths, h.get("v0", vol**2))
        extra = np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])
    if model == "Hull-White":
        shifts = iter(hw_shifts(p, days * steps_per_day, dt))
        x = np.zeros(n_paths)
        rub = x + next(shifts)
    def snapshot():
        daily = rub, usd, spot, np.exp(-integral)
        if model == "Heston" and include_variance:
            return (*daily, np.maximum(v, 0))
        return daily

    yield snapshot()
    for _ in range(days):
        for _ in range(steps_per_day):
            normals = rng.standard_normal((group, n_paths, 3))
            # Сумма независимых мелких dW имеет дисперсию крупного шага.
            independent = normals[0] if group == 1 else normals.sum(axis=0)
            dw = (independent @ factor.T) * noise_scale
            integral += rub * dt
            if model == "Heston":
                z = extra.standard_normal((group, n_paths)).sum(axis=0) * noise_scale
                v, log_step = heston_step(v, h, dt, dw[:, 2], z, rub - usd)
            else:
                log_step = (rub - usd - 0.5 * vol**2) * dt + vol * dw[:, 2]
            spot = spot * np.exp(log_step)
            if model == "Hull-White":
                x = (1 - p["rub"]["kappa"] * dt) * x + p["rub"]["sigma"] * dw[:, 0]
                rub = x + next(shifts)
            else:
                rub_state = cir_step(rub_state, rub, p["rub"], dt, dw[:, 0])
                rub = np.maximum(rub_state, 0)
            if model == "Vasicek":
                u = p["usd"]
                usd = usd + u["kappa"] * (u["theta"] - usd) * dt + u["sigma"] * dw[:, 1]
            else:
                usd_state = cir_step(usd_state, usd, p["usd"], dt, dw[:, 1])
                usd = np.maximum(usd_state, 0)
        yield snapshot()


def demo_params():
    """Условные значения для демонстрации, ставки в долях единицы."""
    return {
        "rub": {"r0": 0.075, "kappa": 1.4, "theta": 0.065, "sigma": 0.07},
        "usd": {"r0": 0.001, "kappa": 0.7, "theta": 0.012, "sigma": 0.035},
        "spot": 74.0,
        "fx_vol": 0.14,
        "corr": [[1, 0.10, 0.20], [0.10, 1, -0.15], [0.20, -0.15, 1]],
    }


def hw_shifts(p, steps, dt):
    """Match E[exp(-sum r dt)] to the input discount curve on the Euler grid."""
    r = p["rub"]
    tenor, zero, power = p["curve"]
    if (
        not np.isfinite([tenor, zero, power]).all()
        or tenor <= 1 / 365
        or steps * dt > tenor
        or power not in (1, 2)
    ):
        raise ValueError("Проверьте кривую и срок сделки Hull-White")
    t = np.arange(steps + 2) * dt
    weight = np.maximum(t - 1 / 365, 0) / (tenor - 1 / 365)
    # One extra point defines the terminal rate, unused in discounting.
    cost = t * (r["r0"] + (zero - r["r0"]) * weight**power)
    # Each innovation enters the accumulated OU integral with a geometric sum.
    loading = np.r_[0.0, np.cumsum((1 - r["kappa"] * dt) ** np.arange(steps))] * dt
    return np.diff(cost) / dt + 0.5 * (r["sigma"] * loading) ** 2
