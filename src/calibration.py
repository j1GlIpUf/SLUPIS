"""Исторические параметры на конец 10 декабря 2021 года."""

from pathlib import Path

import numpy as np
import pandas as pd

from .simulation import correlation_factor

DATA = Path(__file__).resolve().parents[1] / "data"
AS_OF = "2021-12-10"


def observations(name, directory):
    path = Path(directory) / (name + ".csv")
    if not path.is_file():
        raise FileNotFoundError(f"Нет {path}. Выполните python data/download.py или импортируйте CSV по README.")
    raw = pd.read_csv(path, parse_dates=["date", "available"])
    if raw[["date", "available"]].isna().any().any():
        raise ValueError(f"Не указана дата в {name}.")
    raw = raw.loc[raw.date.between("2019-01-01", AS_OF) & (raw.available <= AS_OF)]
    if name != "usd_rub" and (raw.available <= raw.date).any():
        raise ValueError(f"Проверьте лаг публикации ставки {name}.")
    data = raw.set_index("date").value.sort_index()
    if (
        data.empty
        or data.index.has_duplicates
        or not np.isfinite(data).all()
        or (data < 0).any()
        or (name == "usd_rub" and (data == 0).any())
    ):
        raise ValueError(f"Проверьте даты, пропуски и значения в {name}.")
    return data.rename(name) if name == "usd_rub" else data.rename(name) / 100


def fit_cir(series, dt):
    rate = series.to_numpy()[:-1]
    change = np.diff(series)
    # При r=0 случайная часть Эйлера исчезает. Такие точки исключаем из WLS.
    mask = rate > 0
    if mask.sum() < 4 or np.ptp(rate[mask]) == 0:
        raise ValueError("Недостаточно вариации положительных ставок для калибровки CIR.")
    scale = np.sqrt(rate[mask] * dt[mask])
    design = np.column_stack((dt[mask], -rate[mask] * dt[mask])) / scale[:, None]
    intercept, kappa = np.linalg.lstsq(design, change[mask] / scale, rcond=None)[0]
    theta = intercept / kappa if kappa > 0 else np.nan
    method = "WLS"
    # Не экстраполируем долгосрочную ставку за пределы наблюдавшегося режима.
    if not (kappa > 0 and series.min() <= theta <= series.max()):
        theta = np.average(rate, weights=dt)
        predictor = (theta - rate[mask]) * dt[mask] / scale
        kappa = np.dot(predictor, change[mask] / scale) / np.dot(predictor, predictor)
        if kappa <= 0:
            raise ValueError("Данные не поддерживают положительную скорость возврата к среднему.")
        method = "WLS с фиксированной средней"
    innovations = np.full(len(dt), np.nan)
    innovations[mask] = (change[mask] - kappa * (theta - rate[mask]) * dt[mask]) / scale
    sigma = np.sqrt(np.sum(innovations[mask] ** 2) / (mask.sum() - (2 if method == "WLS" else 1)))
    return {"kappa": kappa, "theta": theta, "sigma": sigma, "method": method}, innovations


def fx_shocks(panel, dt):
    returns = panel.log_return.to_numpy()[1:]
    drift = returns.sum() / dt.sum()
    return (returns - drift * dt) / np.sqrt(dt)


def shock_correlation(shock_ru, shock_us, shock_fx):
    shocks = np.column_stack((shock_ru, shock_us, shock_fx))
    shocks = shocks[np.isfinite(shocks).all(axis=1)]
    corr = np.corrcoef(shocks, rowvar=False)
    correlation_factor(corr)
    return corr


def historical(directory=DATA):
    """Панель общих дат и параметры. Начальные значения берем по каждому ряду отдельно."""
    ru, us, fx = [observations(name, directory) for name in ("ruonia", "sofr", "usd_rub")]
    panel = pd.concat([ru, us, fx], axis=1, join="inner").sort_index()
    if len(panel) < 5 or fx.index[-1] != pd.Timestamp(AS_OF):
        raise ValueError("Нужны совместная история и курс на дату оценки.")
    panel["dt"] = panel.index.to_series().diff().dt.days / 365
    panel["log_return"] = np.log(panel.usd_rub).diff()
    dt = panel.dt.to_numpy()[1:]
    rub, shock_ru = fit_cir(panel.ruonia, dt)
    usd, shock_us = fit_cir(panel.sofr, dt)
    shock_fx = fx_shocks(panel, dt)
    vol = np.sqrt(np.sum(shock_fx**2) / (len(dt) - 1))
    corr = shock_correlation(shock_ru, shock_us, shock_fx)
    rub["r0"], usd["r0"] = ru.iloc[-1], us.iloc[-1]
    return panel, {"rub": rub, "usd": usd, "spot": fx.iloc[-1], "fx_vol": vol, "corr": corr, "as_of": AS_OF}


if __name__ == "__main__":
    panel, params = historical()
    panel.to_csv(DATA / "prepared.csv")
    print(panel.index[[0, -1]], len(panel), params)
