"""Связь экранов SLUPIS с историческими данными и расчетами из src."""

from copy import deepcopy
from dataclasses import dataclass, replace
from datetime import date, timedelta
from functools import reduce
from itertools import combinations
from math import lcm
from pathlib import Path

import numpy as np
import pandas as pd

from src.alternatives import calibrated_models, paired
from src.calibration import AS_OF, DATA, historical, observations
from src.pricing import estimate, path_values, summarize
from src.simulation import correlation_factor, simulate_daily, validate_model

ROOT = Path(__file__).resolve().parents[1]
START = date.fromisoformat(AS_OF)
MODELS = {
    "CIR": "CIR",
    "Vasicek": "Васичек",
    "Hull-White": "Халл — Уайт",
    "Heston": "Хестон · сценарный",
    "Heston SMM": "Хестон · SMM",
}
FACTORS = ("RUONIA", "SOFR", "USD/RUB")
CORRELATIONS = {(0, 1): "RUONIA ↔ SOFR", (0, 2): "RUONIA ↔ USD/RUB", (1, 2): "SOFR ↔ USD/RUB"}
DIAGNOSTICS = ("heston_parameters", "heston_moments", "heston_starts", "heston_rolling")


@dataclass(frozen=True)
class Settings:
    nominal: float = 1_000_000
    lower: float | None = 70.0
    upper: float | None = 78.0
    end: date = date(2022, 3, 10)
    paths: int = 50_000
    steps: int = 1
    seed: int = 42
    weekdays: bool = False

    @property
    def days(self):
        return (self.end - START).days

    def validate(self, model, params, fine_steps=None, *, fixings=True):
        if self.days < 1:
            raise ValueError("Погашение должно быть после 10.12.2021.")
        if self.paths < 2 or self.steps < 1 or self.seed < 0:
            raise ValueError("Нужны минимум две траектории, положительное число шагов и неотрицательный seed.")
        if model == "Hull-White" and self.days / 365 > params["curve"][0]:
            horizon = int(params["curve"][0] * 365)
            latest = START + timedelta(days=horizon)
            raise ValueError(f"Халл — Уайт поддерживает до {horizon} дней ACT/365 (по {latest:%d.%m.%Y}).")
        if fixings:
            if not np.isfinite(self.nominal) or self.nominal <= 0:
                raise ValueError("Номинал должен быть положительным.")
            if any(v is not None and (not np.isfinite(v) or v <= 0) for v in (self.lower, self.upper)):
                raise ValueError("Граница курса должна быть положительной.")
            if self.lower is not None and self.upper is not None and self.lower > self.upper:
                raise ValueError("Нижняя граница выше верхней.")
            if self.weekdays and not any((START + timedelta(days=d)).weekday() < 5
                                         for d in range(1, min(self.days, 7) + 1)):
                raise ValueError("До погашения нет ни одной фиксации по будням.")
        if self.days * self.paths * (fine_steps or self.steps) > 1_000_000_000:
            raise ValueError("Слишком большой расчёт. Сократите срок, число траекторий или число подшагов.")
        if fine_steps is not None and fine_steps // self.steps * self.paths > 4_000_000:
            raise ValueError("Общая сетка требует слишком много памяти. Уменьшите число путей или выберите кратные подшаги.")
        validate_model(params)
        correlation_factor(params["corr"])

    def values(self, params, *, fine_steps=None, observe=None):
        return path_values(
            self.lower, self.upper, self.nominal, START, self.end,
            params, self.paths, self.seed, self.steps, fine_steps, self.weekdays, observe=observe,
        )


@dataclass
class History:
    series: dict
    cases: dict
    diagnostics: dict


def load_history(progress, *, recalibrate=False):
    progress(10, "Читаю исторические ряды")
    panel, base = historical()
    raw = {name: observations(name, DATA) for name in ("ruonia", "sofr", "usd_rub")}
    saved = None
    if recalibrate:
        progress(-1, "Калибровка SMM · оптимизация из четырёх начальных точек")
    else:
        saved = {name: pd.read_csv(ROOT / "results" / "historical" / f"{name}.csv") for name in DIAGNOSTICS}
        progress(70, "Загружаю сохранённую калибровку SMM")
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        cases, diagnostics = calibrated_models(panel, base, heston_diagnostics=saved)
    return History(raw, cases, diagnostics)


def checked_values(settings, params, **kwargs):
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        payoff, pv = settings.values(params, **kwargs)
        if not np.isfinite(pv).all():
            raise FloatingPointError
    return payoff, pv


def valuation(progress, settings, params):
    sample = []

    def record(day, state):
        sample.append([values[:12].copy() for values in state[:3]])
        if day % max(1, settings.days // 100) == 0:
            progress(100 * day // settings.days, "Симуляция и оценка контракта")

    payoff, pv = checked_values(settings, params, observe=record)
    return summarize(payoff, pv), np.asarray(sample), np.histogram(payoff, bins=36, range=(0, settings.nominal))


def simulation(progress, settings, params):
    sample, means, quantiles = [], [], []
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        stream = simulate_daily(
            params, settings.paths, settings.days, settings.steps, settings.seed, include_variance=True,
        )
        for day, state in enumerate(stream):
            factors = (*state[:3], *state[4:])
            sample.append([values[:12].copy() for values in factors])
            means.append([np.mean(values) for values in factors])
            quantiles.append(np.quantile(np.stack(factors), [0.05, 0.50, 0.95], axis=1))
            if day % max(1, settings.days // 100) == 0:
                progress(100 * day // settings.days, "Симуляция и расчёт квантилей")
    return np.asarray(sample), np.asarray(means), np.asarray(quantiles)


def comparison(progress, settings, cases):
    prices, pv = {}, {}
    for index, (name, params) in enumerate(cases.items()):
        progress(100 * index // len(cases), f"Оценка · {MODELS[name]}")
        payoff, pv[name] = checked_values(settings, params)
        prices[name] = summarize(payoff, pv[name])
    differences = {(other, base): paired(pv[other], pv[base]) for base, other in combinations(pv, 2)}
    return prices, differences


def model_fields(model):
    for currency in ("rub", "usd"):
        for key in ("r0", "kappa", "theta", "sigma"):
            if model == "Hull-White" and (currency, key) == ("rub", "theta"):
                continue
            yield currency, key
    yield ("spot",)
    if model.startswith("Heston"):
        for key in ("v0", "kappa", "theta", "sigma", "rho"):
            yield "variance", key
    else:
        yield ("fx_vol",)


def set_parameter(params, field, value):
    if field[0] == "corr":
        i, j = field[1:]
        params["corr"][i, j] = params["corr"][j, i] = value
    elif len(field) == 2:
        params[field[0]][field[1]] = value
    else:
        params[field[0]] = value


def experiment_cases(settings, model, params, field, values):
    jobs = []
    fine = None
    if field == ("steps",):
        fine = reduce(lcm, values)
    for value in values:
        contract, scenario = settings, deepcopy(params)
        if field in (("paths",), ("steps",), ("lower",), ("upper",)):
            contract = replace(settings, **{field[0]: value})
        else:
            set_parameter(scenario, field, value)
        try:
            contract.validate(model, scenario, fine)
        except ValueError as error:
            raise ValueError(f"Значение {value if value is not None else 'нет'} · {error}") from error
        jobs.append((value, contract, scenario))
    if field not in (("paths",), ("steps",)):
        settings.validate(model, params)
    return fine, jobs


def experiment(progress, settings, params, field, fine, jobs):
    reference = None
    results = []
    reference_index = max(range(len(jobs)), key=lambda i: jobs[i][0]) if fine is not None else None
    total = len(jobs) + (field not in (("paths",), ("steps",)))
    if reference_index is not None:
        # Сначала мелкая сетка, чтобы считать парные разности без хранения всех выборок.
        jobs = [jobs[reference_index], *jobs[:reference_index], *jobs[reference_index + 1:]]
    elif field != ("paths",):
        progress(0, "Оценка базовых параметров")
        _, reference = checked_values(settings, params)
    for index, (value, contract, scenario) in enumerate(jobs, total - len(jobs)):
        progress(100 * index // total, f"Эксперимент · значение {value if value is not None else 'нет'}")
        _, pv = checked_values(contract, scenario, fine_steps=fine)
        if fine and reference is None:
            reference = pv
        results.append((value, estimate(pv), paired(pv, reference) if reference is not None else None))
    if reference_index is not None:
        results.insert(reference_index, results.pop(0))
    return results
