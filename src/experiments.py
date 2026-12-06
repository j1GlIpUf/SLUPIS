"""Численные эксперименты для одной сделки. Запуск: python -m src.experiments historical"""

import argparse
from functools import cache
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .alternatives import calibrated_models, compare_models
from .calibration import AS_OF, historical
from .plots import counts_plot, history_plot, paths_plot, rolling_variance_plot
from .pricing import estimate, path_values, price_range_accrual, summarize
from .simulation import demo_params

ROOT = Path(__file__).resolve().parents[1]
START, END = AS_OF, "2022-03-10"
NOMINAL = 1_000_000
CONTRACT = (70.0, 78.0, NOMINAL, START, END)
SEED = 42


def load_inputs(mode):
    if mode == "historical":
        return historical()
    if mode == "demo":
        return None, demo_params()
    raise ValueError("Режим должен быть historical или demo.")


def grid_study(baseline):
    rows, values = [], {}
    for steps in [1, 2, 4]:
        before = perf_counter()
        _, values[steps] = baseline(10000, steps, 4)
        rows.append(dict(step_days=1 / steps, seconds=perf_counter() - before, **estimate(values[steps])))
    for row, pv in zip(rows, values.values()):
        paired = estimate(pv - values[4])
        row.update(delta=paired["price"], delta_se=paired["se"])
    return pd.DataFrame(rows)


def parameter_study(params, base, mode):
    def compare(label, scenarios):
        rows = []
        for name, case in scenarios:
            pv = base if case is params else path_values(*CONTRACT, case, len(base), SEED)[1]
            diff = estimate(pv - base)
            rows.append({label: name, **estimate(pv), "delta": diff["price"], "delta_se": diff["se"]})
        return pd.DataFrame(rows)

    matrices = [(mode, params), ("independent", dict(params, corr=np.eye(3)))]
    cases = [
        ("база", params),
        ("fx_vol ×0,7", dict(params, fx_vol=params["fx_vol"] * 0.7)),
        ("fx_vol ×1,3", dict(params, fx_vol=params["fx_vol"] * 1.3)),
        ("θ_RUB = r0_RUB", dict(params, rub=dict(params["rub"], theta=params["rub"]["r0"]))),
        ("θ_USD ×3", dict(params, usd=dict(params["usd"], theta=params["usd"]["theta"] * 3))),
        ("κ_RUB ×2", dict(params, rub=dict(params["rub"], kappa=params["rub"]["kappa"] * 2))),
    ]
    return compare("matrix", matrices), compare("case", cases)


def experiments(params, mode, cases=None):
    """Одна сделка и один seed. Базовые пути храним только на время расчета."""

    @cache
    def baseline(n, step, fine):
        return path_values(*CONTRACT, params, n, SEED, step, fine)

    counts = {n: summarize(*baseline(n, 1, None)) for n in (1000, 5000, 10000, 30000, 50000)}
    grid = grid_study(baseline)
    reference = counts[30000]
    correlations, sensitivity = parameter_study(params, baseline(30000, 1, None)[1], mode)
    bands = [dict(band="70-78", **reference)]
    for label, low, high in [("68-82", 68, 82), ("≥70", 70, None)]:
        price = price_range_accrual(low, high, NOMINAL, START, END, params, 30000, SEED)
        bands.append(dict(band=label, **price))
    weekdays = price_range_accrual(*CONTRACT, params, 30000, SEED, weekdays_only=True)
    tables = {
        "counts": pd.DataFrame([dict(n=n, **price) for n, price in counts.items()]),
        "grid": grid,
        "correlations": correlations,
        "bands": pd.DataFrame(bands),
        "sensitivity": sensitivity,
        "calendar": pd.DataFrame(
            [dict(fixings="все календарные дни", **reference), dict(fixings="только будни", **weekdays)]
        ),
    }
    if cases is not None:
        if cases["CIR"] is not params:
            raise ValueError("Для сравнения нужна та же базовая модель")
        tables.update(compare_models(cases, CONTRACT, SEED, baseline=baseline))
    return tables


def run(mode):
    panel, params = load_inputs(mode)
    out = ROOT / "results" / mode
    out.mkdir(parents=True, exist_ok=True)
    cases, diagnostics = calibrated_models(panel, params) if panel is not None else (None, {})
    tables = {**experiments(params, mode, cases), **diagnostics}
    for name, table in tables.items():
        table.to_csv(out / (name + ".csv"), index=False)
    charts = {"paths": paths_plot(params, SEED), "counts": counts_plot(tables["counts"])}
    if panel is not None:
        charts["history"] = history_plot(panel)
        charts["heston_rolling"] = rolling_variance_plot(tables["heston_rolling"], cases["Heston SMM"]["variance"])
    for name, fig in charts.items():
        fig.savefig(out / f"{name}.png", dpi=150)
        plt.close(fig)
    return tables


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["historical", "demo"])
    mode = parser.parse_args().mode
    print("Историческая калибровка" if mode == "historical" else "Демонстрационный расчет")
    for name, table in run(mode).items():
        if name == "heston_rolling":
            table = table.iloc[[0, -1]]
        print(name, table.to_string(index=False), sep="\n")
