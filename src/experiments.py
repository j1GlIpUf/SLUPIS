"""Четыре эксперимента для одной сделки. Запуск: python -m src.experiments historical"""
import argparse
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .calibration import historical
from .pricing import estimate, path_values, price_range_accrual
from .simulation import demo_params, simulate_daily

ROOT = Path(__file__).resolve().parents[1]
START, END = "2021-12-10", "2022-03-10"
NOMINAL = 1_000_000
CONTRACT = (70., 78., NOMINAL, START, END)
SEED = 42


def experiments(params, mode):
    rows = []
    for count in [1000, 5000, 10000, 30000, 50000]:
        result = price_range_accrual(*CONTRACT, params, count, SEED)
        rows.append(dict(n=count, **result))
    counts = pd.DataFrame(rows)

    rows, values = [], {}
    for steps in [1, 2, 4]:
        before = perf_counter()
        _, values[steps] = path_values(*CONTRACT, params, 10000, SEED, steps, fine_steps=4)
        rows.append(dict(step_days=1 / steps, seconds=perf_counter() - before,
                         **estimate(values[steps])))
    for row, pv in zip(rows, values.values()):
        paired = estimate(pv - values[4])
        row.update(delta=paired["price"], delta_se=paired["se"])
    grid = pd.DataFrame(rows)

    rows = []
    for label, low, high in [("70–78", 70, 78), ("68–82", 68, 82), ("≥70", 70, None)]:
        result = price_range_accrual(low, high, NOMINAL, START, END, params, 30000, SEED)
        rows.append(dict(band=label, **result))
    bands = pd.DataFrame(rows)

    rows = []
    for label, matrix in [(mode, params["corr"]), ("independent", np.eye(3))]:
        _, pv = path_values(*CONTRACT, dict(params, corr=matrix), 30000, SEED)
        if not rows:
            base = pv
        paired = estimate(pv - base)
        rows.append(dict(matrix=label, **estimate(pv), delta=paired["price"], delta_se=paired["se"]))
    return {"counts": counts, "grid": grid, "correlations": pd.DataFrame(rows), "bands": bands}


def process_figure(axis, paths=False):
    labels = ["Ставка RUB, %", "Ставка USD, %", "USD/RUB, ₽ за $"]
    for ax, label in zip(axis, labels):
        ax.set_ylabel(label)
        ax.grid(alpha=.2)
    axis[-1].set_xlabel("Дни от заключения" if paths else "Дата наблюдения")


def figures(params, panel, tables, out, mode):
    title = "Историческая калибровка" if mode == "historical" else "Демонстрационный режим"
    if panel is not None:
        fig, axes = plt.subplots(3, 1, figsize=(9, 6), sharex=True, layout="constrained")
        for ax, name, scale in zip(axes, ["ruonia", "sofr", "usd_rub"], [100, 100, 1]):
            ax.plot(panel.index, panel[name] * scale, lw=1, color="#155e75")
        process_figure(axes)
        fig.suptitle("Данные по общим датам · 2019–2021")
        fig.savefig(out / "history.png", dpi=150)
        plt.close(fig)

    sample = np.array(list(simulate_daily(params, 12, 90, seed=SEED)))
    fig, axes = plt.subplots(3, 1, figsize=(9, 6), sharex=True, layout="constrained")
    for j, scale in enumerate([100, 100, 1]):
        axes[j].plot(sample[:, j] * scale, lw=.9)
    process_figure(axes, paths=True)
    fig.suptitle(title + " · 12 совместных траекторий")
    fig.savefig(out / "paths.png", dpi=150)
    plt.close(fig)

    counts = tables["counts"]
    fig, ax = plt.subplots(figsize=(8, 3.7), layout="constrained")
    ax.errorbar(counts.n, counts.price / 1000, yerr=1.96 * counts.se / 1000,
                fmt="o", color="#0e637b", capsize=5)
    ax.set(xlabel="Число траекторий", ylabel="Цена, тыс. ₽", title=title + " · цена и 95%-й ДИ")
    ax.grid(alpha=.2)
    fig.savefig(out / "counts.png", dpi=150)
    plt.close(fig)


def run(mode):
    if mode == "historical":
        panel, params = historical()
    elif mode == "demo":
        panel, params = None, demo_params()
    else:
        raise ValueError("Режим должен быть historical или demo.")
    out = ROOT / "results" / mode
    out.mkdir(parents=True, exist_ok=True)
    tables = experiments(params, mode)
    for name, table in tables.items():
        table.to_csv(out / (name + ".csv"), index=False)
    figures(params, panel, tables, out, mode)
    return tables


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["historical", "demo"])
    mode = parser.parse_args().mode
    print("Историческая калибровка" if mode == "historical" else "Демонстрационный расчёт")
    for name, table in run(mode).items():
        print(name, table.to_string(index=False), sep="\n")
