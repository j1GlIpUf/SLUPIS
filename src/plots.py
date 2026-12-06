"""Графики для ноутбука и отчета."""

import matplotlib.pyplot as plt
import numpy as np

from .simulation import simulate_daily


def process_figure(axis, paths=False):
    labels = ["Ставка RUB, %", "Ставка USD, %", "USD/RUB, ₽ за $"]
    for ax, label in zip(axis, labels):
        ax.set_ylabel(label)
        ax.grid(alpha=0.2)
    axis[-1].set_xlabel("Дни от заключения" if paths else "Дата наблюдения")


def history_plot(panel):
    fig, axes = plt.subplots(3, 1, figsize=(9, 6), sharex=True, layout="constrained")
    for ax, name, scale in zip(axes, ["ruonia", "sofr", "usd_rub"], [100, 100, 1]):
        ax.plot(panel.index, panel[name] * scale, lw=1, color="#155e75")
    process_figure(axes)
    fig.suptitle("Данные по общим датам · 2019-2021")
    return fig


def paths_plot(params, seed):
    sample = np.array(list(simulate_daily(params, 12, 90, seed=seed)))
    fig, axes = plt.subplots(3, 1, figsize=(9, 6), sharex=True, layout="constrained")
    for j, scale in enumerate([100, 100, 1]):
        axes[j].set_prop_cycle(color=plt.cm.tab20(np.linspace(0, 1, 12)))
        axes[j].plot(sample[:, j] * scale, lw=0.9)
    process_figure(axes, paths=True)
    fig.suptitle("12 совместных траекторий")
    return fig


def counts_plot(counts):
    fig, ax = plt.subplots(figsize=(8, 3.7), layout="constrained")
    ax.errorbar(counts.n, counts.price / 1000, yerr=1.96 * counts.se / 1000, fmt="o", color="#0e637b", capsize=5)
    ax.set(xlabel="Число траекторий", ylabel="Цена, тыс. ₽", title="Цена и 95%-й ДИ")
    ax.grid(alpha=0.2)
    return fig


def model_plot(prices):
    m = prices.iloc[1:]
    fig, ax = plt.subplots(figsize=(8, 3), layout="constrained")
    ax.axvline(0, color="gray", linestyle="--")
    ax.errorbar(m.delta, m.model, xerr=m.high - m.delta, fmt="o", capsize=5, color="#0e637b")
    ax.set(xlabel="Разница с базовой ценой, ₽", title="Парные 95%-е интервалы")
    return fig


def rolling_variance_plot(rolling, params):
    fig, ax = plt.subplots(figsize=(9, 3.5), layout="constrained")
    ax.plot(rolling.date, rolling.variance, color="#155e75", label="Скользящая оценка")
    ax.axhline(params["theta"], color="#9a3412", linestyle="--", label=r"Уровень $\theta_v$ по SMM")
    ax.scatter(rolling.date.iloc[-1], params["v0"], color="#9a3412", zorder=3, label=r"Начальное $v_0$ сделки")
    ax.set(ylabel="Годовая дисперсия", xlabel="Дата наблюдения", title="USD/RUB · окно из 30 доходностей")
    ax.grid(alpha=0.2)
    ax.legend()
    return fig
