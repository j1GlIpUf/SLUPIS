"""Historical Gaussian rate fits and paired model comparisons."""

import numpy as np
import pandas as pd

from .calibration import DATA, fit_cir, fx_shocks, shock_correlation
from .pricing import estimate, path_values
from .simulation import simulate_daily


def fit_ou(series, dt):
    x = series.to_numpy()[:-1]
    scale = np.sqrt(dt)
    design = np.column_stack((scale, -x * scale))
    y = np.diff(series) / scale
    a, k = np.linalg.lstsq(design, y, rcond=None)[0]
    if k <= 0:
        raise ValueError("Нет возврата к среднему в оценке OU")
    residual = y - design @ [a, k]
    return {"kappa": k, "theta": a / k, "sigma": np.linalg.norm(residual) / np.sqrt(len(y) - 2)}, residual


def models(panel, base):
    dt = panel.dt.to_numpy()[1:]
    fx = fx_shocks(panel, dt)
    result = {"CIR": base}
    for name, currency in [("Vasicek", "usd"), ("Hull-White", "rub")]:
        case = dict(base, model=name)
        shocks = []
        for c, series in [("rub", panel.ruonia), ("usd", panel.sofr)]:
            if c == currency:
                params, noise = fit_ou(series, dt)
                case[c] = dict(params, r0=base[c]["r0"])
            else:
                _, noise = fit_cir(series, dt)
            shocks.append(noise)
        case["corr"] = shock_correlation(*shocks, fx)
        result[name] = case
    (row,) = pd.read_csv(DATA / "ofz.csv").itertuples()
    if row.date != base["as_of"]:
        raise ValueError("Дата кривой не совпадает с датой оценки")
    result["Hull-White"]["curve"] = (row.years, np.log1p(row.yield_pct / 100), 1)
    result["Heston"] = dict(
        base, model="Heston", variance={"theta": base["fx_vol"] ** 2, "kappa": 4.0, "sigma": 0.20, "rho": 0.35}
    )
    return result


def paired(values, reference):
    diff = estimate(values - reference)
    return {"delta": diff["price"], "low": diff["ci_low"], "high": diff["ci_high"]}


def comparison(panel, base, contract, seed, n=50000, grid_n=10000):
    return compare_models(models(panel, base), contract, seed, n, grid_n)


def compare_models(cases, contract, seed, n=50000, grid_n=10000, baseline=None):
    """Reuse baseline paths when the same contract and grids were already priced."""

    def pv(p, size=n, step=1, fine=None):
        if p is cases["CIR"] and baseline is not None:
            return baseline(size, step, fine)[1]
        return path_values(*contract, p, size, seed, step, fine)[1]

    prices, grid, scenarios = [], [], []
    values = {}
    for name, p in cases.items():
        v = values[name] = pv(p)
        prices.append(
            dict(
                model=name,
                price=v.mean(),
                half_95=1.96 * estimate(v)["se"],
                half_prefix=1.96 * estimate(v[:grid_n])["se"],
                **paired(v, values["CIR"]),
            )
        )
        fine = pv(p, grid_n, 4, 4)
        for step in (1, 2):
            grid.append(dict(model=name, days=1 / step, reference=0.25, **paired(pv(p, grid_n, step, 4), fine)))

    hw, h = cases["Hull-White"], cases["Heston"]
    grid.append(
        dict(model="Heston", days=0.25, reference=0.125, **paired(pv(h, grid_n, 4, 8), pv(h, grid_n, 8, 8)))
    )
    variants = {"Квадратичная кривая": dict(hw, curve=(*hw["curve"][:2], 2))}
    for key, val in [("sigma", 0.10), ("sigma", 0.30), ("rho", 0.0), ("rho", -0.35)]:
        variants[f"{key} = {val}"] = dict(h, variance={**h["variance"], key: val})
    for label, p in variants.items():
        v = pv(p)
        scenarios.append(dict(model=p["model"], scenario=label, price=v.mean(), **paired(v, values[p["model"]])))

    days = (pd.Timestamp(contract[4]) - pd.Timestamp(contract[3])).days
    negative = np.zeros(n, dtype=bool)
    for _, usd, _, _ in simulate_daily(cases["Vasicek"], n, days, seed=seed):
        negative |= usd < 0
    return {
        "models": pd.DataFrame(prices),
        "model_grid": pd.DataFrame(grid),
        "scenarios": pd.DataFrame(scenarios),
        "negative_usd": pd.DataFrame([{"paths": n, "negative": int(negative.sum())}]),
    }
