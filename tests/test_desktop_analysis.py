from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd
import pytest

from desktop.analysis import (
    ROOT, Settings, comparison, experiment, experiment_cases, load_history, simulation, valuation,
)
from src.pricing import price_range_accrual


def ignore_progress(*_):
    pass


@pytest.fixture(scope="module")
def history():
    from src import alternatives

    def forbidden(*_):
        pytest.fail("Приложение должно загрузить сохранённую калибровку без оптимизации SMM.")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(alternatives, "fit_heston", forbidden)
        return load_history(ignore_progress)


def test_notebook_prices_and_paired_differences(history):
    settings = Settings()
    expected = pd.read_csv(ROOT / "results" / "historical" / "models.csv").set_index("model")
    assert history.cases["Heston"]["variance"]["v0"] == history.cases["Heston"]["fx_vol"] ** 2
    prices, differences = comparison(ignore_progress, settings, history.cases)
    assert len(differences) == 10
    for name, result in prices.items():
        assert result["price"] == pytest.approx(expected.loc[name, "price"], abs=1e-6, rel=0)
        assert 1.96 * result["se"] == pytest.approx(expected.loc[name, "half_95"], abs=1e-6, rel=0)
        if name != "CIR":
            pair = differences[name, "CIR"]
            for key in ("delta", "low", "high"):
                assert pair[key] == pytest.approx(expected.loc[name, key], abs=1e-6, rel=0)


def test_valuation_paths_use_the_priced_ensemble(history):
    settings = replace(Settings(), lower=None, weekdays=True, paths=75, steps=2)
    params = history.cases["CIR"]
    expected = price_range_accrual(
        None, settings.upper, settings.nominal, "2021-12-10", settings.end, params,
        settings.paths, settings.seed, settings.steps, weekdays_only=True,
    )
    actual, sample, (counts, _) = valuation(ignore_progress, settings, params)
    simulated, means, quantiles = simulation(ignore_progress, settings, params)
    assert actual == expected
    assert counts.sum() == settings.paths
    np.testing.assert_array_equal(sample, simulated)
    np.testing.assert_allclose(means[0], [params["rub"]["r0"], params["usd"]["r0"], params["spot"]])
    assert quantiles.shape == (settings.days + 1, 3, 3)


def test_common_experiment_grid_and_validation(history):
    settings, params = replace(Settings(), paths=75), history.cases["CIR"]
    fine, jobs = experiment_cases(settings, "CIR", params, ("steps",), [3, 1, 2])
    assert fine == 6
    rows = experiment(ignore_progress, settings, params, ("steps",), fine, jobs)
    assert [row[0] for row in rows] == [3, 1, 2]
    assert rows[0][2] == {"delta": 0, "low": 0, "high": 0}
    bad_date = replace(settings, end=date(2022, 3, 12))
    with pytest.raises(ValueError, match="91 дней"):
        bad_date.validate("Hull-White", history.cases["Hull-White"])
    with pytest.raises(ValueError, match="матрица"):
        experiment_cases(settings, "CIR", params, ("corr", 0, 1), [1])
