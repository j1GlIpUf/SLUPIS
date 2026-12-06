"""Проверка упакованного приложения через те же экраны и потоки, что использует пользователь."""

import json
import sys
from time import monotonic
from traceback import format_exc

from PySide6.QtCore import QDate, QTimer

from .analysis import ROOT


def run(app, window, output):
    phases = iter(("history", "valuation", "simulation", "comparison", "experiments", "end"))
    phase = next(phases)
    begin = monotonic()
    result = {}

    def verify():
        nonlocal phase
        try:
            if monotonic() - begin > 95:
                raise TimeoutError("Расчёт или загрузка не завершились за 95 секунд.")
            if window.worker is not None:
                return
            if window.message.objectName() == "error":
                raise RuntimeError(window.message.text())
            if phase == "history":
                assert len(window.history.cases) == 5
                assert window.historical.tabs.count() == 5
                window.run_valuation()
            elif phase == "valuation":
                price = window.valuation.values[0].text()
                assert price == "761\u202f043,82 ₽", price
                assert window.valuation.charts.count() == 2
                result["price"] = price
                window.switch_section(1)
                window.model.setCurrentIndex(4)
                window.valuation.paths.setValue(1000)
                window.run_simulation()
            elif phase == "simulation":
                assert window.simulation.charts.count() == 1
                assert "SMM" in window.simulation.caption.text()
                window.switch_section(2)
                window.run_comparison()
            elif phase == "comparison":
                assert window.comparison.prices.rowCount() == 5
                assert window.comparison.differences.rowCount() == 10
                window.switch_section(3)
                rho = next(i for i in range(window.experiments.field.count())
                           if tuple(window.experiments.field.itemData(i)) == ("variance", "rho"))
                window.experiments.field.setCurrentIndex(rho)
                _, values, _ = window.experiments.request()
                assert len(values) == 3 and all(-1 <= value <= 1 for value in values)
                window.experiments.field.setCurrentIndex(1)
                window.experiments.values.setPlainText("1; 2; 4")
                window.run_experiment()
            elif phase == "experiments":
                assert window.experiments.results.rowCount() == 3
                window.apply_theme("light")
                window.restore_history()
                window.switch_section(4)
                window.valuation.end.setDate(QDate(2022, 3, 12))
                window.run_comparison()
                assert "Халл" in window.message.text()
                window.status_style("muted")
                result["screens"] = 5
                result["data"] = (ROOT / "data" / "usd_rub.csv").is_file()
                result["frozen"] = bool(getattr(sys, "frozen", False))
            else:
                timer.stop()
                output.write_text(json.dumps({"ok": True, **result}, ensure_ascii=False), encoding="utf-8")
                app.exit(0)
                return
            phase = next(phases)
        except Exception:
            timer.stop()
            output.write_text(json.dumps({"ok": False, "phase": phase, "error": format_exc()}), encoding="utf-8")
            app.exit(1)

    timer = QTimer(app)
    timer.timeout.connect(verify)
    timer.start(100)
