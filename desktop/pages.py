"""Пять рабочих экранов терминала SLUPIS."""

from datetime import date, datetime, timezone
from functools import partial

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QDate, Qt
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDateEdit, QFormLayout, QGridLayout, QHBoxLayout,
    QPlainTextEdit, QPushButton, QSpinBox, QTabWidget, QVBoxLayout, QWidget,
)

from .analysis import CORRELATIONS, FACTORS, MODELS, START, Settings, model_fields, set_parameter
from .widgets import COLORS, Chart, card, decimal, fill_table, money, number, scroll, table, text_label

PARAMETERS = {
    "r0": ("r₀", "Начальная мгновенная ставка. Определяет стартовый дрейф курса; RUONIA также влияет на дисконт."),
    "kappa": ("κ", "Скорость возврата к среднему, 1/год. Чем выше κ, тем быстрее затухает отклонение."),
    "theta": ("θ", "Долгосрочный уровень ставки. К нему тяготеет средняя траектория."),
    "sigma": ("σ", "Амплитуда случайных колебаний ставки. В CIR умножается на √r, в гауссовских моделях постоянна."),
    "spot": ("Курс S₀, ₽/$", "Начальный курс USD/RUB. Влияет на попадание курса в коридор."),
    "fx_vol": ("σFX · курс", "Постоянная годовая волатильность курса, в долях (0,13 = 13%)."),
}
VARIANCE = {
    "v0": ("v₀", "Начальная годовая дисперсия курса. √v₀ задаёт начальную волатильность."),
    "kappa": ("κᵥ", "Скорость возврата дисперсии к долгосрочному уровню, 1/год."),
    "theta": ("θᵥ", "Долгосрочная годовая дисперсия; √θᵥ — соответствующая волатильность."),
    "sigma": ("ξ", "Волатильность дисперсии. Управляет силой её случайных движений."),
    "rho": ("ρₛᵥ", "Корреляция шоков курса и дисперсии. Влияет на асимметрию доходностей."),
}
MOMENTS = ("Дисперсия", "Асимметрия", "Эксцесс", "АКФ квадратов · лаг 1")
FACTOR_UNITS = ("Годовая ставка, %", "Годовая ставка, %", "Курс, ₽/$", "Годовая дисперсия")
FACTOR_NAMES = (*FACTORS, "Дисперсия Хестона")
PRICE_HEADERS = ["Цена, ₽", "Ст. ошибка, ₽", "Низ 95% ДИ, ₽", "Верх 95% ДИ, ₽"]


def field_info(field):
    if field[0] == "variance":
        return VARIANCE[field[1]]
    if len(field) == 2:
        symbol, description = PARAMETERS[field[1]]
        return f"{symbol} · {field[0].upper()}", description
    return PARAMETERS[field[0]]


def price_cells(result):
    return [number(result[key]) for key in ("price", "se", "ci_low", "ci_high")]


def difference_cells(result):
    return [number(result[key]) for key in ("delta", "low", "high")] if result else ["—"] * 3


def to_qdate(value):
    return QDate(value.year, value.month, value.day)


def action(title, handler):
    button = QPushButton(title)
    button.setObjectName("primary")
    button.clicked.connect(handler)
    return button


def clear(layout):
    while layout.count():
        item = layout.takeAt(0)
        if item.widget() is not None:
            item.widget().hide()
            item.widget().deleteLater()


def add_paths(chart, x, paths, color):
    for values in paths.T:
        pen = pg.mkColor(color)
        pen.setAlpha(100)
        chart.curve(x, values, pen, width=1)


def timestamp(dt):
    return datetime(dt.year, dt.month, dt.day, tzinfo=timezone.utc).timestamp()


def path_charts(samples, theme, settings, *, means=None, quantiles=None):
    content = QWidget()
    grid = QGridLayout(content)
    grid.setContentsMargins(8, 8, 8, 8)
    x = timestamp(START) + np.arange(len(samples)) * 86_400
    for factor in range(samples.shape[1]):
        color = COLORS[factor]
        chart = Chart(theme, FACTOR_NAMES[factor], FACTOR_UNITS[factor], dates=True)
        scale = 100 if factor < 2 else 1
        add_paths(chart, x, samples[:, factor, :] * scale, color)
        if quantiles is not None:
            chart.legend(theme)
            lower, median, upper = (quantiles[:, q, factor] * scale for q in range(3))
            lower_curve = chart.curve(x, lower, color, width=1, dashed=True)
            upper_curve = chart.curve(x, upper, color, "5–95%", width=1, dashed=True)
            brush = pg.mkColor(color)
            brush.setAlpha(40)
            chart.addItem(pg.FillBetweenItem(lower_curve, upper_curve, brush=brush))
            chart.curve(x, median, color, "Медиана", width=1.6, dashed=True)
            chart.curve(x, means[:, factor] * scale, color, "Среднее", width=2.6)
        elif factor == 2:
            for limit in (settings.lower, settings.upper):
                if limit is not None:
                    chart.addLine(y=limit, pen=pg.mkPen(COLORS[2], style=Qt.PenStyle.DashLine))
        grid.addWidget(chart, factor // 2, factor % 2, 1, 2 if factor == 2 and samples.shape[1] == 3 else 1)
    return content


class Valuation(QWidget):
    def __init__(self, window):
        super().__init__()
        self.window = window
        layout = QHBoxLayout(self)
        panel, form_layout = card()
        panel.setFixedWidth(297)
        form_layout.addWidget(text_label("Условия контракта", "section"))
        form = QFormLayout()
        form.setVerticalSpacing(11)
        form_layout.addLayout(form)
        self.nominal = decimal(0, 0, 1e12, 2, 10_000)
        form.addRow("Номинал, ₽", self.nominal)
        self.bounds = []
        for name in ("Нижняя, ₽/$", "Верхняя, ₽/$"):
            line = QHBoxLayout()
            bound = decimal(0, 0, 1e9, 6, 1)
            absent = QCheckBox("Нет")
            absent.toggled.connect(bound.setDisabled)
            line.addWidget(bound, 1)
            line.addWidget(absent)
            form.addRow(name, line)
            self.bounds.append((bound, absent))
        self.end = QDateEdit()
        self.end.setCalendarPopup(True)
        self.end.setDisplayFormat("dd.MM.yyyy")
        self.end.setMinimumDate(to_qdate(START))
        self.end.setMaximumDate(QDate(2100, 12, 31))
        form.addRow("Погашение", self.end)
        self.paths = QSpinBox()
        self.paths.setRange(2, 2_000_000)
        self.paths.setGroupSeparatorShown(True)
        self.paths.setSingleStep(1000)
        self.steps = QSpinBox()
        self.steps.setRange(1, 365)
        self.steps.setToolTip("Число подшагов между календарными днями. Шаг равен 1/n суток.")
        self.seed = QSpinBox()
        self.seed.setRange(0, 2_147_483_647)
        form.addRow("Траектории", self.paths)
        form.addRow("Подшагов в день", self.steps)
        form.addRow("Seed", self.seed)
        self.calendar = QComboBox()
        self.calendar.addItems(["Все дни", "Только будни"])
        form.addRow("Фиксации", self.calendar)
        form_layout.addWidget(text_label("День оценки исключён. Режим «Только будни» исключает субботы и воскресенья."))
        form_layout.addWidget(action("Рассчитать стоимость", window.run_valuation))
        reset = QPushButton("Условия из ноутбука")
        reset.clicked.connect(self.reset)
        form_layout.addWidget(reset)
        form_layout.addStretch()
        settings_area = scroll(panel)
        settings_area.setFixedWidth(313)
        layout.addWidget(settings_area)
        result = QVBoxLayout()
        metric_grid = QGridLayout()
        self.values = []
        for i, name in enumerate(("Стоимость контракта", "Средняя выплата", "Стандартная ошибка", "95% доверительный интервал")):
            metric, contents = card()
            contents.addWidget(text_label(name))
            value = text_label("—", "metric")
            contents.addWidget(value)
            metric_grid.addWidget(metric, i // 2, i % 2)
            self.values.append(value)
        result.addLayout(metric_grid)
        self.caption = text_label("Доверительный интервал измеряет ошибку Монте-Карло.")
        result.addWidget(self.caption)
        self.charts = QTabWidget()
        self.charts.addTab(text_label("Выполните расчёт, чтобы увидеть траектории и распределение выплат."), "Траектории")
        result.addWidget(self.charts, 1)
        layout.addLayout(result, 1)
        self.reset()

    def reset(self):
        settings = Settings()
        self.nominal.setValue(settings.nominal)
        for (bound, absent), value in zip(self.bounds, (settings.lower, settings.upper)):
            bound.setValue(value)
            absent.setChecked(False)
        self.end.setDate(to_qdate(settings.end))
        self.paths.setValue(settings.paths)
        self.steps.setValue(settings.steps)
        self.seed.setValue(settings.seed)
        self.calendar.setCurrentIndex(0)

    def settings(self):
        day = self.end.date()
        lower, upper = (None if absent.isChecked() else widget.value() for widget, absent in self.bounds)
        return Settings(self.nominal.value(), lower, upper, date(day.year(), day.month(), day.day()),
                        self.paths.value(), self.steps.value(), self.seed.value(), bool(self.calendar.currentIndex()))

    def display(self, name, settings, data):
        result, samples, (heights, edges) = data
        for widget, key in zip(self.values, ("price", "mean_payoff", "se")):
            widget.setText(money(result[key]))
        self.values[-1].setText(f"{number(result['ci_low'])} – {money(result['ci_high'])}")
        self.caption.setText(f"{MODELS[name]}  ·  {settings.end:%d.%m.%Y}  ·  {number(settings.paths, 0)} траекторий  ·  "
                             f"Seed {settings.seed}  ·  {'будни' if settings.weekdays else 'все дни'}")
        while self.charts.count():
            widget = self.charts.widget(0)
            self.charts.removeTab(0)
            widget.deleteLater()
        self.charts.addTab(path_charts(samples, self.window.theme, settings), "Совместные траектории")
        chart = Chart(self.window.theme, "Выплата в дату погашения", "Траектории", x_label="Выплата, ₽")
        chart.addItem(pg.BarGraphItem(x0=edges[:-1], x1=edges[1:], height=heights, brush=COLORS[0], pen=None))
        self.charts.addTab(chart, "Распределение выплат")


class Simulation(QWidget):
    def __init__(self, window):
        super().__init__()
        self.window = window
        layout = QHBoxLayout(self)
        self.editor_panel = QVBoxLayout()
        layout.addLayout(self.editor_panel)
        result = QVBoxLayout()
        self.caption = text_label("Симуляция использует срок, шаг, seed и число путей из условий контракта.")
        result.addWidget(self.caption)
        self.charts = QVBoxLayout()
        result.addLayout(self.charts, 1)
        self.charts.addWidget(text_label("Графики показывают выборку путей, среднее, медиану и квантили 5% и 95%."))
        layout.addLayout(result, 1)

    def edit(self, model, params):
        clear(self.editor_panel)
        panel, contents = card()
        panel.setFixedWidth(315)
        contents.addWidget(text_label("Параметры СДУ", "section"))
        contents.addWidget(text_label("Нажмите «?» рядом с параметром. Ставки и волатильности заданы в долях."))
        contents.addWidget(action("Симулировать траектории", self.window.run_simulation))
        feller = text_label("", "warning")
        contents.addWidget(feller)
        form = QFormLayout()
        form.setVerticalSpacing(6)
        contents.addLayout(form)
        correlation_status = text_label("", "warning")
        for field in model_fields(model):
            title, description = field_info(field)
            initial = params[field[0]][field[1]] if len(field) == 2 else params[field[0]]
            low, high = (-1, 1) if field == ("variance", "rho") else (-1e6, 1e9)
            entry = decimal(initial, low, high)
            entry.setToolTip(description)
            entry.setAccessibleDescription(description)
            help_button = QPushButton("?")
            help_button.setFixedWidth(28)
            help_button.setToolTip(description)
            help_button.setAccessibleName(f"Пояснение · {title}")
            help_button.clicked.connect(partial(self.show_help, description))
            row = QHBoxLayout()
            row.addWidget(entry, 1)
            row.addWidget(help_button)
            form.addRow(title, row)
            entry.valueChanged.connect(partial(self.change, params, field, model, feller, correlation_status))
        if model == "Hull-White":
            tenor, zero, power = params["curve"]
            contents.addWidget(text_label(f"RUB привязана к кривой ОФЗ. Узел {number(tenor, 2)} года · "
                                         f"непрерывная ставка {number(zero * 100, 3)}%."))
            curve = QComboBox()
            curve.addItems(["Линейная", "Квадратичная"])
            curve.setCurrentIndex(power - 1)
            curve.setToolTip("Форма интерполяции между RUONIA и трёхмесячным узлом ОФЗ.")
            curve.currentIndexChanged.connect(lambda index: params.update(curve=(tenor, zero, index + 1)))
            form.addRow("Интерполяция", curve)
        contents.addWidget(text_label("Корреляционная матрица", "section"))
        contents.addWidget(text_label("Корреляции мгновенных шоков. Диагональ равна 1, парные элементы симметричны."))
        corr_form = QFormLayout()
        for (i, j), pair in CORRELATIONS.items():
            entry = decimal(params["corr"][i, j], -1, 1, step=0.05)
            corr_form.addRow(pair, entry)
            entry.valueChanged.connect(partial(self.change, params, ("corr", i, j), model, feller, correlation_status))
        contents.addLayout(corr_form)
        contents.addWidget(correlation_status)
        self.update_checks(params, model, feller, correlation_status)
        contents.addStretch(1)
        area = scroll(panel)
        area.setFixedWidth(335)
        self.editor_panel.addWidget(area)

    def show_help(self, description):
        from PySide6.QtWidgets import QToolTip
        sender = self.sender()
        QToolTip.showText(sender.mapToGlobal(sender.rect().bottomLeft()), description, sender)

    @staticmethod
    def change(params, field, model, feller, corr, value):
        set_parameter(params, field, value)
        Simulation.update_checks(params, model, feller, corr)

    @staticmethod
    def update_checks(params, model, feller, corr):
        from src.simulation import correlation_factor
        try:
            correlation_factor(params["corr"])
        except ValueError as error:
            corr.setText(str(error))
        else:
            corr.setText("")
        cir = {"rub": "RUB", "usd": "USD"}
        if model.startswith("Heston"):
            cir["variance"] = "Дисперсия"
        if model == "Hull-White":
            del cir["rub"]
        if model == "Vasicek":
            del cir["usd"]
        lines = []
        for field, label in cir.items():
            p = params[field]
            left, right = 2 * p["kappa"] * p["theta"], p["sigma"] ** 2
            lines.append(f"{label} · {number(left, 5)} {'≥' if left >= right else '<'} {number(right, 5)}"
                         f" · {'выполнено' if left >= right else 'нарушено'}")
        feller.setText("Условие Феллера 2κθ ≥ σ²\n" + "\n".join(lines))
        feller.setToolTip("При положительном начальном состоянии выполнение условия означает, что непрерывный CIR не достигает нуля.")

    def display(self, name, settings, data):
        sample, means, quantiles = data
        self.caption.setText(f"{MODELS[name]}  ·  {settings.end:%d.%m.%Y}  ·  {number(settings.paths, 0)} траекторий  ·  "
                             f"На графике показано до 12 путей")
        clear(self.charts)
        self.charts.addWidget(path_charts(sample, self.window.theme, settings, means=means, quantiles=quantiles))


class Comparison(QWidget):
    def __init__(self, window):
        super().__init__()
        self.window = window
        layout = QVBoxLayout(self)
        controls = QHBoxLayout()
        controls.addWidget(text_label("Все пять моделей используют общие условия сделки и согласованные случайные шоки."))
        controls.addWidget(action("Сравнить модели", window.run_comparison))
        layout.addLayout(controls)
        self.caption = text_label("Парные разности считаются по приведённым выплатам на одинаковых реализациях шума.")
        layout.addWidget(self.caption)
        self.tabs = QTabWidget()
        self.price_tab, self.prices, self.price_chart = self._tab("Цены и интервалы")
        self.delta_tab, self.differences, self.delta_chart = self._tab("Парные разности")
        layout.addWidget(self.tabs, 1)

    def _tab(self, title):
        page = QWidget()
        panel = QVBoxLayout(page)
        charts = QVBoxLayout()
        panel.addLayout(charts, 3)
        view = table()
        panel.addWidget(view, 2)
        self.tabs.addTab(page, title)
        return page, view, charts

    def display(self, settings, data):
        prices, diffs = data
        self.caption.setText(f"Погашение {settings.end:%d.%m.%Y}  ·  {number(settings.paths, 0)} путей  ·  "
                             f"{settings.steps} подшагов в сутки  ·  seed {settings.seed}")
        fill_table(self.prices, ["Модель", *PRICE_HEADERS, "Выплата, ₽"],
                   [[MODELS[name], *price_cells(p), number(p["mean_payoff"])] for name, p in prices.items()])
        fill_table(self.differences, ["Модель", "База", "Разность, ₽", *PRICE_HEADERS[2:]],
                   [[MODELS[a], MODELS[b], *difference_cells(result)] for (a, b), result in diffs.items()])
        for layout in (self.price_chart, self.delta_chart):
            clear(layout)
        ticks = list(enumerate(MODELS[name] for name in prices))
        chart = Chart(self.window.theme, "Оценки и 95% доверительные интервалы", "Стоимость, ₽", ticks=ticks)
        chart.intervals(range(len(prices)), *[[r[k] for r in prices.values()] for k in ("price", "ci_low", "ci_high")], COLORS[0])
        self.price_chart.addWidget(chart)
        vs_cir = {a: r for (a, b), r in diffs.items() if b == "CIR"}
        ticks = list(enumerate(MODELS[name] for name in vs_cir))
        chart = Chart(self.window.theme, "Парные разности относительно CIR", "Разность, ₽", ticks=ticks)
        chart.intervals(range(len(vs_cir)), *[[r[k] for r in vs_cir.values()] for k in ("delta", "low", "high")], COLORS[1])
        chart.addLine(y=0, pen=pg.mkPen(COLORS[2], style=Qt.PenStyle.DashLine))
        self.delta_chart.addWidget(chart)


class Experiments(QWidget):
    def __init__(self, window):
        super().__init__()
        self.window = window
        layout = QHBoxLayout(self)
        panel, contents = card()
        panel.setFixedWidth(294)
        contents.addWidget(text_label("Исследуемый параметр", "section"))
        self.field = QComboBox()
        self.field.currentIndexChanged.connect(self.field_changed)
        contents.addWidget(self.field)
        self.description = text_label()
        contents.addWidget(self.description)
        self.values = QPlainTextEdit()
        self.values.setMaximumHeight(118)
        contents.addWidget(self.values)
        contents.addWidget(text_label("Разделяйте значения точкой с запятой или новой строкой. Десятичный знак — запятая или точка."))
        contents.addWidget(action("Запустить эксперимент", window.run_experiment))
        contents.addStretch()
        layout.addWidget(panel)
        result = QVBoxLayout()
        self.caption = text_label("Остальные параметры берутся из текущего контракта и модели.")
        result.addWidget(self.caption)
        self.charts = QVBoxLayout()
        result.addLayout(self.charts, 3)
        self.results = table()
        result.addWidget(self.results, 2)
        layout.addLayout(result, 1)

    def fields(self, model):
        previous = self.field.currentData()
        self.field.blockSignals(True)
        self.field.clear()
        for label, field in (("Число траекторий", ("paths",)), ("Подшагов в день", ("steps",)),
                             ("Нижняя граница", ("lower",)), ("Верхняя граница", ("upper",))):
            self.field.addItem(label, field)
        for (i, j), pair in CORRELATIONS.items():
            self.field.addItem(pair, ("corr", i, j))
        for field in model_fields(model):
            self.field.addItem(field_info(field)[0], field)
        index = self.field.findData(previous)
        self.field.setCurrentIndex(max(0, index))
        self.field.blockSignals(False)
        self.field_changed()

    def field_changed(self):
        field = self.field.currentData()
        if not field:
            return
        defaults = {
            ("paths",): ("1 000; 5 000; 10 000; 30 000; 50 000", "Сходимость цены и стандартной ошибки при изменении числа путей."),
            ("steps",): ("1; 2; 4; 8", "Число подшагов в сутки. Сравнение использует общую сетку шума и самый мелкий шаг как базу."),
            ("lower",): ("нет; 65; 68; 70", "Задайте нижние границы курса. «Нет» отключает нижнюю границу."),
            ("upper",): ("76; 78; 82; нет", "Задайте верхние границы курса. «Нет» отключает верхнюю границу."),
        }
        if tuple(field) in defaults:
            example, description = defaults[tuple(field)]
        else:
            params = self.window.current_parameters()
            if field[0] == "corr":
                value = params["corr"][field[1], field[2]]
                example = "; ".join(number(v, 5) for v in (max(-0.99, value - 0.15), value, min(0.99, value + 0.15)))
                description = "Зависимость цены от выбранной корреляции. Остальные элементы матрицы фиксированы."
            else:
                value = params[field[0]][field[1]] if len(field) == 2 else params[field[0]]
                candidates = (0.7 * value, value, 1.3 * value)
                if tuple(field) == ("variance", "rho"):
                    candidates = (max(-1, value - 0.15), value, min(1, value + 0.15))
                example = "; ".join(number(v, 7) for v in sorted(set(candidates)))
                description = field_info(field)[1]
        self.description.setText(description)
        self.values.setPlainText(example)

    def request(self):
        field = tuple(self.field.currentData())
        pieces = self.values.toPlainText().replace("\n", ";").split(";")
        values = []
        for piece in pieces:
            token = "".join(piece.split()).lower()
            if not token:
                continue
            try:
                if field in (("paths",), ("steps",)):
                    value = int(token)
                    if value < (2 if field == ("paths",) else 1):
                        raise ValueError
                elif token == "нет" and field in (("lower",), ("upper",)):
                    value = None
                else:
                    value = float(token.replace(",", "."))
                    if not np.isfinite(value):
                        raise ValueError
            except ValueError as error:
                raise ValueError(f"Проверьте значение «{piece.strip()}».") from error
            if value not in values:
                values.append(value)
        if not values or len(values) > 30:
            raise ValueError("Укажите от 1 до 30 различных значений параметра.")
        return field, values, self.field.currentText()

    def display(self, name, field, label, results):
        base = "самый мелкий шаг" if field == ("steps",) else "исходные параметры"
        summary = "Цена и стандартная ошибка" if field == ("paths",) else f"База для парной разности · {base}"
        self.caption.setText(f"{MODELS[name]}  ·  {label}  ·  {summary}")
        tags = [f"{1 / value:.6g}".replace(".", ",") if field == ("steps",) else
                "нет" if value is None else f"{value:.8g}".replace(".", ",") for value, _, _ in results]
        axis_label = "Шаг, суток" if field == ("steps",) else label
        fill_table(self.results, [axis_label, *PRICE_HEADERS, "Разность, ₽", "Низ ДИ разности, ₽", "Верх ДИ разности, ₽"],
                   [[tag, *price_cells(p), *difference_cells(delta)] for tag, (_, p, delta) in zip(tags, results)])
        clear(self.charts)
        chart = Chart(self.window.theme, "Цена и 95% доверительный интервал", "Стоимость, ₽",
                      ticks=list(enumerate(tags)), x_label=axis_label)
        x = range(len(results))
        chart.intervals(x, *[[p[key] for _, p, _ in results] for key in ("price", "ci_low", "ci_high")], COLORS[0], line=True)
        self.charts.addWidget(chart)


class Historical(QWidget):
    def __init__(self, window):
        super().__init__()
        self.window = window
        layout = QVBoxLayout(self)
        control = QHBoxLayout()
        self.source = text_label("Оценка на 10.12.2021")
        control.addWidget(self.source, 1)
        control.addWidget(action("Перекалибровать Хестон SMM", window.run_calibration))
        layout.addLayout(control)
        layout.addWidget(text_label("Калибровка Хестона SMM чувствительна к начальной точке: оценки ρ могут "
                                    "менять знак. Это историческая учебная калибровка.", "warning"))
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs, 1)

    def display(self, history, name, recalibrated=False):
        selected = max(0, self.tabs.currentIndex())
        while self.tabs.count():
            widget = self.tabs.widget(0)
            self.tabs.removeTab(0)
            widget.deleteLater()
        self.source.setText("Источник SMM · " + ("пересчитано в текущем сеансе" if recalibrated else "сохранённые результаты ноутбука"))
        theme = self.window.theme
        series = QWidget()
        series_panel = QVBoxLayout(series)
        for i, data in enumerate(history.series.values()):
            chart = Chart(theme, FACTORS[i], FACTOR_UNITS[i], dates=True)
            chart.curve([timestamp(t) for t in data.index], data.to_numpy() * (100 if i < 2 else 1), COLORS[i])
            series_panel.addWidget(chart)
        self.tabs.addTab(scroll(series), "Временные ряды")
        self.matrix = table()
        self.parameter_table = table()
        parameters = QWidget()
        panel = QVBoxLayout(parameters)
        panel.addWidget(self.parameter_table, 3)
        self.matrix_title = text_label("", "section")
        panel.addWidget(self.matrix_title)
        self.matrix.setMinimumHeight(148)
        panel.addWidget(self.matrix, 2)
        self.tabs.addTab(parameters, "Параметры и корреляции")
        self.show_parameters(history, name)

        diagnostics = history.diagnostics
        rolling = diagnostics["heston_rolling"]
        chart = Chart(theme, "Годовая дисперсия · скользящее окно из 30 доходностей", "Дисперсия", dates=True)
        chart.legend(theme)
        times = [timestamp(date.fromisoformat(str(d)[:10])) for d in rolling["date"]]
        chart.curve(times, rolling["variance"].to_numpy(), COLORS[0], "История")
        for model, color in (("Heston", COLORS[2]), ("Heston SMM", COLORS[1])):
            level = history.cases[model]["variance"]["theta"]
            chart.curve([times[0], times[-1]], [level] * 2, color, f"θᵥ · {MODELS[model]}", dashed=True)
        self.tabs.addTab(chart, "Скользящая дисперсия")

        moments = diagnostics["heston_moments"]
        view = table()
        fill_table(view, ["Момент", "История", "Сценарный", "Ст. ошибка", "SMM · подгонка", "SMM · проверка", "Ст. ошибка"],
                   [[label, *[number(v, 6) for v in row]] for label, row in zip(MOMENTS,
                    moments[["historical", "scenario_check", "scenario_mc_se", "smm_fit",
                             "smm_check", "smm_mc_se"]].to_numpy())])
        self.tabs.addTab(view, "Сравнение моментов")
        smm = QWidget()
        smm_layout = QVBoxLayout(smm)
        params = table()
        fill_table(params, ["Модель", "κᵥ", "θᵥ", "ξ", "ρₛᵥ", "v₀"],
                   [[MODELS[model], *[number(history.cases[model]["variance"][p], 7)
                                     for p in ("kappa", "theta", "sigma", "rho", "v0")]]
                    for model in ("Heston", "Heston SMM")])
        smm_layout.addWidget(params, 2)
        starts = table()
        rows = diagnostics["heston_starts"]
        fill_table(starts, ["Старт", "Нач. κᵥ", "Нач. θᵥ", "Нач. ξ", "Нач. ρ", "Итог κᵥ", "Итог θᵥ",
                            "Итог ξ", "Итог ρ", "Нач. J", "Подгонка J", "Проверка J", "Сошлось", "Вычислений"],
                   [[f"{i + 1}{' · выбран' if row.selected else ''}",
                     *[number(getattr(row, key), 5) for key in ("start_kappa", "start_theta", "start_sigma",
                       "start_rho", "kappa", "theta", "sigma", "rho", "start_loss", "loss", "check_loss")],
                     "Да" if row.converged else "Нет", row.evaluations] for i, row in enumerate(rows.itertuples())])
        smm_layout.addWidget(text_label("Диагностика оптимизации из четырёх начальных точек", "section"))
        smm_layout.addWidget(starts, 3)
        self.tabs.addTab(smm, "Калибровка SMM")
        self.tabs.setCurrentIndex(selected)

    def show_parameters(self, history, name):
        params = history.cases[name]
        rows = []
        for field in model_fields(name):
            label, _ = field_info(field)
            value = params[field[0]][field[1]] if len(field) == 2 else params[field[0]]
            rows.append([label, number(value, 9)])
        if name == "Hull-White":
            rows.append(["Узел ОФЗ · лет", number(params["curve"][0], 3)])
            rows.append(["Непрерывная ставка ОФЗ", number(params["curve"][1], 9)])
        fill_table(self.parameter_table, ["Параметр", MODELS[name]], rows)
        self.matrix_title.setText(f"Исторические корреляции · {MODELS[name]}")
        fill_table(self.matrix, ["Фактор", *FACTORS],
                   [[factor, *[number(v, 5) for v in row]] for factor, row in zip(FACTORS, params["corr"])])
