"""Окно терминала и выполнение расчётов в Qt-потоке."""

import logging
from copy import deepcopy
from functools import partial

from PySide6.QtCore import QLibraryInfo, QLocale, QThread, QTimer, QTranslator, Signal, Slot
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QComboBox, QFrame, QHBoxLayout, QMainWindow,
    QProgressBar, QPushButton, QSizePolicy, QStackedWidget, QVBoxLayout, QWidget,
)

from .analysis import MODELS, comparison, experiment, experiment_cases, load_history, simulation, valuation
from .pages import Comparison, Experiments, Historical, Simulation, Valuation
from .widgets import Chart, stylesheet, text_label

SECTIONS = (
    ("Оценка контракта", "Оценка Range Accrual"),
    ("Симуляция и СДУ", "Симуляция и параметры моделей"),
    ("Сравнение моделей", "Сравнение моделей"),
    ("Эксперименты", "Численные эксперименты"),
    ("История и SMM", "Исторические данные и калибровка"),
)
HW_NOTICE = "Халл — Уайт · до 0,25 года ACT/365 (по 11.03.2022)."
SMM_NOTICE = "Хестон SMM · параметры чувствительны к начальной точке калибровки."


class Calculation(QThread):
    ready = Signal(object)
    failed = Signal(str)
    progress = Signal(int, str)

    def __init__(self, operation, parent):
        super().__init__(parent)
        self.operation = operation

    def run(self):
        try:
            data = self.operation(self.progress.emit)
        except (ValueError, RuntimeError, OSError) as error:
            self.failed.emit(str(error))
        except FloatingPointError:
            self.failed.emit("Численная ошибка. Проверьте параметры СДУ, срок и шаг симуляции.")
        except MemoryError:
            self.failed.emit("Недостаточно памяти. Уменьшите число траекторий или подшагов.")
        except Exception:
            logging.exception("Ошибка фонового расчёта")
            self.failed.emit("Не удалось завершить расчёт. Проверьте исторические данные и параметры.")
        else:
            self.ready.emit(data)


class Terminal(QMainWindow):
    def __init__(self):
        super().__init__()
        self.theme = "dark"
        self.worker = None
        self.receiver = None
        self.history = None
        self.cases = {}
        self.setWindowTitle("SLUPIS · Range Accrual")
        self.resize(1350, 900)
        self.setMinimumSize(1060, 700)
        root = QWidget()
        self.setCentralWidget(root)
        shell = QHBoxLayout(root)
        shell.setContentsMargins(0, 0, 0, 0)
        shell.setSpacing(0)
        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(199)
        navigation = QVBoxLayout(sidebar)
        navigation.setContentsMargins(13, 17, 13, 16)
        navigation.setSpacing(7)
        navigation.addWidget(text_label("SLUPIS", "brand"))
        navigation.addWidget(text_label("USD/RUB  ·  Range Accrual"))
        navigation.addSpacing(21)
        self.nav = QButtonGroup(self)
        for index, (label, _) in enumerate(SECTIONS):
            button = QPushButton(label)
            button.setObjectName("nav")
            button.setCheckable(True)
            self.nav.addButton(button, index)
            navigation.addWidget(button)
        self.nav.idClicked.connect(self.switch_section)
        navigation.addStretch(1)
        navigation.addWidget(text_label("Тема интерфейса"))
        selector = QComboBox()
        selector.addItem("Тёмная", "dark")
        selector.addItem("Светлая", "light")
        selector.currentIndexChanged.connect(lambda: self.apply_theme(selector.currentData()))
        navigation.addWidget(selector)
        shell.addWidget(sidebar)

        work = QVBoxLayout()
        work.setContentsMargins(25, 18, 25, 10)
        work.setSpacing(11)
        shell.addLayout(work, 1)
        self.heading = text_label("", "heading")
        work.addWidget(self.heading)
        bar = QFrame()
        bar.setObjectName("toolbar")
        controls = QHBoxLayout(bar)
        controls.setContentsMargins(12, 6, 12, 6)
        controls.addWidget(text_label("Модель"))
        self.model = QComboBox()
        for key, label in MODELS.items():
            self.model.addItem(label, key)
        self.model.setMinimumWidth(180)
        self.model.setToolTip("Параметры каждой модели редактируются отдельно.")
        controls.addWidget(self.model)
        self.restore = QPushButton("Восстановить исторические параметры")
        self.restore.clicked.connect(self.restore_history)
        controls.addWidget(self.restore)
        controls.addStretch()
        controls.addWidget(text_label("Дата оценки 10.12.2021"))
        work.addWidget(bar)
        self.limits = text_label("", "warning")
        work.addWidget(self.limits)

        self.pages = QStackedWidget()
        self.valuation = Valuation(self)
        self.simulation = Simulation(self)
        self.comparison = Comparison(self)
        self.experiments = Experiments(self)
        self.historical = Historical(self)
        for page in (self.valuation, self.simulation, self.comparison, self.experiments, self.historical):
            self.pages.addWidget(page)
        work.addWidget(self.pages, 1)
        status = QHBoxLayout()
        self.message = text_label()
        self.message.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.progress = QProgressBar()
        self.progress.setFixedWidth(145)
        self.progress.setTextVisible(False)
        self.progress.hide()
        status.addWidget(self.message, 1)
        status.addWidget(self.progress)
        work.addLayout(status)
        self.model.currentIndexChanged.connect(self.model_changed)
        self.switch_section(0)
        self.apply_theme(self.theme)
        self.set_actions()
        QTimer.singleShot(0, self.load)

    def apply_theme(self, theme):
        self.theme = theme
        self.setStyleSheet(stylesheet(theme))
        for chart in self.findChildren(Chart):
            chart.apply_theme(theme)

    def switch_section(self, index):
        self.pages.setCurrentIndex(index)
        self.nav.button(index).setChecked(True)
        self.heading.setText(SECTIONS[index][1])
        self.update_limits()

    def update_limits(self):
        model, index = self.model.currentData(), self.pages.currentIndex()
        notices = []
        if model == "Hull-White" or index == 2:
            notices.append(HW_NOTICE)
        if model == "Heston SMM" or index == 2:
            notices.append(SMM_NOTICE)
        self.limits.setText("   ".join(notices))
        self.limits.setVisible(bool(notices))

    def current_parameters(self):
        return self.cases[self.model.currentData()]

    def model_changed(self):
        self.update_limits()
        if self.history is not None:
            self.simulation.edit(self.model.currentData(), self.current_parameters())
            self.experiments.fields(self.model.currentData())
            self.historical.show_parameters(self.history, self.model.currentData())
            self.set_actions()

    def restore_history(self):
        self.cases = deepcopy(self.history.cases)
        self.model_changed()
        self.message.setText("Восстановлены исторические параметры всех пяти моделей.")

    def load(self):
        self.start(load_history, partial(self.accept_history, False), "Загружаю исторические параметры")

    def accept_history(self, recalibrated, history):
        self.history = history
        if recalibrated:
            self.cases["Heston SMM"] = deepcopy(history.cases["Heston SMM"])
        else:
            self.cases = deepcopy(history.cases)
        self.historical.display(history, self.model.currentData(), recalibrated)
        self.model_changed()
        self.message.setText("Калибровка SMM обновлена." if recalibrated else "Загружены исторические параметры.")

    def set_actions(self):
        ready = self.history is not None and self.worker is None
        self.restore.setEnabled(ready)
        for button in self.pages.findChildren(QPushButton, "primary"):
            button.setEnabled(ready)

    def model_request(self, fixings=True):
        name = self.model.currentData()
        params = deepcopy(self.current_parameters())
        settings = self.valuation.settings()
        settings.validate(name, params, fixings=fixings)
        return name, settings, params

    def run_valuation(self):
        try:
            name, settings, params = self.model_request()
        except ValueError as error:
            self.fail(str(error))
            return
        self.start(lambda progress: valuation(progress, settings, params),
                   partial(self.valuation.display, name, settings), "Оцениваю Range Accrual")

    def run_simulation(self):
        try:
            name, settings, params = self.model_request(fixings=False)
        except ValueError as error:
            self.fail(str(error))
            return
        self.start(lambda progress: simulation(progress, settings, params),
                   partial(self.simulation.display, name, settings), "Симулирую траектории")

    def run_comparison(self):
        settings, cases = self.valuation.settings(), deepcopy(self.cases)
        for name, params in cases.items():
            try:
                settings.validate(name, params)
            except ValueError as error:
                self.fail(f"{MODELS[name]} · {error}")
                return
        self.start(lambda progress: comparison(progress, settings, cases),
                   partial(self.comparison.display, settings), "Сравниваю пять моделей")

    def run_experiment(self):
        name = self.model.currentData()
        settings, params = self.valuation.settings(), deepcopy(self.current_parameters())
        try:
            field, values, label = self.experiments.request()
            fine, jobs = experiment_cases(settings, name, params, field, values)
        except ValueError as error:
            self.fail(str(error))
            return
        self.start(lambda progress: experiment(progress, settings, params, field, fine, jobs),
                   partial(self.experiments.display, name, field, label), "Запускаю эксперимент")

    def run_calibration(self):
        self.start(partial(load_history, recalibrate=True),
                   partial(self.accept_history, True), "Запускаю калибровку Хестона SMM")

    def start(self, operation, receiver, description):
        if self.worker is not None:
            return
        self.worker = Calculation(operation, self)
        self.receiver = receiver
        self.worker.ready.connect(self.receive)
        self.worker.failed.connect(self.fail)
        self.worker.progress.connect(self.step)
        self.worker.finished.connect(self.done)
        self.progress.show()
        self.step(-1, description)
        self.set_actions()
        self.worker.start()

    def status_style(self, style):
        self.message.setObjectName(style)
        self.message.style().unpolish(self.message)
        self.message.style().polish(self.message)

    @Slot(int, str)
    def step(self, progress, description):
        self.status_style("muted")
        self.message.setText(description)
        self.progress.setRange(0, 0 if progress < 0 else 100)
        self.progress.setValue(max(0, progress))

    @Slot(str)
    def fail(self, error):
        self.status_style("error")
        self.message.setText(error)

    @Slot(object)
    def receive(self, data):
        self.message.setText("Расчёт завершён.")
        try:
            self.receiver(data)
        except Exception:
            logging.exception("Ошибка отображения результатов")
            self.fail("Не удалось отобразить результаты. Повторите расчёт или перезапустите приложение.")

    @Slot()
    def done(self):
        self.worker.deleteLater()
        self.worker = None
        self.receiver = None
        self.progress.hide()
        self.set_actions()

    def closeEvent(self, event):
        if self.worker is not None:
            self.message.setText("Дождитесь завершения текущего расчёта перед закрытием приложения.")
            event.ignore()
        else:
            super().closeEvent(event)


def application(args):
    locale = QLocale("ru_RU")
    QLocale.setDefault(locale)
    app = QApplication(args)
    translator = QTranslator(app)
    if translator.load(locale, "qtbase", "_", QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)):
        app.installTranslator(translator)
    app.setApplicationName("SLUPIS")
    app.setStyle("Fusion")
    return app
