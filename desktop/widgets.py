"""Общие виджеты, оформление и интерактивные графики."""

from datetime import datetime, timezone

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QLocale, Qt
from PySide6.QtWidgets import (
    QAbstractItemView, QDoubleSpinBox, QFrame, QHeaderView, QLabel, QScrollArea,
    QMenu, QSizePolicy, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

COLORS = ("#387dea", "#16a38d", "#bc7f28", "#ae65d4")
THEMES = {
    "dark": ("#111820", "#19232e", "#243240", "#354657", "#edf3fa", "#aebfd1", "#5b9cff", "#ffc877"),
    "light": ("#edf2f7", "#ffffff", "#e4edf7", "#c5d1de", "#17293b", "#4b647c", "#2463c5", "#9c5311"),
}


def number(value, digits=2):
    return f"{value:,.{digits}f}".replace(",", "\u202f").replace(".", ",")


def money(value):
    return f"{number(value)} ₽"


def text_label(text="", style="muted"):
    label = QLabel(text)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setWordWrap(True)
    label.setObjectName(style)
    return label


def decimal(value, low=-1e9, high=1e9, digits=10, step=0.01):
    widget = QDoubleSpinBox()
    widget.setRange(low, high)
    widget.setDecimals(digits)
    widget.setSingleStep(step)
    widget.setLocale(QLocale(QLocale.Language.Russian, QLocale.Country.Russia))
    widget.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
    widget.setKeyboardTracking(False)
    widget.setValue(value)
    return widget


def card():
    widget = QFrame()
    widget.setObjectName("card")
    layout = QVBoxLayout(widget)
    layout.setContentsMargins(16, 14, 16, 14)
    layout.setSpacing(10)
    return widget, layout


def scroll(content):
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setFrameShape(QFrame.Shape.NoFrame)
    area.setWidget(content)
    return area


def fill_table(table, headers, rows):
    table.setSortingEnabled(False)
    table.clear()
    table.setColumnCount(len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.setRowCount(len(rows))
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            item = QTableWidgetItem(str(value))
            if j:
                item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            table.setItem(i, j, item)
    table.resizeColumnsToContents()


def table():
    view = QTableWidget()
    view.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    view.setAlternatingRowColors(True)
    view.verticalHeader().setVisible(False)
    view.verticalHeader().setDefaultSectionSize(35)
    view.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
    view.horizontalHeader().setStretchLastSection(True)
    return view


class CalendarAxis(pg.DateAxisItem):
    def tickStrings(self, values, scale, spacing):
        fmt = "%Y" if spacing >= 31_536_000 else "%m.%Y" if spacing >= 2_419_200 else "%d.%m"
        return [datetime.fromtimestamp(float(v), timezone.utc).strftime(fmt) if 0 <= v < 4.1e9 else ""
                for v in values]


class Chart(pg.PlotWidget):
    def __init__(self, theme, title, unit, *, dates=False, ticks=None, x_label=None):
        axes = {"bottom": CalendarAxis(orientation="bottom", utcOffset=0)} if dates else None
        super().__init__(axisItems=axes, enableMenu=False)
        self.getPlotItem().hideButtons()
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self.open_menu)
        self.setMinimumHeight(175)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.showGrid(x=True, y=True, alpha=0.23)
        self.getPlotItem().setTitle(title, size="11pt")
        self.setLabel("left", unit)
        if x_label:
            self.setLabel("bottom", x_label)
        if ticks:
            self.getAxis("bottom").setTicks([ticks])
        self.apply_theme(theme)

    def open_menu(self, point):
        view = self.getViewBox()
        menu = QMenu(self)
        menu.addAction("Сбросить масштаб", lambda: view.autoRange())
        menu.addAction("Перемещать график", lambda: view.setMouseMode(pg.ViewBox.PanMode))
        menu.addAction("Выделять область", lambda: view.setMouseMode(pg.ViewBox.RectMode))
        menu.exec(self.viewport().mapToGlobal(point))

    def apply_theme(self, theme):
        _, surface, _, line, primary, muted, _, _ = THEMES[theme]
        self.setBackground(surface)
        self.getPlotItem().titleLabel.setAttr("color", primary)
        for axis in ("bottom", "left"):
            self.getAxis(axis).setPen(line)
            self.getAxis(axis).setTextPen(muted)
            self.getAxis(axis).labelStyle["color"] = muted
            self.getAxis(axis)._updateLabel()
        if self.getPlotItem().legend:
            self.getPlotItem().legend.setLabelTextColor(primary)

    def legend(self, theme):
        self.addLegend(labelTextColor=THEMES[theme][4], offset=(-8, 8))

    def curve(self, x, y, color, name=None, *, width=2, dashed=False):
        pen = pg.mkPen(color, width=width, style=Qt.PenStyle.DashLine if dashed else Qt.PenStyle.SolidLine)
        return self.plot(x, y, pen=pen, name=name)

    def intervals(self, x, center, low, high, color, *, line=False):
        x, center, low, high = (np.asarray(v, dtype=float) for v in (x, center, low, high))
        self.addItem(pg.ErrorBarItem(x=x, y=center, bottom=center-low, top=high-center, beam=0.16,
                                     pen=pg.mkPen(color, width=1.4)))
        self.plot(x, center, pen=pg.mkPen(color, width=1.7) if line else None,
                  symbol="o", symbolSize=8, symbolBrush=color, symbolPen=None)


def stylesheet(theme):
    bg, surface, hover, line, primary, muted, accent, warn = THEMES[theme]
    return f"""
    QWidget {{ background: {bg}; color: {primary}; font-size: 13px; }}
    QFrame#card, QFrame#sidebar, QFrame#toolbar {{ background: {surface}; border: 1px solid {line}; border-radius: 9px; }}
    QFrame#sidebar {{ border-radius: 0; }}
    QFrame#card QLabel, QFrame#sidebar QLabel, QFrame#toolbar QLabel, QTabWidget QWidget {{ background: transparent; }}
    QLabel#brand {{ font-size: 27px; font-weight: 760; color: {accent}; }}
    QLabel#heading {{ font-size: 27px; font-weight: 680; }}
    QLabel#section {{ font-size: 15px; font-weight: 670; }}
    QLabel#metric {{ font-size: 22px; font-weight: 680; }}
    QLabel#muted {{ color: {muted}; }}
    QLabel#warning {{ color: {warn}; }}
    QLabel#error {{ color: {warn}; font-weight: 640; }}
    QLineEdit, QPlainTextEdit, QAbstractSpinBox, QComboBox, QTableWidget,
    QFrame#card QLineEdit, QFrame#card QPlainTextEdit, QFrame#card QAbstractSpinBox,
    QFrame#card QComboBox, QTabWidget QTableWidget {{
        background: {surface}; border: 1px solid {line}; border-radius: 5px;
        selection-background-color: {accent}; selection-color: white; padding: 4px 7px;
    }}
    QLineEdit:focus, QAbstractSpinBox:focus, QComboBox:focus, QPlainTextEdit:focus {{ border-color: {accent}; }}
    QAbstractSpinBox:disabled, QComboBox:disabled, QPlainTextEdit:disabled {{ color: {muted}; }}
    QComboBox QAbstractItemView, QCalendarWidget QWidget {{ background: {surface}; }}
    QCheckBox {{ background: transparent; spacing: 5px; }}
    QCheckBox::indicator {{ width: 14px; height: 14px; border: 1px solid {muted}; border-radius: 3px; background: {surface}; }}
    QCheckBox::indicator:checked {{ width: 8px; height: 8px; border: 4px solid {accent}; background: {primary}; }}
    QPushButton {{ background: {surface}; border: 1px solid {line}; border-radius: 6px; padding: 7px 11px; }}
    QPushButton:hover {{ background: {hover}; border-color: {accent}; }}
    QPushButton:focus {{ border-color: {accent}; }}
    QPushButton:disabled {{ color: {muted}; }}
    QPushButton#primary {{ background: {accent}; border-color: {accent}; color: {"#111820" if theme == "dark" else "white"}; font-weight: 670; }}
    QPushButton#primary:hover {{ border: 1px solid {primary}; }}
    QPushButton#primary:disabled {{ background: {hover}; border-color: {line}; color: {muted}; }}
    QPushButton#nav {{ text-align: left; background: transparent; border: 1px solid transparent; padding: 10px 11px; }}
    QPushButton#nav:hover {{ background: {hover}; }}
    QPushButton#nav:checked {{ background: {hover}; color: {accent}; border-color: {line}; font-weight: 670; }}
    QTabWidget::pane {{ border: 1px solid {line}; border-radius: 5px; }}
    QTabBar::tab {{ color: {muted}; padding: 8px 11px; }}
    QTabBar::tab:selected {{ color: {accent}; border-bottom: 2px solid {accent}; }}
    QHeaderView::section {{ background: {hover}; color: {primary}; border: none; padding: 6px 8px; }}
    QTableWidget {{ gridline-color: {line}; alternate-background-color: {hover}; }}
    QProgressBar {{ border: 1px solid {line}; border-radius: 4px; background: {surface}; }}
    QProgressBar::chunk {{ background: {accent}; border-radius: 3px; }}
    QToolTip {{ background: {surface}; color: {primary}; border: 1px solid {line}; padding: 4px; }}
    """
