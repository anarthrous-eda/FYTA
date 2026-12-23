# Adapted from FYPA fypa/viewer/flow_controls.py on feature/current-flow, based on commit
# b06a78f (working tree blob e1bb18a). Use FYTA’s Air speed scale.
# AGPL-3.0-or-later. See NOTICE.
# Text goes to Qt through plain(), as on FYPA's fix/security-audit branch (from
# commit a0b699c).
"""Air velocity settings attached to the Board tab's arrows button."""
from __future__ import annotations

from dataclasses import asdict

from PySide6.QtCore import QEvent, QPoint, QSize, Qt, QSignalBlocker, QTimer, Signal
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFrame, QGridLayout, QHBoxLayout, QLabel, QSizePolicy, QSlider,
    QToolButton, QToolTip,
)

from fyta.viewer.airflow import FlowStyle
from fyta.viewer.fypa_copies.theme import current_theme as _T
from fyta.viewer.bench_style import icon
from fyta.viewer.plain_text import plain


class FlowCog(QToolButton):
    """A second target below the arrows, outside the toolbar's layout."""

    def __init__(self, canvas, arrow):
        super().__init__(canvas)
        self.arrow = arrow
        self.setObjectName("flowCog")
        self.setAccessibleName("Air velocity settings")
        self.setToolTip(plain(self.accessibleName()))
        self.setFocusPolicy(Qt.NoFocus)
        self.setIconSize(QSize(14, 14))
        self.setFixedSize(24, 20)
        self.setCursor(Qt.PointingHandCursor)
        self.hide()
        # Leave enough time to cross the small gap or approach at an angle.
        self._leave = QTimer(self)
        self._leave.setSingleShot(True)
        self._leave.setInterval(200)
        self._leave.timeout.connect(self.hide)
        arrow.installEventFilter(self)
        self.installEventFilter(self)

    def apply_theme(self):
        t = _T()
        self.setIcon(icon("gear", t["accent"]))
        self.setStyleSheet(
            "QToolButton#flowCog {{background:{bg_alt};border:1px solid {border};"
            "border-radius:5px;padding:0;}} QToolButton#flowCog:hover {{"
            "background:{bg_selection};border-color:{accent};}}".format(**t))

    def place(self):
        a = self.arrow
        x = a.width() // 2
        if a.toolButtonStyle() == Qt.ToolButtonTextBesideIcon:
            x = a.iconSize().width() // 2 + 10
        self.move(a.mapTo(self.parentWidget(), QPoint(x - self.width() // 2, a.height() + 2)))
        self.raise_()

    def eventFilter(self, obj, event):
        kind = event.type()
        if kind == QEvent.Enter:
            self._leave.stop()
            if obj is self.arrow and self.arrow.isVisible():
                self.place()
                self.show()
        elif kind == QEvent.Leave:
            self._leave.start()
        elif kind == QEvent.Hide and obj is self.arrow:
            self.hide()
        elif kind == QEvent.ToolTip and obj is self.arrow:
            # A normal tooltip at the pointer would cover the cog.
            QToolTip.showText(obj.mapToGlobal(QPoint(obj.width(), 0)), obj.toolTip(), obj)
            return True
        return False


class FlowControls(QFrame):
    changed = Signal()

    def __init__(self, canvas):
        super().__init__(canvas, Qt.Popup | Qt.FramelessWindowHint)
        self.setObjectName("flowPopup")
        self.setAccessibleName("Air velocity settings")
        self.setMinimumWidth(max(278, self.fontMetrics().horizontalAdvance("M") * 26))
        self._anchor = None
        self._delay = QTimer(self)
        self._delay.setSingleShot(True)
        self._delay.timeout.connect(self.changed)
        layout = QGridLayout(self)
        layout.setContentsMargins(13, 10, 13, 13)
        layout.setHorizontalSpacing(9)
        layout.setVerticalSpacing(6)
        layout.setColumnStretch(1, 1)
        header = QHBoxLayout()
        header.setSpacing(7)
        self.glyph = QLabel()
        header.addWidget(self.glyph)
        header.addWidget(QLabel("<b>Air velocity</b>"), 1)
        self.reset = QToolButton()
        self.reset.setObjectName("flowReset")
        self.reset.setText("Reset")
        self.reset.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.reset.setIconSize(QSize(14, 14))
        self.reset.setToolTip("Restore these controls to their defaults, keeping Display")
        self.reset.setAccessibleName("Reset air velocity settings")
        self.reset.clicked.connect(self._reset)
        header.addWidget(self.reset)
        layout.addLayout(header, 0, 0, 1, 3)
        defaults = FlowStyle()

        def choice(row, label, options, default, tip):
            box = QComboBox()
            box.addItems(options)
            box.setCurrentText(default)
            box.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
            box.setToolTip(plain(tip))
            box.setAccessibleName(label)
            layout.addWidget(QLabel(label), row, 0)
            layout.addWidget(box, row, 1, 1, 2)
            box.currentIndexChanged.connect(self._update)
            return box

        def slider(row, name, limits, value, suffix, tip):
            control = QSlider(Qt.Horizontal)
            control.setRange(*limits)
            control.setValue(value)
            control.setMinimumWidth(32)
            control.setToolTip(plain(tip))
            control.setAccessibleName(name)
            readout = QToolButton()
            readout.setObjectName("flowValue")
            readout.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
            readout.setIconSize(QSize(12, 12))
            readout.setFixedWidth(readout.fontMetrics().horizontalAdvance("100%") + 34)
            readout.setToolTip(plain(f"Reset {name.lower()} to {value}{suffix}"))
            readout.setAccessibleName(readout.toolTip())
            readout.clicked.connect(lambda: control.setValue(value))

            def show_value(n):
                readout.setText(f"{n}{suffix}")
                readout.setIcon(icon("reset", _T()["accent"]) if n != value else QIcon())
                readout.setEnabled(n != value)

            show_value(value)
            layout.addWidget(QLabel(name), row, 0)
            layout.addWidget(control, row, 1)
            layout.addWidget(readout, row, 2)
            control.valueChanged.connect(show_value)
            control.valueChanged.connect(lambda: self._delay.start(120))
            return control

        self.mode = choice(1, "Display", ["Grid", "Adaptive", "Streamlines"], defaults.mode,
                           "Grid uses regular spacing. Adaptive favours faster air and "
                           "bends. Streamlines follow the solved air on a plane or in 3D.")
        self.density = slider(2, "Density", (5, 300), defaults.density, "",
                              "At 30, Grid uses the spacing in Surroundings. Increase for more "
                              "arrows or paths. Positions stay fixed as you pan or zoom.")
        self.arrow_size = slider(3, "Size", (40, 160), defaults.size, "%",
                                 "Scale arrows or streamline heads.")
        self.length = choice(4, "Length", ["Uniform", "Proportional", "Square root"],
                             defaults.length, "Uniform emphasises direction. Proportional scales "
                             "linearly with speed. Square root brings out slower air.")
        self.colour = choice(5, "Colour", ["White", "Black", "Magnitude"], defaults.colour,
                             "Magnitude uses the colours on the Air speed scale.")
        self.minimum = slider(6, "Minimum", (0, 100), defaults.minimum, "%",
                              "Hide speeds below this percentage of the selected Air speed range.")
        self.lines = QCheckBox("Show paths")
        self.lines.setChecked(defaults.lines)
        self.lines.setToolTip("Turn off to show just the arrowheads along each path.")
        self.animate = QCheckBox("Animate")
        self.animate.setToolTip("Move heads along the solved paths. Motion shows direction only.")
        stream_options = QHBoxLayout()
        for box in (self.lines, self.animate):
            stream_options.addWidget(box)
            box.toggled.connect(self._update)
        layout.addLayout(stream_options, 7, 0, 1, 3)
        self._update()
        self.hide()

    def show_at(self, anchor):
        """Open directly below the arrow or the compact toolbar's More button."""
        self._anchor = anchor
        QToolTip.hideText()
        t = _T()
        self.glyph.setPixmap(icon("arrows", t["accent"]).pixmap(19, 19))
        self.reset.setIcon(icon("reset", t["accent"]))
        self.setStyleSheet(
            "QFrame#flowPopup {{background:{bg};border:1px solid {border};border-radius:6px;}}"
            "QToolButton {{border:1px solid transparent;padding:3px;border-radius:4px;"
            "color:{fg};background:transparent;}}"
            "QToolButton#flowReset {{background:{bg_alt};border-color:{border};}}"
            "QToolButton#flowValue:enabled {{color:{accent};}}"
            "QToolButton#flowValue:disabled {{color:{fg};}}"
            "QToolButton#flowReset:hover,QToolButton#flowValue:enabled:hover {{"
            "background:{bg_hover_strong};border-color:{accent};}}".format(**t))
        self.place()
        self.show()
        self.mode.setFocus(Qt.PopupFocusReason)

    def place(self):
        self.layout().activate()
        self.adjustSize()
        a = self._anchor
        area = a.screen().availableGeometry()
        p = a.mapToGlobal(QPoint(a.width() // 2, 0))
        x = p.x() - self.width() // 2
        y = p.y() + a.height() + 4
        if y + self.height() > area.bottom():
            y = p.y() - self.height() - 4
        self.move(max(area.left(), min(x, area.right() - self.width())), max(area.top(), y))

    def mousePressEvent(self, event):
        # Consume a dismissal on the board so it doesn't also select copper.
        if not self.rect().contains(event.position().toPoint()):
            self.setAttribute(Qt.WA_NoMouseReplay)
        super().mousePressEvent(event)

    def hideEvent(self, event):
        # Commit the last slider movement before a quick close and reopen.
        if self._delay.isActive():
            self._delay.stop()
            self.changed.emit()
        super().hideEvent(event)

    def _reset(self):
        self.restore({"mode": self.mode.currentText()})
        self.changed.emit()

    def _update(self):
        self._delay.stop()
        stream = self.mode.currentText() == "Streamlines"
        self.lines.setVisible(stream)
        self.animate.setVisible(stream)
        if self.isVisible():
            self.place()
        self.changed.emit()

    def options(self):
        return FlowStyle(self.mode.currentText(), self.density.value(), self.arrow_size.value(),
                         self.length.currentText(), self.colour.currentText(),
                         self.minimum.value(), self.lines.isChecked(), self.animate.isChecked())

    def restore(self, saved):
        if not isinstance(saved, dict):
            saved = {}
        with QSignalBlocker(self):
            for name, default in asdict(FlowStyle()).items():
                value = saved.get(name)
                if type(value) is not type(default):
                    value = default
                control = self.arrow_size if name == "size" else getattr(self, name)
                if isinstance(control, QComboBox):
                    control.setCurrentText(value if control.findText(value) >= 0 else default)
                elif isinstance(control, QSlider):
                    control.setValue(max(control.minimum(), min(control.maximum(), value)))
                else:
                    control.setChecked(value)
            self._update()
