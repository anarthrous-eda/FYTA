"""Board controls for Bench. Values come from the visible FYTA analysis."""

from __future__ import annotations

from PySide6.QtCore import QEvent, QPoint, QPointF, QSignalBlocker, QSize, Qt
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QDialog,
    QDialogButtonBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QSizePolicy,
    QStyledItemDelegate,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from fyta import display_units as du
from fyta.viewer.fypa_copies.theme import current_theme
from fyta.viewer.live_theme import themed_style
from fyta.viewer.bench_style import BOARD_ICONS, icon

STATUS = {
    "pass": ("Within limit", "ok"),
    "fail": ("Over limit", "err"),
    "warn": ("Near limit", "warn"),
    "unchecked": ("Unchecked", "fg_muted"),
}


def tool(text, tip, slot=None):
    b = QToolButton()
    b.setObjectName("benchAction")
    b.setText(text)
    b.setToolTip(tip)
    b.setAccessibleName(text)
    b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
    if slot is not None:
        b.clicked.connect(slot)
    return b


class ModeButton(QToolButton):
    """Keep the menu chevron visible even when the toolbar hides its captions."""

    def __init__(self):
        super().__init__()
        self.setObjectName("benchAction")
        self.setToolTip("Choose what the board colours show (M / Shift+M)")
        self.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.setCheckable(True)
        self.setChecked(True)

    def paintEvent(self, event):
        super().paintEvent(event)
        ink = QColor(current_theme()["accent"])
        if not self.isEnabled():
            ink.setAlphaF(0.4)
        with QPainter(self) as p:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            pen = QPen(ink, 1.6)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            p.setPen(pen)
            p.translate(self.width() - 14, self.height() / 2)
            p.drawPolyline(QPolygonF([QPointF(-4, -2), QPointF(0, 2), QPointF(4, -2)]))


def margin_text(row):
    if row.t_junction_c is None or row.tj_max_c is None:
        return "—"
    return du.fmt(row.tj_max_c - row.t_junction_c, du.DTEMP, "+.1f")


class ShareBar(QStyledItemDelegate):
    """Read the table's numeric sort role without touching filtering or exports."""

    def __init__(self, table, budget):
        super().__init__(table)
        self.budget = budget

    def sizeHint(self, option, index):
        size = super().sizeHint(option, index)
        size.setWidth(size.width() + 83)
        return size

    def paint(self, painter, option, index):
        percent = index.data(Qt.ItemDataRole.UserRole)
        if percent is None or option.rect.width() < 106:
            super().paint(painter, option, index)
            return
        # Keep the value and selection in the native style, including above 100%.
        super().paint(painter, option, index)
        t = current_theme()
        tone = "accent"
        if self.budget:
            tone = "err" if percent > 100 else "warn" if percent > 85 else "ok"
        track = option.rect.adjusted(8, 0, -62, 0)
        track.setTop(option.rect.center().y() - 2)
        track.setHeight(5)
        painter.save()
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(t["bg_hover_strong"]))
        painter.drawRoundedRect(track, 2, 2)
        track.setWidth(round(track.width() * min(1, abs(percent) / 100)))
        painter.setBrush(QColor(t[tone]))
        painter.drawRoundedRect(track, 2, 2)
        painter.restore()


class BoardIconDialog(QDialog):
    """Compare both states of each option before switching the toolbar."""

    def __init__(self, parent, selected, choose):
        super().__init__(parent)
        self.setWindowTitle("Board style icons")
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        grid = QGridLayout(self)
        grid.setContentsMargins(20, 16, 20, 16)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(7)
        centre = Qt.AlignmentFlag.AlignCenter
        grid.addWidget(QLabel("<b>Icon pair</b>"), 0, 0)
        grid.setColumnMinimumWidth(0, 150)
        grid.setColumnMinimumWidth(3, 12)
        for col, title in ((1, "Layers"), (4, "Realistic")):
            grid.addWidget(QLabel(f"<b>{title}</b>"), 0, col, 1, 2, centre)
            for n, size in enumerate((16, 22)):
                grid.addWidget(QLabel(f"{size} px"), 1, col + n, centre)
        self.group = QButtonGroup(self)
        self.previews = []
        for row, (key, (label, flat, real)) in enumerate(BOARD_ICONS.items(), 2):
            option = QRadioButton(label)
            option.setChecked(key == selected)
            self.group.addButton(option)
            option.clicked.connect(lambda checked=False, k=key: choose(k))
            grid.addWidget(option, row, 0)
            for col, glyph, state, tone in (
                (1, flat, "Layers", "fg_muted"),
                (4, real, "Realistic", "accent"),
            ):
                for n, size in enumerate((16, 22)):
                    btn = QToolButton()
                    btn.setAccessibleName(f"{label}, {state}, {size} px")
                    btn.setCursor(Qt.CursorShape.PointingHandCursor)
                    btn.setFixedSize(41, 37)
                    btn.setIconSize(QSize(size, size))
                    btn.clicked.connect(option.click)
                    grid.addWidget(btn, row, col + n, centre)
                    self.previews.append((btn, glyph, tone))
        close = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        close.rejected.connect(self.close)
        grid.setRowMinimumHeight(len(BOARD_ICONS) + 2, 2)
        grid.addWidget(close, len(BOARD_ICONS) + 3, 0, 1, 6)
        self.apply_theme()

    def apply_theme(self):
        t = current_theme()
        self.setStyleSheet(f"""
            QToolButton {{
                background:{t["bg_alt"]}; border:1px solid {t["border"]}; border-radius:7px;
            }}
            QToolButton:hover {{ background:{t["bg_hover_strong"]}; }}
            QToolButton:focus {{ border-color:{t["accent"]}; }}
            QToolButton:pressed {{ background:{t["bg_hover"]}; }}
        """)
        for button, glyph, tone in self.previews:
            button.setIcon(icon(glyph, t[tone]))


class Pin(QWidget):
    """A transparent marker above the live gradient, leaving range editing intact."""

    def __init__(self, win):
        self.bar = win.scale.bar
        super().__init__(self.bar)
        self.win = win
        self.setGeometry(self.bar.rect())
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.value = None
        self.pinned = False
        self.dragging = False
        self.tracking = True
        self.bar.setToolTip(
            self.bar.toolTip() + "\nShift+drag to pin a value. Right-click to release."
        )
        self.bar.installEventFilter(self)
        win.view.viewer.mouseHoveredAt.connect(self.follow)

    def clear(self):
        self.pinned = self.dragging = False
        self.value = None
        self.update()

    def set_tracking(self, on):
        self.tracking = on
        if not on and not self.pinned:
            self.clear()

    def follow(self, _x, _y, inside):
        if not self.tracking or self.pinned or not self.bar.isVisible():
            return
        point = getattr(self.win.view, "_last_pick", None)
        self.value = self.win.view.value_at(*point) if inside and point else None
        self.update()

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Type.Resize:
            self.setGeometry(obj.rect())
        if event.type() == QEvent.Type.MouseButtonPress:
            if event.button() == Qt.MouseButton.RightButton:
                self.clear()
                return True
            if (
                event.button() == Qt.MouseButton.LeftButton
                and event.modifiers() & Qt.KeyboardModifier.ShiftModifier
            ):
                self.dragging = True
        if self.dragging and event.type() in (
            QEvent.Type.MouseButtonPress,
            QEvent.Type.MouseMove,
            QEvent.Type.MouseButtonRelease,
        ):
            self.pinned = True
            self.value = self.bar._x_to_value(event.position().x())
            self.dragging = event.type() != QEvent.Type.MouseButtonRelease
            self.update()
            return True
        return False

    def paintEvent(self, event):
        if self.value is None:
            return
        lo, hi = self.bar.dataRange()
        if not lo <= self.value <= hi:
            return
        x = round(self.bar._value_to_x(self.value))
        strip = self.bar._strip_rect()
        with QPainter(self) as p:
            for colour, width in [("#101b2c", 4), ("#ffffff", 2)]:
                p.setPen(QPen(QColor(colour), width))
                p.drawLine(x, int(strip.top()) - 3, x, int(strip.bottom()) + 3)
            if self.pinned:
                divisor, unit = self.bar._display_unit()
                text = f"{self.value / divisor:.4g} {unit}"
                tw = p.fontMetrics().horizontalAdvance(text) + 10
                p.fillRect(self.width() - tw - 5, 4, tw, 20, QColor("#cbe3ff"))
                p.setPen(QColor("#132131"))
                p.drawText(self.width() - tw, 18, text)


class ResultStrip(QFrame):
    """A collapsible board-side view of the native part rows."""

    def __init__(self, win):
        super().__init__(win.view)
        self.win = win
        self.setObjectName("benchResults")
        self.entries = {}
        self.selection = None
        self.solved = False
        self.loads = {}
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(0)
        self.toggle = QPushButton()
        self.toggle.setObjectName("benchSummary")
        self.toggle.setCheckable(True)
        self.toggle.setFixedHeight(40)
        self.toggle.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        self.toggle.toggled.connect(self.expand)
        line = QHBoxLayout(self.toggle)
        line.setContentsMargins(12, 3, 12, 3)
        line.setSpacing(10)
        self.symbol = QLabel()
        line.addWidget(self.symbol)
        self.count = QLabel()
        line.addWidget(self.count)
        self.name = QLabel()
        self.name.setTextFormat(Qt.TextFormat.PlainText)
        line.addWidget(self.name)
        self.load = QLabel()
        self.load.setObjectName("benchNumber")
        line.addWidget(self.load)
        self.readings = []
        for label in ("Board", "Junction", "Limit", "Margin"):
            key = QLabel(label)
            key.setObjectName("benchDim")
            value = QLabel()
            value.setObjectName("benchNumber")
            readings = QHBoxLayout()
            readings.setSpacing(6)
            readings.addWidget(key)
            readings.addWidget(value)
            line.addLayout(readings)
            self.readings.append((key, value))
        line.addStretch()
        self.budget = QLabel()
        self.status = QLabel()
        self.meter = QProgressBar()
        self.meter.setTextVisible(False)
        self.meter.setFixedSize(86, 6)
        self.meter.setRange(0, 100)
        line.addWidget(self.meter)
        line.addWidget(self.budget)
        line.addWidget(self.status)
        self.arrow = QLabel()
        line.addWidget(self.arrow)
        for child in self.toggle.findChildren(QWidget):
            child.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.table = QTableWidget(0, 8)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setHorizontalHeaderLabels(
            ["Part", "Heat load", "Board", "Case", "Junction", "Margin", "Budget", "Status"]
        )
        self.table.setShowGrid(False)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(25)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.currentCellChanged.connect(self.select_row)
        self.table.cellClicked.connect(self.select_row)
        self.table.cellDoubleClicked.connect(self.frame_row)
        self.table.hide()
        box.addWidget(self.toggle)
        box.addWidget(self.table)
        self.hide()

    def frame_row(self, row, _col):
        item = self.table.item(row, 0)
        if item is not None:
            self.win.show_part(item.text(), switch=False)

    def select_row(self, row, _column, *_old):
        item = self.table.item(row, 0)
        if item is None:
            return
        des = item.text()
        if self.win.view.highlight == des:
            return
        self.win.show_part(des, switch=False, frame=False)
        self.select(des)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.fit_readings()

    def fit_readings(self):
        self.load.setVisible(not self.solved or self.width() >= 1080)
        for (label, value), threshold in zip(self.readings, (840, 0, 940, 590), strict=True):
            label.setVisible(self.solved and self.width() >= threshold)
            value.setVisible(self.solved and self.width() >= threshold)
        self.budget.setVisible(self.solved and self.width() >= 700)
        self.meter.setVisible(self.width() >= 1010 and bool(self.budget.text()))

    def expand(self, on):
        if on:
            self.fill_rows()
        self.table.setVisible(on)
        self.update_heading()

    def update_heading(self):
        t = current_theme()
        expanded = self.toggle.isChecked()
        self.arrow.setPixmap(icon("down" if expanded else "up", t["accent"]).pixmap(18, 18))
        self.symbol.setPixmap(icon("table", t["accent"]).pixmap(18, 18))
        self.count.setText(f"Parts ({len(self.loads)})")
        self.count.setStyleSheet(f"font-weight:600; color:{t['accent']};")
        verb = "Collapse" if expanded else "Expand"
        self.toggle.setAccessibleName(f"{verb} part readings, {len(self.loads)} parts")

    def fill_rows(self):
        t = current_theme()
        table = self.table
        with QSignalBlocker(table):
            table.setRowCount(len(self.loads))
            for column in range(2, table.columnCount()):
                table.setColumnHidden(column, not self.solved)
            for i, (des, power) in enumerate(self.loads.items()):
                row = self.entries.get(des)
                values = [des, f"{power:.3g} W"]
                tone = "fg_muted"
                if row is not None:
                    status, tone = (
                        ("Out of date", "warn") if self.win._stale else STATUS[row.status]
                    )
                    values.extend(
                        [
                            du.fmt(row.t_board_c, du.TEMP),
                            du.fmt(row.t_case_c, du.TEMP) or "—",
                            du.fmt(row.t_junction_c, du.TEMP) or "—",
                            margin_text(row),
                            f"{100 * row.budget_used:.0f} %"
                            if row.budget_used is not None
                            else "—",
                            status,
                        ]
                    )
                elif self.solved:
                    values.extend(["—"] * 6)
                for j, text in enumerate(values):
                    item = QTableWidgetItem(text)
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                    if j in (5, 6, 7):
                        item.setForeground(QColor(t[tone]))
                    table.setItem(i, j, item)
            table.setFixedHeight(
                table.horizontalHeader().sizeHint().height() + 25 * min(5, len(self.loads)) + 2
            )
            self.select(self.selection)

    def refresh(self):
        w = self.win
        analysis, parts = w._shown_analysis()
        self.entries = {r.designator: r for r in analysis.part_rows} if analysis else {}
        self.solved = bool(self.entries)
        self.loads = {d: row.power_w for d, row in self.entries.items()}
        for part in parts:
            if part.dissipates:
                self.loads.setdefault(part.designator, part.power_w or 0.0)
        self.setVisible(bool(self.loads))
        self.update_heading()
        if self.loads:
            self.select(w.view.highlight)
            self.fit_readings()
            if self.toggle.isChecked():
                self.fill_rows()

    def select(self, des):
        if not self.loads:
            return
        # With no board selection the summary shows the first reading. Leave the
        # table unselected so clicking bare board cannot select an unrelated part.
        selected = des in self.loads
        if not selected:
            des = next(iter(self.loads))
        self.selection = des if selected else None
        t = current_theme()
        self.name.setText(des)
        self.name.setStyleSheet(
            f"font-weight: bold; color:{t['fg_strong']};background:{t['bg_selection']};"
            "border-radius:4px; padding:3px 8px;"
        )
        if self.toggle.isChecked():
            with QSignalBlocker(self.table):
                if selected:
                    self.table.selectRow(list(self.loads).index(des))
                else:
                    self.table.setCurrentCell(-1, -1)
                    self.table.clearSelection()
        row = self.entries.get(des)
        self.load.setText(f"{self.loads[des]:.3g} W")
        if row is None:
            for _, value in self.readings:
                value.setText("—")
            self.budget.clear()
            self.meter.hide()
            self.status.setText("Out of date" if self.win._stale else "")
            self.status.setStyleSheet(f"color:{t['warn']}")
            return
        status, tone = STATUS[row.status]
        values = (
            du.fmt(row.t_board_c, du.TEMP),
            du.fmt(row.t_junction_c, du.TEMP) or "—",
            du.fmt(row.tj_max_c, du.TEMP) or "—",
            margin_text(row),
        )
        for (_, label), text in zip(self.readings, values, strict=True):
            label.setText(text)
        self.budget.setText(
            f"{row.budget_used * 100:.0f}% of budget" if row.budget_used is not None else ""
        )
        self.status.setText("Out of date" if self.win._stale else status)
        colour = t["warn" if self.win._stale else tone]
        self.status.setStyleSheet(f"color:{colour}; font-weight:600")
        self.budget.setStyleSheet(f"color:{colour}")
        self.meter.setVisible(self.width() >= 1010 and row.budget_used is not None)
        self.meter.setValue(round(100 * min(1, max(0, row.budget_used or 0))))
        self.meter.setStyleSheet(f"""
            QProgressBar {{border:0; background:{t["bg_hover_strong"]}; border-radius:3px;}}
            QProgressBar::chunk {{background:{colour}; border-radius:3px;}}
        """)


class SpacingPopup(QFrame):
    """Edit the plane's existing unit fields without moving anything below the row."""

    def __init__(self, anchor, fields, pairs):
        super().__init__(anchor, Qt.WindowType.Popup | Qt.WindowType.FramelessWindowHint)
        self.anchor = anchor
        self.pairs = pairs
        self.setObjectName("spacingPopup")
        themed_style(
            self,
            lambda t: (
                f"QFrame#spacingPopup {{background:{t['bg']};border:1px solid {t['border']};"
                "border-radius:5px;}"
            ),
        )
        col = QVBoxLayout(self)
        col.setContentsMargins(12, 9, 12, 12)
        col.setSpacing(9)
        head = QHBoxLayout()
        title = QLabel("Arrow spacing")
        themed_style(title, lambda t: f"color:{t['fg_strong']};font-weight:600;")
        head.addWidget(title, 1)
        reset = QPushButton("Reset")
        reset.setToolTip("Restore default spacing for the visible axes")
        reset.clicked.connect(self.reset)
        head.addWidget(reset)
        col.addLayout(head)
        col.addLayout(fields)
        for _, box in pairs:
            box.setMinimumWidth(74)

    def reset(self):
        from fyta.viewer.surroundings_panel import DEFAULT_ARROW_SPACING

        for (_, box), default in zip(self.pairs, DEFAULT_ARROW_SPACING, strict=True):
            if not box.isHidden():
                box.setValue(default)

    def mousePressEvent(self, event):  # noqa: N802 - Qt override
        # Qt clears this flag on each press. Replaying a dismissal on the
        # spacing button would immediately open the popup again.
        pos = self.anchor.mapFromGlobal(event.globalPosition().toPoint())
        if self.anchor.rect().contains(pos):
            self.setAttribute(Qt.WidgetAttribute.WA_NoMouseReplay)
        super().mousePressEvent(event)

    def toggle(self):
        if self.isVisible():
            self.close()
            return
        self.before = [box.value() for _, box in self.pairs]
        self.adjustSize()
        a = self.anchor
        area = a.screen().availableGeometry()
        origin = a.mapToGlobal(QPoint(0, 0))
        x = origin.x() + a.width() - self.width()
        y = origin.y() + a.height() + 4
        if y + self.height() > area.bottom():
            y = origin.y() - self.height() - 4
        self.move(max(area.left(), min(x, area.right() - self.width())), max(area.top(), y))
        self.show()
        first = next(box for _, box in self.pairs if not box.isHidden())
        first.setFocus()
        first.selectAll()

    def keyPressEvent(self, event):  # noqa: N802 - Qt override
        if event.key() == Qt.Key.Key_Escape:
            for (_, box), value in zip(self.pairs, self.before, strict=True):
                box.setValue(value)
            self.close()
        elif event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.close()
        else:
            super().keyPressEvent(event)


class SpacingButton(QToolButton):
    """Keep the air velocity plane selector and its axis settings on one line."""

    def __init__(self, fields, pairs):
        super().__init__()
        self.setAccessibleName("Air velocity arrow spacing")
        self.setIconSize(QSize(17, 17))
        self.setFixedHeight(25)
        self.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        themed_style(self, lambda t: (
            f"QToolButton {{ color:{t['fg']}; background:{t['bg_hover']}; "
            f"border:1px solid {t['border']}; border-radius:4px; padding:1px 5px; }}"
            f"QToolButton:hover {{ background:{t['bg_selection']}; }}"
        ))
        self.popup = SpacingPopup(self, fields, pairs)
        self.clicked.connect(self.popup.toggle)
        for tag, box in pairs:
            tag.setBuddy(box)
            box.setAccessibleName(f"{tag.text()} arrow spacing")
            box.valueChanged.connect(self.refresh)
        self.apply_theme()
        self.refresh()

    def apply_theme(self):
        self.setIcon(icon("adjust_spacing", current_theme()["accent"]))

    def refresh(self):
        names = [
            f"{tag.text()} {box.text()}" for tag, box in self.popup.pairs if not box.isHidden()
        ]
        self.setToolTip("Arrow spacing  ·  " + "   ".join(names))
