# Copied from FYSA (github.com/anarthrous-eda/FYSA) fysa/viewer/messages_tab.py at commit
# 4999f4b, with names changed for FYTA. AGPL-3.0-or-later; see NOTICE.
# Adapted from FYPA (github.com/anarthrous-eda/FYPA) fypa/viewer/tabs/messages.py at
# commit e37b443: the same table, glyphs, level filters, auto-scroll, batching, export
# and Clear, as a standalone widget rather than a viewer mixin, with FYTA's
# per-column header filters added and a fixed-records mode. AGPL-3.0-or-later; see NOTICE.
"""The Messages tab: every log record as a sortable, filterable table.

As FYPA's: one row per record - Time, Level (a glyph; the level name in its
tooltip), Source (the logger, or what the message is about) and Message -
newest first. The filter bar has a checkbox per level, Auto-scroll, a count
of the rows shown, CSV export and Clear; each column header also has an
Excel-style filter (:mod:`fyta.viewer.fypa_copies.table_filter`), as FYTA's
other tables do.

Two modes:

* **log** (the board window): fed by the process-wide log buffer
  (:mod:`fyta.log_buffer`), so it holds everything logged since FYTA started,
  including what was logged before the window opened. Records arriving from
  worker threads are queued onto the GUI thread and added in batches.
* **fixed**: :meth:`MessagesTab.set_records` replaces the rows with a
  given list (a run's problems, notes and errors).

In log mode :meth:`MessagesTab.set_records` adds a window's own records to
the log's, in time order (the What-if window's problems and run notes).
"""
from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from fyta import log_buffer
from fyta.log_buffer import MessageRecord
from fyta.viewer.fypa_copies.table_export import TableCsvExport
from fyta.viewer.fypa_copies.table_filter import TableColumnFilter
from fyta.viewer.fypa_copies.theme import _T
from fyta.viewer.live_theme import themed_style
from fyta.viewer.plain_text import plain

COLUMNS = ("Time", "Level", "Source", "Message")
FILTER_LEVELS: tuple[tuple[str, int], ...] = (
    ("❌ Errors", logging.ERROR),
    ("⚠ Warnings", logging.WARNING),
    ("ℹ Info", logging.INFO),
    ("🐛 Debug", logging.DEBUG),
)
FLUSH_MS = 150


def level_glyph(level: int) -> str:
    """The Level cell's glyph (bands, so CRITICAL and custom levels map)."""
    if level >= logging.CRITICAL:
        return "🛑"
    if level >= logging.ERROR:
        return "❌"
    if level >= logging.WARNING:
        return "⚠"
    if level >= logging.INFO:
        return "ℹ"
    return "🐛"


def _band(level: int) -> int:
    """The filter checkbox a level falls under."""
    for _label, lv in FILTER_LEVELS:
        if level >= lv:
            return lv
    return logging.DEBUG


def record(level: int, source: str, message: str, ts: float | None = None) -> MessageRecord:
    """A record for the fixed mode."""
    return MessageRecord(ts=time.time() if ts is None else ts, level=level,
                         level_name=logging.getLevelName(level), name=source,
                         message=message)


class _SortItem(QTableWidgetItem):
    """Sorts by the key on Qt.UserRole (QTableWidgetItem aliases EditRole to
    DisplayRole, so a key there would replace the shown text)."""

    def __lt__(self, other) -> bool:
        a = self.data(Qt.ItemDataRole.UserRole)
        b = other.data(Qt.ItemDataRole.UserRole) if isinstance(other, QTableWidgetItem) \
            else None
        if a is not None and b is not None:
            try:
                return a < b
            except TypeError:
                pass
        return super().__lt__(other)


class _Signaller(QObject):
    record_ready = Signal(object)


class MessagesTab(QWidget):
    """See the module docstring. *live*: follow the log buffer (log mode);
    otherwise rows come from :meth:`set_records`."""

    def __init__(self, parent=None, *, live: bool = True, name: str = "Messages",
                 notify=None, file_stem=None, start_dir=None) -> None:
        super().__init__(parent)
        self.live = live
        self._fixed: list[MessageRecord] = []
        self._pending: list[MessageRecord] = []
        self._show_all = False
        outer = QVBoxLayout(self)
        outer.setContentsMargins(8, 8, 8, 8)
        row = QHBoxLayout()
        row.addWidget(QLabel("Show:"))
        self.level_boxes: dict[int, QCheckBox] = {}
        for label, lv in FILTER_LEVELS:
            box = QCheckBox(label)
            box.setChecked(True)
            box.toggled.connect(lambda _on: self.populate())
            row.addWidget(box)
            self.level_boxes[lv] = box
        row.addSpacing(12)
        self.autoscroll = QCheckBox("Auto-scroll")
        self.autoscroll.setChecked(True)
        self.autoscroll.setToolTip("Scroll to the newest message whenever one arrives. Turn off "
                                   "to read older rows without the view jumping.")
        row.addWidget(self.autoscroll)
        row.addStretch(1)
        self.summary = QLabel("")
        themed_style(self.summary, lambda t: f"QLabel {{ color: {t['fg_muted']}; }}")
        row.addWidget(self.summary)
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(list(COLUMNS))
        self.col_filter = TableColumnFilter(self.table, numeric_cols=(0, 1))
        self.col_filter.changed.connect(self._apply_column_filter)
        t = self.table
        t.setSortingEnabled(True)
        t.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        t.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        t.setAlternatingRowColors(True)
        t.verticalHeader().setVisible(False)
        header = t.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        header.setStretchLastSection(True)
        themed_style(t, lambda th: (
            f"QTableWidget {{ background-color: {th['bg']}; color: {th['fg']};"
            f" gridline-color: {th['gridline']}; alternate-background-color: {th['bg_alt']}; }}"
            f"QHeaderView::section {{ background-color: {th['bg_header']};"
            f" color: {th['fg_strong']}; padding: 4px; border: 1px solid {th['border']}; }}"
            f"QTableWidget::item:selected {{ background-color: {th['bg_selection']}; }}"))
        self.export = TableCsvExport(
            t, name=name, cell_text={1: lambda item: item.toolTip()},
            full_view=self._all_levels, full_count=self._total,
            file_stem=file_stem, start_dir=start_dir, notify=notify)
        row.addWidget(self.col_filter.make_clear_button())
        row.addWidget(self.export.make_button())
        self.clear_btn = QPushButton("Clear")
        self.clear_btn.setToolTip("Drop every message shown here" + (
            " (the log since FYTA started)" if live else ""))
        self.clear_btn.clicked.connect(self.clear)
        row.addWidget(self.clear_btn)
        outer.addLayout(row)
        outer.addWidget(t, 1)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(FLUSH_MS)
        self._timer.timeout.connect(self._flush)
        if live:
            log_buffer.install()
            self._signaller = _Signaller(self)
            self._signaller.record_ready.connect(self._on_record,
                                                 Qt.ConnectionType.QueuedConnection)
            sig = self._signaller

            def listener(rec: MessageRecord) -> None:
                try:
                    sig.record_ready.emit(rec)
                except RuntimeError:          # the widget is gone
                    log_buffer.remove_listener(listener)
            self._listener = listener
            log_buffer.add_listener(listener)
            self.destroyed.connect(lambda *_a, fn=listener: log_buffer.remove_listener(fn))
        self.populate()

    # --- the records -------------------------------------------------------------

    def records(self) -> list[MessageRecord]:
        if not self.live:
            return list(self._fixed)
        if not self._fixed:
            return log_buffer.records()
        return sorted([*log_buffer.records(), *self._fixed], key=lambda r: r.ts)

    def _total(self) -> int:
        return (log_buffer.count() if self.live else 0) + len(self._fixed)

    def set_records(self, records: list[MessageRecord]) -> None:
        """The window's own records: in fixed mode the only rows, in log
        mode merged with the log's (replacing the last set)."""
        self._fixed = list(records)
        self.populate()

    def allowed_levels(self) -> set[int]:
        return {lv for lv, box in self.level_boxes.items() if box.isChecked()}

    def apply_theme(self) -> None:
        """Rebuild the rows: the level column's colours are the theme's."""
        self.populate()

    def populate(self) -> None:
        """Rebuild the rows from the records and the level filter."""
        self._pending = []
        recs = self.records()
        allowed = None if self._show_all else self.allowed_levels()
        t = self.table
        t.setSortingEnabled(False)
        t.setRowCount(0)
        shown = [r for r in recs if allowed is None or _band(r.level) in allowed]
        t.setRowCount(len(shown))
        for i, rec in enumerate(shown):
            self._fill(i, rec)
        t.setSortingEnabled(True)
        t.sortByColumn(0, Qt.SortOrder.DescendingOrder)
        for c in (0, 1, 2):
            t.resizeColumnToContents(c)
        self._apply_column_filter()

    @contextmanager
    def _all_levels(self) -> Iterator[None]:
        """Every record in the table, level boxes ignored (a full export)."""
        self._show_all = True
        self.populate()
        try:
            yield
        finally:
            self._show_all = False
            self.populate()

    def _on_record(self, rec: MessageRecord) -> None:
        self._pending.append(rec)
        if not self._timer.isActive():
            self._timer.start()

    def _flush(self) -> None:
        pending, self._pending = self._pending, []
        allowed = self.allowed_levels()
        shown = [r for r in pending if _band(r.level) in allowed]
        if shown:
            t = self.table
            t.setSortingEnabled(False)
            start = t.rowCount()
            t.setRowCount(start + len(shown))
            for i, rec in enumerate(shown):
                self._fill(start + i, rec)
            t.setSortingEnabled(True)
            header = t.horizontalHeader()
            t.sortByColumn(header.sortIndicatorSection(), header.sortIndicatorOrder())
            self._apply_column_filter()
            if self.autoscroll.isChecked():
                if header.sortIndicatorOrder() == Qt.SortOrder.DescendingOrder:
                    t.scrollToTop()
                else:
                    t.scrollToBottom()
        else:
            self._update_summary()

    def _fill(self, row: int, rec: MessageRecord) -> None:
        th = _T()
        t = self.table
        ti = _SortItem(log_buffer.format_timestamp(rec.ts))
        ti.setData(Qt.ItemDataRole.UserRole, float(rec.ts))
        t.setItem(row, 0, ti)
        li = _SortItem(level_glyph(rec.level))
        li.setData(Qt.ItemDataRole.UserRole, int(rec.level))
        li.setToolTip(plain(rec.level_name))
        li.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        if rec.level >= logging.ERROR:
            li.setForeground(QBrush(QColor(th["err"])))
        elif rec.level >= logging.WARNING:
            li.setForeground(QBrush(QColor(th["warn"])))
        elif rec.level <= logging.DEBUG:
            li.setForeground(QBrush(QColor(th["fg_dim"])))
        t.setItem(row, 1, li)
        si = QTableWidgetItem(rec.name)
        si.setToolTip(plain(rec.name))
        t.setItem(row, 2, si)
        mi = QTableWidgetItem(rec.message.replace("\r\n", " | ").replace("\n", " | "))
        mi.setToolTip(plain(rec.message))
        t.setItem(row, 3, mi)

    # --- filters and counts ------------------------------------------------------------

    def _apply_column_filter(self) -> None:
        t = self.table
        for r in range(t.rowCount()):
            t.setRowHidden(r, not self.col_filter.accepts(r))
        self._update_summary()

    def visible_rows(self) -> int:
        return sum(1 for r in range(self.table.rowCount()) if not self.table.isRowHidden(r))

    def _update_summary(self) -> None:
        self.summary.setText(f"{self.visible_rows()} message(s) shown out of "
                             f"{self._total()} total")

    def clear(self) -> None:
        if self.live:
            log_buffer.clear()
        self._fixed = []
        self.populate()

    def messages_text(self) -> str:
        """Every row shown, oldest first, as text (tests, copying)."""
        t = self.table
        rows = []
        for r in range(t.rowCount()):
            cells = [t.item(r, c) for c in range(4)]
            if t.isRowHidden(r) or any(c is None for c in cells):
                continue
            ti, li, si, mi = cells
            assert ti is not None and li is not None and si is not None and mi is not None
            rows.append((ti.data(Qt.ItemDataRole.UserRole) or 0.0,
                         f"{li.toolTip()} {si.text()}: {mi.text()}"))
        return "\n".join(text for _ts, text in sorted(rows, key=lambda x: x[0]))
