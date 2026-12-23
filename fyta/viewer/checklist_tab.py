# Copied from FYSA (github.com/anarthrous-eda/FYSA) fysa/viewer/checklist_tab.py at commit
# 4999f4b, with names changed for FYTA. AGPL-3.0-or-later; see NOTICE.
"""The Checklist tab: what the design still needs before its results mean
much (:mod:`fyta.checklist`).

A tile per analysis says whether it is ready (no open high or medium
priority item). The table lists every item with its priority, what it
affects and a button that opens the tab where it is fixed; the panel below
explains the selected item and what to do. An item the user accepts as it
is can be dismissed (kept in the project file) and restored.

The list is rebuilt whenever the setup changes (parts, stackup materials,
conditions, variant), so an item goes away when it is fixed.
"""
from __future__ import annotations

import html
import logging

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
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

from fyta import checklist as rd
from fyta.viewer.fypa_copies.theme import _T
from fyta.viewer.live_theme import themed_style
from fyta.viewer.kpi import FAIL, PASS, WARN, KpiStrip, status_colour
from fyta.viewer.plain_text import plain

log = logging.getLogger(__name__)

COLUMNS = ["Priority", "Item", "Affects", "Fix on", ""]
_PRIORITY_STATUS = {rd.HIGH: FAIL, rd.MEDIUM: WARN, rd.LOW: PASS}
_PRIORITY_GLYPH = {rd.HIGH: "●●●", rd.MEDIUM: "●●", rd.LOW: "●"}


def _ro(text: str) -> QTableWidgetItem:
    it = QTableWidgetItem(text)
    it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEditable)
    return it


class ChecklistTab(QWidget):
    #: Open the named tab (a gap's "Fix on").
    goTo = Signal(str, str)
    #: A gap was dismissed or restored (the window saves the project).
    dismissedChanged = Signal()
    #: The list was rebuilt: the number of open high and medium items.
    counted = Signal(int)

    def __init__(self, window, parent=None) -> None:
        super().__init__(parent)
        self.main = window
        self.gaps: list[rd.Gap] = []
        lay = QVBoxLayout(self)
        self.summary = QLabel("Open a design to see what it still needs.")
        self.summary.setWordWrap(True)
        lay.addWidget(self.summary)
        self.kpi = KpiStrip()
        lay.addWidget(self.kpi)
        bar = QHBoxLayout()
        self.show_dismissed = QCheckBox("Show dismissed")
        self.show_dismissed.toggled.connect(self._fill)
        bar.addWidget(self.show_dismissed)
        bar.addStretch(1)
        btn = QPushButton("Check again")
        btn.setToolTip("Rebuild the list from the design and the project as they are now")
        btn.clicked.connect(self.refresh)
        bar.addWidget(btn)
        lay.addLayout(bar)
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.table.itemSelectionChanged.connect(self._on_pick)
        lay.addWidget(self.table, 2)
        self.detail = QLabel("")
        self.detail.setWordWrap(True)
        self.detail.setTextFormat(Qt.TextFormat.RichText)
        self.detail.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.detail.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.detail.setMinimumHeight(110)
        themed_style(self.detail, lambda t: (
            f"QLabel {{ background-color: {t['bg_alt']}; border: 1px "
            f"solid {t['border']}; border-radius: 4px; padding: 8px; }}"))
        lay.addWidget(self.detail, 1)

    # --- data --------------------------------------------------------------------

    def open_count(self) -> int:
        """Open items of high or medium priority."""
        return sum(1 for g in rd.open_gaps(self.gaps) if g.priority in (rd.HIGH, rd.MEDIUM))

    def clear(self) -> None:
        self.gaps = []
        self._fill()

    def refresh(self) -> None:
        w = self.main
        if w.board is None or w.project is None:
            self.clear()
            return
        try:
            self.gaps = rd.find_gaps(w.board, w.project, w.parts)
        except Exception as e:  # noqa: BLE001 - the checklist must not stop the app
            log.exception("Checklist failed")
            self.gaps = []
            self.summary.setText(plain(f"The checklist could not be built: {e}"))
            self.counted.emit(0)
            return
        self._fill()

    def apply_theme(self) -> None:
        """Refill: the priority column's colours are the theme's. The same row
        stays selected."""
        row = self.table.currentRow()
        self._fill()
        if 0 <= row < self.table.rowCount():
            self.table.selectRow(row)

    def _visible(self) -> list[rd.Gap]:
        return [g for g in self.gaps if self.show_dismissed.isChecked() or not g.dismissed]

    def _fill(self) -> None:
        gaps = self._visible()
        ready = rd.readiness(self.gaps)
        self.kpi.set_tiles([
            ("ready" if ok else "not ready",
             f"{rd.ANALYSIS_LABEL[a]}" + (f": {n} open" if n else ""),
             "pass" if ok else "warn") for a, (ok, n) in ready.items()] if self.gaps
            or self.main.board is not None else [])
        n_dis = sum(1 for g in self.gaps if g.dismissed)
        if self.main.board is None:
            self.summary.setText("Open a design to see what it still needs.")
        else:
            self.summary.setText(
                "FYTA fills whatever the design does not say with a default. These are the "
                "defaults in force, most important first: an analysis is ready when nothing "
                "of high or medium priority is open for it. "
                f"<b>{rd.summary_text(self.gaps)}.</b>"
                + (f" {n_dis} dismissed." if n_dis else ""))
        t = self.table
        t.setRowCount(len(gaps))
        for i, g in enumerate(gaps):
            pr = _ro(f"{_PRIORITY_GLYPH[g.priority]} {g.priority}"
                     + (" (dismissed)" if g.dismissed else ""))
            pr.setForeground(QBrush(QColor(
                _T()["fg_dim"] if g.dismissed
                else status_colour(_PRIORITY_STATUS[g.priority]))))
            pr.setData(Qt.ItemDataRole.UserRole + 1, g.id)
            t.setItem(i, 0, pr)
            t.setItem(i, 1, _ro(g.title))
            t.setItem(i, 2, _ro(", ".join(rd.ANALYSIS_LABEL[a] for a in g.affects)))
            go = QPushButton(f"Open {g.tab}")
            go.setToolTip(plain(g.action))
            go.clicked.connect(lambda _c=False, tab=g.tab, page=g.page:
                               self.goTo.emit(tab, page))
            t.setCellWidget(i, 3, go)
            dis = QPushButton("Restore" if g.dismissed else "Dismiss")
            dis.setToolTip("Put this item back on the list" if g.dismissed else
                           "I have looked at this and accept it as it is")
            dis.clicked.connect(lambda _c=False, gid=g.id, on=not g.dismissed:
                                self.set_dismissed(gid, on))
            t.setCellWidget(i, 4, dis)
        t.resizeColumnsToContents()
        t.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        if gaps:
            t.selectRow(0)
        else:
            self.detail.setText("Nothing open." if self.main.board is not None else "")
        self.counted.emit(self.open_count())

    def set_dismissed(self, gap_id: str, dismissed: bool) -> None:
        proj = self.main.project
        if proj is None:
            return
        ids: set[str] = set(proj.dismissed_gaps or ())
        if dismissed:
            ids.add(gap_id)
        else:
            ids.discard(gap_id)
        proj.dismissed_gaps = sorted(ids)
        self.dismissedChanged.emit()
        self.refresh()

    def _on_pick(self) -> None:
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return
        it = self.table.item(rows[0].row(), 0)
        gid = it.data(Qt.ItemDataRole.UserRole + 1) if it is not None else None
        g = next((x for x in self.gaps if x.id == gid), None)
        if g is None:
            return
        items = ("<br><b>Concerns:</b> " + html.escape(", ".join(g.items))) if g.items else ""
        self.detail.setText(
            f"<b>{html.escape(g.title)}</b><br>{html.escape(g.detail)}{items}<br>"
            f"<b>Affects:</b> {', '.join(rd.ANALYSIS_LABEL[a] for a in g.affects)}<br>"
            f"<b>To fix, on the {g.tab} tab:</b> {html.escape(g.action)}")
