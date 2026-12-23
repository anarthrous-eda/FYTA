# The scenario actions, run worker and per-part comparison table follow
# FYSA's fysa/viewer/whatif_tab.py (github.com/anarthrous-eda/FYSA, commit
# 4999f4b); the content is FYTA's. AGPL-3.0-or-later; see NOTICE.
"""The Scenarios tab: what-if changes to the thermal setup, each solved and
compared part by part with the design as it is (:mod:`fyta.scenarios`).

Parts, Stackup and Conditions edit either the base design or the selected
scenario. Only scenario-specific geometry lives here.
"""
from __future__ import annotations

import copy
import logging
from collections.abc import Callable

from PySide6.QtCore import QObject, Qt, QThread, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QGroupBox,
    QHeaderView,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QPushButton,
    QMessageBox,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from fyta import analysis as an
from fyta import display_units as du
from fyta.scenarios import Scenario, ScenarioResult, ViaArray, run_scenario
from fyta.thermal import materials as mt
from fyta.viewer.board_view import comparable_layers, prepare_view
from fyta.viewer.fypa_copies.table_export import TableCsvExport
from fyta.viewer.fypa_copies.theme import _T
from fyta.viewer.plain_text import plain
from fyta.viewer.sort_item import SortItem
from fyta.viewer.unit_widgets import UnitSpinBox, headers

log = logging.getLogger(__name__)

RESULT_COLS = ["Part", ("As designed", du.TEMP), ("Scenario", du.TEMP), ("Change", du.DTEMP),
               "Status", "Via share", "Model"]


class _Worker(QObject):
    """Solves a scenario; its signals are what FYPA's progress dialog
    (:mod:`fyta.viewer.fypa_copies.solve_progress`) listens to."""

    stage_changed = Signal(str)
    substage_changed = Signal(str)
    total_stages = Signal(int)
    done = Signal(object)
    failed = Signal(str)
    stopped = Signal()

    def __init__(self, board, shapes, project, scenario: Scenario,
                 base: an.Analysis | None) -> None:
        super().__init__()
        self.board, self.shapes = board, shapes
        self.project = copy.deepcopy(project)
        self.scenario = copy.deepcopy(scenario)
        self.base = base
        self.cancel = False

    def run(self) -> None:
        try:
            res = run_scenario(self.board, self.shapes, self.project, self.scenario,
                               base=self.base, progress=self.stage_changed.emit,
                               detail=self.substage_changed.emit,
                               stages=self.total_stages.emit,
                               cancelled=lambda: self.cancel)
            if self.cancel:
                raise an.Cancelled()
            # Here, before the first hover over the shown scenario.
            self.substage_changed.emit("preparing the view")
            prepare_view(res.analysis, res.base)
            if self.cancel:
                raise an.Cancelled()
        except an.Cancelled:
            self.stopped.emit()
            return
        except Exception as e:  # noqa: BLE001 - shown to the user
            log.exception("Scenario failed")
            self.failed.emit(f"{type(e).__name__}: {e}")
            return
        self.done.emit(res)


def _ro_u(v: float | None, kind: str, spec: str = ".1f") -> QTableWidgetItem:
    """A read-only number in the shown unit, sorting by that number."""
    return _ro(du.number(v, kind, spec), None if v is None else du.to_display(v, kind))


def _ro(text: str, value: float | None = None) -> QTableWidgetItem:
    it = SortItem(text)
    if value is not None:
        it.setData(Qt.ItemDataRole.UserRole, float(value))
    it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEditable)
    return it


class ScenariosTab(QWidget):
    #: A scenario was solved.
    computed = Signal()
    #: The set of solved scenarios changed (one solved, edited, deleted or
    #: cleared). Board and Temperatures follow the active result.
    resultsChanged = Signal()
    targetChanged = Signal()
    edited = Signal()
    #: A run is about to start (`_worker` is set) or its thread has finished.
    runningChanged = Signal()
    #: Stop was asked for; the run ends after the step it is on.
    stopping = Signal()
    #: How a run ended, before its results are shown: "done", "failed" or
    #: "stopped", and the error's text.
    runEnded = Signal(str, str)

    def __init__(self, window, notify: Callable[[str], None], parent=None) -> None:
        super().__init__(parent)
        self.main = window
        self.notify = notify
        self.scenarios: list[Scenario] = []
        self.results: dict[str, ScenarioResult] = {}
        self._thread: QThread | None = None
        self._worker: _Worker | None = None
        self._filling = False

        self._selected: Scenario | None = None
        outer = QVBoxLayout(self)
        actions = QHBoxLayout()
        actions.addWidget(QLabel("<b>Compare part</b>"))
        self.compare_part = QComboBox()
        self.compare_part.setMinimumWidth(110)
        self.compare_part.currentIndexChanged.connect(self.refresh_overview)
        actions.addWidget(self.compare_part)
        actions.addStretch(1)
        self.new_btn = QPushButton("New scenario…")
        self.new_btn.clicked.connect(self.ask_create)
        self.copy_btn = QPushButton("Duplicate…")
        self.copy_btn.clicked.connect(lambda: self.ask_create(duplicate=True))
        self.rename_btn = QPushButton("Rename…")
        self.rename_btn.clicked.connect(self._rename)
        self.delete_btn = QPushButton("Delete")
        self.delete_btn.clicked.connect(self._confirm_delete)
        for button in (self.new_btn, self.copy_btn, self.rename_btn, self.delete_btn):
            actions.addWidget(button)
        outer.addLayout(actions)
        split = QSplitter(Qt.Orientation.Vertical)
        outer.addWidget(split, 1)
        self.overview = QTableWidget(0, 7)
        self.overview.verticalHeader().hide()
        self.overview.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.overview.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.overview.setWordWrap(False)
        header = self.overview.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.overview.setColumnWidth(0, 175)
        self.overview.setAlternatingRowColors(True)
        self.overview.verticalHeader().setDefaultSectionSize(38)
        self.overview.currentCellChanged.connect(self._pick)
        split.addWidget(self.overview)

        self.geometry_dialog = QDialog(self)
        self.geometry_dialog.setWindowTitle("Scenario copper, vias and coins")
        geometry = QVBoxLayout(self.geometry_dialog)
        geometry.addWidget(self._build_copper())
        geometry.addWidget(self._build_vias())
        geometry.addWidget(self._build_coins())
        close = QPushButton("Done")
        close.clicked.connect(self.geometry_dialog.accept)
        geometry.addWidget(close, 0, Qt.AlignmentFlag.AlignRight)
        self.geometry_btn = QPushButton("Copper, vias and coins…")
        self.geometry_btn.clicked.connect(self.geometry_dialog.open)

        res = QWidget()
        rl = QVBoxLayout(res)
        rl.setContentsMargins(0, 6, 0, 0)
        edit = QHBoxLayout()
        self.desc = QLabel()
        self.desc.setTextFormat(Qt.TextFormat.PlainText)
        self.desc.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        edit.addWidget(self.desc, 1)
        for name in ("Conditions", "Parts", "Stackup"):
            button = QPushButton(name)
            button.clicked.connect(lambda checked=False, n=name: self.main._go_to_tab(n))
            edit.addWidget(button)
        edit.addWidget(self.geometry_btn)
        rl.addLayout(edit)
        bar = QHBoxLayout()
        self.run_btn = QPushButton("Run Scenario")
        self.run_btn.setToolTip("Solve this scenario and compare it with the design as it is")
        self.run_btn.clicked.connect(self._run_selected)
        bar.addWidget(self.run_btn)
        self.board_btn = QPushButton("Show on Board")
        self.board_btn.setToolTip("View the selected design on Board")
        self.board_btn.setEnabled(False)
        self.board_btn.clicked.connect(self._show_on_board)
        bar.addWidget(self.board_btn)
        self.compare_btn = QPushButton("Compare on Board")
        self.compare_btn.setToolTip("Swipe between the reference and scenario temperatures in 2D")
        self.compare_btn.setEnabled(False)
        self.compare_btn.clicked.connect(self._compare_on_board)
        bar.addWidget(self.compare_btn)
        self.status = QLabel("")
        self.status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        bar.addWidget(self.status, 1)
        self.table = QTableWidget(0, len(RESULT_COLS))
        self.table.setHorizontalHeaderLabels(headers(RESULT_COLS))
        self.table.verticalHeader().setVisible(False)
        self.table.setSortingEnabled(True)
        self.export = TableCsvExport(self.table, name="Scenario", numeric_cols=(1, 2, 3),
                                     file_stem=lambda: (window.design.stem if window.design
                                                        else "design"),
                                     start_dir=lambda: (str(window.design.parent)
                                                        if window.design else ""),
                                     notify=notify)
        bar.addWidget(self.export.make_button())
        self.summary = QLabel("")
        self.summary.setWordWrap(True)
        rl.addLayout(bar)
        rl.addWidget(self.summary)
        rl.addWidget(self.table, 1)
        split.addWidget(res)
        split.setSizes([240, 340])
        self.run_btn.setEnabled(False)
        for button in (self.new_btn, self.copy_btn, self.rename_btn, self.delete_btn,
                       self.geometry_btn):
            button.setEnabled(False)

    def _build_copper(self) -> QGroupBox:
        g = QGroupBox("Copper: make a layer solid copper over the whole board")
        self.copper_box = QHBoxLayout(g)
        self.fill_boxes: list[QCheckBox] = []
        return g

    def _build_vias(self) -> QGroupBox:
        g = QGroupBox("Thermal vias: an array through the board under a part's largest pad")
        v = QVBoxLayout(g)
        row = QHBoxLayout()
        self.via_part = QComboBox()
        self.via_rows = QSpinBox()
        self.via_rows.setRange(1, 20)
        self.via_rows.setValue(3)
        self.via_cols = QSpinBox()
        self.via_cols.setRange(1, 20)
        self.via_cols.setValue(3)
        self.via_pitch = UnitSpinBox(du.LENGTH, 0.3, 10, 0.1, 2)
        self.via_pitch.setValue(1.0)
        self.via_drill = UnitSpinBox(du.LENGTH, 0.1, 2.0, 0.05, 2)
        self.via_drill.setValue(0.3)
        self.via_fill = QComboBox()
        self.via_fill.addItem("empty", "")
        for name in mt.via_fills():
            self.via_fill.addItem(name, name)
        self.via_fill.setToolTip("What fills the added vias' bores: nothing (the plated wall "
                                 "alone), or a fill. Copper plated shut about triples a "
                                 "0.3 mm via's conduction")
        add = QPushButton("Add")
        add.clicked.connect(self._add_vias)
        for w in (QLabel("part"), self.via_part, QLabel("rows"), self.via_rows,
                  QLabel("cols"), self.via_cols, QLabel("pitch"), self.via_pitch,
                  QLabel("drill"), self.via_drill, QLabel("fill"), self.via_fill, add):
            row.addWidget(w)
        row.addStretch(1)
        v.addLayout(row)
        self.via_list = QListWidget()
        self.via_list.setMaximumHeight(80)
        v.addWidget(self.via_list)
        rem = QPushButton("Remove selected")
        rem.clicked.connect(self._remove_vias)
        v.addWidget(rem, 0, Qt.AlignmentFlag.AlignLeft)
        return g

    def _build_coins(self) -> QGroupBox:
        from fyta.coins import BOND_LABELS, BONDS, FIT_LABELS, FITS, KIND_LABELS, KINDS
        g = QGroupBox("Copper coins and pedestals: solid metal through the board under a part")
        v = QVBoxLayout(g)
        row = QHBoxLayout()
        self.coin_part = QComboBox()
        self.coin_kind = QComboBox()
        for k in KINDS:
            self.coin_kind.addItem(KIND_LABELS[k], k)
        self.coin_kind.setToolTip("Coin: through the whole board. Pedestal: the metal base "
                                  "rising to the part's layer, of the base's metal (set the "
                                  "metal base on the Conditions tab)")
        self.coin_fit = QComboBox()
        for f in FITS:
            self.coin_fit.addItem(FIT_LABELS[f], f)
        self.coin_fit.setToolTip("The coin's outline: the part's exposed pad (its body when it "
                                 "has none), or its body")
        self.coin_margin = UnitSpinBox(du.LENGTH, -20, 20, 0.1, 2)
        self.coin_margin.setValue(0.0)
        self.coin_margin.setToolTip("Grows (or, negative, shrinks) the outline on every side")
        self.coin_material = QComboBox()
        for name, m in mt.coin_materials().items():
            self.coin_material.addItem(f"{name} ({m.k:g} W/m·K)", name)
        self.coin_bond = QComboBox()
        for b in BONDS:
            self.coin_bond.addItem(BOND_LABELS[b], b)
        self.coin_bond.setToolTip("Bonded: plated over or soldered in, one piece with the "
                                  "board's copper. Press-fit: joined to the layers through its "
                                  "side wall's contact resistance (set on the Conditions tab "
                                  "for the design's own coins)")
        add = QPushButton("Add")
        add.clicked.connect(self._add_coin)
        for w in (self.coin_kind, QLabel("part"), self.coin_part, QLabel("outline"),
                  self.coin_fit,
                  QLabel("margin"), self.coin_margin, QLabel("metal"), self.coin_material,
                  self.coin_bond, add):
            row.addWidget(w)
        row.addStretch(1)
        v.addLayout(row)
        self.coin_list = QListWidget()
        self.coin_list.setMaximumHeight(80)
        v.addWidget(self.coin_list)
        rem = QPushButton("Remove selected")
        rem.clicked.connect(self._remove_coin)
        v.addWidget(rem, 0, Qt.AlignmentFlag.AlignLeft)
        return g

    def set_design(self, *, select_base: bool = False) -> None:
        """A window starts on the base, even for a project with saved scenarios."""
        self.stop()
        self.geometry_dialog.close()
        w = self.main
        self.scenarios = [Scenario.from_dict(d) for d in (w.project.what_ifs
                                                          if w.project else ())]
        self.results = {}
        self.status.clear()
        for b in self.fill_boxes:
            self.copper_box.removeWidget(b)
            b.deleteLater()
        self.fill_boxes = []
        if w.board is not None:
            for c in w.board.stackup.copper:
                b = QCheckBox(c.name)
                b.toggled.connect(self._on_fill)
                self.copper_box.addWidget(b)
                self.fill_boxes.append(b)
        self.compare_part.blockSignals(True)
        self.compare_part.clear()
        self.compare_part.blockSignals(False)
        self._select(None if select_base or not self.scenarios else self.scenarios[0])
        self.resultsChanged.emit()

    def current(self) -> Scenario | None:
        return self._selected

    def select(self, sid: str | None) -> None:
        self._select(next((s for s in self.scenarios if s.id == sid), None))

    def _pick(self, row: int, _col: int, previous: int, _old_col: int) -> None:
        if row >= 0 and row != previous:
            self._select(self.scenarios[row - 1] if row else None)

    def _select(self, s: Scenario | None) -> None:
        # Placement edits belong to the project. Honour Cancel in its unsaved edits dialog.
        editor = getattr(self.main, "editor", None)
        if s is not None and editor is not None and editor.active:
            editor.set_active(False)
            if editor.active:
                s = None
        self._selected = s
        if self._thread is None:
            self.status.clear()
        self.refresh_overview()
        self._update_controls()
        self.targetChanged.emit()

    def _update_controls(self) -> None:
        s = self.current()
        active = s is not None
        loaded = self.main.board is not None
        self.new_btn.setEnabled(loaded)
        for button in (self.rename_btn, self.delete_btn, self.copy_btn, self.geometry_btn):
            button.setEnabled(active)
        self.run_btn.setText("Run Scenario" if active else "Run")
        self.run_btn.setEnabled(loaded and self._thread is None
                                and getattr(self.main, "_solve_thread", None) is None)
        self.run_btn.setToolTip("Solve this scenario and compare with the base design"
                                if active else "Run the base design")
        self.desc.setText(plain(s.name if s else "Base design"))
        self.desc.setToolTip(plain(s.describe() if s else ""))
        if s:
            self.geometry_dialog.setWindowTitle(f"{s.name} · Copper, vias and coins")
            self._filling = True
            for b in self.fill_boxes:
                b.setChecked(b.text() in s.filled_layers)
            names = [p.designator for p in self.main.parts
                     if p.dissipates or p.designator in s.parts]
            for combo in (self.via_part, self.coin_part):
                part = combo.currentText()
                combo.clear()
                combo.addItems(names)
                combo.setCurrentText(part)
            self._fill_vias(s)
            self._fill_coins(s)
            self._filling = False
        self._show_result(self.results.get(s.id) if s else None)

    def _base_analysis(self):
        if self.main.analysis is not None and not self.main._stale:
            return self.main.analysis
        return next((r.base for r in self.results.values()), None)

    def refresh_overview(self) -> None:
        """Pin the base and compare the same physical temperature for the chosen part."""
        base = self._base_analysis()
        parts = dict.fromkeys(r.designator for r in base.part_rows) if base else {}
        for result in self.results.values():
            parts.update(dict.fromkeys(r.designator for r in result.analysis.part_rows))
        parts.update(dict.fromkeys(p.designator for p in self.main.parts if p.dissipates))
        combo = self.compare_part
        keep = combo.currentText()
        combo.blockSignals(True)
        combo.clear()
        combo.addItems(list(parts))
        combo.setCurrentText(keep)
        combo.blockSignals(False)
        des = combo.currentText()

        def reading(analysis):
            if analysis is None:
                return None
            return next((r for r in analysis.part_rows if r.designator == des), None)

        before = reading(base)
        table = self.overview
        table.blockSignals(True)
        table.setHorizontalHeaderLabels(headers([
            "Design", "Changes from base", ("Temperature", du.TEMP), ("ΔT", du.DTEMP),
            ("Margin", du.DTEMP), "Budget", "Status"]))
        table.setRowCount(1 + len(self.scenarios))
        for row, s in enumerate([None, *self.scenarios]):
            result = self.results.get(s.id) if s else None
            analysis = base if s is None else (result.analysis if result else None)
            r = reading(analysis)
            summary = " · ".join(s.changes()) if s else ""
            values = [s.name if s else "Base design", summary or "—",
                      "—", "—", "—", "—", "Not run" if analysis is None else "—"]
            if r is not None:
                tj = r.t_junction_c
                value = tj if tj is not None else r.t_board_c
                values[2] = ("Tj   " if tj is not None else "Board   ") + du.number(
                    value, du.TEMP, ".1f")
                if s and before is not None and (before.t_junction_c is None) == (tj is None):
                    ref = before.t_board_c if tj is None else before.t_junction_c
                    values[3] = du.number(value - ref, du.DTEMP, "+.1f")
                if tj is not None and r.tj_max_c is not None:
                    values[4] = du.number(r.tj_max_c - tj, du.DTEMP, "+.1f")
                if r.budget_used is not None:
                    values[5] = f"{r.budget_used:.1%}"
                values[6] = r.status.capitalize()
            for col, text in enumerate(values):
                item = _ro(text)
                item.setToolTip(plain(text))
                if col == 6 and r:
                    tone = {an.FAIL: "err", an.WARN: "warn", an.PASS: "ok"}.get(r.status)
                    if tone:
                        item.setForeground(QColor(_T()[tone]))
                if col in (0, 2):
                    font = item.font()
                    font.setBold(True)
                    item.setFont(font)
                if col in (2, 3, 4, 5):
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                table.setItem(row, col, item)
        selected = self.current()
        table.setCurrentCell(1 + self.scenarios.index(selected) if selected else 0, 0)
        table.blockSignals(False)

    def _save(self, s: Scenario | None = None) -> None:
        w = self.main
        if w.project is not None:
            w.project.what_ifs = [x.to_dict() for x in self.scenarios]
            w._save_project()
        if s is not None:
            if self._worker and self._worker.scenario.id == s.id:
                self.stop()
            if self.results.pop(s.id, None) is not None:
                self.resultsChanged.emit()
            if self._thread is None:
                self.status.clear()
            self.refresh_overview()
            self._update_controls()
            self.edited.emit()

    def _fill_vias(self, s: Scenario) -> None:
        self.via_list.clear()
        for v in s.via_arrays:
            self.via_list.addItem(v.describe())

    def _fill_coins(self, s: Scenario) -> None:
        from fyta.coins import Coin
        self.coin_list.clear()
        for c in s.coins:
            self.coin_list.addItem(Coin.from_dict(c).describe())

    # --- edits ---------------------------------------------------------------------------

    def _on_fill(self, _on: bool) -> None:
        s = self.current()
        if s is None or self._filling:
            return
        s.filled_layers = [b.text() for b in self.fill_boxes if b.isChecked()]
        self._save(s)

    def add_vias(self, array: ViaArray) -> None:
        s = self.current()
        if s is None:
            return
        s.via_arrays.append(array)
        self._save(s)

    def _add_vias(self) -> None:
        des = self.via_part.currentText()
        if not des:
            self.notify("Give a part a power first: vias go under a part.")
            return
        self.add_vias(ViaArray(des, self.via_rows.value(), self.via_cols.value(),
                               self.via_pitch.value(), self.via_drill.value(),
                               str(self.via_fill.currentData() or "")))

    def _remove_vias(self) -> None:
        s = self.current()
        row = self.via_list.currentRow()
        if s is None or not 0 <= row < len(s.via_arrays):
            return
        del s.via_arrays[row]
        self._save(s)

    def add_coin(self, coin: dict) -> None:
        s = self.current()
        if s is None:
            return
        s.coins.append(dict(coin))
        self._save(s)

    def _add_coin(self) -> None:
        from fyta.coins import Coin
        s = self.current()
        des = self.coin_part.currentText()
        if s is None:
            return
        if not des:
            self.notify("Give a part a power first: a coin goes under a part.")
            return
        kind = str(self.coin_kind.currentData())
        coin = Coin(name=f"{'Pedestal' if kind == 'pedestal' else 'Coin'} under {des}",
                    designator=des, kind=kind,
                    fit=str(self.coin_fit.currentData()),
                    margin_mm=float(self.coin_margin.value()),
                    material=str(self.coin_material.currentData()),
                    bond=str(self.coin_bond.currentData()))
        self.add_coin(coin.to_dict())

    def _remove_coin(self) -> None:
        s = self.current()
        row = self.coin_list.currentRow()
        if s is None or not 0 <= row < len(s.coins):
            return
        del s.coins[row]
        self._save(s)

    # --- the list ----------------------------------------------------------------------

    def _ask_name(self, title: str, initial: str, old: Scenario | None = None) -> str:
        name, ok = QInputDialog.getText(self, title, "Scenario name", text=initial)
        if not ok or not name.strip():
            return ""
        name = name.strip()
        if name.casefold() == "base design" or any(
                s is not old and s.name.casefold() == name.casefold() for s in self.scenarios):
            self.notify("Choose a unique scenario name.")
            return ""
        return name

    def ask_create(self, *, duplicate: bool = False) -> None:
        old = self.current() if duplicate else None
        title = "Duplicate scenario" if old else "New scenario"
        initial = f"{old.name} (copy)" if old else f"Scenario {len(self.scenarios) + 1}"
        name = self._ask_name(title, initial)
        if name:
            if old:
                self._duplicate(name)
            else:
                self.new_scenario(name)
            if self.main.tabs.currentWidget() is self:
                self.main._go_to_tab("Parts" if old else "Conditions")

    def new_scenario(self, name: str | None = None) -> Scenario:
        s = Scenario(name=name or f"Scenario {len(self.scenarios) + 1}")
        self.scenarios.append(s)
        self._save()
        self._select(s)
        return s

    def _duplicate(self, name: str | None = None) -> None:
        s = self.current()
        if s is None:
            return
        d = copy.deepcopy(s.to_dict())
        d.pop("id")
        d["name"] = name or s.name + " (copy)"
        new = Scenario.from_dict(d)
        self.scenarios.append(new)
        self._save()
        self._select(new)

    def _rename(self) -> None:
        s = self.current()
        if s is None:
            return
        name = self._ask_name("Rename scenario", s.name, s)
        if name:
            s.name = name
            self._save()
            if s.id in self.results:
                self.results[s.id].scenario.name = name
                self.resultsChanged.emit()
            self._select(s)

    def _confirm_delete(self) -> None:
        s = self.current()
        if s and QMessageBox.question(self, "Delete scenario", plain(f"Delete “{s.name}”?"),
                                      QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                      QMessageBox.StandardButton.No) == QMessageBox.StandardButton.Yes:
            self._delete()

    def _delete(self) -> None:
        s = self.current()
        if s is None:
            return
        if self._worker and self._worker.scenario.id == s.id:
            self.stop()
        self.scenarios.remove(s)
        self._selected = None
        if self.results.pop(s.id, None) is not None:
            self.resultsChanged.emit()
        self._save()
        self._select(None)

    def _run_selected(self) -> None:
        if self.current() is not None:
            self.run()
        else:
            self.main.run()

    # --- running -------------------------------------------------------------------------

    def run(self) -> None:
        s = self.current()
        w = self.main
        if (s is None or w.board is None or w.copper is None or self._thread is not None
                or getattr(w, "_solve_thread", None) is not None):
            return
        base = self._base_analysis()
        self.status.setText("Solving the base design first…" if base is None else
                            "Solving…")
        thread = QThread(self)
        worker = _Worker(w.board, w.copper.shapes, w.project, s, base)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        # Bound methods of this widget, never lambdas: Qt runs a lambda slot in
        # the worker's thread (FYSA's lesson).
        worker.stage_changed.connect(self._on_progress)
        worker.done.connect(self._on_done)
        worker.failed.connect(self._on_failed)
        worker.stopped.connect(self._on_stopped)
        for sig in (worker.done, worker.failed, worker.stopped):
            sig.connect(thread.quit)
        thread.finished.connect(self._on_finished)
        self._thread, self._worker = thread, worker
        self.run_btn.setEnabled(False)
        self.runningChanged.emit()
        thread.start()

    def stop(self) -> None:
        if self._worker is not None:
            self._worker.cancel = True
            self.status.setText("Stopping…")
            self.stopping.emit()

    def wait(self, timeout_s: float = 600.0) -> bool:
        import time

        from PySide6.QtWidgets import QApplication
        end = time.monotonic() + timeout_s
        while self._thread is not None and time.monotonic() < end:
            QApplication.processEvents()
            time.sleep(0.01)
        return self._thread is None

    def _on_progress(self, msg: str) -> None:
        if self._worker is not None and not self._worker.cancel:
            self.status.setText(plain(msg))

    def _on_failed(self, msg: str) -> None:
        self.status.setText(plain(f"Scenario failed: {msg}"))
        self.runEnded.emit("failed", msg)

    def _on_stopped(self) -> None:
        self.status.setText("Stopped.")
        self.runEnded.emit("stopped", "")

    def _on_finished(self) -> None:
        if self._thread is not None:
            self._thread.deleteLater()
        if self._worker is not None:
            self._worker.deleteLater()
        self._thread = self._worker = None
        self._update_controls()
        self.runningChanged.emit()

    def _on_done(self, res: ScenarioResult) -> None:
        # The worker solves a copy. Stop, a setup change or deleting the
        # scenario can overtake a result queued for the window.
        # A rename alone leaves the inputs of this run unchanged.
        saved = next((s for s in self.scenarios if s.id == res.scenario.id), None)
        if saved:
            res.scenario.name = saved.name
        if (self._worker is None or self._worker.cancel or self._worker.board is not self.main.board
                or saved != res.scenario):
            self._on_stopped()
            return
        self.runEnded.emit("done", "")
        self.results[res.scenario.id] = res
        self.status.setText("Done.")
        self.refresh_overview()
        self.computed.emit()
        self.resultsChanged.emit()
        cur = self.current()
        if cur is not None and cur.id == res.scenario.id:
            self._show_result(res)

    def current_results(self) -> list[ScenarioResult]:
        """The solved scenarios that still match their saved settings."""
        return [self.results[s.id] for s in self.scenarios if s.id in self.results]

    def clear_results(self) -> None:
        """The design's setup changed: every comparison is out of date."""
        self.stop()
        had = bool(self.results)
        self.results.clear()
        self.refresh_overview()
        self._show_result(None)
        if had:
            self.resultsChanged.emit()

    def _show_on_board(self) -> None:
        s = self.current()
        if s is not None and s.id in self.results:
            self.main.show_scenario_on_board(s.id)
        else:
            self.main.tabs.setCurrentWidget(self.main.board_page)

    def can_compare(self) -> bool:
        s = self.current()
        res = self.results.get(s.id) if s else None
        return res is not None and comparable_layers(res.analysis, res.base)

    def _compare_on_board(self) -> None:
        s = self.current()
        if s is not None and s.id in self.results:
            self.main.show_scenario_on_board(s.id, compare=True)

    def units_changed(self) -> None:
        """Show the scenario and its result in the new units."""
        self.table.setHorizontalHeaderLabels(headers(RESULT_COLS))
        self.refresh_overview()
        self._update_controls()

    def _show_result(self, res: ScenarioResult | None) -> None:
        t = self.table
        t.setSortingEnabled(False)
        self.board_btn.setEnabled(self.main.board is not None)
        self.compare_btn.setEnabled(res is not None and self.can_compare())
        if res is None:
            t.setRowCount(0)
            self.summary.setText("Run Scenario to compare each part with the base design."
                                 if self.current() else "")
            t.setSortingEnabled(True)
            return
        self.summary.setText(plain(res.summary()))
        t.setRowCount(len(res.rows))
        for i, r in enumerate(res.rows):
            t.setItem(i, 0, _ro(r.designator))
            t.setItem(i, 1, _ro_u(r.base_t_c, du.TEMP))
            t.setItem(i, 2, _ro_u(r.t_c, du.TEMP))
            t.setItem(i, 3, _ro_u(r.delta_k, du.DTEMP, "+.1f"))
            t.setItem(i, 4, _ro(f"{r.base_status} → {r.status}"))
            vs = ("" if r.via_share is None else
                  f"{100 * (r.base_via_share or 0):.0f} → {100 * r.via_share:.0f} %")
            t.setItem(i, 5, _ro(vs))
            t.setItem(i, 6, _ro(r.level))
        t.setSortingEnabled(True)
        t.sortItems(2, Qt.SortOrder.DescendingOrder)
        t.resizeColumnsToContents()
