"""The SETUP tabs: Parts, Stackup and Conditions.

Every edit is written to the project file beside the design straight away
(the window's ``save``) and marks the results out of date. A value the user
did not enter shows what FYTA will use and where it comes from (a design
parameter, the package library, a footprint guess) in grey italics; typing
over it makes it the user's, and clearing the cell gives it back to the
design or library.
"""
from __future__ import annotations

import html
import logging
from collections.abc import Callable
from typing import TypedDict

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QGuiApplication, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMenu,
    QPushButton,
    QSplitter,
    QStyledItemDelegate,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from fyta import display_units as du
from fyta.coins import BOND_LABELS, BONDS, FIT_LABELS, FITS, KIND_LABELS, KINDS
from fyta.importers import part_data as pd
from fyta.importers.altium.extract import STACK_PLY_COPPER
from fyta.importers.tables import WORKBOOK_SUFFIXES, parse_text
from fyta.parts import (
    FROM_USER,
    POWER_SIMPLE,
    POWER_SINKS,
    PartSetup,
    ResolvedPart,
    Sink,
    parse_quantity,
    resolve_parts,
    sinks_power,
)
from fyta.cfd.quality import AIR_QUALITIES, DRAFT_GUIDANCE
from fyta.scenarios import scenario_board, scenario_part_setups
from fyta.settings import (
    FILL_MODE_LABELS,
    FILL_MODES,
    FILL_NONE,
    MESH_QUALITIES,
    MESH_QUALITY_LABELS,
    ThermalSettings,
)
from fyta.thermal import materials as mt
from fyta.viewer.fypa_copies.table_export import TableCsvExport
from fyta.viewer.fypa_copies.table_filter import TableColumnFilter
from fyta.viewer.fypa_copies.theme import _T
from fyta.viewer.live_theme import themed_style
from fyta.viewer.page_list import PAGE_ROLE, STATUS_ROLE, PagedTab  # noqa: F401 (re-exported)
from fyta.viewer.fypa_copies.widgets import HelpBadge
from fyta.viewer.prefs import add_ic_designators_listener, ic_designator_matcher
from fyta.viewer.scenario_setup import (
    editing,
    editing_settings,
    mark_cell,
    mark_field,
    part_text,
    part_value,
)
from fyta.viewer.sort_item import SortItem
from fyta.viewer.fypa_heat import CopperHeatRow
from fyta.viewer.plain_text import plain
from fyta.viewer.spread_widgets import SpreadFields
from fyta.viewer.stackup_view import (
    ASYM_KEY,
    ASYM_ROLE,
    CHOICE_ROLE,
    CHOOSABLE_ROLE,
    DEFAULT_ROLE,
    EDITED_ROLE,
    KIND_ROLE,
    THICK_ROLE,
    CrossSection,
    DrawnPly,
    KindKey,
    PlyTable,
    StackupDelegate,
)
from fyta.viewer.toggle_switch import ToggleSwitch
from fyta.viewer.unit_widgets import UNIT_ROLE, UnitSpinBox, headers, item_si, unit_item

log = logging.getLogger(__name__)

_USER_TIP = "Entered by you (saved in the project file). Clear the cell to use the design's " \
            "or the library's value."


def _ro(text: str, number: float | None = None) -> QTableWidgetItem:
    it = SortItem(text)
    if number is not None:
        it.setData(Qt.ItemDataRole.UserRole, float(number))
    it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEditable)
    return it


def _header_tip(table: QTableWidget, col: int, tip: str) -> None:
    it = table.horizontalHeaderItem(col)
    if it is not None:
        it.setToolTip(plain(tip))


def _fmt(v: float | None, spec: str) -> str:
    return "" if v is None else format(v, spec)


def _unit_text(v: float, kind: str) -> str:
    from fyta.viewer.unit_widgets import text
    return text(v, kind)


class _ComboDelegate(QStyledItemDelegate):
    """A drop-down editor for a column: *choices()* gives ``(label, value)``
    pairs; the cell's text is the label."""

    def __init__(self, choices: Callable[[int], list[str]], parent=None) -> None:
        super().__init__(parent)
        self._choices = choices

    def createEditor(self, parent, option, index):  # noqa: N802 - Qt override
        c = QComboBox(parent)
        c.addItems(self._choices(index.row()))
        return c

    def setEditorData(self, editor, index) -> None:  # noqa: N802 - Qt override
        i = editor.findText(index.data() or "")
        editor.setCurrentIndex(max(i, 0))

    def setModelData(self, editor, model, index) -> None:  # noqa: N802 - Qt override
        model.setData(index, editor.currentText())


# --- Parts ------------------------------------------------------------------------

class PartsTab(QWidget):
    """Each part's power and package model, and the supply rails of the
    selected part."""

    #: The user changed a part's setup (the window saves and re-resolves).
    changed = Signal()
    #: A part was double-clicked: show it on the board.
    partPicked = Signal(str)
    #: The Auto Setup button.
    autoSetupRequested = Signal()
    #: The Import button: ask for a file of part data.
    importRequested = Signal()

    #: A ``(name, kind)`` heading carries the shown unit (unit_widgets.headers).
    COLS = ["Part", "Part number", "Footprint", "Side", "Simple", "Power (W)", "Package",
            ("θJC", du.TRES), ("θJB", du.TRES), ("θJC bot", du.TRES), ("Tj max", du.TEMP),
            "Heatsink", "Exclude", "Sources", "Notes"]
    (C_DES, C_PN, C_FP, C_SIDE, C_SIMPLE, C_P, C_PKG, C_JC, C_JB, C_JCB, C_TJ, C_HS, C_EX,
     C_SRC, C_NOTE) = range(15)
    _FIELD = {C_P: ("power_w", "W"), C_JC: ("theta_jc", "C/W"), C_JB: ("theta_jb", "C/W"),
              C_JCB: ("theta_jc_bot", "C/W"), C_TJ: ("tj_max_c", "C")}
    _NUMERIC = (C_P, C_JC, C_JB, C_JCB, C_TJ)
    SCENARIO_COLUMNS = {**{k: c for c, (k, _) in _FIELD.items()}, "package": C_PKG,
                        "excluded": C_EX, "power_mode": C_SIMPLE, "heatsink": C_HS,
                        "part_number": C_PN}
    #: The columns shown in the chosen units, and their kind.
    _KIND = {C_JC: du.TRES, C_JB: du.TRES, C_JCB: du.TRES, C_TJ: du.TEMP}
    #: What a block pasted without headings puts in each column it lands on.
    _PASTE = {C_DES: pd.DESIGNATOR, C_PN: pd.PART_NUMBER, C_P: pd.POWER_W, C_PKG: pd.PKG, C_JC: "theta_jc",
              C_JB: "theta_jb", C_JCB: "theta_jc_bot", C_TJ: "tj_max_c", C_EX: pd.EXCLUDED}
    #: Files that can be dropped on the tab.
    _DROP_SUFFIXES = (".csv", ".tsv", ".txt", ".fyheat", *WORKBOOK_SUFFIXES)

    SINK_COLS = ["Rail (net)", "Pins", "Voltage (V)", "Current (A)", "Output", "Power (W)",
                 "Where from"]
    S_NET, S_PINS, S_V, S_I, S_OUT, S_P, S_NOTE = range(7)

    def __init__(self, window, notify: Callable[[str], None], parent=None) -> None:
        super().__init__(parent)
        self.main = window
        self._filling = False
        self._sink_part: str | None = None
        lay = QVBoxLayout(self)
        bar = QHBoxLayout()
        self.auto_btn = QPushButton("Auto Setup…")
        self.auto_btn.setToolTip("Find each part's supply rails, their voltages and worst-case "
                                 "currents, and its thermal values, from the design and a "
                                 "folder of data sheets. You review the suggestions first.")
        self.auto_btn.clicked.connect(self.autoSetupRequested)
        bar.addWidget(self.auto_btn)
        self.import_btn = QPushButton("Import…")
        self.import_btn.setToolTip(
            "Read each part's power, supply rails and package values from a spreadsheet "
            "or a CSV file (also File > Import > Part Data…). You review the values first. "
            "A block copied from a spreadsheet can be pasted straight into the table "
            "(Ctrl+V), and a file dropped on it.")
        self.import_btn.clicked.connect(self.importRequested)
        bar.addWidget(self.import_btn)
        self.sink_btn = QPushButton("Heatsink…")
        self.sink_btn.setToolTip("Add, change or remove the selected part's heatsink: its "
                                 "rating or its fins, the interface, how it is mounted")
        self.sink_btn.clicked.connect(self._on_heatsink)
        bar.addWidget(self.sink_btn)
        self.only_hot = QCheckBox("Parts with power only")
        self.only_hot.toggled.connect(self._apply_filter)
        bar.addWidget(self.only_hot)
        self.only_ics = QCheckBox("ICs only")
        self.only_ics.setToolTip("Show only the parts whose designator marks an IC (U?, IC? "
                                 "by default; change the list in Settings)")
        self.only_ics.toggled.connect(self._apply_filter)
        bar.addWidget(self.only_ics)
        self._is_ic = ic_designator_matcher()
        add_ic_designators_listener(self._on_ic_designators_changed)
        bar.addStretch(1)
        self.summary = QLabel("")
        bar.addWidget(self.summary)
        lay.addLayout(bar)
        #: The spread power (the window writes it: FytaWindow.set_spread).
        self.spread = SpreadFields(compact=True)
        self.spread.edited.connect(self._set_spread)
        lay.addWidget(self.spread)
        #: The copper heating from FYPA (the window writes it).
        self.copper_heat = CopperHeatRow()
        self.copper_heat.toggled.connect(lambda on: self.main.set_copper_heat_on(on))
        self.copper_heat.removeRequested.connect(lambda: self.main.remove_copper_heat())
        lay.addWidget(self.copper_heat)
        split = QSplitter(Qt.Orientation.Vertical)
        lay.addWidget(split, 1)
        top = QWidget()
        tl = QVBoxLayout(top)
        tl.setContentsMargins(0, 0, 0, 0)
        self.table = QTableWidget(0, len(self.COLS))
        self.table.setHorizontalHeaderLabels(headers(self.COLS))
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        _header_tip(self.table, self.C_HS,
            "The part's heatsink, if it has one. Double-click (or select the part and press "
            "Heatsink…) to add, change or remove one.")
        _header_tip(self.table, self.C_PN,
            "The manufacturer part number: from the design's parameters named in Settings > "
            "Import heading names > Part number (first match wins), or typed or imported "
            "here.")
        _header_tip(self.table, self.C_SIMPLE,
            "Ticked: the part's power is one figure (the Power column). Unticked: it is the "
            "sum over its supply rails, edited below.")
        self.filter = TableColumnFilter(self.table, numeric_cols=self._NUMERIC,
                                        skip_cols=(self.C_EX, self.C_SIMPLE))
        self.filter.changed.connect(self._apply_filter)
        # Click a header to sort by it; no column is sorted until one is clicked,
        # so the rows start in their own order.
        self.table.horizontalHeader().setSortIndicator(-1, Qt.SortOrder.AscendingOrder)
        self.table.setSortingEnabled(True)
        self.table.setItemDelegateForColumn(
            self.C_PKG, _ComboDelegate(lambda _r: ["", *mt.packages()], self.table))
        self.table.itemChanged.connect(self._on_edit)
        self.table.cellDoubleClicked.connect(self._on_double)
        self.table.itemSelectionChanged.connect(self._on_select)
        paste = QShortcut(QKeySequence(QKeySequence.StandardKey.Paste), self.table)
        paste.setContext(Qt.ShortcutContext.WidgetShortcut)
        paste.activated.connect(self.paste_clipboard)
        self.table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._on_table_menu)
        self.setAcceptDrops(True)
        # Above the table and at its right, as FYPA's tables: clear the column
        # filters, how many rows are shown, and Export table.
        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(self.filter.make_clear_button())
        self.count = QLabel("")
        themed_style(self.count, lambda t: f"QLabel {{ color: {t['fg_muted']}; }}")
        row.addWidget(self.count)
        self.export = TableCsvExport(
            self.table, name="Parts", numeric_cols=self._NUMERIC,
            file_stem=lambda: window.design.stem if window.design else "design",
            start_dir=lambda: str(window.design.parent) if window.design else "",
            notify=notify)
        row.addWidget(self.export.make_button())
        tl.addLayout(row)
        tl.addWidget(self.table, 1)
        split.addWidget(top)

        self.sink_box = QGroupBox("Supply rails")
        sl = QVBoxLayout(self.sink_box)
        self.sink_info = QLabel("Select a part above to see or edit its supply rails.")
        self.sink_info.setWordWrap(True)
        sl.addWidget(self.sink_info)
        self.sinks = QTableWidget(0, len(self.SINK_COLS))
        self.sinks.setHorizontalHeaderLabels(self.SINK_COLS)
        self.sinks.verticalHeader().setVisible(False)
        self.sinks.horizontalHeader().setSectionResizeMode(self.S_NOTE,
                                                           QHeaderView.ResizeMode.Stretch)
        _header_tip(self.sinks, self.S_OUT,
            "An output the part feeds (a regulator's output rail): its power leaves the part, "
            "so it is subtracted.")
        _header_tip(self.sinks, self.S_I,
            "The worst-case current it draws from this rail: 0.012, 12mA or 12 mA.")
        self.sinks.itemChanged.connect(self._on_sink_edit)
        sl.addWidget(self.sinks, 1)
        sb = QHBoxLayout()
        self.add_sink = QPushButton("Add Rail")
        self.add_sink.clicked.connect(self._on_add_sink)
        self.del_sink = QPushButton("Remove Rail")
        self.del_sink.clicked.connect(self._on_del_sink)
        self.find_sinks = QPushButton("Find Supply Pins")
        self.find_sinks.setToolTip("Add each rail the part has a supply pin on "
                                   "(VCC, VDD, VS ...), with the rail's voltage from its name.")
        self.find_sinks.clicked.connect(self._on_find_sinks)
        for b in (self.add_sink, self.del_sink, self.find_sinks):
            sb.addWidget(b)
        sb.addStretch(1)
        self.sink_total = QLabel("")
        sb.addWidget(self.sink_total)
        sl.addLayout(sb)
        split.addWidget(self.sink_box)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 1)
        self._show_sinks(None)

    # --- the parts table ---------------------------------------------------------

    def fill(self, parts: list[ResolvedPart]) -> None:
        self._filling = True
        scenario = editing(self.main)
        selected = self.selected_part()
        current = self.table.currentColumn()
        self._base_parts = {p.designator: p for p in parts}
        if scenario is not None:
            parts = resolve_parts(self.main.board,
                                  scenario_part_setups(self.main.project.parts, scenario))
        self._parts = {p.designator: p for p in parts}
        self.auto_btn.setVisible(scenario is None)
        self.import_btn.setVisible(scenario is None)
        self.copper_heat.setEnabled(scenario is None)
        self.setAcceptDrops(scenario is None)
        t = self.table
        t.setHorizontalHeaderLabels(headers(self.COLS))
        t.setSortingEnabled(False)
        t.setRowCount(len(parts))
        dim = QBrush(QColor(_T()["fg_dim"]))
        for r, p in enumerate(parts):
            t.setItem(r, self.C_DES, _ro(p.designator))
            # Plain whatever its source (like the footprint): the design's
            # part number is normally simply right, not a stand-in to check.
            pn = SortItem(p.part_number)
            pn.setToolTip(plain(_USER_TIP if p.part_number_from == FROM_USER else
                          f"From the {p.part_number_from}. Type another to use it instead."
                          if p.part_number_from else "None found in the design: type one."))
            t.setItem(r, self.C_PN, pn)
            t.setItem(r, self.C_FP, _ro(p.footprint))
            t.setItem(r, self.C_SIDE, _ro(p.side + ("" if p.fitted else " (not fitted)")))
            simple = SortItem("")
            simple.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled
                            | Qt.ItemFlag.ItemIsSelectable)
            simple.setCheckState(Qt.CheckState.Checked if p.power_mode == POWER_SIMPLE
                                 else Qt.CheckState.Unchecked)
            simple.setToolTip("Ticked: one power figure. Unticked: the sum over its supply "
                              "rails (below).")
            t.setItem(r, self.C_SIMPLE, simple)
            for c, value, origin, spec in (
                    (self.C_P, p.power_w, p.power_from, ".4g"),
                    (self.C_JC, p.theta_jc, p.theta_jc_from, ".3g"),
                    (self.C_JB, p.theta_jb, p.theta_jb_from, ".3g"),
                    (self.C_JCB, p.theta_jc_bot, p.theta_jc_bot_from, ".3g"),
                    (self.C_TJ, p.tj_max_c, p.tj_max_from, ".0f")):
                kind = self._KIND.get(c)
                if kind is not None:
                    self._value_item(r, c, du.number(value, kind, spec),
                                     None if value is None else du.to_display(value, kind),
                                     origin, dim)
                else:
                    self._value_item(r, c, _fmt(value, spec), value, origin, dim)
            if p.power_mode == POWER_SINKS:
                it = t.item(r, self.C_P)
                if it is not None:
                    it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEditable)
                    n = len(p.sinks)
                    it.setToolTip(plain(f"The sum over its {n} supply rail(s) (below). Tick Simple "
                                  "to enter one figure instead."
                                  + ("\n\nNot known: " + "; ".join(p.sink_problems)
                                     if p.sink_problems else "")))
                    if p.power_w is None:
                        it.setText("?")
            self._value_item(r, self.C_PKG, p.package.name if p.package else "", None,
                             p.package_from, dim)
            pkg_item = t.item(r, self.C_PKG)
            if p.package is not None and pkg_item is not None:
                pkg_item.setToolTip(plain(f"{pkg_item.toolTip()}\n\nLibrary entry: "
                                    f"{p.package.example_part}, {p.package.source}"))
            self._evidence_tips(r, p)
            hs = _ro(p.heatsink.describe() if p.heatsink is not None else "")
            hs.setToolTip("Double-click to add, change or remove its heatsink")
            t.setItem(r, self.C_HS, hs)
            ex = SortItem("")
            ex.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled
                        | Qt.ItemFlag.ItemIsSelectable)
            ex.setCheckState(Qt.CheckState.Checked if p.excluded else Qt.CheckState.Unchecked)
            ex.setToolTip("Leave this part out of the model (its power is ignored)")
            t.setItem(r, self.C_EX, ex)
            src = sorted({o for o in (p.power_from, p.package_from, p.theta_jb_from,
                                      p.tj_max_from) if o})
            t.setItem(r, self.C_SRC, _ro(", ".join(src)))
            t.setItem(r, self.C_NOTE, _ro("; ".join(p.notes + p.sink_problems)))
            if scenario is not None:
                base = self._base_parts.get(p.designator)
                for key, col in self.SCENARIO_COLUMNS.items():
                    cell = t.item(r, col)
                    if cell is None:
                        continue
                    if key in scenario.parts.get(p.designator, {}):
                        mark_cell(cell, part_text(key, part_value(base, key)))
                    elif cell.toolTip() == _USER_TIP:
                        cell.setToolTip("Inherited from the base design")
        t.setSortingEnabled(True)
        if selected:
            self.focus_part(selected, current)
        t.resizeColumnsToContents()
        t.horizontalHeader().setSectionResizeMode(self.C_NOTE, QHeaderView.ResizeMode.Stretch)
        self._filling = False
        self.show_summary(parts)
        self._apply_filter()
        self._show_sinks(self._sink_part)

    def focus_part(self, des: str, column: int, *, reveal: bool = False) -> None:
        for r in range(self.table.rowCount()):
            it = self.table.item(r, self.C_DES)
            if it is not None and it.text() == des:
                if reveal and self.table.isRowHidden(r):
                    self.only_hot.setChecked(False)
                    self.only_ics.setChecked(False)
                    self.filter.clear_all()
                self.table.setCurrentCell(r, max(0, column))
                return

    def _set_spread(self, values: dict) -> None:
        scenario = editing(self.main)
        if scenario is None:
            self.main.set_spread(values)
            return
        base = ThermalSettings.from_dict(self.main.project.thermal_settings)
        scenario.update_conditions(base, values)
        self.show_summary()
        self.main.scenarios_tab._save(scenario)

    def show_summary(self, parts: list[ResolvedPart] | None = None) -> None:
        """The parts' power in all, the spread power, the copper heating and
        their sum, and the spread fields and copper heating row as the project
        has them."""
        if parts is None:
            parts = getattr(self.main, "parts", []) or []
        project = getattr(self.main, "project", None)
        scenario = editing(self.main)
        settings = editing_settings(self.main) if project is not None else None
        if scenario is not None:
            parts = list(self._parts.values())
        for key, field in (("spread_power_w", self.spread.power),
                           ("spread_region", self.spread.region),
                           ("spread_sides", self.spread.sides)):
            mark_field(field, scenario is not None and key in scenario.conditions)
        self.spread.set_settings(settings)
        hot = sum(1 for p in parts if p.dissipates)
        total = sum(p.power_w or 0.0 for p in parts if p.dissipates)
        spread = settings.spread_power_w if settings is not None else 0.0
        if scenario is not None:
            total *= scenario.power_scale
            spread *= scenario.power_scale
        entry = getattr(project, "copper_heat", None)
        if scenario and entry and scenario.power_scale != 1:
            # Copper losses scale as current squared, as in run_analysis.
            entry = dict(entry)
            for key in ("planes_w", "vias_w"):
                entry[key] = (entry.get(key) or 0.0) * scenario.power_scale ** 2
        self.copper_heat.set_entry(entry)
        copper = self.copper_heat.total_w(entry)
        text = f"{du.plural(hot, 'part')} {'dissipates' if hot == 1 else 'dissipate'} " \
            f"{total:.3g} W"
        extra = (f" + {spread:.3g} W spread" if spread > 0 else "") \
            + (f" + {copper:.3g} W copper" if copper > 0 else "")
        self.summary.setText(plain(f"{text}{extra} = {total + spread + copper:.3g} W in all"
                             if extra else f"{text} in all"))

    def _evidence_tips(self, r: int, p: ResolvedPart) -> None:
        """Where auto setup found a value: the data sheet's own words."""
        if self.main.project is None:
            return
        s = self._setup(p.designator)
        for c, (name, _unit) in self._FIELD.items():
            why = s.auto.get(name)
            it = self.table.item(r, c)
            scenario = editing(self.main)
            if scenario and name in scenario.parts.get(p.designator, {}):
                continue
            if why and it is not None:
                it.setToolTip(plain(f"From the data sheet (Auto Setup): {why}\n\nType a value to "
                              "override it."))

    def _value_item(self, r: int, c: int, text: str, number, origin: str, dim) -> None:
        it = SortItem(text)
        if number is not None:
            it.setData(Qt.ItemDataRole.UserRole, float(number))
        if origin and origin != FROM_USER:
            it.setForeground(dim)
            f = QFont(it.font())
            f.setItalic(True)
            it.setFont(f)
            it.setToolTip(plain(f"From the {origin}. Type a value to override it."))
        elif origin == FROM_USER:
            it.setToolTip(plain(_USER_TIP))
        self.table.setItem(r, c, it)

    def _on_ic_designators_changed(self) -> None:
        """Settings changed which designators are ICs."""
        self._is_ic = ic_designator_matcher()
        self._apply_filter()

    def _apply_filter(self) -> None:
        only_hot = self.only_hot.isChecked()
        only_ics = self.only_ics.isChecked()
        total = self.table.rowCount()
        shown = 0
        for r in range(total):
            it = self.table.item(r, self.C_P)
            hot = it is not None and bool(it.text())
            des = self.table.item(r, self.C_DES)
            ic = des is not None and self._is_ic(des.text())
            show = (self.filter.accepts(r) and (hot or not only_hot)
                    and (ic or not only_ics))
            self.table.setRowHidden(r, not show)
            shown += int(show)
        self.count.setText(f"{shown} of {du.plural(total, 'part')}")

    def selected_part(self) -> str | None:
        rows = {i.row() for i in self.table.selectedItems()}
        if len(rows) != 1:
            return None
        it = self.table.item(rows.pop(), self.C_DES)
        return it.text() if it is not None else None

    def _on_heatsink(self) -> None:
        des = self.selected_part()
        if des is None:
            self.main.statusBar().showMessage("Select a part first.", 5000)
            return
        from fyta.viewer.heatsink_dialog import edit_heatsink
        edit_heatsink(self.main, des, scenario=editing(self.main))

    def _on_double(self, row: int, col: int) -> None:
        if col == self.C_HS:
            it = self.table.item(row, self.C_DES)
            if it is not None:
                from fyta.viewer.heatsink_dialog import edit_heatsink
                edit_heatsink(self.main, it.text(), scenario=editing(self.main))
            return
        if col in (self.C_DES, self.C_FP, self.C_SIDE, self.C_SRC, self.C_NOTE):
            it = self.table.item(row, self.C_DES)
            if it is not None:
                self.partPicked.emit(it.text())

    def _setup(self, des: str) -> PartSetup:
        assert self.main.project is not None
        base = self.main.project.parts.get(des, {})
        scenario = editing(self.main)
        if scenario is not None:
            base = {**base, **scenario.parts.get(des, {})}
        return PartSetup.from_dict(base)

    def _store(self, des: str, s: PartSetup, field: str = "sinks") -> None:
        assert self.main.project is not None
        scenario = editing(self.main)
        if scenario is not None:
            base = self._base_parts.get(des)
            value = [k.to_dict() for k in s.sinks] if field == "sinks" else getattr(s, field)
            inherited = part_value(base, field)
            # The simple figure is independent of the sum from the supply rails.
            if field == "power_w" and base is not None and base.power_mode == POWER_SINKS:
                inherited = PartSetup.from_dict(self.main.project.parts.get(des)).power_w
            if field == "power_mode" and "sinks" in scenario.parts.get(des, {}):
                inherited = None
            scenario.set_part(des, field, None if value == inherited else value)
            if field == "sinks" and s.power_mode != self._setup(des).power_mode:
                scenario.set_part(des, "power_mode", s.power_mode)
            self.main.scenarios_tab._save(scenario)
            self.fill(self.main.parts)
            return
        setups = self.main.project.parts
        if s.is_empty():
            setups.pop(des, None)
        else:
            setups[des] = s.to_dict()
        self.changed.emit()

    def _on_edit(self, item: QTableWidgetItem) -> None:
        if self._filling or self.main.project is None:
            return
        r, c = item.row(), item.column()
        des_item = self.table.item(r, self.C_DES)
        if des_item is None:
            return
        des = des_item.text()
        s = self._setup(des)
        text = item.text().strip()
        if c in self._FIELD:
            name, unit = self._FIELD[c]
            if c == self.C_P and s.mode == POWER_SINKS:
                return
            if text:
                kind = self._KIND.get(c)
                v = (du.try_parse(text, kind) if kind is not None
                     else parse_quantity(text, unit))
                if c == self.C_P and v is not None and v < 0:
                    self.main.statusBar().showMessage(
                        f"{des}: Minimum power is 0 W. The old value is kept.", 6000)
                    self.fill(self.main.parts)
                    return
                if v is None:
                    self.main.statusBar().showMessage(
                        f"{des}: '{text}' is not a value in "
                        f"{du.unit(kind) if kind is not None else unit}", 6000)
                    self.fill(self.main.parts)
                    return
                setattr(s, name, v)
            else:
                setattr(s, name, None)
            s.auto.pop(name, None)          # the user's now
        elif c == self.C_PKG:
            s.package = text or None
        elif c == self.C_PN:
            s.part_number = text or None
        elif c == self.C_EX:
            s.excluded = item.checkState() == Qt.CheckState.Checked
        elif c == self.C_SIMPLE:
            s.power_mode = (POWER_SIMPLE if item.checkState() == Qt.CheckState.Checked
                            else POWER_SINKS)
            self._sink_part = des
        else:
            return
        field = next(k for k, col in self.SCENARIO_COLUMNS.items() if col == c)
        self._store(des, s, field)

    # --- pasting and dropping part data ---------------------------------------------

    def _on_table_menu(self, pos) -> None:
        menu = QMenu(self.table)
        paste = menu.addAction("Paste")
        paste.setShortcut(QKeySequence(QKeySequence.StandardKey.Paste))
        paste.setEnabled(self.main.project is not None
                         and bool(QGuiApplication.clipboard().text().strip()))
        paste.triggered.connect(self.paste_clipboard)
        imp = menu.addAction("Import Part Data…")
        imp.setEnabled(self.main.project is not None and editing(self.main) is None)
        imp.triggered.connect(self.importRequested)
        fypa = menu.addAction("Import FYPA Results…")
        fypa.setEnabled(self.main.project is not None and editing(self.main) is None)
        fypa.triggered.connect(lambda: self.main._on_import_fypa_results())
        menu.setToolTipsVisible(True)
        menu.exec(self.table.viewport().mapToGlobal(pos))

    def paste_clipboard(self) -> None:
        self.paste_text(QGuiApplication.clipboard().text())

    def _say(self, text: str) -> None:
        self.main.statusBar().showMessage(text, 7000)

    def paste_text(self, text: str):
        """Paste *text* (a block copied from a spreadsheet) into the table.

        One cell goes into the selected cell as if typed. A block with a
        heading row is read by its headings; one without lands where the
        selected cell is, column by column and down the rows shown, or by
        its designators when it starts in the Part column. Either way the
        import window shows what will change first; it is returned (None when
        nothing was opened)."""
        if self.main.project is None:
            return None
        block = parse_text(text or "", name="Clipboard")
        if not block.rows:
            self._say("Nothing to paste: copy the cells in the spreadsheet first.")
            return None
        if len(block.rows) == 1 and block.n_cols == 1:
            self._paste_cell(block.rows[0][0])
            return None
        if editing(self.main) is not None:
            self._say("Paste one value at a time in a scenario. Import tables in Base design.")
            return None
        from fyta.viewer.prefs import load_import_headings
        if pd.find_header_row(block, load_import_headings()) is not None:
            return self.main.open_part_import(table=block, review=True)
        row, col = self.table.currentRow(), self.table.currentColumn()
        if row < 0 or col < 0:
            self._say("The pasted block has no headings: select the cell to paste it at "
                      "first.")
            return None
        params = [self._PASTE.get(col + j) for j in range(block.n_cols)]
        if not any(p not in (None, pd.DESIGNATOR) for p in params):
            self._say("Nothing to paste there: part number, power, package, θ and Tj max can "
                      "be pasted. "
                      "Select the cell in one of those columns to paste at.")
            return None

        def heading(j: int) -> str:
            it = self.table.horizontalHeaderItem(col + j)
            return it.text() if it is not None and col + j < self.table.columnCount() else ""
        # A column that lands where nothing can be pasted is left out without
        # a question: it carries no heading for the import to ask about.
        columns = [pd.Column(j, heading(j) if p else "", p, known=True)
                   for j, p in enumerate(params)]
        if col != self.C_DES:
            # No designators in the block: it goes down the rows shown.
            shown = [r for r in range(row, self.table.rowCount())
                     if not self.table.isRowHidden(r)]
            names = [it.text() for r in shown
                     if (it := self.table.item(r, self.C_DES)) is not None]
            n = min(len(names), len(block.rows))
            over = len(block.rows) - n
            block = type(block)(
                [[names[i], *block.rows[i]] for i in range(n)], name=block.name,
                notes=((f"{over} pasted row(s) had no row of the table to go to.",)
                       if over else ()))
            for c in columns:
                c.index += 1
            columns.insert(0, pd.Column(0, "Part", pd.DESIGNATOR, known=True))
        cmap = pd.ColumnMap(None, pd.LAYOUT_PART, columns)
        pd.fill_samples(block, cmap)
        return self.main.open_part_import(table=block, cmap=cmap, review=True)

    def _paste_cell(self, text: str) -> None:
        it = self.table.currentItem()
        if it is None or not (it.flags() & Qt.ItemFlag.ItemIsEditable) \
                or it.column() not in (*self._FIELD, self.C_PKG, self.C_PN):
            self._say("Select a part number, power, package, θ or Tj max cell to paste a "
                      "value into.")
            return
        if it.column() == self.C_PKG:
            text = pd.match_package(text) or text
        it.setText(text)            # as if typed: _on_edit takes it

    def _dropped_file(self, event):
        from pathlib import Path
        for url in event.mimeData().urls() if event.mimeData().hasUrls() else ():
            path = Path(url.toLocalFile())
            if path.suffix.lower() in self._DROP_SUFFIXES:
                return path
        return None

    def dragEnterEvent(self, event) -> None:  # noqa: N802 (Qt override)
        if (editing(self.main) is None and self.main.project is not None
                and self._dropped_file(event) is not None):
            event.acceptProposedAction()

    def dragMoveEvent(self, event) -> None:  # noqa: N802 (Qt override)
        self.dragEnterEvent(event)

    def dropEvent(self, event) -> None:  # noqa: N802 (Qt override)
        if editing(self.main) is not None:
            return
        path = self._dropped_file(event)
        if path is not None:
            event.acceptProposedAction()
            if path.suffix.lower() == ".fyheat":
                self.main.open_fypa_heat(path)
            else:
                self.main.open_part_import(path)

    # --- the sinks of one part ------------------------------------------------------

    def _on_select(self) -> None:
        rows = {i.row() for i in self.table.selectedItems()}
        des = None
        if len(rows) == 1:
            it = self.table.item(rows.pop(), self.C_DES)
            des = it.text() if it is not None else None
        self._sink_part = des
        self._show_sinks(des)

    def _show_sinks(self, des: str | None) -> None:
        self._filling_sinks = True
        p = getattr(self, "_parts", {}).get(des) if des else None
        on = p is not None and self.main.project is not None
        for w in (self.sinks, self.add_sink, self.del_sink, self.find_sinks):
            w.setEnabled(on)
        if not on or p is None:
            self.sink_box.setTitle("Supply rails")
            self.sinks.setRowCount(0)
            self.sink_total.setText("")
            self.sink_info.setText("Select a part above to see or edit its supply rails.")
            self._filling_sinks = False
            return
        s = self._setup(p.designator)
        self.sink_box.setTitle(f"Supply rails of {p.designator}")
        mode = ("its power is the sum of these" if s.mode == POWER_SINKS else
                "Simple is ticked, so its single power figure is used; untick it to use "
                "these")
        self.sink_info.setText(
            plain(f"Each rail {p.designator} draws from, with the rail's voltage and the worst-case "
            f"current; {mode}. An Output (a regulator's output rail) is subtracted: a "
            "regulator dissipates what it draws less what it delivers."))
        t = self.sinks
        t.setRowCount(len(s.sinks))
        for r, k in enumerate(s.sinks):
            t.setItem(r, self.S_NET, QTableWidgetItem(k.net))
            t.setItem(r, self.S_PINS, QTableWidgetItem(k.pins))
            t.setItem(r, self.S_V, QTableWidgetItem(_fmt(k.voltage_v, ".4g")))
            t.setItem(r, self.S_I, QTableWidgetItem(_fmt(k.current_a, ".4g")))
            out = QTableWidgetItem("")
            out.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled
                         | Qt.ItemFlag.ItemIsSelectable)
            out.setCheckState(Qt.CheckState.Checked if k.delivers else Qt.CheckState.Unchecked)
            t.setItem(r, self.S_OUT, out)
            pw = k.power_w
            t.setItem(r, self.S_P, _ro("" if pw is None else f"{-pw if k.delivers else pw:.4g}",
                                       pw))
            note = _ro(k.note)
            note.setToolTip(plain(k.note))
            t.setItem(r, self.S_NOTE, note)
        t.resizeColumnsToContents()
        t.horizontalHeader().setSectionResizeMode(self.S_NOTE, QHeaderView.ResizeMode.Stretch)
        total, problems = sinks_power(s.sinks)
        if not s.sinks:
            self.sink_total.setText("No rails")
        elif total is None:
            self.sink_total.setText(plain("Total: not known (" + "; ".join(problems) + ")"))
        else:
            self.sink_total.setText(f"Total {total:.4g} W")
        self._filling_sinks = False

    def _on_sink_edit(self, item: QTableWidgetItem) -> None:
        if getattr(self, "_filling_sinks", False) or self._sink_part is None \
                or self.main.project is None:
            return
        des = self._sink_part
        s = self._setup(des)
        r, c = item.row(), item.column()
        if not 0 <= r < len(s.sinks):
            return
        k = s.sinks[r]
        text = item.text().strip()
        if c == self.S_NET:
            k.net = text
        elif c == self.S_PINS:
            k.pins = text
        elif c in (self.S_V, self.S_I):
            unit = "V" if c == self.S_V else "A"
            v = parse_quantity(text, unit) if text else None
            if text and v is None:
                self.main.statusBar().showMessage(f"{des}: '{text}' is not a value in {unit}",
                                                  6000)
                self._show_sinks(des)
                return
            if c == self.S_V:
                k.voltage_v = v
            else:
                if v is not None and v < 0:
                    self.main.statusBar().showMessage(
                        f"{des}: a current is positive; tick Output for a rail the part feeds",
                        6000)
                    self._show_sinks(des)
                    return
                k.current_a = v
            k.note = "entered"
        elif c == self.S_OUT:
            k.delivers = item.checkState() == Qt.CheckState.Checked
        else:
            return
        s.auto.pop("sinks", None)
        self._store(des, s)

    def _on_add_sink(self) -> None:
        if self._sink_part is None or self.main.project is None:
            return
        s = self._setup(self._sink_part)
        s.sinks.append(Sink(note="entered"))
        if s.power_mode is None and len(s.sinks) == 1 and s.power_w is not None:
            s.power_mode = POWER_SIMPLE     # keep the figure until the user switches
        self._store(self._sink_part, s)

    def _on_del_sink(self) -> None:
        if self._sink_part is None or self.main.project is None:
            return
        rows = sorted({i.row() for i in self.sinks.selectedItems()}, reverse=True)
        if not rows:
            return
        s = self._setup(self._sink_part)
        for r in rows:
            if 0 <= r < len(s.sinks):
                del s.sinks[r]
        self._store(self._sink_part, s)

    def _on_find_sinks(self) -> None:
        board = getattr(self.main, "board", None)
        if self._sink_part is None or self.main.project is None or board is None:
            return
        from fyta.autosetup.classify import suggest
        from fyta.autosetup.design import design_parts
        part = next((p for p in design_parts(board) if p.designator == self._sink_part), None)
        if part is None:
            return
        sug = next((x for x in suggest([part]).suggestions
                    if x.designator == self._sink_part), None)
        found = [k for k in (sug.sinks if sug else []) if not k.delivers]
        if not found:
            self.main.statusBar().showMessage(
                f"{self._sink_part}: no supply pins (VCC, VDD, VS ...) with names found", 6000)
            return
        s = self._setup(self._sink_part)
        have = {k.net for k in s.sinks}
        for k in found:
            if k.net not in have:
                k.note = k.note.replace("; current: no data sheet, enter it", "")
                s.sinks.append(k)
        self._store(self._sink_part, s)


# --- Stackup ------------------------------------------------------------------------

class StackupFigures(TypedDict):
    k_xy: float
    k_z: float
    copper_share: float
    share: list[float]


def stackup_figures(rows: list[tuple[str, float, float, float]]) -> StackupFigures:
    """Whole-board figures from ``(kind, thickness_mm, k_in_plane, k_through)``
    per ply: the effective in-plane k (thickness-weighted, the plies side by
    side), the effective through k (the plies in series), copper's share of
    the in-plane conduction and each ply's share of the through-board
    resistance (``share``, percent, in the order given)."""
    total = sum(t for _, t, _, _ in rows)
    g_xy = sum(t * kxy for _, t, kxy, _ in rows)
    r = [t / kz if kz > 0 else 0.0 for _, t, _, kz in rows]
    r_sum = sum(r)
    g_cu = sum(t * kxy for kind, t, kxy, _ in rows if kind == STACK_PLY_COPPER)
    return {"k_xy": g_xy / total if total > 0 else 0.0,
            "k_z": total / r_sum if r_sum > 0 else 0.0,
            "copper_share": 100.0 * g_cu / g_xy if g_xy > 0 else 0.0,
            "share": [100.0 * x / r_sum if r_sum > 0 else 0.0 for x in r]}


#: Mirror plies whose thicknesses differ by less than this share of the
#: thicker (or by under :data:`SYMMETRY_ABS_MM`) count as the same.
SYMMETRY_REL = 0.01
SYMMETRY_ABS_MM = 0.0005


def symmetry_mismatches(plies: list[tuple[str, float, str]]
                        ) -> list[tuple[int, int, tuple[str, ...]]]:
    """Mirror pairs that differ, from ``(kind, thickness_mm, material)`` per
    ply, top to bottom: ``(i, j, what)`` with *j* the mirror of *i* (the
    first ply with the last, and so on inwards; a middle ply has none) and
    *what* naming ``"kind"``, ``"thickness"`` and / or ``"material"``. A
    board that is not symmetric warps as it heats and cools."""
    n = len(plies)
    out = []
    for i in range(n // 2):
        j = n - 1 - i
        (ki, ti, mi), (kj, tj, mj) = plies[i], plies[j]
        if ki != kj:
            out.append((i, j, ("kind",)))
            continue
        what = []
        if abs(ti - tj) > max(SYMMETRY_ABS_MM, SYMMETRY_REL * max(ti, tj)):
            what.append("thickness")
        if mi != mj:
            what.append("material")
        if what:
            out.append((i, j, tuple(what)))
    return out


def _short_source(source: str) -> str:
    """A material's source cut to its first clause: who said it."""
    for sep in (",", ". ", ":"):
        if sep in source:
            source = source.split(sep, 1)[0]
    return source.strip()


class _Tile(QFrame):
    """One figure of the Stackup tab's summary strip."""

    def __init__(self, caption: str, tip: str, parent=None) -> None:
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setToolTip(plain(tip))
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 5, 10, 5)
        lay.setSpacing(0)
        self.caption = QLabel(caption)
        self.value = QLabel("-")
        self.value.setTextFormat(Qt.TextFormat.RichText)
        f = self.value.font()
        f.setPointSizeF(f.pointSizeF() * 1.3)
        self.value.setFont(f)
        lay.addWidget(self.caption)
        lay.addWidget(self.value)

    def apply_theme(self) -> None:
        last = getattr(self, "_last", None)
        if last is not None:
            self.set(*last)

    def set(self, value: str, unit: str = "", warn: bool = False) -> None:
        self._last = (value, unit, warn)
        t = _T()
        self.caption.setStyleSheet(f"color: {t['fg_muted']}")
        small = (f" <span style='font-size: small; color: {t['fg_muted']}'>{html.escape(unit)}</span>"
                 if unit else "")
        value = html.escape(value)
        if warn:
            value = f"<span style='color: {t['warn']}'>{value}</span>"
        self.value.setText(f"{value}{small}")


#: In the project's viewer settings: True while the Stackup tab's Auto mirror
#: is on.
AUTO_MIRROR_KEY = "stackup_auto_mirror"


class StackupTab(QWidget):
    """The plies with the thermal material of each, drawn beside the table
    as a cross-section, with the whole board's figures above.

    An edit to a row of a selection of several is made to every row of it
    (the key below the table selects the plies of a kind, or those that
    differ from their mirror), and with Auto mirror on to each one's
    mirror too."""

    changed = Signal()
    COLS = ["Ply", ("Thickness", du.LENGTH), "Material", "k in-plane (W/m·K)",
            "k through (W/m·K)", "Through-board resistance", "Source"]
    C_PLY, C_TH, C_MAT, C_KXY, C_KZ, C_SHARE, C_SRC = range(7)
    DEFAULT = "(default)"

    def __init__(self, window, notify: Callable[[str], None], parent=None) -> None:
        super().__init__(parent)
        self.main = window
        self._filling = False
        self._plies: list = []
        #: Rows whose ply differs from its mirror.
        self._asym_rows: set[int] = set()
        self._design_mm: dict[str, float] = {}
        lay = QVBoxLayout(self)

        strip = QHBoxLayout()
        self.t_copper = _Tile("Copper layers", "Copper layers in the stack")
        self.t_total = _Tile("Total thickness", "Every ply added up, masks included")
        self.t_kxy = _Tile("Effective k in-plane",
                           "The plies side by side: each ply's k weighted by its thickness. "
                           "Sets how far heat spreads across the board; nearly all of it "
                           "is the copper's")
        self.t_kz = _Tile("Effective k through",
                          "The plies in series: total thickness over the sum of each ply's "
                          "thickness / k. Sets how well heat crosses from one face to the "
                          "other")
        self.t_default = _Tile("On the default material",
                               "Laminate and soldermask plies with no material chosen: they "
                               "use the default dielectric of the Conditions tab (soldermask: "
                               "LPI soldermask)")
        self.t_symmetry = _Tile("Symmetry",
                                "Each ply against its mirror (the first with the last, and so "
                                "on inwards): kind, thickness and material. An unbalanced "
                                "stack warps as it heats and cools")
        for tile in (self.t_copper, self.t_total, self.t_kxy, self.t_kz, self.t_default,
                     self.t_symmetry):
            strip.addWidget(tile, 1)
        lay.addLayout(strip)

        # The table's buttons, right-aligned on a line of their own (added
        # below, once the table exists).
        top_row = QHBoxLayout()
        top_row.addStretch(1)
        lay.addLayout(top_row)

        body = QSplitter(Qt.Orientation.Horizontal)
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.setSpacing(2)
        head = QHBoxLayout()
        head.setContentsMargins(0, 0, 6, 0)
        head.setSpacing(3)
        head.addWidget(QLabel("Cross-section"), 0, Qt.AlignmentFlag.AlignBottom)
        head.addStretch(1)
        self.section_info = HelpBadge(
            f"To scale; plies too thin to see are drawn {CrossSection.MIN_PX} px thick. "
            "Click a ply to select its row, Ctrl-click to add it to the selection or take "
            "it out; hover one for its name and thickness.")
        head.addWidget(self.section_info, 0, Qt.AlignmentFlag.AlignBottom)
        ll.addLayout(head)
        self.section = CrossSection()
        self.section.setToolTip("")
        self.section.plyClicked.connect(self.table_select)
        self.section.plyToggled.connect(self._toggle_row)
        ll.addWidget(self.section, 1)
        body.addWidget(left)

        self.table = PlyTable(0, len(self.COLS))
        self.table.setHorizontalHeaderLabels(headers(self.COLS))
        self.table.verticalHeader().setVisible(False)
        self.table.setShowGrid(False)
        self.delegate = StackupDelegate(
            {"ply": self.C_PLY, "thickness": self.C_TH, "material": self.C_MAT,
             "share": self.C_SHARE},
            self._material_choices, self.DEFAULT, self._reset_row, self.table)
        self.table.setItemDelegate(self.delegate)
        self.table.itemChanged.connect(self._on_edit)
        self.table.itemSelectionChanged.connect(self._on_selection)
        self.table.clicked.connect(self._on_click)
        tips = {self.C_TH: "Double-click to type a thickness (with a unit if you like: "
                           "0.035mm, 1.4mil, 1oz). Copper also shows its weight",
                self.C_MAT: "Click to choose the ply's material",
                self.C_SHARE: "Each ply's share of the board's resistance to heat crossing "
                              "from one face to the other: the plies to choose with care",
                self.C_SRC: "Where the conductivity comes from: hover a cell for the full "
                            "reference and what was assumed"}
        for c, tip in tips.items():
            _header_tip(self.table, c, tip)
        right_side = QWidget()
        rl = QVBoxLayout(right_side)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(4)
        rl.addWidget(self.table, 1)
        self.key = KindKey()
        self.key.picked.connect(self._on_key)
        rl.addWidget(self.key)
        body.addWidget(right_side)
        body.setStretchFactor(0, 0)
        body.setStretchFactor(1, 1)
        body.setSizes([250, 900])
        lay.addWidget(body, 1)

        self.mirror_btn = ToggleSwitch("Auto mirror")
        self.mirror_btn.setToolTip(
            "While on, a thickness or material you change (or put back with ↺) is "
            "changed on the ply's mirror too: the first ply with the last, and so on "
            "inwards. A mirror of another kind is left as it is, and the middle ply of "
            "an odd stack has none. Kept with the project.")
        self.mirror_btn.toggled.connect(self._on_mirror_toggled)
        top_row.addWidget(self.mirror_btn, 0, Qt.AlignmentFlag.AlignVCenter)
        # A setting, apart from the two actions after it.
        top_row.addSpacing(12)
        self.reset_btn = QPushButton("Reset thicknesses")
        self.reset_btn.setToolTip("Put the design's thickness back on every ply")
        self.reset_btn.clicked.connect(self._on_reset)
        top_row.addWidget(self.reset_btn, 0, Qt.AlignmentFlag.AlignBottom)
        self.export = TableCsvExport(
            self.table, name="Stackup", numeric_cols=(self.C_TH, self.C_KXY, self.C_KZ,
                                                      self.C_SHARE),
            cell_text={self.C_PLY: lambda it: f"{it.text()} ({it.data(KIND_ROLE)})",
                       self.C_MAT: lambda it: it.text() + (f" {self.DEFAULT}"
                                                           if it.data(DEFAULT_ROLE) else ""),
                       self.C_SRC: lambda it: it.data(Qt.ItemDataRole.UserRole) or it.text()},
            file_stem=lambda: window.design.stem if window.design else "design",
            start_dir=lambda: str(window.design.parent) if window.design else "",
            notify=notify)
        top_row.addWidget(self.export.make_button(), 0, Qt.AlignmentFlag.AlignBottom)

    def table_select(self, row: int) -> None:
        """Select the one row *row*."""
        if 0 <= row < self.table.rowCount():
            self.table.select_rows({row}, row)
            item = self.table.item(row, 0)
            if item is not None:
                self.table.scrollToItem(item)

    def _toggle_row(self, row: int) -> None:
        """Add *row* to the selection, or take it out."""
        sel = self.table.selected_rows()
        if 0 <= row < self.table.rowCount():
            self.table.select_rows(sel ^ {row}, row)

    def _key_rows(self, key: str) -> set[int]:
        """The rows a key entry stands for: the plies of a kind, or those
        that differ from their mirror."""
        if key == ASYM_KEY:
            return set(self._asym_rows)
        return {r for r, p in enumerate(self._plies) if p.kind == key}

    def _on_key(self, key: str, add: bool) -> None:
        """A click on the key selects its plies (again: clears the
        selection); a Ctrl-click adds them or, all in already, takes them
        out."""
        rows = self._key_rows(key)
        if not rows:
            return
        sel = self.table.selected_rows()
        if add:
            new = sel - rows if rows <= sel else sel | rows
        else:
            new = set() if sel == rows else rows
        self.table.select_rows(new, self.table.currentRow())

    def _on_selection(self) -> None:
        if self._filling:
            return
        rows = self.table.selected_rows()
        self.section.set_selected(rows)
        keys = [k for k, _ in KindKey.ENTRIES]
        avail = {k for k in keys if self._key_rows(k)}
        self.key.set_state({k for k in avail if self._key_rows(k) <= rows}, avail)

    def _on_mirror_toggled(self, on: bool) -> None:
        w = self.main
        if self._filling or w.project is None:
            return
        if bool(w.project.viewer_settings.get(AUTO_MIRROR_KEY)) == on:
            return
        if on:
            w.project.viewer_settings[AUTO_MIRROR_KEY] = True
        else:
            w.project.viewer_settings.pop(AUTO_MIRROR_KEY, None)
        save = getattr(w, "_save_project", None)
        if save is not None:
            save()

    def _targets(self, row: int) -> tuple[list[int], list[tuple[int, int]]]:
        """The rows an edit of *row* goes to: the selection when *row* is in
        it (else *row* alone) and, with Auto mirror on, each one's mirror of
        the same kind; then the ``(row, mirror)`` pairs left out because
        the mirror is of another kind."""
        sel = self.table.selected_rows()
        base = sel if row in sel else {row}
        rows = set(base)
        skipped = []
        if self.mirror_btn.isChecked():
            n = len(self._plies)
            for b in sorted(base):
                m = n - 1 - b
                if m in base or not 0 <= m < n:
                    continue
                if self._plies[m].kind != self._plies[b].kind:
                    skipped.append((b, m))
                    continue
                rows.add(m)
        return sorted(rows), skipped

    def _report(self, done: str, n: int, skipped: list[tuple[int, int]],
                copper: int = 0) -> None:
        """Say on the status bar what an edit of several plies did and what
        it left alone; an edit of one ply that touched nothing else says
        nothing."""
        lines = []
        if n > 1:
            lines.append(f"{done} {n} plies.")
        for b, m in skipped:
            pb, pm = self._plies[b], self._plies[m]
            lines.append(f"{pm.name}, the mirror of {pb.name}, is {pm.kind}, not "
                         f"{pb.kind}: left as it was.")
        if copper:
            lines.append(f"{copper} copper {'ply' if copper == 1 else 'plies'} left as "
                         "they were: copper's conductor is set on the Conditions tab.")
        if lines:
            self.main.statusBar().showMessage(" ".join(lines), 8000)

    def _material_choices(self, row: int) -> list[str]:
        if 0 <= row < len(self._plies) and self._plies[row].kind == STACK_PLY_COPPER:
            return []
        choice = "(base design)" if editing(self.main) is not None else self.DEFAULT
        return [choice, *mt.dielectrics()]

    def _on_click(self, index) -> None:
        """One click opens a material's drop-down."""
        if index.column() != self.C_MAT or not index.data(CHOOSABLE_ROLE):
            return
        self.table.edit(index)
        editor = self.table.indexWidget(index)
        if isinstance(editor, QComboBox):
            QTimer.singleShot(0, editor.showPopup)

    def _item(self, text: str, kind: str, number: float | None = None) -> QTableWidgetItem:
        it = _ro(text, number)
        it.setData(KIND_ROLE, kind)
        return it

    def fill(self) -> None:
        from fyta.stackup import build_stackup
        from fyta.thermal.build import ply_material
        w = self.main
        if w.board is None or w.project is None:
            self._plies, self._asym_rows = [], set()
            self.table.setRowCount(0)
            self.section.set_plies([])
            self._on_selection()
            return
        # The selection outlives the refill an edit brings: kept by ply name.
        names = [p.name for p in self._plies]
        keep = {names[r] for r in self.table.selected_rows() if r < len(names)}
        cur = self.table.currentRow()
        cur_name = names[cur] if 0 <= cur < len(names) else None
        self._filling = True
        self.mirror_btn.setChecked(bool(w.project.viewer_settings.get(AUTO_MIRROR_KEY)))
        scenario = editing(w)
        settings = editing_settings(w)
        materials = w.project.ply_materials
        if scenario is not None:
            materials = {**materials, **scenario.ply_materials}
        cu = mt.conductors().get(settings.conductor) or mt.conductors()[mt.DEFAULT_CONDUCTOR]
        stack = (scenario_board(w.board, scenario) if scenario else w.board).stackup
        plies = list(stack.plies)
        self._plies = plies
        try:
            original = w.board.stackup if scenario else build_stackup(w.board.extract)
            self._design_mm = {p.name: p.thickness_mm for p in original.plies}
        except Exception:      # noqa: BLE001 - only the reset's tooltip needs it
            log.debug("design stackup for the reset tooltip", exc_info=True)
            self._design_mm = {}
        mats = []
        base = (mt.coin_materials()[settings.base_metal] if settings.base_layer
                else None)
        for p in plies:
            if p.kind == STACK_PLY_COPPER and base is not None and p.name == settings.base_layer:
                mats.append((f"{base.name} (metal base)", base.k, base.k, base.source,
                             base.assumption, False))
            elif p.kind == STACK_PLY_COPPER:
                mats.append((cu.name, cu.k, cu.k, cu.source, cu.assumption, False))
            else:
                m, assumed = ply_material(p, settings, materials)
                mats.append((m.name, m.k_xy, m.k_z, m.source, m.assumption, assumed))
        fig = stackup_figures([(p.kind, p.thickness_mm, m[1], m[2])
                               for p, m in zip(plies, mats, strict=True)])
        mismatches = symmetry_mismatches([(p.kind, p.thickness_mm, m[0])
                                          for p, m in zip(plies, mats, strict=True)])
        asym: dict[int, tuple[str, ...]] = {}
        asym_tip: dict[int, str] = {}
        for i, j, what in mismatches:
            for a, b in ((i, j), (j, i)):
                asym[a] = what
                pa, pb = plies[a], plies[b]
                if "kind" in what:
                    asym_tip[a] = (f"Not symmetric: its mirror, {pb.name}, is {pb.kind}, "
                                   f"not {pa.kind}.")
                    continue
                parts = []
                if "thickness" in what:
                    parts.append(f"{du.fmt(pb.thickness_mm, du.LENGTH, '.4f')} thick")
                if "material" in what:
                    parts.append(mats[b][0])
                asym_tip[a] = (f"Not symmetric: its mirror, {pb.name}, is "
                               f"{' and '.join(parts)}.")
        t = self.table
        t.setHorizontalHeaderLabels(headers(self.COLS))
        t.setRowCount(len(plies))
        right = int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        for r, (p, (name, kxy, kz, source, assumption, assumed)) in enumerate(
                zip(plies, mats, strict=True)):
            kind = p.kind
            what = asym.get(r, ())
            ply_it = self._item(p.name, kind)
            ply_it.setData(ASYM_ROLE, what)
            if what:
                ply_it.setToolTip(plain(asym_tip[r]))
            t.setItem(r, self.C_PLY, ply_it)
            shown = du.number(p.thickness_mm, du.LENGTH, ".4f")
            th = QTableWidgetItem(shown)
            th.setData(KIND_ROLE, kind)
            th.setData(Qt.ItemDataRole.UserRole, du.to_display(p.thickness_mm, du.LENGTH))
            # What is shown stands for the exact value (not the rounded text).
            th.setData(UNIT_ROLE, (shown, p.thickness_mm))
            th.setData(THICK_ROLE, float(p.thickness_mm))
            edited = (p.name in scenario.stackup if scenario is not None
                      else "thickness_mm" in p.overridden)
            th.setData(EDITED_ROLE, edited)
            th.setData(ASYM_ROLE, what)
            tips = []
            if edited and p.name in self._design_mm:
                tips.append(f"Edited: the design gives "
                            f"{du.fmt(self._design_mm[p.name], du.LENGTH, '.4f')}. "
                            "Click ↺ to put it back.")
            if "thickness" in what:
                tips.append(asym_tip[r])
            if tips:
                th.setToolTip(plain("\n".join(tips)))
            if scenario and edited and p.name in self._design_mm:
                mark_cell(th, du.fmt_g(self._design_mm[p.name], du.LENGTH))
            t.setItem(r, self.C_TH, th)
            mat = self._item(name, kind)
            mat.setData(DEFAULT_ROLE, assumed)
            mat.setData(ASYM_ROLE, what)
            choosable = kind != STACK_PLY_COPPER
            mat.setData(CHOOSABLE_ROLE, choosable)
            if choosable:
                mat.setFlags(mat.flags() | Qt.ItemFlag.ItemIsEditable)
                mat.setToolTip(plain(f"Using {name}: no material chosen for this ply."
                               if assumed else "Click to choose another material"))
            else:
                mat.setToolTip("Copper conductivity is set on the Conditions tab")
            if "material" in what:
                mat.setToolTip(plain(f"{asym_tip[r]}\n{mat.toolTip()}"))
            if scenario and p.name in scenario.ply_materials:
                mark_cell(mat, w.project.ply_materials.get(p.name, "Default material"))
            t.setItem(r, self.C_MAT, mat)
            for c, k in ((self.C_KXY, kxy), (self.C_KZ, kz)):
                it = self._item(f"{k:g}", kind, k)
                it.setData(Qt.ItemDataRole.TextAlignmentRole, right)
                t.setItem(r, c, it)
            share = fig["share"][r]
            sh = self._item("<0.1%" if share < 0.1 else f"{share:.1f}%", kind, share)
            sh.setToolTip(plain(f"{p.name} is {share:.1f}% of the board's resistance to heat "
                          "crossing from one face to the other"))
            t.setItem(r, self.C_SHARE, sh)
            src = self._item(f"{_short_source(source)}  ⓘ", kind)
            src.setData(Qt.ItemDataRole.UserRole, source)
            src.setToolTip(plain(f"{source}\n\n{assumption}".strip()))
            t.setItem(r, self.C_SRC, src)
        t.resizeColumnsToContents()
        t.resizeRowsToContents()
        t.horizontalHeader().setSectionResizeMode(self.C_SRC, QHeaderView.ResizeMode.Stretch)
        self.section.set_plies([DrawnPly(p.name, p.kind, p.thickness_mm, i in asym)
                                for i, p in enumerate(plies)])
        self._asym_rows = set(asym)
        rows = [r for r, p in enumerate(plies) if p.name in keep]
        t.select_rows(rows, next((r for r in rows if plies[r].name == cur_name), None))

        n_cu = len(stack.copper)
        others = [p for p in plies if p.kind != STACK_PLY_COPPER]
        n_def = sum(1 for m, p in zip(mats, plies, strict=True)
                    if p.kind != STACK_PLY_COPPER and m[5])
        self.t_copper.set(str(n_cu))
        self.t_total.set(du.number(stack.total_thickness_mm, du.LENGTH, ".3f"),
                         du.unit(du.LENGTH))
        self.t_kxy.set(f"{fig['k_xy']:.3g}",
                       f"W/m·K · {fig['copper_share']:.0f}% in copper")
        self.t_kz.set(f"{fig['k_z']:.2g}", "W/m·K")
        self.t_default.set(str(n_def), f"of {len(others)} plies")
        if mismatches:
            self.t_symmetry.set(f"{len(mismatches)}", "mirror pair(s) differ", warn=True)
            lines = [f"{plies[i].name} / {plies[j].name}: {', '.join(what)}"
                     for i, j, what in mismatches]
            self.t_symmetry.setToolTip(plain("Mirror pairs that differ (marked in the table and "
                                       "the cross-section):\n" + "\n".join(lines)))
        else:
            self.t_symmetry.set("Symmetric")
            self.t_symmetry.setToolTip(plain("Every ply matches its mirror in kind, thickness "
                                       f"(within {SYMMETRY_REL:.0%}) and material."))
        n_edit = (len(scenario.stackup) if scenario is not None else
                  sum(1 for p in plies if "thickness_mm" in p.overridden))
        self.reset_btn.setToolTip("Inherit all thicknesses from the base design" if scenario
                                  else "Put the design's thickness back on every ply")
        self.reset_btn.setText(f"Reset thicknesses ({n_edit} edited)" if n_edit
                               else "Reset thicknesses")
        self.reset_btn.setEnabled(bool(n_edit))
        self._filling = False
        self._on_selection()

    def _on_edit(self, item: QTableWidgetItem) -> None:
        """A thickness typed or a material chosen: made to every row
        :meth:`_targets` gives, with one save and one refill."""
        w = self.main
        if self._filling or w.project is None or w.board is None:
            return
        r = item.row()
        if not 0 <= r < len(self._plies):
            return
        scenario = editing(w)
        thicknesses = scenario.stackup if scenario else w.project.stackup_overrides
        materials = scenario.ply_materials if scenario else w.project.ply_materials
        copper = 0
        if item.column() == self.C_TH:
            raw = item.text().replace("✎", "").strip()
            held = item.data(UNIT_ROLE)
            v: float | None = (held[1] if isinstance(held, (tuple, list)) and raw == held[0]
                               else du.try_parse(raw, du.LENGTH))
            if v is None or v <= 0:
                w.statusBar().showMessage(
                    f"A thickness is a positive number of {du.unit(du.LENGTH)} (or with its "
                    "unit: 0.035mm, 1.4mil, 1oz)", 6000)
                QTimer.singleShot(0, self.fill)
                return
            rows, skipped = self._targets(r)
            changed = 0
            for row in rows:
                ply = self._plies[row]
                was = (held[1] if row == r and isinstance(held, (tuple, list))
                       else ply.thickness_mm)
                if v == was:
                    continue
                if scenario and v == self._design_mm.get(ply.name):
                    thicknesses.pop(ply.name, None)
                else:
                    thicknesses.setdefault(ply.name, {})["thickness_mm"] = v
                changed += 1
            done = "Thickness set on"
        elif item.column() == self.C_MAT:
            name = item.data(CHOICE_ROLE)
            if not name:
                return
            now = None if name in (self.DEFAULT, "(base design)") else name
            if now is not None and now not in mt.dielectrics():
                return
            rows, skipped = self._targets(r)
            changed = 0
            for row in rows:
                ply = self._plies[row]
                if ply.kind == STACK_PLY_COPPER:
                    copper += 1
                    continue
                value = now
                if scenario and now == w.project.ply_materials.get(ply.name):
                    value = None
                if materials.get(ply.name) == value:
                    continue
                if value is None:
                    materials.pop(ply.name, None)
                else:
                    materials[ply.name] = value
                changed += 1
            done = "Material set on"
        else:
            return
        if not changed:
            # Nothing to change: show the cell as it was (and forget the choice,
            # so choosing it again for a wider selection still counts).
            QTimer.singleShot(0, self.fill)
            return
        self._report(done, changed, skipped, copper)
        self._commit(item.column() == self.C_TH)

    def _commit(self, thickness: bool = True) -> None:
        scenario = editing(self.main)
        if scenario is not None:
            self.main.scenarios_tab._save(scenario)
            self.fill()
            return
        if thickness:
            self.main.board.set_stackup_overrides(self.main.project.stackup_overrides)
        self.changed.emit()

    def _reset_row(self, row: int) -> None:
        """Put the design's thickness back on one ply: on every row
        :meth:`_targets` gives for it."""
        w = self.main
        if w.project is None or w.board is None or not 0 <= row < len(self._plies):
            return
        rows, skipped = self._targets(row)
        scenario = editing(w)
        thicknesses = scenario.stackup if scenario else w.project.stackup_overrides
        changed = 0
        for r in rows:
            name = self._plies[r].name
            ov = thicknesses.get(name)
            if not ov or "thickness_mm" not in ov:
                continue
            del ov["thickness_mm"]
            if not ov:
                del thicknesses[name]
            changed += 1
        if not changed:
            return
        self._report("Design thickness put back on", changed, skipped)
        self._commit()

    def _on_reset(self) -> None:
        w = self.main
        if w.project is None or w.board is None:
            return
        scenario = editing(w)
        thicknesses = scenario.stackup if scenario else w.project.stackup_overrides
        if thicknesses:
            thicknesses.clear()
            self._commit()


# --- Conditions ----------------------------------------------------------------------

class ConditionsTab(PagedTab):
    """Ambient, orientation, airflow, radiation, plating and the mesh: seven
    pages behind a list on the left, each row of it saying how its page is
    set."""

    changed = Signal()

    def __init__(self, window, parent=None) -> None:
        super().__init__(parent)
        self.main = window
        self._filling = False

        def spin(lo: float, hi: float, step: float, decimals: int, suffix: str,
                 tip: str) -> QDoubleSpinBox:
            """*suffix* is the unit, or a fyta.display_units kind to show in
            the chosen units."""
            if suffix in du.KINDS:
                s: QDoubleSpinBox = UnitSpinBox(suffix, lo, hi, step, decimals)
            else:
                s = QDoubleSpinBox()
                s.setRange(lo, hi)
                s.setSingleStep(step)
                s.setDecimals(decimals)
                s.setSuffix(suffix)
            s.setToolTip(plain(tip))
            s.setKeyboardTracking(False)
            s.valueChanged.connect(self._on_change)
            return s

        def combo(items: list[tuple[str, str]], tip: str, *, default: str | None = None) -> QComboBox:
            c = QComboBox()
            for label, data in items:
                c.addItem(label, data)
            if default is not None:
                c.setCurrentIndex(c.findData(default))
            c.setToolTip(plain(tip))
            c.currentIndexChanged.connect(self._on_change)
            return c

        lay = self.add_page("surroundings", "Surroundings")
        f = QFormLayout()
        lay.addLayout(f)
        self.ambient = spin(-60, 200, 1, 1, du.TEMP, "Air temperature far from the board; the "
                            "surroundings it radiates to are taken at the same temperature")
        f.addRow("Ambient", self.ambient)
        self.orientation = combo([("Horizontal (components up)", "horizontal"),
                                  ("Vertical", "vertical")],
                                 "Sets the natural-convection correlations: hot face up / "
                                 "down for a horizontal board, a vertical plate otherwise")
        f.addRow("Board orientation", self.orientation)
        self.surround_same = QCheckBox("Radiate to surroundings at the ambient")
        self.surround_same.toggled.connect(self._on_change)
        f.addRow(self.surround_same)
        self.surround = spin(-60, 300, 1, 1, du.TEMP, "Temperature of what the board radiates "
                             "to (an enclosure's walls), when not the air's")
        f.addRow("Surroundings", self.surround)
        self.surround_split = QCheckBox("The bottom face sees surroundings of its own")
        self.surround_split.setToolTip("Outdoors the top sees the sky (colder than the air on "
                                       "a clear day or night) and the bottom the ground (warmer "
                                       "in the sun): Surroundings is then the top's")
        self.surround_split.toggled.connect(self._on_change)
        f.addRow(self.surround_split)
        self.surround_bottom = spin(-60, 300, 1, 1, du.TEMP, "What the bottom face radiates "
                                    "to (the ground under the board)")
        f.addRow("Surroundings, bottom", self.surround_bottom)
        self.altitude = spin(-400, 11000, 250, 0, " m", "Height above sea level: thinner air "
                             "convects less (ISA atmosphere)")
        f.addRow("Altitude", self.altitude)
        lay.addStretch(1)

        lay = self.add_page("radiation", "Radiation")
        f = QFormLayout()
        lay.addLayout(f)
        self.radiation = QCheckBox("Radiate to the surroundings")
        self.radiation.toggled.connect(self._on_change)
        f.addRow(self.radiation)
        self.emissivity = spin(0.01, 1.0, 0.05, 2, "", "Emissivity of both board faces")
        f.addRow("Emissivity", self.emissivity)
        self.emis_pick = QComboBox()
        self.emis_pick.addItem("Pick a surface…", None)
        for name, e in mt.emissivities().items():
            self.emis_pick.addItem(f"{name} ({e.value:g})", e.value)
        self.emis_pick.activated.connect(self._on_emis_pick)
        f.addRow("", self.emis_pick)
        g = QGroupBox("Sun and hot objects")
        lay.addWidget(g)
        f = QFormLayout(g)
        self.sun = QCheckBox("Sun (or a lamp) on the board; on the box when it is in one")
        self.sun.setToolTip("A fixed heat input: the irradiance landing on each face times "
                            "its solar absorptivity. Held at its peak (steady state), so "
                            "conservative")
        self.sun.toggled.connect(self._on_change)
        f.addRow(self.sun)
        w_m2 = " W/m²"
        self.sun_top = spin(0, 5000, 50, 0, w_m2, "Irradiance landing on the top face: "
                            f"{mt.SUN_PEAK_W_M2:g} W/m² is the peak sun of MIL-STD-810 "
                            "Method 505; a face tilted from the sun gets the cosine of the "
                            "angle of it")
        self.sun_bottom = spin(0, 5000, 50, 0, w_m2, "Irradiance landing on the bottom face "
                               "(light reflected up from the ground)")
        row = QHBoxLayout()
        for wdg in (QLabel("top"), self.sun_top, QLabel("bottom"), self.sun_bottom):
            row.addWidget(wdg)
        f.addRow("On the board", row)
        self.solar_abs = spin(0.0, 1.0, 0.05, 2, "", "Share of the sun the board's faces "
                              "absorb (not the emissivity: white paint absorbs 0.3 of the "
                              "sun but emits 0.9). The parts' tops take a black moulding's")
        self.solar_pick = self._solar_combo(self.solar_abs)
        row = QHBoxLayout()
        row.addWidget(self.solar_abs)
        row.addWidget(self.solar_pick, 1)
        f.addRow("Board absorptivity", row)
        self.box_sun_lid = spin(0, 5000, 50, 0, w_m2, "Irradiance landing on the box's lid")
        self.box_sun_side = spin(0, 5000, 50, 0, w_m2, "Irradiance landing on one long side "
                                 "of the box (a low sun)")
        row = QHBoxLayout()
        for wdg in (QLabel("lid"), self.box_sun_lid, QLabel("side"), self.box_sun_side):
            row.addWidget(wdg)
        f.addRow("On the box", row)
        self.box_abs = spin(0.0, 1.0, 0.05, 2, "", "Share of the sun the box's walls absorb; "
                            "dust and weathering raise it")
        self.box_abs_pick = self._solar_combo(self.box_abs)
        row = QHBoxLayout()
        row.addWidget(self.box_abs)
        row.addWidget(self.box_abs_pick, 1)
        f.addRow("Box absorptivity", row)
        self.hot_object = QCheckBox("A hot (or cold) object in view")
        self.hot_object.setToolTip("An engine, an oven wall, a neighbouring card, a cold "
                                   "window: black, at its temperature, filling a share of each "
                                   "face's view (the view factor). In a box it acts on the box")
        self.hot_object.toggled.connect(self._on_change)
        f.addRow(self.hot_object)
        self.hot_c = spin(-60, 1500, 5, 1, du.TEMP, "The object's surface temperature")
        f.addRow("Its temperature", self.hot_c)
        self.hot_top = spin(0.0, 1.0, 0.05, 3, "", "Share of the top face's view it fills "
                            "(0 - 1)")
        self.hot_bottom = spin(0.0, 1.0, 0.05, 3, "", "Share of the bottom face's view it "
                               "fills (0 - 1)")
        row = QHBoxLayout()
        for wdg in (QLabel("top"), self.hot_top, QLabel("bottom"), self.hot_bottom):
            row.addWidget(wdg)
        f.addRow("View factor", row)
        self.hot_area = UnitSpinBox(du.LENGTH_BIG, 1, 1e5, 10, 1)
        self.hot_area.setToolTip("The object's side facing the board (taken square, its "
                                 "area as this side squared)")
        self.hot_dist = UnitSpinBox(du.LENGTH_BIG, 0, 1e5, 5, 1)
        self.hot_dist.setToolTip("How far it is from the board's face")
        self.hot_area.setValue(100.0)
        self.hot_dist.setValue(50.0)
        to_top = QPushButton("Set Top")
        to_top.clicked.connect(lambda: self._work_out_view(self.hot_top))
        to_bot = QPushButton("Set Bottom")
        to_bot.clicked.connect(lambda: self._work_out_view(self.hot_bottom))
        row = QHBoxLayout()
        for wdg in (QLabel("side"), self.hot_area, QLabel("at"), self.hot_dist, to_top,
                    to_bot):
            row.addWidget(wdg)
        self.hot_calc = [self.hot_area, self.hot_dist, to_top, to_bot]
        f.addRow("Work it out", row)
        lay.addStretch(1)

        lay = self.add_page("air", "Air model")
        f = QFormLayout()
        lay.addLayout(f)
        self.air_model = combo([("Correlations (fast)", "correlations"),
                                ("Solved air (CFD)", "solved")],
                               "Correlations: textbook formulas for each face and part (seconds). "
                               "Solved air: the air round the board solved on a 3D grid over "
                               "the air region (Surroundings), still or forced, with radiation "
                               "by view factor, exchanged with the board model")
        f.addRow("Air", self.air_model)
        self.air_quality = combo(
            [(q.label, q.name) for q in AIR_QUALITIES.values()],
            "Draft takes fewer air iterations and simplifies intermediate board solves. "
            f"{DRAFT_GUIDANCE} "
            "Fine uses 20% smaller air cells and tighter convergence tests. "
            "Board mesh quality is set separately under Mesh.", default="standard")
        f.addRow("Solve quality", self.air_quality)
        self.air_device = combo(
            [("Automatic", "auto"), ("Graphics card", "gpu"), ("Processor", "cpu")],
            "Automatic uses an NVIDIA graphics card with CuPy when available. "
            "If the card cannot solve the air, FYTA uses the processor.")
        self.board_device = combo(
            [("Processor", "cpu"), ("Graphics card", "gpu")],
            "Correlations use the processor by default. The graphics card can speed up "
            "large boards but can take longer on smaller ones. FYTA uses the processor "
            "if the board or card is unsuitable. Both use the same temperature tolerance.")
        devices = QHBoxLayout()
        devices.addWidget(self.air_device)
        devices.addWidget(self.board_device)
        f.addRow("Solve on", devices)
        self.air_fine = spin(0.1, 20, 0.25, 2, du.LENGTH, "Solved air: the grid's smallest "
                             "cells, at the board's and the parts' faces. Halving it makes "
                             "up to eight times the cells")
        self.air_max = spin(0.5, 100, 1, 1, du.LENGTH_BIG, "Solved air: the grid's largest "
                            "cells, far from the board")
        f.addRow("Smallest cell", self.air_fine)
        f.addRow("Largest cell", self.air_max)
        self.air_sizes = QLabel()
        self.air_sizes.setWordWrap(True)
        f.addRow(self.air_sizes)
        self.air_turb = combo([("Laminar", "laminar"), ("LVEL (turbulent)", "lvel")],
                              "Solved air: laminar suits still air and air over parts and "
                              "boards (within 4 % on a measured heated cube). LVEL, the "
                              "electronics tools' algebraic turbulence model with their cap, "
                              "for long ducts and channels at Re_Dh over about 5 000 (a "
                              "channel's heat transfer within 16 %); over parts it reads "
                              "about 25 % high")
        f.addRow("Turbulence", self.air_turb)
        self.air_nest = QCheckBox("Fine grid only round the board")
        self.air_nest.setToolTip("Solved air: the smallest cells only in a box round the board "
                                 "and its parts, inside a coarse grid over the rest of the "
                                 "region (about half the cells, the same answer to a degree "
                                 "or two). Off: one grid, its fine lines running the whole way "
                                 "across the region. On an NVIDIA graphics card one grid is "
                                 "used either way: it is faster there")
        self.air_nest.toggled.connect(self._on_change)
        f.addRow(self.air_nest)
        self.air_precision = combo(
            [("Single", "single"), ("Double", "double")],
            "The precision used to solve the air equations. The temperatures, pressures "
            "and velocities remain in double precision at both settings.")
        f.addRow("Matrix precision", self.air_precision)
        self.air_limit = spin(50, 100000, 250, 0, "", "Maximum total air iterations. "
                              "A result that reaches this limit may still be changing.")
        f.addRow("Air iteration limit", self.air_limit)
        lay.addStretch(1)

        lay = self.add_page("convection", "Convection")
        f = QFormLayout()
        lay.addLayout(f)
        self.h_mode = combo([("Natural (still air)", "natural"), ("Forced (moving air)",
                                                                 "forced"),
                             ("Fixed coefficients", "fixed")],
                            "Natural and forced use textbook correlations (Incropera) at each "
                            "face's mean temperature; fixed uses the values below")
        f.addRow("Mode", self.h_mode)
        self.air_speed = spin(0.05, 50, 0.5, 2, du.SPEED, "Free-stream air speed along the "
                              "board (laminar / turbulent flat-plate correlation)")
        f.addRow("Air speed", self.air_speed)
        self.h_top = spin(0, 10000, 1, 2, " W/m²K", "Top-face convection coefficient")
        self.h_bottom = spin(0, 10000, 1, 2, " W/m²K", "Bottom-face convection coefficient")
        f.addRow("h top (fixed)", self.h_top)
        f.addRow("h bottom (fixed)", self.h_bottom)
        g = QGroupBox("Moving air")
        lay.addWidget(g)
        f = QFormLayout(g)
        self.flow_angle = spin(-360, 360, 45, 0, " °", "Where the air flows to, in the "
                               "board's plane: 0 along +x, 90 along +y, 180 along -x")
        f.addRow("Flow direction", self.flow_angle)
        self.air_input = combo([("Air speed", "speed"), ("Volume through a duct", "volume"),
                                ("Fan curve against the system", "fan")],
                               "Give the air as a speed, as a volume flow through the duct "
                               "the board sits in (speed = flow / duct area), or as a fan's "
                               "curve: the flow is where it meets the system's resistance")
        f.addRow("Air given as", self.air_input)
        self.air_volume = spin(0.0, 100000, 5, 1, du.FLOW, "Volume flow (1 CFM = 1.699 m³/h)")
        f.addRow("Volume flow", self.air_volume)
        self.duct_w = spin(1, 10000, 10, 1, du.LENGTH_BIG, "The duct's width across the flow")
        self.duct_h = spin(1, 1000, 5, 1, du.LENGTH_BIG, "The duct's height")
        row = QHBoxLayout()
        row.addWidget(self.duct_w)
        row.addWidget(QLabel("x"))
        row.addWidget(self.duct_h)
        f.addRow("Duct", row)
        self.fan = QTableWidget(0, 2)
        self.fan.setHorizontalHeaderLabels(headers(self.FAN_COLS))
        self.fan.verticalHeader().setVisible(False)
        self.fan.setMaximumHeight(120)
        self.fan.setToolTip("The fan's data-sheet curve: static pressure against flow, from no "
                            "flow (shut-off) to free air (1 CFM = 1.699 m³/h; 1 inH2O = "
                            "249 Pa)")
        self.fan.itemChanged.connect(self._on_change)
        f.addRow("Fan curve", self.fan)
        row = QHBoxLayout()
        b = QPushButton("Add Point")
        b.clicked.connect(self._add_fan_point)
        row.addWidget(b)
        b = QPushButton("Remove Point")
        b.clicked.connect(self._remove_fan_point)
        row.addWidget(b)
        row.addStretch(1)
        f.addRow("", row)
        self.sys_dp = spin(0.01, 100000, 5, 2, du.PRESSURE, "The system's pressure drop (duct, "
                           "filters, vents, boards) at the flow beside it; it rises with "
                           "the flow squared")
        self.sys_q = spin(0.01, 100000, 5, 1, du.FLOW, "The flow that pressure drop is at")
        row = QHBoxLayout()
        row.addWidget(self.sys_dp)
        row.addWidget(QLabel("at"))
        row.addWidget(self.sys_q)
        f.addRow("System resistance", row)
        self.bottom_same = QCheckBox("The bottom face sees the same air")
        self.bottom_same.toggled.connect(self._on_change)
        f.addRow(self.bottom_same)
        self.bottom_speed = spin(0.0, 50, 0.5, 2, du.SPEED, "Air speed under the board")
        f.addRow("Bottom air speed", self.bottom_speed)
        self.local_h = QCheckBox("Local coefficient along the flow (highest at the leading edge)")
        self.local_h.toggled.connect(self._on_change)
        f.addRow(self.local_h)
        self.air_heating = QCheckBox("Air warms along the board (parts downstream see warmer "
                                     "air)")
        self.air_heating.toggled.connect(self._on_change)
        f.addRow(self.air_heating)
        self.ch_top = spin(0.5, 1000, 1, 1, du.LENGTH_BIG, "Height of the air channel over the top "
                           "face: to the lid, or the next card")
        self.ch_bot = spin(0.5, 1000, 1, 1, du.LENGTH_BIG, "Height of the air channel under the "
                           "bottom face")
        row = QHBoxLayout()
        row.addWidget(QLabel("top"))
        row.addWidget(self.ch_top)
        row.addWidget(QLabel("bottom"))
        row.addWidget(self.ch_bot)
        f.addRow("Channel height", row)
        self.mixing = spin(0.0, 100, 0.5, 2, du.LENGTH_BIG, "Warming air mixes sideways between strips: "
                           "a plume widens as sqrt(2 x this x distance). 0: no mixing. An "
                           "assumption to tune, not a measured value")
        self.mixing.setSpecialValueText("none")
        f.addRow("Sideways mixing", self.mixing)
        self.wakes = QCheckBox("Wakes behind tall parts")
        self.wakes.setToolTip("Behind parts taller than 1 mm the coefficient drops (the "
                              "recirculation, about 2 heights) then peaks where the flow "
                              "reattaches, as wall-mounted cube studies show; the factors are "
                              "assumptions")
        self.wakes.toggled.connect(self._on_change)
        f.addRow(self.wakes)
        self.wake_factor = spin(0.05, 1.0, 0.05, 2, "", "Factor on the coefficient in the "
                                "recirculation behind a tall part (assumed)")
        self.wake_peak = spin(1.0, 3.0, 0.05, 2, "", "Factor where the flow reattaches, "
                              "falling back to 1 over 4 heights (assumed)")
        row = QHBoxLayout()
        row.addWidget(QLabel("behind x"))
        row.addWidget(self.wake_factor)
        row.addWidget(QLabel("reattaching x"))
        row.addWidget(self.wake_peak)
        f.addRow("Wake factors", row)
        self.speed_note = QLabel("")
        f.addRow("", self.speed_note)
        lay.addStretch(1)

        lay = self.add_page("enclosure", "Enclosure")
        f = QFormLayout()
        lay.addLayout(f)
        self.enclosure = QCheckBox("The board is in a box (one air temperature inside)")
        self.enclosure.setToolTip("All the board's heat leaves through the box's walls (and "
                                  "any air through it): the box's air, warmer than the room, "
                                  "is the board's ambient. Margins are still judged against "
                                  "the room.")
        self.enclosure.toggled.connect(self._on_change)
        f.addRow(self.enclosure)
        self.box_l = spin(1, 5000, 10, 1, du.LENGTH_BIG, "Outside length")
        self.box_w = spin(1, 5000, 10, 1, du.LENGTH_BIG, "Outside width")
        self.box_h = spin(1, 5000, 5, 1, du.LENGTH_BIG, "Outside height")
        row = QHBoxLayout()
        for wdg in (self.box_l, QLabel("x"), self.box_w, QLabel("x"), self.box_h):
            row.addWidget(wdg)
        f.addRow("Size", row)
        self.box_wall = spin(0.05, 50, 0.5, 2, du.LENGTH_BIG, "Wall thickness")
        self.box_k = spin(0.01, 500, 1, 2, " W/m·K", "Wall conductivity: aluminium 167 "
                          "(6061-T6), steel about 50, ABS / polycarbonate about 0.2")
        row = QHBoxLayout()
        row.addWidget(self.box_wall)
        row.addWidget(self.box_k)
        f.addRow("Wall", row)
        self.box_eps = spin(0.01, 1.0, 0.05, 2, "", "Emissivity of the walls, inside and out "
                            "(anodised aluminium 0.77, painted about 0.9, bare 0.05 - 0.2)")
        f.addRow("Wall emissivity", self.box_eps)
        self.box_vent = spin(0.0, 100000, 1, 2, du.FLOW, "Room air through the box (vents, a "
                             "fan); 0: sealed. A fan set under Moving air also counts")
        self.box_vent.setSpecialValueText("sealed")
        f.addRow("Air through it", self.box_vent)
        self.box_standoff = spin(0.0, 5000, 1, 1, du.LENGTH_BIG, "The gap between the "
                                 "board's bottom face and the wall it faces (the floor, for "
                                 "a board lying flat): its standoffs' height. It moves no "
                                 "temperature: the Checklist uses it to say whether the "
                                 "board fits and whether a wall is close to a face. 0: not "
                                 "given (the Checklist then takes the best case)")
        self.box_standoff.setSpecialValueText("not given")
        f.addRow("Board standoff", self.box_standoff)
        lay.addStretch(1)

        v = self.add_page("contacts", "Contacts")
        intro = QLabel("Where a board face touches a chassis, a cold plate or a gap pad: "
                       "a rectangle or a part's footprint (a mounting hole), held at "
                       "a temperature or joined through an area resistance (as gap-pad "
                       "data sheets give). Blank temperature: the ambient.")
        intro.setWordWrap(True)
        v.addWidget(intro)
        self.contacts = QTableWidget(0, len(self.CONTACT_COLS))
        self.contacts.setHorizontalHeaderLabels(headers(self.CONTACT_COLS))
        self.contacts.verticalHeader().setVisible(False)
        self.contacts.setItemDelegateForColumn(
            1, _ComboDelegate(lambda _r: ["top", "bottom"], self.contacts))
        self.contacts.setItemDelegateForColumn(
            4, _ComboDelegate(lambda _r: ["resistance", "fixed"], self.contacts))
        self.contacts.itemChanged.connect(self._on_contact_edit)
        self.contacts.setMinimumHeight(110)
        v.addWidget(self.contacts, 1)
        row = QHBoxLayout()
        add = QPushButton("Add Contact")
        add.clicked.connect(self._add_contact)
        rem = QPushButton("Remove Contact")
        rem.clicked.connect(self._remove_contact)
        row.addWidget(add)
        row.addWidget(rem)
        row.addStretch(1)
        v.addLayout(row)

        lay = self.add_page("materials", "Materials and vias")
        f = QFormLayout()
        lay.addLayout(f)
        self.dielectric = combo([(n, n) for n in mt.dielectrics()],
                                "Material of every laminate ply without its own choice on "
                                "the Stackup tab")
        f.addRow("Default dielectric", self.dielectric)
        self.conductor = combo([(f"{n} ({c.k:g} W/m·K)", n)
                                for n, c in mt.conductors().items()],
                               "Conductivity of the copper layers and via barrels")
        f.addRow("Copper", self.conductor)
        self.base_layer = combo([("None", "")],
                                "An insulated metal substrate board: the copper layer that is "
                                "the board's metal base, solid over the whole board. Set its "
                                "thickness on the Stackup tab. Pedestals rise from it")
        f.addRow("Metal base", self.base_layer)
        self.base_metal = combo([(f"{n} ({c.k:g} W/m·K)", n)
                                 for n, c in mt.coin_materials().items()],
                                "The metal base's metal: copper is NCAB's recommendation for "
                                "pedestals; an aluminium base is possible without plating",
                                default=mt.DEFAULT_COIN)
        f.addRow("Base metal", self.base_metal)
        self.include_vias = QCheckBox("Model vias and plated holes as copper barrels")
        self.include_vias.toggled.connect(self._on_change)
        f.addRow(self.include_vias)
        self.plating = spin(0.001, 0.2, 0.005, 3, du.LENGTH, "Copper wall thickness of "
                            "through-via and plated component-hole barrels. 25 um is assumed "
                            "unless you set it: ask the fabricator (IPC-6012 Class 2 asks for "
                            "20 um on average, Class 3 for 25)")
        f.addRow("Plating, through and component holes", self.plating)
        self.plating_blind = spin(0.001, 0.2, 0.005, 3, du.LENGTH, "Copper wall of blind vias "
                                  "(one end on an outer layer), plated with the outer layers")
        f.addRow("Plating, blind vias", self.plating_blind)
        self.plating_buried = spin(0.001, 0.2, 0.005, 3, du.LENGTH, "Copper wall of buried "
                                   "vias (both ends inside), plated with their core: "
                                   "thinner, 15 um assumed")
        f.addRow("Plating, buried vias", self.plating_buried)
        self.plating_micro = spin(0.001, 0.2, 0.005, 3, du.LENGTH, "Copper wall of microvias "
                                  "(one dielectric, drill 0.15 mm or less): 12 um assumed. "
                                  "Plating thicker than half the drill closes the hole")
        f.addRow("Plating, microvias", self.plating_micro)
        self.fill_mode = combo([(FILL_MODE_LABELS[m], m) for m in FILL_MODES],
                               "Which vias have their bore filled. As the design says: the "
                               "vias its IPC-4761 type marks as filled (V, VI, VII), with the "
                               "fill material it names (Altium) or the one below. A fill "
                               "adds to the plated wall: copper plated shut about triples a "
                               "0.3 mm via's conduction, solder adds a third, a paste a few "
                               "percent, an epoxy plug almost nothing")
        f.addRow("Vias filled", self.fill_mode)
        self.via_fill = combo([(n if v.k is None else f"{n} ({v.k:g} W/m·K)", n)
                           for n, v in mt.via_fills().items()],
                          "The fill of every via when all are filled; else of a via the "
                          "design marks as filled without naming a material FYTA knows")
        f.addRow("Via fill material", self.via_fill)
        self.pth_solder = QCheckBox("Through-hole parts' holes are solder-filled (leads "
                                    "soldered in)")
        self.pth_solder.setToolTip(
            "The plated holes of fitted through-hole parts are taken as full of solder, "
            "which carries heat between the layers beside the barrel's wall. Parts with one "
            "pad (mounting holes, test points) and pads of no part stay empty. Off: every "
            "component hole is an empty tube, as on a bare board (also right for press-fit "
            "pins)")
        self.pth_solder.toggled.connect(self._on_change)
        f.addRow(self.pth_solder)
        self.part_bodies = QCheckBox("Model part bodies (top and sides to the air, the board "
                                     "under them joined across the gap)")
        self.part_bodies.setToolTip("Off: a two-resistor part's case loses heat from its top "
                                    "only, and the board under it is simply covered")
        self.part_bodies.toggled.connect(self._on_change)
        f.addRow(self.part_bodies)
        self.board_edges = QCheckBox("Board edges lose heat (convection and radiation)")
        self.board_edges.setToolTip("Off: the edges of the board and its cut-outs are "
                                    "adiabatic")
        self.board_edges.toggled.connect(self._on_change)
        f.addRow(self.board_edges)
        self.laminate_sheets = QCheckBox("Heat spreads through thick laminate (hidden "
                                         "sheets in it)")
        self.laminate_sheets.setToolTip(
            "Laminate between two copper layers thicker than 0.4 mm is cut by up to three "
            "hidden sheets, so heat from a small part spreads as it goes through it. Off: "
            "one step from copper layer to copper layer, which runs a small part over a "
            "thick core cool. On adds unknowns, so a 2-layer board solves slower")
        self.laminate_sheets.toggled.connect(self._on_change)
        f.addRow(self.laminate_sheets)
        lay.addStretch(1)

        v = self.add_page("coins", "Copper coins")
        self.coins = QTableWidget(0, len(self.COIN_COLS))
        self.coins.setHorizontalHeaderLabels(headers(self.COIN_COLS))
        self.coins.verticalHeader().setVisible(False)
        self.coins.setToolTip(
            "Solid metal blocks through the board (blank layers: its whole thickness): a "
            "rectangle, an outline read from a drawing layer, or a part's exposed pad or body "
            "grown by a margin. Bonded: plated over or soldered in. Press-fit: joined to the "
            "layers through its side wall's area resistance. A pedestal is the metal base "
            "rising to the circuit layer (From layer; blank: its part's side), of the base's "
            "metal")
        self.coins.setItemDelegateForColumn(
            2, _ComboDelegate(lambda _r: [FIT_LABELS[f] for f in FITS], self.coins))
        self.coins.setItemDelegateForColumn(
            5, _ComboDelegate(lambda _r: list(mt.coin_materials()), self.coins))
        self.coins.setItemDelegateForColumn(
            6, _ComboDelegate(lambda _r: [BOND_LABELS[b] for b in BONDS], self.coins))
        self.coins.setItemDelegateForColumn(
            8, _ComboDelegate(lambda _r: [KIND_LABELS[k] for k in KINDS], self.coins))
        for col in (9, 10):
            self.coins.setItemDelegateForColumn(
                col, _ComboDelegate(lambda _r: ["", *self._copper_names()], self.coins))
        self.coins.itemChanged.connect(self._on_contact_edit)
        self.coins.setMinimumHeight(110)
        v.addWidget(self.coins, 1)
        row = QHBoxLayout()
        add = QPushButton("Add Coin")
        add.clicked.connect(self._add_coin)
        rem = QPushButton("Remove Coin")
        rem.clicked.connect(self._remove_coin)
        from_layer = QPushButton("Coins From Layer…")
        from_layer.setToolTip("Read coin outlines from a drawing layer of the design (an "
                              "Altium mechanical layer, a KiCad user layer) or a Gerber file")
        from_layer.clicked.connect(self._coins_from_layer)
        for b in (add, rem, from_layer):
            row.addWidget(b)
        row.addStretch(1)
        v.addLayout(row)

        lay = self.add_page("mesh", "Mesh")
        f = QFormLayout()
        lay.addLayout(f)
        self.mesh_quality = combo(
            [(MESH_QUALITY_LABELS[q], q) for q in MESH_QUALITIES],
            "Draft: larger triangles over the board and near the hot parts, for quick runs "
            "while setting a design up. Fine: smaller ones, to check that the answer no "
            "longer moves with the mesh. The Checklist notes a Draft mesh")
        f.addRow("Quality", self.mesh_quality)
        self.mesh_mode = combo([("Automatic", "auto"),
                                ("Follow every copper edge", "conforming"),
                                ("Copper share of each triangle", "coverage")],
                               "Automatic follows every copper edge unless the board is too "
                               "dense for it (many layers of fine copper), then gives each "
                               "triangle its exact share of copper on each layer. Near the "
                               "hot parts the mesh is fine either way.")
        f.addRow("Copper in the mesh", self.mesh_mode)
        self.mesh_area = spin(0, 100, 0.1, 3, " mm²", "Largest triangle; 0 picks one for "
                              "about 30 000 triangles over the board (40 000 when meshed "
                              "by copper share) at Standard quality, larger at Draft and "
                              "smaller at Fine")
        self.mesh_area.setSpecialValueText("automatic")
        f.addRow("Largest triangle", self.mesh_area)
        self.simplify = spin(0.0, 0.5, 0.005, 3, du.LENGTH, "Copper edges are simplified by "
                             "this much before meshing")
        f.addRow("Simplify copper by", self.simplify)
        lay.addStretch(1)
        # A single mapping drives loading, saving and finding an overridden field.
        self.fields: dict[str, QWidget] = {
            "ambient_c": self.ambient,
            "orientation": self.orientation,
            "surround_same": self.surround_same,
            "surround_c": self.surround,
            "surround_split": self.surround_split,
            "surround_bottom_c": self.surround_bottom,
            "altitude_m": self.altitude,
            "radiation": self.radiation,
            "emissivity": self.emissivity,
            "sun": self.sun,
            "sun_top_w_m2": self.sun_top,
            "sun_bottom_w_m2": self.sun_bottom,
            "solar_absorptivity": self.solar_abs,
            "box_sun_lid_w_m2": self.box_sun_lid,
            "box_sun_side_w_m2": self.box_sun_side,
            "box_absorptivity": self.box_abs,
            "hot_object": self.hot_object,
            "hot_object_c": self.hot_c,
            "hot_view_top": self.hot_top,
            "hot_view_bottom": self.hot_bottom,
            "air_model": self.air_model,
            "air_quality": self.air_quality,
            "air_device": self.air_device,
            "board_device": self.board_device,
            "air_fine_mm": self.air_fine,
            "air_max_mm": self.air_max,
            "air_turbulence": self.air_turb,
            "air_nest": self.air_nest,
            "air_precision": self.air_precision,
            "air_max_iterations": self.air_limit,
            "h_mode": self.h_mode,
            "air_speed_m_s": self.air_speed,
            "h_top": self.h_top,
            "h_bottom": self.h_bottom,
            "flow_angle_deg": self.flow_angle,
            "air_input": self.air_input,
            "air_volume_m3_h": self.air_volume,
            "duct_width_mm": self.duct_w,
            "duct_height_mm": self.duct_h,
            "fan_curve": self.fan,
            "system_dp_pa": self.sys_dp,
            "system_flow_m3_h": self.sys_q,
            "bottom_air_same": self.bottom_same,
            "air_speed_bottom_m_s": self.bottom_speed,
            "local_h": self.local_h,
            "air_heating": self.air_heating,
            "channel_top_mm": self.ch_top,
            "channel_bottom_mm": self.ch_bot,
            "air_mixing_mm": self.mixing,
            "wakes": self.wakes,
            "wake_factor": self.wake_factor,
            "wake_peak": self.wake_peak,
            "enclosure": self.enclosure,
            "box_l_mm": self.box_l,
            "box_w_mm": self.box_w,
            "box_h_mm": self.box_h,
            "box_wall_mm": self.box_wall,
            "box_wall_k": self.box_k,
            "box_emissivity": self.box_eps,
            "box_vent_m3_h": self.box_vent,
            "box_standoff_mm": self.box_standoff,
            "contacts": self.contacts,
            "coins": self.coins,
            "dielectric": self.dielectric,
            "conductor": self.conductor,
            "base_layer": self.base_layer,
            "base_metal": self.base_metal,
            "include_vias": self.include_vias,
            "via_plating_mm": self.plating,
            "plating_blind_mm": self.plating_blind,
            "plating_buried_mm": self.plating_buried,
            "plating_micro_mm": self.plating_micro,
            "via_fill_mode": self.fill_mode,
            "via_fill": self.via_fill,
            "pth_solder": self.pth_solder,
            "part_bodies": self.part_bodies,
            "board_edges": self.board_edges,
            "laminate_sheets": self.laminate_sheets,
            "mesh_quality": self.mesh_quality,
            "mesh_mode": self.mesh_mode,
            "mesh_max_area_mm2": self.mesh_area,
            "mesh_simplify_mm": self.simplify,
        }
        self.field_pages = {key: i for i in range(self.stack.count())
                            for key, field in self.fields.items()
                            if (page := self.stack.widget(i)) and page.isAncestorOf(field)}
        self._shown_fields: dict = {}
        self.pages.setCurrentRow(0)

    CONTACT_COLS = ["Name", "Face", "Part (or blank)", ("Rectangle x0 y0 x1 y1", du.LENGTH),
                    "Mode", ("Area resistance", du.CONTACT_RES), ("Chassis", du.TEMP)]
    FAN_COLS = [("Flow", du.FLOW), ("Pressure", du.PRESSURE)]
    COIN_COLS = ["Name", "Part (or blank)", "Outline", ("Margin", du.LENGTH),
                 ("Rectangle x0 y0 x1 y1", du.LENGTH), "Metal", "Bond",
                 ("Side wall", du.CONTACT_RES), "Kind", "From layer", "To layer"]

    def _show_status(self) -> None:
        """A word beside each page's name on how it is set, so a page need not
        be opened to see that it is off or what mode it is in."""
        radiation = ["on" if self.radiation.isChecked() else "off"]
        if self.sun.isChecked():
            radiation.append("sun")
        if self.hot_object.isChecked():
            radiation.append("hot object")
        modes = {"natural": "natural", "forced": "forced", "fixed": "fixed h"}
        meshes = {"auto": "automatic", "conforming": "copper edges", "coverage": "copper share"}
        n = self.contacts.rowCount()
        n_coins = self.coins.rowCount()
        air = "correlations"
        if self.air_model.currentData() == "solved":
            quality = AIR_QUALITIES[self.air_quality.currentData()]
            cell = self.air_fine.value() * quality.grid_scale
            air = f"solved, {du.fmt(cell, du.LENGTH, '.2g')}"
            if quality.name != "standard":
                air += f", {quality.name}"
        elif self.board_device.currentData() == "gpu":
            air += ", GPU requested"
        status = {
            "surroundings": du.fmt(self.ambient.value(), du.TEMP, ".3g"),
            "radiation": ", ".join(radiation),
            "air": air,
            "convection": modes.get(str(self.h_mode.currentData()), ""),
            "enclosure": "in a box" if self.enclosure.isChecked() else "none",
            "contacts": str(n) if n else "none",
            "coins": str(n_coins) if n_coins else "none",
            "materials": self.dielectric.currentText().split(" (")[0],
            "mesh": ", ".join(w for w in (
                meshes.get(str(self.mesh_mode.currentData()), ""),
                {"draft": "draft", "fine": "fine"}.get(str(self.mesh_quality.currentData()), ""))
                if w),
        }
        self.set_status(status)

    def fill(self) -> None:
        s = editing_settings(self.main)
        self._filling = True
        self._fill_base_layers(s)       # its choices are the design's own layers
        for key, widget in self.fields.items():
            value = getattr(s, key)
            if isinstance(widget, QCheckBox):
                widget.setChecked(value)
            elif isinstance(widget, QComboBox):
                widget.setCurrentIndex(max(widget.findData(value), 0))
            elif isinstance(widget, QDoubleSpinBox):
                widget.setValue(value)
        self.fan.blockSignals(True)
        self.fan.setHorizontalHeaderLabels(headers(self.FAN_COLS))
        self.fan.setRowCount(len(s.fan_curve))
        for r, (q, pr) in enumerate(s.fan_curve):
            self.fan.setItem(r, 0, unit_item(q, du.FLOW))
            self.fan.setItem(r, 1, unit_item(pr, du.PRESSURE))
        self.fan.blockSignals(False)
        self._fill_contacts(s)
        self._fill_coins(s)
        self._filling = False
        self._enable()
        # Compare displayed values. An inherited value may have more significant
        # digits than its spin box or a contact's table cell can display.
        self._shown_fields = self._values()
        self.mark_changes()

    def mark_changes(self) -> None:
        s = editing(self.main)
        keys = set(s.conditions) if s else set()
        for key, field in self.fields.items():
            mark_field(field, key in keys)
        pages = {self.field_pages.get(k) for k in keys}
        for i in range(self.pages.count()):
            item = self.pages.item(i)
            label = item.text().removesuffix("  •")
            item.setText(label + ("  •" if i in pages else ""))

    def _enable(self) -> None:
        self._show_status()
        solved = self.air_model.currentData() == "solved"
        self.air_quality.setEnabled(solved)
        self.air_device.setVisible(solved)
        self.air_device.setEnabled(solved)
        self.board_device.setVisible(not solved)
        self.board_device.setEnabled(not solved)
        self.air_precision.setEnabled(solved)
        self.air_limit.setEnabled(solved)
        quality = AIR_QUALITIES[self.air_quality.currentData()]
        fine = self.air_fine.value()
        fine, coarse = quality.grid(fine, max(fine, self.air_max.value()))
        self.air_sizes.setText(
            f"{quality.label} targets {du.fmt_g(fine, du.LENGTH)} near solids "
            f"and up to {du.fmt_g(coarse, du.LENGTH_BIG)} farther away.")
        self.air_sizes.setVisible(solved)
        self.air_fine.setEnabled(solved)
        self.air_max.setEnabled(solved)
        self.air_turb.setEnabled(solved)
        self.air_nest.setEnabled(solved and self.air_device.currentData() != "gpu")
        mode = self.h_mode.currentData()
        forced = mode == "forced"
        volume = self.air_input.currentData() in ("volume", "fan")
        fan = self.air_input.currentData() == "fan"
        self.air_speed.setEnabled(forced and not volume)
        for wdg in (self.fan, self.sys_dp, self.sys_q):
            wdg.setEnabled(forced and fan)
        heating = forced and self.air_heating.isChecked()
        self.mixing.setEnabled(heating)
        self.wakes.setEnabled(forced)
        self.wake_factor.setEnabled(forced and self.wakes.isChecked())
        self.wake_peak.setEnabled(forced and self.wakes.isChecked())
        for wdg in (self.box_l, self.box_w, self.box_h, self.box_wall, self.box_k,
                    self.box_eps, self.box_vent, self.box_standoff):
            wdg.setEnabled(self.enclosure.isChecked())
        for wdg in (self.flow_angle, self.air_input, self.bottom_same, self.local_h,
                    self.air_heating):
            wdg.setEnabled(forced)
        self.air_volume.setEnabled(forced and volume and not fan)
        for wdg in (self.duct_w, self.duct_h):
            wdg.setEnabled(forced and volume)
        self.bottom_speed.setEnabled(forced and not self.bottom_same.isChecked())
        self.ch_top.setEnabled(forced and self.air_heating.isChecked())
        self.ch_bot.setEnabled(forced and self.air_heating.isChecked())
        own = not self.surround_same.isChecked()
        self.surround.setEnabled(own)
        self.surround_split.setEnabled(own)
        self.surround_bottom.setEnabled(own and self.surround_split.isChecked())
        sun, boxed = self.sun.isChecked(), self.enclosure.isChecked()
        for wdg in (self.sun_top, self.sun_bottom, self.solar_abs, self.solar_pick):
            wdg.setEnabled(sun and not boxed)
        for wdg in (self.box_sun_lid, self.box_sun_side, self.box_abs, self.box_abs_pick):
            wdg.setEnabled(sun and boxed)
        for wdg in (self.hot_c, self.hot_top, self.hot_bottom, *self.hot_calc):
            wdg.setEnabled(self.hot_object.isChecked())
        if forced and volume:
            area = self.duct_w.value() * self.duct_h.value() * 1e-6
            q = self.air_volume.value()
            pre = ""
            if fan:
                from fyta.fans import operating_point
                op = operating_point(self._read_fan(), self.sys_dp.value(), self.sys_q.value())
                if op is None:
                    self.speed_note.setText("Give the fan's curve: at least two points.")
                    return
                q = op.flow_m3_h
                pre = (f"The fan runs at {du.fmt(q, du.FLOW, '.3g')} and "
                       f"{du.fmt(op.pressure_pa, du.PRESSURE, '.3g')}: ")
            v = q / 3600.0 / max(area, 1e-9)
            self.speed_note.setText(f"{pre}{du.fmt(v, du.SPEED, '.3g')} in the duct")
        else:
            self.speed_note.setText("")
        self.h_top.setEnabled(mode == "fixed")
        self.h_bottom.setEnabled(mode == "fixed")
        self.emissivity.setEnabled(self.radiation.isChecked())
        self.emis_pick.setEnabled(self.radiation.isChecked())
        vias = self.include_vias.isChecked()
        for wdg in (self.plating, self.plating_blind, self.plating_buried, self.plating_micro,
                    self.fill_mode, self.pth_solder):
            wdg.setEnabled(vias)
        self.via_fill.setEnabled(vias and self.fill_mode.currentData() != FILL_NONE)

    def _values(self) -> dict:
        values: dict = {"fan_curve": self._read_fan(), "contacts": self._read_contacts(),
                        "coins": self._read_coins()}
        for key, widget in self.fields.items():
            if isinstance(widget, QCheckBox):
                values[key] = widget.isChecked()
            elif isinstance(widget, QComboBox):
                values[key] = widget.currentData()
            elif isinstance(widget, QDoubleSpinBox):
                values[key] = widget.value()
        values["air_max_iterations"] = int(self.air_limit.value())
        values["air_max_mm"] = max(self.air_max.value(), self.air_fine.value())
        return values

    def settings(self) -> ThermalSettings:
        s = editing_settings(self.main)
        for key, value in self._values().items():
            setattr(s, key, value)
        return s

    # --- the fan's curve ---------------------------------------------------------------

    def _read_fan(self) -> list[list[float]]:
        out = []
        for r in range(self.fan.rowCount()):
            a, b = self.fan.item(r, 0), self.fan.item(r, 1)
            if a is None or b is None:
                continue
            try:
                q, p = item_si(a, du.FLOW), item_si(b, du.PRESSURE)
            except ValueError:
                continue
            if q is None or p is None:
                continue
            out.append([q, p])
        return sorted(out)

    def _add_fan_point(self) -> None:
        r = self.fan.rowCount()
        self.fan.blockSignals(True)
        self.fan.insertRow(r)
        self.fan.setItem(r, 0, QTableWidgetItem(""))
        self.fan.setItem(r, 1, QTableWidgetItem(""))
        self.fan.blockSignals(False)

    def _remove_fan_point(self) -> None:
        r = self.fan.currentRow()
        if r >= 0:
            self.fan.removeRow(r)
            self._on_change()

    # --- chassis contacts -----------------------------------------------------------

    def _fill_contacts(self, s: ThermalSettings) -> None:
        from fyta.contacts import load_contacts
        t = self.contacts
        cs = load_contacts(s)
        t.blockSignals(True)
        t.setHorizontalHeaderLabels(headers(self.CONTACT_COLS))
        t.setRowCount(len(cs))
        for r, c in enumerate(cs):
            rect = QTableWidgetItem()
            shown = " ".join(_unit_text(v, du.LENGTH) for v in c.rect)
            rect.setText(shown)
            rect.setData(UNIT_ROLE, (shown, list(c.rect)))
            vals = [c.name, c.side, c.designator, rect, c.mode,
                    unit_item(c.r_k_cm2_w, du.CONTACT_RES), unit_item(c.t_c, du.TEMP)]
            for col, v in enumerate(vals):
                t.setItem(r, col, v if isinstance(v, QTableWidgetItem) else QTableWidgetItem(v))
        t.blockSignals(False)
        t.resizeColumnsToContents()

    def _read_contacts(self) -> list[dict]:
        from fyta.contacts import Contact
        out = []
        t = self.contacts
        for r in range(t.rowCount()):
            def cell(col: int, r: int = r) -> str:
                it = t.item(r, col)
                return it.text().strip() if it is not None else ""
            d: dict = {"name": cell(0) or f"Contact {r + 1}", "side": cell(1) or "bottom",
                       "designator": cell(2), "mode": cell(4) or "resistance"}
            rect_item = t.item(r, 3)
            held = rect_item.data(UNIT_ROLE) if rect_item is not None else None
            if isinstance(held, (tuple, list)) and cell(3) == str(held[0]).strip():
                rect = list(held[1])
            else:
                rect = [du.try_parse(x, du.LENGTH) for x in cell(3).replace(",", " ").split()]
            if len(rect) == 4 and all(v is not None for v in rect):
                d["rect"] = rect
            for key, col, kind in (("r_k_cm2_w", 5, du.CONTACT_RES), ("t_c", 6, du.TEMP)):
                try:
                    v = item_si(t.item(r, col), kind)
                    if v is not None:
                        d[key] = v
                except ValueError:
                    pass
            out.append(Contact.from_dict(d).to_dict())
        return out

    def _on_contact_edit(self, _item) -> None:
        self._on_change()

    def _add_contact(self) -> None:
        t = self.contacts
        r = t.rowCount()
        t.blockSignals(True)
        t.insertRow(r)
        for col, v in enumerate([f"Contact {r + 1}", "bottom", "", "", "resistance",
                                 unit_item(1.0, du.CONTACT_RES), ""]):
            t.setItem(r, col, v if isinstance(v, QTableWidgetItem) else QTableWidgetItem(v))
        t.blockSignals(False)
        self._on_change()

    def _remove_contact(self) -> None:
        r = self.contacts.currentRow()
        if r >= 0:
            self.contacts.removeRow(r)
            self._on_change()

    def _copper_names(self) -> list[str]:
        board = getattr(self.main, "board", None)
        try:
            return [c.name for c in board.stackup.copper] if board is not None else []
        except Exception:  # noqa: BLE001 - no stackup: no names to offer
            return []

    def _fill_base_layers(self, s: ThermalSettings) -> None:
        c = self.base_layer
        c.blockSignals(True)
        c.clear()
        c.addItem("None", "")
        names = self._copper_names()
        for n in names:
            c.addItem(n, n)
        if s.base_layer and s.base_layer not in names:
            c.addItem(f"{s.base_layer} (not in the stackup)", s.base_layer)
        c.setCurrentIndex(max(c.findData(s.base_layer), 0))
        c.blockSignals(False)

    # --- copper coins -----------------------------------------------------------------

    #: The coin's full dict on its name cell, so an outline read from a layer
    #: (which the table does not show) comes back.
    _COIN_ROLE = Qt.ItemDataRole.UserRole + 7

    def _fill_coins(self, s: ThermalSettings) -> None:
        from fyta.coins import load_coins
        t = self.coins
        cs = load_coins(s)
        t.blockSignals(True)
        t.setHorizontalHeaderLabels(headers(self.COIN_COLS))
        t.setRowCount(len(cs))
        for r, c in enumerate(cs):
            name = QTableWidgetItem(c.name)
            name.setData(self._COIN_ROLE, c.to_dict())
            rect = QTableWidgetItem()
            if c.polygon:
                rect.setText(c.where())
                rect.setFlags(rect.flags() & ~Qt.ItemFlag.ItemIsEditable)
                rect.setToolTip("Read from the design: remove the coin and read the layer "
                                "again to change it")
            else:
                shown = " ".join(_unit_text(v, du.LENGTH) for v in c.rect)
                rect.setText(shown)
                rect.setData(UNIT_ROLE, (shown, list(c.rect)))
            vals = [name, c.designator, FIT_LABELS.get(c.fit, c.fit),
                    unit_item(c.margin_mm, du.LENGTH), rect, c.material,
                    BOND_LABELS.get(c.bond, c.bond), unit_item(c.r_k_cm2_w, du.CONTACT_RES),
                    KIND_LABELS.get(c.kind, c.kind), c.top, c.bottom]
            for col, v in enumerate(vals):
                t.setItem(r, col, v if isinstance(v, QTableWidgetItem) else QTableWidgetItem(v))
        t.blockSignals(False)
        t.resizeColumnsToContents()

    def _read_coins(self) -> list[dict]:
        from fyta.coins import Coin
        out = []
        t = self.coins
        fits = {v: k for k, v in FIT_LABELS.items()}
        bonds = {v: k for k, v in BOND_LABELS.items()}
        kinds = {v: k for k, v in KIND_LABELS.items()}
        for r in range(t.rowCount()):
            def cell(col: int, r: int = r) -> str:
                it = t.item(r, col)
                return it.text().strip() if it is not None else ""
            name_item = t.item(r, 0)
            held = name_item.data(self._COIN_ROLE) if name_item is not None else None
            d: dict = dict(held) if isinstance(held, dict) else {}
            d.update({"name": cell(0) or f"Coin {r + 1}", "designator": cell(1),
                      "fit": fits.get(cell(2), cell(2)), "material": cell(5),
                      "bond": bonds.get(cell(6), cell(6)),
                      "kind": kinds.get(cell(8), cell(8)), "top": cell(9),
                      "bottom": cell(10)})
            if not d.get("polygon"):
                d.pop("rect", None)
                rect_item = t.item(r, 4)
                kept = rect_item.data(UNIT_ROLE) if rect_item is not None else None
                if isinstance(kept, (tuple, list)) and cell(4) == str(kept[0]).strip():
                    rect = list(kept[1])
                else:
                    rect = [du.try_parse(x, du.LENGTH)
                            for x in cell(4).replace(",", " ").split()]
                if len(rect) == 4 and all(v is not None for v in rect):
                    d["rect"] = rect
            for key, col, kind in (("margin_mm", 3, du.LENGTH),
                                   ("r_k_cm2_w", 7, du.CONTACT_RES)):
                try:
                    v = item_si(t.item(r, col), kind)
                    if v is not None:
                        d[key] = v
                except ValueError:
                    pass
            out.append(Coin.from_dict(d).to_dict())
        return out

    def _append_coins(self, coins: list[dict]) -> None:
        s = editing_settings(self.main)
        s.coins = self._read_coins() + [dict(c) for c in coins]
        self._fill_coins(s)
        self._on_change()

    def _add_coin(self) -> None:
        from fyta.coins import Coin
        self._append_coins([Coin(name=f"Coin {self.coins.rowCount() + 1}").to_dict()])

    def _remove_coin(self) -> None:
        r = self.coins.currentRow()
        if r >= 0:
            self.coins.removeRow(r)
            self._on_change()

    def _coins_from_layer(self) -> None:
        board = getattr(self.main, "board", None)
        if board is None:
            return
        from fyta.viewer.coin_layer_dialog import pick_coins
        coins = pick_coins(self, board, start=self.coins.rowCount() + 1)
        if coins:
            self._append_coins([c.to_dict() for c in coins])

    def _solar_combo(self, target: QDoubleSpinBox) -> QComboBox:
        """A "pick a surface" list setting *target* to a sourced solar
        absorptivity."""
        c = QComboBox()
        c.addItem("Pick a surface…", None)
        for name, e in mt.solar_absorptivities().items():
            c.addItem(f"{name} ({e.value:g})", e.value)
            c.setItemData(c.count() - 1, f"{e.source}\n{e.assumption}", Qt.ItemDataRole.ToolTipRole)

        def picked(index: int) -> None:
            v = c.itemData(index)
            if v is not None:
                target.setValue(float(v))
            c.setCurrentIndex(0)
        c.activated.connect(picked)
        return c

    def _work_out_view(self, target: QDoubleSpinBox) -> None:
        """Set *target* to the view factor of a square object of the side
        and distance given, centred over the board (as discs:
        :func:`fyta.thermal.view_factor.facing`)."""
        from fyta.thermal.build import board_outline
        from fyta.thermal.view_factor import facing
        board = self.main.board
        try:
            area = float(board_outline(board).area) if board is not None else 0.0
        except Exception:  # noqa: BLE001 - no outline: say so below
            area = 0.0
        if area <= 0:
            self.main.notify("Open a design first: the view factor needs the board's size.")
            return
        side = self.hot_area.value()
        target.setValue(facing(area, side * side, self.hot_dist.value()))

    def _on_emis_pick(self, index: int) -> None:
        v = self.emis_pick.itemData(index)
        if v is not None:
            self.emissivity.setValue(float(v))
        self.emis_pick.setCurrentIndex(0)

    def _on_change(self, *_args) -> None:
        if self._filling or self.main.project is None:
            return
        self._enable()
        s = editing(self.main)
        if s is None:
            self.main.project.thermal_settings = self.settings().to_dict()
            self.changed.emit()
            return
        values = self._values()
        changed = {k: v for k, v in values.items() if v != self._shown_fields.get(k)}
        if changed:
            self._shown_fields = values
            s.update_conditions(ThermalSettings.from_dict(self.main.project.thermal_settings),
                                changed)
            self.mark_changes()
            self.main.stackup_tab.fill()
            self.main.scenarios_tab._save(s)
