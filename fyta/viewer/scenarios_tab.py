# The tab's shape (scenario list with New / Duplicate / Rename / Delete, the
# editor beside it, a worker thread per run, the comparison table) follows
# FYSA's fysa/viewer/whatif_tab.py (github.com/anarthrous-eda/FYSA, commit
# 4999f4b); the content is FYTA's. AGPL-3.0-or-later; see NOTICE.
"""The Scenarios tab: what-if changes to the thermal setup, each solved and
compared part by part with the design as it is (:mod:`fyta.scenarios`).

A scenario changes only what it lists: conditions (a ticked box), every
part's power (a factor) or single parts' power and package, ply thickness
and material, copper layers made solid, and thermal vias under a part.
Scenarios are saved in the project file (``what_ifs``) on every edit.
"""
from __future__ import annotations

import copy
import logging
from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QObject, Qt, QThread, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from fyta import analysis as an
from fyta import display_units as du
from fyta.importers.altium.extract import STACK_PLY_COPPER
from fyta.parts import parse_quantity
from fyta.scenarios import Scenario, ScenarioResult, ViaArray, run_scenario
from fyta.settings import (
    FILL_MODE_LABELS,
    FILL_MODES,
    SPREAD_REGION_LABELS,
    SPREAD_REGIONS,
    SPREAD_SIDE_LABELS,
    SPREAD_SIDES,
    ThermalSettings,
)
from fyta.thermal import materials as mt
from fyta.viewer.board_view import prepare_view
from fyta.viewer.fypa_copies.table_export import TableCsvExport
from fyta.viewer.setup_tabs import _ComboDelegate
from fyta.viewer.sort_item import SortItem
from fyta.viewer.unit_widgets import UnitSpinBox, headers, item_si, unit_item

log = logging.getLogger(__name__)

RESULT_COLS = ["Part", ("As designed", du.TEMP), ("Scenario", du.TEMP), ("Change", du.DTEMP),
               "Status", "Via share", "Model"]
STACK_COLS = ["Ply", "Kind", ("Thickness", du.THIN), ("Scenario thickness", du.THIN),
              "Material", "Scenario material"]
_DESIGN = "(as designed)"


class _Worker(QObject):
    progress = Signal(str)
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
                               base=self.base, progress=self.progress.emit,
                               cancelled=lambda: self.cancel)
            if self.cancel:
                raise an.Cancelled()
            # Here, before the first hover over the shown scenario.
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
    #: cleared): the board's "Showing" list follows it.
    resultsChanged = Signal()

    def __init__(self, window, notify: Callable[[str], None], parent=None) -> None:
        super().__init__(parent)
        self.main = window
        self.notify = notify
        self.scenarios: list[Scenario] = []
        self.results: dict[str, ScenarioResult] = {}
        self._thread: QThread | None = None
        self._worker: _Worker | None = None
        self._filling = False

        outer = QHBoxLayout(self)
        split = QSplitter(Qt.Orientation.Horizontal)
        outer.addWidget(split)

        left = QWidget()
        ll = QVBoxLayout(left)
        ll.addWidget(QLabel("<b>Scenarios</b>"))
        self.list = QListWidget()
        self.list.currentRowChanged.connect(self._on_pick)
        ll.addWidget(self.list, 1)
        row = QHBoxLayout()
        for text, slot in (("New", self.new_scenario), ("Duplicate", self._duplicate),
                           ("Rename", self._rename), ("Delete", self._delete)):
            b = QPushButton(text)
            b.clicked.connect(slot)
            row.addWidget(b)
        ll.addLayout(row)
        split.addWidget(left)

        right = QSplitter(Qt.Orientation.Vertical)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        editor = QWidget()
        el = QVBoxLayout(editor)
        self.desc = QLabel("Pick or create a scenario (New).")
        self.desc.setWordWrap(True)
        el.addWidget(self.desc)
        el.addWidget(self._build_conditions())
        el.addWidget(self._build_power())
        el.addWidget(self._build_stackup())
        el.addWidget(self._build_copper())
        el.addWidget(self._build_vias())
        el.addWidget(self._build_coins())
        el.addWidget(self._build_sinks())
        el.addStretch(1)
        scroll.setWidget(editor)
        right.addWidget(scroll)

        res = QWidget()
        rl = QVBoxLayout(res)
        bar = QHBoxLayout()
        self.run_btn = QPushButton("Run Scenario")
        self.run_btn.setToolTip("Solve this scenario and compare it with the design as it is")
        self.run_btn.clicked.connect(self.run)
        bar.addWidget(self.run_btn)
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop)
        bar.addWidget(self.stop_btn)
        self.board_btn = QPushButton("Show on Board")
        self.board_btn.setToolTip("Show this scenario on the Board page, coloured by its "
                                  "change from the design (K)")
        self.board_btn.setEnabled(False)
        self.board_btn.clicked.connect(self._show_on_board)
        bar.addWidget(self.board_btn)
        self.status = QLabel("")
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
        right.addWidget(res)
        right.setSizes([520, 300])
        split.addWidget(right)
        left.setMaximumWidth(300)
        split.setSizes([220, 1100])
        self._set_enabled(False)

    # --- editor sections -------------------------------------------------------------

    def _build_conditions(self) -> QGroupBox:
        g = QGroupBox("Conditions (tick what the scenario changes)")
        f = QFormLayout(g)
        self.cond: dict[str, tuple[QCheckBox, QWidget]] = {}

        def spin(lo, hi, step, dec, suffix) -> QDoubleSpinBox:
            """*suffix* is the unit, or a fyta.display_units kind to show
            in the chosen units."""
            if suffix in du.KINDS:
                return UnitSpinBox(suffix, lo, hi, step, dec)
            s = QDoubleSpinBox()
            s.setRange(lo, hi)
            s.setSingleStep(step)
            s.setDecimals(dec)
            s.setSuffix(suffix)
            return s

        def combo(items) -> QComboBox:
            c = QComboBox()
            for label, value in items:
                c.addItem(label, value)
            return c

        editors: list[tuple[str, str, QWidget]] = [
            ("ambient_c", "Ambient", spin(-55, 150, 5, 1, du.TEMP)),
            ("orientation", "Orientation", combo([("horizontal", "horizontal"),
                                                  ("vertical", "vertical")])),
            ("h_mode", "Convection", combo([("natural (still air)", "natural"),
                                            ("forced (moving air)", "forced"),
                                            ("fixed coefficients", "fixed")])),
            ("air_speed_m_s", "Air speed", spin(0.1, 30, 0.5, 2, du.SPEED)),
            ("h_top", "h top (fixed)", spin(0, 1000, 1, 1, " W/m²K")),
            ("h_bottom", "h bottom (fixed)", spin(0, 1000, 1, 1, " W/m²K")),
            ("radiation", "Radiation", combo([("on", True), ("off", False)])),
            ("emissivity", "Emissivity", spin(0.01, 1.0, 0.05, 2, "")),
            ("via_plating_mm", "Plating, through and component holes",
             spin(0.005, 0.1, 0.005, 3, du.LENGTH)),
            ("plating_blind_mm", "Plating, blind vias", spin(0.005, 0.1, 0.005, 3, du.LENGTH)),
            ("plating_buried_mm", "Plating, buried vias",
             spin(0.005, 0.1, 0.005, 3, du.LENGTH)),
            ("plating_micro_mm", "Plating, microvias", spin(0.005, 0.1, 0.005, 3, du.LENGTH)),
            ("via_fill_mode", "Vias filled", combo([(FILL_MODE_LABELS[m], m)
                                                    for m in FILL_MODES])),
            ("via_fill", "Via fill material", combo([(n, n) for n in mt.via_fills()])),
            ("pth_solder", "Through-hole parts' holes soldered",
             combo([("on", True), ("off", False)])),
            ("exposed_pad_path", "Exposed-pad path", combo([("on", True), ("off", False)])),
            ("flow_angle_deg", "Flow direction", spin(-360, 360, 45, 0, " °")),
            ("air_heating", "Air warms along the board", combo([("on", True), ("off", False)])),
            ("altitude_m", "Altitude", spin(-400, 11000, 500, 0, " m")),
            ("surround_c", "Surroundings", spin(-55, 300, 5, 1, du.TEMP)),
            ("surround_bottom_c", "Surroundings, bottom (ground)",
             spin(-55, 300, 5, 1, du.TEMP)),
            ("sun", "Sun", combo([("on", True), ("off", False)])),
            ("sun_top_w_m2", "Sun on the top face", spin(0, 5000, 100, 0, " W/m²")),
            ("box_sun_lid_w_m2", "Sun on the box's lid", spin(0, 5000, 100, 0, " W/m²")),
            ("solar_absorptivity", "Board solar absorptivity", spin(0.0, 1.0, 0.05, 2, "")),
            ("box_absorptivity", "Box solar absorptivity", spin(0.0, 1.0, 0.05, 2, "")),
            ("hot_object", "Hot object", combo([("on", True), ("off", False)])),
            ("hot_object_c", "Hot object's temperature", spin(-55, 1500, 10, 1, du.TEMP)),
            ("hot_view_top", "Hot object's view factor, top", spin(0.0, 1.0, 0.05, 3, "")),
        ]
        for key, label, w in editors:
            self._add_condition(f, key, label, w)
        return g

    def _add_condition(self, form: QFormLayout, key: str, label: str, w: QWidget) -> None:
        """A condition the scenario may change: a tick box and its editor."""
        box = QCheckBox(label)
        box.toggled.connect(self._on_condition)
        w.setEnabled(False)
        w.setMaximumWidth(220)
        if isinstance(w, QDoubleSpinBox):
            w.valueChanged.connect(self._on_condition)
        elif isinstance(w, QComboBox):
            w.currentIndexChanged.connect(self._on_condition)
        self.cond[key] = (box, w)
        form.addRow(box, w)

    def _build_power(self) -> QGroupBox:
        g = QGroupBox("Power")
        v = QVBoxLayout(g)
        row = QHBoxLayout()
        row.addWidget(QLabel("Every part's power and the spread power ×"))
        self.scale = QDoubleSpinBox()
        self.scale.setRange(0.0, 100.0)
        self.scale.setDecimals(2)
        self.scale.setSingleStep(0.1)
        self.scale.valueChanged.connect(self._on_scale)
        row.addWidget(self.scale)
        row.addStretch(1)
        v.addLayout(row)
        # The spread power, as conditions (ThermalSettings keys).
        f = QFormLayout()
        spread = QDoubleSpinBox()
        spread.setRange(0.0, 10000.0)
        spread.setDecimals(3)
        spread.setSingleStep(0.5)
        spread.setSuffix(" W")
        spread.setToolTip("The low-power parts' heat as one figure, spread over the board "
                          "(the multiplier above scales it too)")
        region = QComboBox()
        for key in SPREAD_REGIONS:
            region.addItem(SPREAD_REGION_LABELS[key], key)
        sides = QComboBox()
        for key in SPREAD_SIDES:
            sides.addItem(SPREAD_SIDE_LABELS[key], key)
        self._add_condition(f, "spread_power_w", "Spread power", spread)
        self._add_condition(f, "spread_region", "Spread over", region)
        self._add_condition(f, "spread_sides", "Spread side", sides)
        v.addLayout(f)
        v.addWidget(QLabel("Single parts (blank = as designed):"))
        self.parts = QTableWidget(0, 5)
        self.parts.setHorizontalHeaderLabels(["Part", "Power (W)", "Scenario power (W)",
                                              "Package", "Scenario package"])
        self.parts.verticalHeader().setVisible(False)
        self.parts.setItemDelegateForColumn(
            4, _ComboDelegate(lambda _r: [_DESIGN, *mt.packages()], self.parts))
        self.parts.itemChanged.connect(self._on_part_edit)
        self.parts.setMinimumHeight(120)
        v.addWidget(self.parts)
        return g

    def _build_stackup(self) -> QGroupBox:
        g = QGroupBox("Stackup and materials (blank = as designed)")
        v = QVBoxLayout(g)
        self.stack = QTableWidget(0, 6)
        self.stack.setHorizontalHeaderLabels(headers(STACK_COLS))
        self.stack.verticalHeader().setVisible(False)
        self.stack.setItemDelegateForColumn(
            5, _ComboDelegate(lambda _r: [_DESIGN, *mt.dielectrics()], self.stack))
        self.stack.itemChanged.connect(self._on_stack_edit)
        self.stack.setMinimumHeight(140)
        v.addWidget(self.stack)
        v.addWidget(QLabel("A copper ply's thickness is its copper weight (35 µm = 1.38 mil = "
                           "1 oz); a thickness typed as 1oz is read so."))
        return g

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

    def _build_sinks(self) -> QGroupBox:
        g = QGroupBox("Heatsinks: add, replace or take away a part's heatsink")
        v = QVBoxLayout(g)
        row = QHBoxLayout()
        self.sink_part = QComboBox()
        self.sink_theta = UnitSpinBox(du.TRES, 0.01, 500, 1, 2)
        self.sink_theta.setValue(10.0)
        self.sink_theta.setToolTip("The heatsink's rated θSA")
        self.sink_tim = UnitSpinBox(du.TRES, 0.0, 50, 0.1, 2)
        self.sink_tim.setValue(0.5)
        self.sink_tim.setToolTip("The interface between the part and the sink")
        add = QPushButton("Rated Sink")
        add.setToolTip("Give the part a rated heatsink in this scenario")
        add.clicked.connect(self._add_sink)
        copy = QPushButton("Edit…")
        copy.setToolTip("Describe the scenario's heatsink in full (fins, size, interface)")
        copy.clicked.connect(self._edit_sink)
        none = QPushButton("No Sink")
        none.setToolTip("Take the design's heatsink off this part in this scenario")
        none.clicked.connect(self._no_sink)
        for wdg in (QLabel("part"), self.sink_part, QLabel("θSA"), self.sink_theta,
                    QLabel("interface"), self.sink_tim, add, copy, none):
            row.addWidget(wdg)
        row.addStretch(1)
        v.addLayout(row)
        self.sink_list = QListWidget()
        self.sink_list.setMaximumHeight(80)
        v.addWidget(self.sink_list)
        rem = QPushButton("As designed")
        rem.setToolTip("Drop the selected part's heatsink change from the scenario")
        rem.clicked.connect(self._drop_sink)
        v.addWidget(rem, 0, Qt.AlignmentFlag.AlignLeft)
        return g

    def _fill_sinks(self, s: Scenario) -> None:
        from fyta.scenarios import _part_change
        self.sink_list.clear()
        for des, d in sorted(s.parts.items()):
            if "heatsink" in d:
                self.sink_list.addItem(f"{des}: {_part_change('heatsink', d['heatsink'])}")
        w = self.main
        names = sorted({p.designator for p in w.parts
                        if p.dissipates or p.heatsink is not None or p.designator in s.parts})
        cur = self.sink_part.currentText()
        self.sink_part.clear()
        self.sink_part.addItems(names)
        if cur in names:
            self.sink_part.setCurrentText(cur)

    def _set_sink(self, des: str, value: dict | None) -> None:
        s = self.current()
        if s is None or not des:
            return
        d = dict(s.parts.get(des, {}))
        if value is None:
            d.pop("heatsink", None)
        else:
            d["heatsink"] = value
        if d:
            s.parts[des] = d
        else:
            s.parts.pop(des, None)
        self._fill_sinks(s)
        self._save(s)

    def _add_sink(self) -> None:
        from fyta.heatsinks import Heatsink
        self._set_sink(self.sink_part.currentText(),
                       Heatsink(theta_sa=self.sink_theta.value(),
                                tim_r_c_w=self.sink_tim.value()).to_dict())

    def _edit_sink(self) -> None:
        from fyta.heatsinks import Heatsink
        from fyta.parts import PartSetup
        from fyta.viewer.heatsink_dialog import HeatsinkDialog, part_size
        des = self.sink_part.currentText()
        s = self.current()
        if s is None or not des:
            return
        raw = s.parts.get(des, {}).get("heatsink")
        if raw is None and self.main.project is not None:
            raw = PartSetup.from_dict(self.main.project.parts.get(des)).heatsink
        current = Heatsink.from_dict(raw) if raw else None
        base = ThermalSettings.from_dict({**(self.main.project.thermal_settings
                                             if self.main.project else {}), **s.conditions})
        dlg = HeatsinkDialog(des, current, base, self, part_size=part_size(self.main, des))
        if dlg.exec():
            self._set_sink(des, {"kind": "none"} if dlg.removed else dlg.heatsink().to_dict())

    def _no_sink(self) -> None:
        self._set_sink(self.sink_part.currentText(), {"kind": "none"})

    def _drop_sink(self) -> None:
        row = self.sink_list.currentRow()
        it = self.sink_list.item(row) if row >= 0 else None
        if it is not None:
            self._set_sink(it.text().split(":", 1)[0], None)

    # --- data --------------------------------------------------------------------------

    def set_design(self) -> None:
        """Fill from the window's design and project (after a load)."""
        self.stop()
        w = self.main
        self.scenarios = [Scenario.from_dict(d) for d in (w.project.what_ifs
                                                          if w.project else ())]
        self.results = {}
        for b in self.fill_boxes:
            b.deleteLater()
        self.fill_boxes = []
        if w.board is not None:
            for c in w.board.stackup.copper:
                b = QCheckBox(c.name)
                b.toggled.connect(self._on_fill)
                self.copper_box.addWidget(b)
                self.fill_boxes.append(b)
        self._fill_list()
        self.resultsChanged.emit()

    def current(self) -> Scenario | None:
        row = self.list.currentRow()
        return self.scenarios[row] if 0 <= row < len(self.scenarios) else None

    def _save(self, s: Scenario | None = None) -> None:
        w = self.main
        if s is not None:
            if self.results.pop(s.id, None) is not None:
                self.resultsChanged.emit()
            self.desc.setText(f"<b>{s.name}</b>: {s.describe()}")
            self._show_result(None)
        if w.project is not None:
            w.project.what_ifs = [x.to_dict() for x in self.scenarios]
            w._save_project()

    def _fill_list(self, select: int | None = None) -> None:
        self.list.blockSignals(True)
        self.list.clear()
        for s in self.scenarios:
            self.list.addItem(s.name)
        self.list.blockSignals(False)
        if self.scenarios:
            self.list.setCurrentRow(select if select is not None else 0)
        self._on_pick(self.list.currentRow())

    def _set_enabled(self, on: bool) -> None:
        for wdg in (self.scale, self.parts, self.stack, self.via_list, self.run_btn,
                    self.via_part, self.sink_part, self.sink_list, self.coin_part,
                    self.coin_list):
            wdg.setEnabled(on)
        for box, _w in self.cond.values():
            box.setEnabled(on)
        for b in self.fill_boxes:
            b.setEnabled(on)

    def _on_pick(self, _row: int) -> None:
        s = self.current()
        ok = s is not None and self.main.board is not None
        self._set_enabled(ok and self._thread is None)
        if s is None or not ok:
            self.desc.setText("Pick or create a scenario (New).")
            return
        self._filling = True
        try:
            self.desc.setText(f"<b>{s.name}</b>: {s.describe()}")
            base = ThermalSettings.from_dict(self.main.project.thermal_settings
                                             if self.main.project else None)
            for key, (box, w) in self.cond.items():
                on = key in s.conditions
                box.setChecked(on)
                w.setEnabled(on)
                value = s.conditions.get(key, getattr(base, key))
                if isinstance(w, QDoubleSpinBox):
                    w.setValue(float(value))
                elif isinstance(w, QComboBox):
                    i = w.findData(value)
                    w.setCurrentIndex(max(i, 0))
            self.scale.setValue(s.power_scale)
            self._fill_parts(s)
            self._fill_stack(s)
            names = set(s.filled_layers)
            for b in self.fill_boxes:
                b.setChecked(b.text() in names)
            self._fill_vias(s)
            self._fill_coins(s)
            self._fill_sinks(s)
        finally:
            self._filling = False
        self._show_result(self.results.get(s.id))

    def _fill_parts(self, s: Scenario) -> None:
        w = self.main
        t = self.parts
        hot = [p for p in w.parts if p.dissipates or p.designator in s.parts]
        t.setRowCount(len(hot))
        for i, p in enumerate(hot):
            d = s.parts.get(p.designator, {})
            t.setItem(i, 0, _ro(p.designator))
            t.setItem(i, 1, _ro("" if p.power_w is None else f"{p.power_w:g}", p.power_w))
            t.setItem(i, 2, QTableWidgetItem("" if d.get("power_w") is None
                                             else f"{d['power_w']:g}"))
            t.setItem(i, 3, _ro(p.package.name if p.package else ""))
            t.setItem(i, 4, QTableWidgetItem(d.get("package") or _DESIGN))
        t.resizeColumnsToContents()
        self.via_part.clear()
        self.via_part.addItems([p.designator for p in hot])
        self.coin_part.clear()
        self.coin_part.addItems([p.designator for p in hot])

    def _fill_stack(self, s: Scenario) -> None:
        w = self.main
        if w.board is None:
            return
        from fyta.thermal.build import ply_material
        base = ThermalSettings.from_dict(w.project.thermal_settings if w.project else None)
        mats = w.project.ply_materials if w.project else {}
        t = self.stack
        plies = list(w.board.stackup.plies)
        t.setRowCount(len(plies))
        for i, p in enumerate(plies):
            t.setItem(i, 0, _ro(p.name))
            t.setItem(i, 1, _ro(p.kind))
            t.setItem(i, 2, _ro_u(p.thickness_mm, du.THIN, ".4f"))
            ov = s.stackup.get(p.name, {}).get("thickness_mm")
            t.setItem(i, 3, unit_item(ov, du.THIN))
            if p.kind == STACK_PLY_COPPER:
                t.setItem(i, 4, _ro(mt.conductors()[base.conductor].name))
                t.setItem(i, 5, _ro(""))
            else:
                m, _assumed = ply_material(p, base, mats)
                t.setItem(i, 4, _ro(m.name))
                t.setItem(i, 5, QTableWidgetItem(s.ply_materials.get(p.name, _DESIGN)))
        t.resizeColumnsToContents()

    def _fill_coins(self, s: Scenario) -> None:
        from fyta.coins import Coin
        self.coin_list.clear()
        for c in s.coins:
            self.coin_list.addItem(Coin.from_dict(c).describe())

    def _fill_vias(self, s: Scenario) -> None:
        self.via_list.clear()
        for v in s.via_arrays:
            self.via_list.addItem(v.describe())

    # --- edits ---------------------------------------------------------------------------

    def _on_condition(self, *_a) -> None:
        s = self.current()
        if s is None or self._filling:
            return
        for key, (box, w) in self.cond.items():
            w.setEnabled(box.isChecked())
            if not box.isChecked():
                s.conditions.pop(key, None)
                continue
            value: Any
            if isinstance(w, QDoubleSpinBox):
                value = float(w.value())
            elif isinstance(w, QComboBox):
                value = w.currentData()
            else:  # pragma: no cover
                continue
            s.conditions[key] = value
        # Surroundings of their own need the switches that say so.
        if "surround_c" in s.conditions or "surround_bottom_c" in s.conditions:
            s.conditions["surround_same"] = False
        else:
            s.conditions.pop("surround_same", None)
        if "surround_bottom_c" in s.conditions:
            s.conditions["surround_split"] = True
        else:
            s.conditions.pop("surround_split", None)
        # So does a figure for the sun or the hot object, unless the
        # scenario says on or off itself.
        for switch, keys in (("sun", ("sun_top_w_m2", "box_sun_lid_w_m2")),
                             ("hot_object", ("hot_object_c", "hot_view_top"))):
            if switch not in self.cond or self.cond[switch][0].isChecked():
                continue
            if any(k in s.conditions for k in keys):
                s.conditions[switch] = True
            else:
                s.conditions.pop(switch, None)
        self._save(s)

    def _on_scale(self, v: float) -> None:
        s = self.current()
        if s is None or self._filling:
            return
        s.power_scale = float(v)
        self._save(s)

    def _on_part_edit(self, item: QTableWidgetItem) -> None:
        s = self.current()
        if s is None or self._filling or item.column() not in (2, 4):
            return
        name = self.parts.item(item.row(), 0)
        if name is None:
            return
        des = name.text()
        d = dict(s.parts.get(des, {}))
        text = item.text().strip()
        if item.column() == 2:
            if not text:
                d.pop("power_w", None)
            else:
                w = parse_quantity(text, "W")
                if w is None or w < 0:
                    self.notify(f"{text!r} is not a power (e.g. 0.8 or 800mW).")
                    self._on_pick(self.list.currentRow())
                    return
                d["power_w"] = w
        else:
            if text in ("", _DESIGN):
                d.pop("package", None)
            else:
                d["package"] = text
        if d:
            s.parts[des] = d
        else:
            s.parts.pop(des, None)
        self._save(s)

    def _on_stack_edit(self, item: QTableWidgetItem) -> None:
        s = self.current()
        if s is None or self._filling or item.column() not in (3, 5):
            return
        name = self.stack.item(item.row(), 0)
        if name is None:
            return
        ply = name.text()
        text = item.text().strip()
        if item.column() == 3:
            if not text:
                s.stackup.pop(ply, None)
            else:
                try:
                    mm = item_si(item, du.THIN)
                    if mm is None or mm <= 0:
                        raise ValueError
                except ValueError:
                    self.notify(f"{text!r} is not a thickness (in {du.unit(du.THIN)}, or with "
                                "its unit: 35um, 1.4mil, 1oz).")
                    self._on_pick(self.list.currentRow())
                    return
                s.stackup[ply] = {"thickness_mm": mm}
        else:
            if text in ("", _DESIGN):
                s.ply_materials.pop(ply, None)
            else:
                s.ply_materials[ply] = text
        self._save(s)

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
        self._fill_vias(s)
        self._save(s)

    def _add_vias(self) -> None:
        des = self.via_part.currentText()
        if not des:
            self.notify("Give a part a power first: vias go under a part.")
            return
        self.add_vias(ViaArray(des, self.via_rows.value(), self.via_cols.value(),
                               self.via_pitch.value(), self.via_drill.value(),
                               str(self.via_fill.currentData() or "")))

    def add_coin(self, coin: dict) -> None:
        s = self.current()
        if s is None:
            return
        s.coins.append(dict(coin))
        self._fill_coins(s)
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
        self._fill_coins(s)
        self._save(s)

    def _remove_vias(self) -> None:
        s = self.current()
        row = self.via_list.currentRow()
        if s is None or not 0 <= row < len(s.via_arrays):
            return
        del s.via_arrays[row]
        self._fill_vias(s)
        self._save(s)

    # --- the list ----------------------------------------------------------------------

    def new_scenario(self, name: str | None = None) -> Scenario:
        s = Scenario(name=name or f"Scenario {len(self.scenarios) + 1}")
        self.scenarios.append(s)
        self._save()
        self._fill_list(len(self.scenarios) - 1)
        return s

    def _duplicate(self) -> None:
        s = self.current()
        if s is None:
            return
        d = s.to_dict()
        d.pop("id")
        d["name"] = s.name + " (copy)"
        self.scenarios.append(Scenario.from_dict(d))
        self._save()
        self._fill_list(len(self.scenarios) - 1)

    def _rename(self) -> None:
        s = self.current()
        if s is None:
            return
        name, ok = QInputDialog.getText(self, "Rename Scenario", "Name:", text=s.name)
        if ok and name.strip():
            s.name = name.strip()
            self._save()
            self._fill_list(self.list.currentRow())

    def _delete(self) -> None:
        row = self.list.currentRow()
        if not 0 <= row < len(self.scenarios):
            return
        s = self.scenarios.pop(row)
        if self.results.pop(s.id, None) is not None:
            self.resultsChanged.emit()
        self._save()
        self._fill_list(min(row, len(self.scenarios) - 1) if self.scenarios else None)

    # --- running -------------------------------------------------------------------------

    def run(self) -> None:
        s = self.current()
        w = self.main
        if s is None or w.board is None or w.copper is None or self._thread is not None:
            return
        base = w.analysis if (w.analysis is not None and not w._stale) else None
        self._set_enabled(False)
        self.stop_btn.setEnabled(True)
        self.status.setText("Solving the design as it is first…" if base is None else
                            "Solving…")
        thread = QThread(self)
        worker = _Worker(w.board, w.copper.shapes, w.project, s, base)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        # Bound methods of this widget, never lambdas: Qt runs a lambda slot in
        # the worker's thread (FYSA's lesson).
        worker.progress.connect(self._on_progress)
        worker.done.connect(self._on_done)
        worker.failed.connect(self._on_failed)
        worker.stopped.connect(self._on_stopped)
        for sig in (worker.done, worker.failed, worker.stopped):
            sig.connect(thread.quit)
        thread.finished.connect(self._on_finished)
        self._thread, self._worker = thread, worker
        thread.start()

    def stop(self) -> None:
        if self._worker is not None:
            self._worker.cancel = True
            self.status.setText("Stopping…")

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
            self.status.setText(msg)

    def _on_failed(self, msg: str) -> None:
        self.status.setText(f"Scenario failed: {msg}")

    def _on_stopped(self) -> None:
        self.status.setText("Stopped.")

    def _on_finished(self) -> None:
        if self._thread is not None:
            self._thread.deleteLater()
        if self._worker is not None:
            self._worker.deleteLater()
        self._thread = self._worker = None
        self.stop_btn.setEnabled(False)
        self._on_pick(self.list.currentRow())

    def _on_done(self, res: ScenarioResult) -> None:
        # The worker solves a copy. Stop, a setup change or deleting the
        # scenario can overtake a result queued for the window.
        if (self._worker is None or self._worker.cancel or self._worker.board is not self.main.board
                or res.scenario not in self.scenarios):
            self._on_stopped()
            return
        self.results[res.scenario.id] = res
        self.status.setText("Done.")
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
        self._show_result(None)
        if had:
            self.resultsChanged.emit()

    def _show_on_board(self) -> None:
        s = self.current()
        if s is not None and s.id in self.results:
            self.main.show_scenario_on_board(s.id)

    def units_changed(self) -> None:
        """Show the scenario and its result in the new units."""
        self.table.setHorizontalHeaderLabels(headers(RESULT_COLS))
        self.stack.setHorizontalHeaderLabels(headers(STACK_COLS))
        if self.current() is not None:
            self._on_pick(self.list.currentRow())

    def _show_result(self, res: ScenarioResult | None) -> None:
        t = self.table
        t.setSortingEnabled(False)
        self.board_btn.setEnabled(res is not None)
        if res is None:
            t.setRowCount(0)
            self.summary.setText("Not run yet: press Run Scenario.")
            t.setSortingEnabled(True)
            return
        self.summary.setText(res.summary())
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
