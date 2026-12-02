"""The SETUP tabs: Parts, Stackup and Conditions.

Every edit is written to the project file beside the design straight away
(the window's ``save``) and marks the results out of date. A value the user
did not enter shows what HETA will use and where it comes from (a design
parameter, the package library, a footprint guess) in grey italics; typing
over it makes it the user's, and clearing the cell gives it back to the
design or library.
"""
from __future__ import annotations

import logging
from collections.abc import Callable

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QScrollArea,
    QStyledItemDelegate,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from heta.importers.altium.extract import STACK_PLY_COPPER
from heta.parts import FROM_USER, PartSetup, ResolvedPart, parse_quantity
from heta.settings import ThermalSettings
from heta.thermal import materials as mt
from heta.viewer.fypa_copies.table_export import TableCsvExport
from heta.viewer.fypa_copies.table_filter import TableColumnFilter
from heta.viewer.fypa_copies.theme import _T

log = logging.getLogger(__name__)

_USER_TIP = "Entered by you (saved in the project file). Clear the cell to use the design's " \
            "or the library's value."


def _ro(text: str, number: float | None = None) -> QTableWidgetItem:
    it = QTableWidgetItem(text)
    if number is not None:
        it.setData(Qt.ItemDataRole.UserRole, float(number))
    it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEditable)
    return it


def _fmt(v: float | None, spec: str) -> str:
    return "" if v is None else format(v, spec)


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
    """Each part's power and package model."""

    #: The user changed a part's setup (the window saves and re-resolves).
    changed = Signal()
    #: A part was double-clicked: show it on the board.
    partPicked = Signal(str)

    COLS = ["Part", "Footprint", "Side", "Power (W)", "Package", "θJC (°C/W)", "θJB (°C/W)",
            "Tj max (°C)", "Exclude", "Sources", "Notes"]
    C_DES, C_FP, C_SIDE, C_P, C_PKG, C_JC, C_JB, C_TJ, C_EX, C_SRC, C_NOTE = range(11)
    _FIELD = {C_P: ("power_w", "W"), C_JC: ("theta_jc", "C/W"), C_JB: ("theta_jb", "C/W"),
              C_TJ: ("tj_max_c", "C")}

    def __init__(self, window, notify: Callable[[str], None], parent=None) -> None:
        super().__init__(parent)
        self.main = window
        self._filling = False
        lay = QVBoxLayout(self)
        info = QLabel(
            "Enter the power each part dissipates, and its package so HETA can model its "
            "junction (θJC to its top, θJB to the board: the two-resistor model of JEDEC "
            "JESD15-3). Values in grey italics come from the design's HETA_* parameters, "
            "the package library or a guess from the footprint name; hover for the source. "
            "Type over one to make it yours, clear it to give it back.")
        info.setWordWrap(True)
        lay.addWidget(info)
        bar = QHBoxLayout()
        self.only_hot = QCheckBox("Parts with power only")
        self.only_hot.toggled.connect(self._apply_filter)
        bar.addWidget(self.only_hot)
        bar.addStretch(1)
        self.summary = QLabel("")
        bar.addWidget(self.summary)
        lay.addLayout(bar)
        self.table = QTableWidget(0, len(self.COLS))
        self.table.setHorizontalHeaderLabels(self.COLS)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.filter = TableColumnFilter(self.table, numeric_cols=(self.C_P, self.C_JC,
                                                                  self.C_JB, self.C_TJ),
                                        skip_cols=(self.C_EX,))
        self.filter.changed.connect(self._apply_filter)
        self.table.horizontalHeader().setSectionResizeMode(self.C_NOTE,
                                                           QHeaderView.ResizeMode.Stretch)
        self.table.setItemDelegateForColumn(
            self.C_PKG, _ComboDelegate(lambda _r: ["", *mt.packages()], self.table))
        self.table.itemChanged.connect(self._on_edit)
        self.table.cellDoubleClicked.connect(self._on_double)
        lay.addWidget(self.table, 1)
        row = QHBoxLayout()
        row.addWidget(self.filter.make_clear_button())
        row.addStretch(1)
        self.export = TableCsvExport(
            self.table, name="Parts", numeric_cols=(self.C_P, self.C_JC, self.C_JB, self.C_TJ),
            file_stem=lambda: window.design.stem if window.design else "design",
            start_dir=lambda: str(window.design.parent) if window.design else "",
            notify=notify)
        row.addWidget(self.export.make_button())
        lay.addLayout(row)

    def fill(self, parts: list[ResolvedPart]) -> None:
        self._filling = True
        t = self.table
        t.setSortingEnabled(False)
        t.setRowCount(len(parts))
        dim = QBrush(QColor(_T()["fg_dim"]))
        for r, p in enumerate(parts):
            t.setItem(r, self.C_DES, _ro(p.designator))
            t.setItem(r, self.C_FP, _ro(p.footprint))
            t.setItem(r, self.C_SIDE, _ro(p.side + ("" if p.fitted else " (not fitted)")))
            for c, value, origin, spec in (
                    (self.C_P, p.power_w, p.power_from, ".4g"),
                    (self.C_JC, p.theta_jc, p.theta_jc_from, ".3g"),
                    (self.C_JB, p.theta_jb, p.theta_jb_from, ".3g"),
                    (self.C_TJ, p.tj_max_c, p.tj_max_from, ".0f")):
                self._value_item(r, c, _fmt(value, spec), value, origin, dim)
            self._value_item(r, self.C_PKG, p.package.name if p.package else "", None,
                             p.package_from, dim)
            pkg_item = t.item(r, self.C_PKG)
            if p.package is not None and pkg_item is not None:
                pkg_item.setToolTip(f"{pkg_item.toolTip()}\n\nLibrary entry: "
                                    f"{p.package.example_part}, {p.package.source}")
            ex = QTableWidgetItem("")
            ex.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled
                        | Qt.ItemFlag.ItemIsSelectable)
            ex.setCheckState(Qt.CheckState.Checked if p.excluded else Qt.CheckState.Unchecked)
            ex.setToolTip("Leave this part out of the model (its power is ignored)")
            t.setItem(r, self.C_EX, ex)
            src = sorted({o for o in (p.power_from, p.package_from, p.theta_jb_from,
                                      p.tj_max_from) if o})
            t.setItem(r, self.C_SRC, _ro(", ".join(src)))
            t.setItem(r, self.C_NOTE, _ro("; ".join(p.notes)))
        t.resizeColumnsToContents()
        t.horizontalHeader().setSectionResizeMode(self.C_NOTE, QHeaderView.ResizeMode.Stretch)
        hot = sum(1 for p in parts if p.dissipates)
        total = sum(p.power_w or 0.0 for p in parts if p.dissipates)
        self.summary.setText(f"{hot} part(s) dissipate {total:.3g} W in all")
        self._filling = False
        self._apply_filter()

    def _value_item(self, r: int, c: int, text: str, number, origin: str, dim) -> None:
        it = QTableWidgetItem(text)
        if number is not None:
            it.setData(Qt.ItemDataRole.UserRole, float(number))
        if origin and origin != FROM_USER:
            it.setForeground(dim)
            f = QFont(it.font())
            f.setItalic(True)
            it.setFont(f)
            it.setToolTip(f"From the {origin}. Type a value to override it.")
        elif origin == FROM_USER:
            it.setToolTip(_USER_TIP)
        self.table.setItem(r, c, it)

    def _apply_filter(self) -> None:
        for r in range(self.table.rowCount()):
            it = self.table.item(r, self.C_P)
            hot = it is not None and bool(it.text())
            show = self.filter.accepts(r) and (hot or not self.only_hot.isChecked())
            self.table.setRowHidden(r, not show)

    def _on_double(self, row: int, col: int) -> None:
        if col in (self.C_DES, self.C_FP, self.C_SIDE, self.C_SRC, self.C_NOTE):
            it = self.table.item(row, self.C_DES)
            if it is not None:
                self.partPicked.emit(it.text())

    def _on_edit(self, item: QTableWidgetItem) -> None:
        if self._filling or self.main.project is None:
            return
        r, c = item.row(), item.column()
        des_item = self.table.item(r, self.C_DES)
        if des_item is None:
            return
        des = des_item.text()
        setups = self.main.project.parts
        s = PartSetup.from_dict(setups.get(des))
        text = item.text().strip()
        if c in self._FIELD:
            name, unit = self._FIELD[c]
            if text:
                v = parse_quantity(text, unit)
                if v is None or (c == self.C_P and v < 0):
                    self.main.statusBar().showMessage(
                        f"{des}: '{text}' is not a value in {unit}", 6000)
                    self.changed.emit()     # refill: the cell goes back
                    return
                setattr(s, name, v)
            else:
                setattr(s, name, None)
        elif c == self.C_PKG:
            s.package = text or None
        elif c == self.C_EX:
            s.excluded = item.checkState() == Qt.CheckState.Checked
        else:
            return
        if s.is_empty():
            setups.pop(des, None)
        else:
            setups[des] = s.to_dict()
        self.changed.emit()


# --- Stackup ------------------------------------------------------------------------

class StackupTab(QWidget):
    """The plies with the thermal material of each."""

    changed = Signal()
    COLS = ["Ply", "Kind", "Thickness (mm)", "Material", "k in-plane (W/m·K)",
            "k through (W/m·K)", "Source"]
    DEFAULT = "(default)"

    def __init__(self, window, notify: Callable[[str], None], parent=None) -> None:
        super().__init__(parent)
        self.main = window
        self._filling = False
        lay = QVBoxLayout(self)
        info = QLabel(
            "Choose each laminate and soldermask ply's material; '(default)' uses the "
            "default dielectric of the Conditions tab (soldermask plies: LPI soldermask). "
            "Edit a thickness to override the design's. Copper conductivity is set on the "
            "Conditions tab. ✎ marks an overridden thickness.")
        info.setWordWrap(True)
        lay.addWidget(info)
        self.table = QTableWidget(0, len(self.COLS))
        self.table.setHorizontalHeaderLabels(self.COLS)
        self.table.verticalHeader().setVisible(False)
        self.table.setItemDelegateForColumn(3, _ComboDelegate(self._material_choices,
                                                              self.table))
        self.table.itemChanged.connect(self._on_edit)
        lay.addWidget(self.table, 1)
        row = QHBoxLayout()
        self.summary = QLabel("")
        row.addWidget(self.summary, 1)
        btn = QPushButton("Reset thicknesses")
        btn.clicked.connect(self._on_reset)
        row.addWidget(btn)
        self.export = TableCsvExport(
            self.table, name="Stackup", numeric_cols=(2, 4, 5),
            file_stem=lambda: window.design.stem if window.design else "design",
            start_dir=lambda: str(window.design.parent) if window.design else "",
            notify=notify)
        row.addWidget(self.export.make_button())
        lay.addLayout(row)
        self._plies: list = []

    def _material_choices(self, row: int) -> list[str]:
        if 0 <= row < len(self._plies) and self._plies[row].kind == STACK_PLY_COPPER:
            return []
        return [self.DEFAULT, *mt.dielectrics()]

    def fill(self) -> None:
        from heta.thermal.build import ply_material
        w = self.main
        if w.board is None or w.project is None:
            self.table.setRowCount(0)
            return
        self._filling = True
        settings = ThermalSettings.from_dict(w.project.thermal_settings)
        cu = mt.conductors().get(settings.conductor) or mt.conductors()[mt.DEFAULT_CONDUCTOR]
        plies = list(w.board.stackup.plies)
        self._plies = plies
        t = self.table
        t.setRowCount(len(plies))
        dim = QBrush(QColor(_T()["fg_dim"]))
        for r, p in enumerate(plies):
            t.setItem(r, 0, _ro(p.name))
            t.setItem(r, 1, _ro(p.kind))
            th = QTableWidgetItem(f"{p.thickness_mm:.4f}" + (" ✎" if "thickness_mm"
                                                              in p.overridden else ""))
            th.setData(Qt.ItemDataRole.UserRole, p.thickness_mm)
            t.setItem(r, 2, th)
            if p.kind == STACK_PLY_COPPER:
                mat = _ro(cu.name)
                mat.setForeground(dim)
                t.setItem(r, 3, mat)
                t.setItem(r, 4, _ro(f"{cu.k:g}", cu.k))
                t.setItem(r, 5, _ro(f"{cu.k:g}", cu.k))
                src = _ro(cu.source)
                src.setToolTip(f"{cu.source}\n\n{cu.assumption}".strip())
                t.setItem(r, 6, src)
                continue
            m, assumed = ply_material(p, settings, w.project.ply_materials)
            mat = QTableWidgetItem(self.DEFAULT if assumed else m.name)
            if assumed:
                mat.setToolTip(f"Using {m.name}: no material chosen for this ply.")
            t.setItem(r, 3, mat)
            t.setItem(r, 4, _ro(f"{m.k_xy:g}", m.k_xy))
            t.setItem(r, 5, _ro(f"{m.k_z:g}", m.k_z))
            src = _ro(m.source)
            src.setToolTip(f"{m.source}\n\n{m.assumption}".strip())
            t.setItem(r, 6, src)
        t.resizeColumnsToContents()
        t.horizontalHeader().setSectionResizeMode(6, QHeaderView.ResizeMode.Stretch)
        n_ass = sum(1 for p in plies if p.kind != STACK_PLY_COPPER
                    and p.name not in w.project.ply_materials)
        self.summary.setText(f"{len(w.board.stackup.copper)} copper layers, "
                             f"{w.board.stackup.total_thickness_mm:.3f} mm; "
                             f"{n_ass} ply material(s) on the default")
        self._filling = False

    def _on_edit(self, item: QTableWidgetItem) -> None:
        w = self.main
        if self._filling or w.project is None or w.board is None:
            return
        r = item.row()
        if not 0 <= r < len(self._plies):
            return
        ply = self._plies[r]
        if item.column() == 2:
            try:
                v: float | None = float(item.text().replace("✎", "").replace("mm", "")
                                        .replace(",", ".").strip())
            except ValueError:
                v = None
            if v is None or v <= 0:
                w.statusBar().showMessage("A thickness is a positive number of mm", 6000)
            else:
                w.project.stackup_overrides.setdefault(ply.name, {})["thickness_mm"] = v
                w.board.set_stackup_overrides(w.project.stackup_overrides)
        elif item.column() == 3:
            name = item.text()
            if name == self.DEFAULT or not name:
                w.project.ply_materials.pop(ply.name, None)
            elif name in mt.dielectrics():
                w.project.ply_materials[ply.name] = name
        else:
            return
        self.changed.emit()

    def _on_reset(self) -> None:
        w = self.main
        if w.project is None or w.board is None or not w.project.stackup_overrides:
            return
        w.project.stackup_overrides.clear()
        w.board.set_stackup_overrides({})
        self.changed.emit()


# --- Conditions ----------------------------------------------------------------------

class ConditionsTab(QWidget):
    """Ambient, orientation, airflow, radiation, plating and the mesh."""

    changed = Signal()

    def __init__(self, window, parent=None) -> None:
        super().__init__(parent)
        self.main = window
        self._filling = False
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body = QWidget()
        lay = QVBoxLayout(body)
        scroll.setWidget(body)
        outer.addWidget(scroll)

        def spin(lo: float, hi: float, step: float, decimals: int, suffix: str,
                 tip: str) -> QDoubleSpinBox:
            s = QDoubleSpinBox()
            s.setRange(lo, hi)
            s.setSingleStep(step)
            s.setDecimals(decimals)
            s.setSuffix(suffix)
            s.setToolTip(tip)
            s.setKeyboardTracking(False)
            s.valueChanged.connect(self._on_change)
            return s

        def combo(items: list[tuple[str, str]], tip: str) -> QComboBox:
            c = QComboBox()
            for label, data in items:
                c.addItem(label, data)
            c.setToolTip(tip)
            c.currentIndexChanged.connect(self._on_change)
            return c

        g = QGroupBox("Surroundings")
        f = QFormLayout(g)
        self.ambient = spin(-60, 200, 1, 1, " °C", "Air temperature far from the board; the "
                            "surroundings it radiates to are taken at the same temperature")
        f.addRow("Ambient", self.ambient)
        self.orientation = combo([("Horizontal (components up)", "horizontal"),
                                  ("Vertical", "vertical")],
                                 "Sets the natural-convection correlations: hot face up / "
                                 "down for a horizontal board, a vertical plate otherwise")
        f.addRow("Board orientation", self.orientation)
        lay.addWidget(g)

        g = QGroupBox("Convection")
        f = QFormLayout(g)
        self.h_mode = combo([("Natural (still air)", "natural"), ("Forced (moving air)",
                                                                 "forced"),
                             ("Fixed coefficients", "fixed")],
                            "Natural and forced use textbook correlations (Incropera) at each "
                            "face's mean temperature; fixed uses the values below")
        f.addRow("Mode", self.h_mode)
        self.air_speed = spin(0.05, 50, 0.5, 2, " m/s", "Free-stream air speed along the "
                              "board (laminar / turbulent flat-plate correlation)")
        f.addRow("Air speed", self.air_speed)
        self.h_top = spin(0, 10000, 1, 2, " W/m²K", "Top-face convection coefficient")
        self.h_bottom = spin(0, 10000, 1, 2, " W/m²K", "Bottom-face convection coefficient")
        f.addRow("h top (fixed)", self.h_top)
        f.addRow("h bottom (fixed)", self.h_bottom)
        lay.addWidget(g)

        g = QGroupBox("Radiation")
        f = QFormLayout(g)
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
        lay.addWidget(g)

        g = QGroupBox("Materials and vias")
        f = QFormLayout(g)
        self.dielectric = combo([(n, n) for n in mt.dielectrics()],
                                "Material of every laminate ply without its own choice on "
                                "the Stackup tab")
        f.addRow("Default dielectric", self.dielectric)
        self.conductor = combo([(f"{n} ({c.k:g} W/m·K)", n)
                                for n, c in mt.conductors().items()],
                               "Conductivity of the copper layers and via barrels")
        f.addRow("Copper", self.conductor)
        self.include_vias = QCheckBox("Model vias and plated holes as copper barrels")
        self.include_vias.toggled.connect(self._on_change)
        f.addRow(self.include_vias)
        self.plating = spin(0.001, 0.2, 0.005, 3, " mm", "Copper wall thickness of via and "
                            "plated-hole barrels. 25 um is assumed unless you set it: ask "
                            "the fabricator")
        f.addRow("Via plating", self.plating)
        lay.addWidget(g)

        g = QGroupBox("Mesh")
        f = QFormLayout(g)
        self.mesh_area = spin(0, 100, 0.1, 3, " mm²", "Largest triangle; 0 picks one for "
                              "about 30 000 triangles over the board")
        self.mesh_area.setSpecialValueText("automatic")
        f.addRow("Largest triangle", self.mesh_area)
        self.simplify = spin(0.0, 0.5, 0.005, 3, " mm", "Copper edges are simplified by "
                             "this much before meshing")
        f.addRow("Simplify copper by", self.simplify)
        lay.addWidget(g)
        self.note = QLabel("")
        self.note.setWordWrap(True)
        lay.addWidget(self.note)
        lay.addStretch(1)

    def fill(self) -> None:
        w = self.main
        s = ThermalSettings.from_dict(w.project.thermal_settings if w.project else None)
        self._filling = True
        self.ambient.setValue(s.ambient_c)
        self.orientation.setCurrentIndex(max(self.orientation.findData(s.orientation), 0))
        self.h_mode.setCurrentIndex(max(self.h_mode.findData(s.h_mode), 0))
        self.air_speed.setValue(s.air_speed_m_s)
        self.h_top.setValue(s.h_top)
        self.h_bottom.setValue(s.h_bottom)
        self.radiation.setChecked(s.radiation)
        self.emissivity.setValue(s.emissivity)
        self.dielectric.setCurrentIndex(max(self.dielectric.findData(s.dielectric), 0))
        self.conductor.setCurrentIndex(max(self.conductor.findData(s.conductor), 0))
        self.include_vias.setChecked(s.include_vias)
        self.plating.setValue(s.via_plating_mm)
        self.mesh_area.setValue(s.mesh_max_area_mm2)
        self.simplify.setValue(s.mesh_simplify_mm)
        self._filling = False
        self._enable()
        self.note.setText("" if (w.project and w.project.thermal_settings) else
                          "These are HETA's defaults: change any of them (or set them as "
                          "they are) to record the conditions in the project file.")

    def _enable(self) -> None:
        mode = self.h_mode.currentData()
        self.air_speed.setEnabled(mode == "forced")
        self.h_top.setEnabled(mode == "fixed")
        self.h_bottom.setEnabled(mode == "fixed")
        self.emissivity.setEnabled(self.radiation.isChecked())
        self.emis_pick.setEnabled(self.radiation.isChecked())
        self.plating.setEnabled(self.include_vias.isChecked())

    def settings(self) -> ThermalSettings:
        w = self.main
        s = ThermalSettings.from_dict(w.project.thermal_settings if w.project else None)
        s.ambient_c = self.ambient.value()
        s.orientation = str(self.orientation.currentData())
        s.h_mode = str(self.h_mode.currentData())
        s.air_speed_m_s = self.air_speed.value()
        s.h_top = self.h_top.value()
        s.h_bottom = self.h_bottom.value()
        s.radiation = self.radiation.isChecked()
        s.emissivity = self.emissivity.value()
        s.dielectric = str(self.dielectric.currentData())
        s.conductor = str(self.conductor.currentData())
        s.include_vias = self.include_vias.isChecked()
        s.via_plating_mm = self.plating.value()
        s.mesh_max_area_mm2 = self.mesh_area.value()
        s.mesh_simplify_mm = self.simplify.value()
        return s

    def _on_emis_pick(self, index: int) -> None:
        v = self.emis_pick.itemData(index)
        if v is not None:
            self.emissivity.setValue(float(v))
        self.emis_pick.setCurrentIndex(0)

    def _on_change(self, *_args) -> None:
        self._enable()
        if self._filling or self.main.project is None:
            return
        self.main.project.thermal_settings = self.settings().to_dict()
        self.note.setText("")
        self.changed.emit()
