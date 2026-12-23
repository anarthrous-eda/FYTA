"""The sandbox board window: a board's shape, stackup and copper, for a new
sandbox board (File > New Sandbox Board…, the launcher's Sandbox card) or
the one open (File > Edit Sandbox Board…). Three tabs:

* **Board**: the outline (a rectangle, with rounded corners, or a polygon
  typed one ``x, y`` corner a line), its size, and mounting holes cut out of
  it.
* **Stackup**: one of the standard stackups (``fyta/data/stackups.json``),
  then changed as wanted, a row per copper layer: its name, copper
  thickness, the dielectric below it, and whether it is solid copper over
  the board, partial (a routed layer: its coverage) or bare. Add Layer puts
  a bare layer in above the bottom one; Remove Layer takes the selected
  inner layer out. The stackup's name reads *Custom* once it no longer
  matches one. The soldermask covers both faces (0: none).
* **Copper**: the copper each placed part stands on (its body grown by a
  margin), and pours: copper rectangles on a layer (editor mode's Place
  Copper draws them too).

Entry points: :func:`new_sandbox_dialog` (asks where to save the board and
returns its path) and :func:`edit_sandbox_board` (returns the changed board,
for the window to save in its project).
"""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from fyta import display_units as du
from fyta.importers import sandbox as sb
from fyta.viewer.fypa_copies.theme import _file_dialog_options, _T
from fyta.viewer.plain_text import plain
from fyta.viewer.unit_widgets import UnitSpinBox, headers

CUSTOM = "Custom"
_COL_NAME, _COL_COPPER, _COL_GAP, _COL_FILL, _COL_COVER = range(5)
_INNER_NAME = re.compile(r"^Inner \d+$")

_FILL_TIPS = {
    sb.FILL_BARE: "No copper modelled on this layer (but its pours and the copper under the "
                  "parts): a signal layer's tracks are left out, so the board runs a little "
                  "hotter than it will",
    sb.FILL_PARTIAL: "A routed layer: copper over the whole board at the coverage's share of "
                     "copper's conductivity, a uniform stand-in for its tracks and pours",
    sb.FILL_SOLID: "Copper over the whole board: a plane or a pour",
}


def _table(cols: list, parent: QWidget) -> QTableWidget:
    t = QTableWidget(0, len(cols), parent)
    t.setHorizontalHeaderLabels(headers(cols))
    t.verticalHeader().setVisible(False)
    t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
    t.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    t.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    return t


class SandboxBoardDialog(QDialog):
    """The board's shape, stackup and copper. :meth:`board` reads what the
    window holds."""

    def __init__(self, parent: QWidget | None = None, board: sb.SandboxBoard | None = None,
                 *, title: str = "New Sandbox Board", ok_text: str = "Create…") -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setObjectName("sandboxBoardDialog")
        self.resize(700, 560)
        self._presets = sb.presets()
        self._filling = False
        start = board or sb.board_from_preset()
        t = _T()

        lay = QVBoxLayout(self)
        self.tabs = QTabWidget(self)
        self.tabs.addTab(self._build_board_tab(), "Board")
        self.tabs.addTab(self._build_stackup_tab(), "Stackup")
        self.tabs.addTab(self._build_copper_tab(), "Copper")
        lay.addWidget(self.tabs, 1)

        self.thickness_label = QLabel(self)
        self.thickness_label.setObjectName("sandboxThickness")
        self.thickness_label.setToolTip("Copper and laminate, top to bottom; the soldermask "
                                        "is on top of this")
        lay.addWidget(self.thickness_label)
        self.problem_label = QLabel(self)
        self.problem_label.setWordWrap(True)
        self.problem_label.setStyleSheet(f"QLabel {{ color: {t['warn']}; }}")
        lay.addWidget(self.problem_label)

        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, self)
        ok = self.buttons.button(QDialogButtonBox.StandardButton.Ok)
        ok.setText(ok_text)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        lay.addWidget(self.buttons)

        self.set_board(start)

    # --- the tabs -----------------------------------------------------------------------

    def _build_board_tab(self) -> QWidget:
        w = QWidget(self)
        v = QVBoxLayout(w)
        form = QFormLayout()
        self.shape_combo = QComboBox(w)
        for s in sb.OUTLINES:
            self.shape_combo.addItem(sb.OUTLINE_LABELS[s], s)
        self.shape_combo.setToolTip("The board's outline: a rectangle, a rectangle with "
                                    "rounded corners, or a polygon given corner by corner")
        self.shape_combo.currentIndexChanged.connect(self._on_changed)
        form.addRow("Outline", self.shape_combo)
        self.width_spin = UnitSpinBox(du.LENGTH_BIG, sb.MIN_SIZE_MM, sb.MAX_SIZE_MM, 1.0, 1, w)
        self.width_spin.setToolTip("The board's size along x")
        self.height_spin = UnitSpinBox(du.LENGTH_BIG, sb.MIN_SIZE_MM, sb.MAX_SIZE_MM, 1.0, 1, w)
        self.height_spin.setToolTip("The board's size along y")
        size = QHBoxLayout()
        size.addWidget(self.width_spin)
        size.addWidget(QLabel("×"))
        size.addWidget(self.height_spin)
        size.addStretch(1)
        self.width_spin.valueChanged.connect(self._on_changed)
        self.height_spin.valueChanged.connect(self._on_changed)
        form.addRow("Size", size)
        self.corner_spin = UnitSpinBox(du.LENGTH_BIG, 0.0, sb.MAX_SIZE_MM / 2, 0.5, 1, w)
        self.corner_spin.setToolTip("The corners' radius")
        self.corner_spin.valueChanged.connect(self._on_changed)
        form.addRow("Corner radius", self.corner_spin)
        self.points_edit = QPlainTextEdit(w)
        self.points_edit.setObjectName("sandboxPoints")
        self.points_edit.setToolTip("The polygon's corners in order, one 'x, y' a line, in mm "
                                    "from the board's origin")
        self.points_edit.setPlaceholderText("0, 0\n100, 0\n100, 60\n60, 80\n0, 80")
        self.points_edit.setFixedHeight(110)
        self.points_edit.textChanged.connect(self._on_changed)
        form.addRow("Corners", self.points_edit)
        v.addLayout(form)
        v.addWidget(QLabel("Mounting holes"))
        self.holes_table = _table([("X", du.LENGTH_BIG), ("Y", du.LENGTH_BIG),
                                   ("Diameter", du.LENGTH)], w)
        self.holes_table.setObjectName("sandboxHoles")
        self.holes_table.setToolTip("Holes cut out of the board (unplated): their centres "
                                    "and diameters")
        self.holes_table.itemSelectionChanged.connect(self._sync_buttons)
        v.addWidget(self.holes_table, 1)
        row = QHBoxLayout()
        self.add_hole_btn = QPushButton("Add Hole", w)
        self.add_hole_btn.setToolTip("A 3.2 mm hole (an M3 screw's) 4 mm in from the "
                                     "lower-left corner; set where it goes")
        self.add_hole_btn.clicked.connect(lambda: self.add_hole())
        self.remove_hole_btn = QPushButton("Remove Hole", w)
        self.remove_hole_btn.clicked.connect(self.remove_hole)
        row.addWidget(self.add_hole_btn)
        row.addWidget(self.remove_hole_btn)
        row.addStretch(1)
        v.addLayout(row)
        return w

    def _build_stackup_tab(self) -> QWidget:
        w = QWidget(self)
        v = QVBoxLayout(w)
        form = QFormLayout()
        self.preset_combo = QComboBox(w)
        for name, p in self._presets.items():
            self.preset_combo.addItem(name, name)
            self.preset_combo.setItemData(self.preset_combo.count() - 1,
                                          f"{p.description}; {p.thickness_mm:.2f} mm",
                                          Qt.ItemDataRole.ToolTipRole)
        self.preset_combo.addItem(CUSTOM, "")
        self.preset_combo.setToolTip("A standard 1.6 mm FR-4 stackup to start from: planes "
                                     "solid, signal layers bare. Change any row below.")
        self.preset_combo.activated.connect(self._on_preset)
        form.addRow("Stackup", self.preset_combo)
        self.mask_spin = UnitSpinBox(du.THIN, 0.0, 0.1, 0.005, 3, w)
        self.mask_spin.setToolTip("Soldermask over both faces (0: none)")
        self.mask_spin.valueChanged.connect(self._on_changed)
        form.addRow("Soldermask", self.mask_spin)
        v.addLayout(form)
        self.table = _table(["Layer", ("Copper", du.THIN), ("Dielectric below", du.LENGTH),
                             "Copper fill", "Coverage (%)"], w)
        self.table.setObjectName("sandboxLayers")
        self.table.itemChanged.connect(self._on_changed)
        self.table.itemSelectionChanged.connect(self._sync_buttons)
        v.addWidget(self.table, 1)
        row = QHBoxLayout()
        self.add_btn = QPushButton("Add Layer", w)
        self.add_btn.setToolTip("A bare copper layer above the bottom one, with the dielectric "
                                "below it the same as the one above")
        self.add_btn.clicked.connect(self.add_layer)
        self.remove_btn = QPushButton("Remove Layer", w)
        self.remove_btn.setToolTip("Take the selected inner layer and the dielectric below it out")
        self.remove_btn.clicked.connect(self.remove_layer)
        row.addWidget(self.add_btn)
        row.addWidget(self.remove_btn)
        row.addStretch(1)
        v.addLayout(row)
        return w

    def _build_copper_tab(self) -> QWidget:
        w = QWidget(self)
        v = QVBoxLayout(w)
        row = QHBoxLayout()
        self.part_copper_check = QCheckBox("Copper under each placed part, reaching", w)
        self.part_copper_check.setToolTip(
            "Each placed part stands on copper on its side: its body grown by this much, for "
            "its pads and the copper round them. Off: a part on a bare layer reaches the "
            "copper below only through the laminate.")
        self.part_copper_check.toggled.connect(self._on_changed)
        self.part_copper_spin = UnitSpinBox(du.LENGTH, 0.0, sb.MAX_PART_COPPER_MM, 0.5, 2, w)
        self.part_copper_spin.setToolTip("How far the copper reaches beyond the part's body")
        self.part_copper_spin.valueChanged.connect(self._on_changed)
        row.addWidget(self.part_copper_check)
        row.addWidget(self.part_copper_spin)
        row.addWidget(QLabel("beyond its body"))
        row.addStretch(1)
        v.addLayout(row)
        v.addWidget(QLabel("Pours"))
        self.pours_table = _table(["Layer", ("X", du.LENGTH_BIG), ("Y", du.LENGTH_BIG),
                                   ("Width", du.LENGTH_BIG), ("Height", du.LENGTH_BIG), "Net"],
                                  w)
        self.pours_table.setObjectName("sandboxPours")
        self.pours_table.setToolTip("Copper rectangles on a layer, from their lower-left "
                                    "corner; editor mode's Place Copper (C) draws them too")
        self.pours_table.itemChanged.connect(self._on_changed)
        self.pours_table.itemSelectionChanged.connect(self._sync_buttons)
        v.addWidget(self.pours_table, 1)
        row = QHBoxLayout()
        self.add_pour_btn = QPushButton("Add Pour", w)
        self.add_pour_btn.setToolTip("A 20 x 20 mm pour on the top layer at the board's "
                                     "lower-left; set where it goes")
        self.add_pour_btn.clicked.connect(lambda: self.add_pour())
        self.remove_pour_btn = QPushButton("Remove Pour", w)
        self.remove_pour_btn.clicked.connect(self.remove_pour)
        row.addWidget(self.add_pour_btn)
        row.addWidget(self.remove_pour_btn)
        row.addStretch(1)
        v.addLayout(row)
        return w

    # --- filling ------------------------------------------------------------------------

    def set_board(self, board: sb.SandboxBoard) -> None:
        """Show *board*: its shape, stackup and copper."""
        self._filling = True
        try:
            self.shape_combo.setCurrentIndex(max(self.shape_combo.findData(board.outline), 0))
            w, h = board.size()
            self.width_spin.setValue(w)
            self.height_spin.setValue(h)
            self.corner_spin.setValue(board.corner_mm)
            self.points_edit.setPlainText(sb.format_points(board.points))
            self.holes_table.setRowCount(0)
            for hole in board.holes:
                self.add_hole(hole)
            self._set_stackup(board)
            self.part_copper_check.setChecked(board.part_copper_mm is not None)
            self.part_copper_spin.setValue(board.part_copper_mm
                                           if board.part_copper_mm is not None
                                           else sb.DEFAULT_PART_COPPER_MM)
            self.pours_table.setRowCount(0)
            for p in board.pours:
                self.add_pour(p)
        finally:
            self._filling = False
        self._on_changed()

    def _set_stackup(self, board: sb.SandboxBoard) -> None:
        was = self._filling
        self._filling = True
        try:
            self.mask_spin.setValue(board.soldermask_top_mm)
            self.table.setRowCount(0)
            for L in board.layers:
                self._append_row(L)
        finally:
            self._filling = was

    def _append_row(self, L: sb.SandboxLayer, at: int | None = None) -> None:
        r = self.table.rowCount() if at is None else at
        self.table.insertRow(r)
        name = QTableWidgetItem(L.name)
        name.setData(Qt.ItemDataRole.UserRole, L.net)
        self.table.setItem(r, _COL_NAME, name)
        cu = UnitSpinBox(du.THIN, sb.MIN_COPPER_MM, sb.MAX_COPPER_MM, 0.0175, 4, self)
        cu.setValue(L.copper_mm)
        cu.setToolTip("17.5 µm is 0.5 oz, 35 µm 1 oz, 70 µm 2 oz")
        cu.valueChanged.connect(self._on_changed)
        self.table.setCellWidget(r, _COL_COPPER, cu)
        gap = UnitSpinBox(du.LENGTH, 0.0, sb.MAX_GAP_MM, 0.05, 3, self)
        gap.setValue(L.gap_below_mm)
        gap.valueChanged.connect(self._on_changed)
        self.table.setCellWidget(r, _COL_GAP, gap)
        fill = QComboBox(self)
        for f in sb.FILLS:
            fill.addItem(sb.FILL_LABELS[f], f)
            fill.setItemData(fill.count() - 1, _FILL_TIPS[f], Qt.ItemDataRole.ToolTipRole)
        fill.setCurrentIndex(max(fill.findData(L.fill), 0))
        fill.currentIndexChanged.connect(self._on_changed)
        self.table.setCellWidget(r, _COL_FILL, fill)
        cover = _percent_spin(self)
        cover.setValue(L.coverage * 100)
        cover.setToolTip("A partial layer's share of copper: about 20 - 40 % for a routed "
                         "signal layer, more with pours")
        cover.valueChanged.connect(self._on_changed)
        self.table.setCellWidget(r, _COL_COVER, cover)

    def _spin(self, r: int, col: int, table: QTableWidget | None = None) -> QDoubleSpinBox:
        w = (table or self.table).cellWidget(r, col)
        assert isinstance(w, QDoubleSpinBox)
        return w

    def _fill(self, r: int) -> QComboBox:
        w = self.table.cellWidget(r, _COL_FILL)
        assert isinstance(w, QComboBox)
        return w

    # --- reading ------------------------------------------------------------------------

    def layers(self) -> list[sb.SandboxLayer]:
        out = []
        n = self.table.rowCount()
        for r in range(n):
            item = self.table.item(r, _COL_NAME)
            fill = str(self._fill(r).currentData())
            net = str(item.data(Qt.ItemDataRole.UserRole) or "") if item else ""
            out.append(sb.SandboxLayer(
                name=item.text().strip() if item else "",
                copper_mm=float(self._spin(r, _COL_COPPER).value()),
                gap_below_mm=float(self._spin(r, _COL_GAP).value()) if r + 1 < n else 0.0,
                fill=fill, net=net if fill != sb.FILL_BARE else "",
                coverage=float(self._spin(r, _COL_COVER).value()) / 100.0))
        return out

    def _points(self) -> list[tuple[float, float]]:
        try:
            return sb.parse_points(self.points_edit.toPlainText())
        except ValueError:
            return []

    def holes(self) -> list[sb.SandboxHole]:
        out = []
        for r in range(self.holes_table.rowCount()):
            x, y, d = (self._spin(r, c, self.holes_table).value() for c in range(3))
            out.append(sb.SandboxHole(float(x), float(y), float(d)))
        return out

    def pours(self) -> list[sb.SandboxPour]:
        out = []
        t = self.pours_table
        for r in range(t.rowCount()):
            layer = t.cellWidget(r, 0)
            assert isinstance(layer, QComboBox)
            x, y, w, h = (self._spin(r, c, t).value() for c in range(1, 5))
            net = t.cellWidget(r, 5)
            assert isinstance(net, QLineEdit)
            out.append(sb.SandboxPour(layer=layer.currentText(), x_mm=float(x), y_mm=float(y),
                                      w_mm=float(w), h_mm=float(h),
                                      net=net.text().strip() or sb.DEFAULT_SOLID_NET))
        return out

    def board(self) -> sb.SandboxBoard:
        mask = float(self.mask_spin.value())
        shape = str(self.shape_combo.currentData())
        b = sb.SandboxBoard(
            width_mm=float(self.width_spin.value()), height_mm=float(self.height_spin.value()),
            layers=self.layers(), soldermask_top_mm=mask, soldermask_bottom_mm=mask,
            outline=shape, corner_mm=float(self.corner_spin.value()),
            points=self._points() if shape == sb.OUTLINE_POLYGON else [],
            holes=self.holes(), pours=self.pours(),
            part_copper_mm=float(self.part_copper_spin.value())
            if self.part_copper_check.isChecked() else None)
        b.preset = sb.matching_preset(b) or ""
        return b

    # --- rows -----------------------------------------------------------------------

    def add_layer(self) -> None:
        """A bare inner layer above the bottom one."""
        n = self.table.rowCount()
        if n >= sb.MAX_LAYERS or n < 1:
            return
        above = self.layers()[n - 2] if n >= 2 else self.layers()[0]
        self._filling = True
        try:
            self._append_row(sb.SandboxLayer(name="Inner", copper_mm=0.0175,
                                              gap_below_mm=above.gap_below_mm or 0.2),
                             at=n - 1)
            self._renumber_inner()
        finally:
            self._filling = False
        self.table.selectRow(n - 1)
        self._refresh_pour_layers()
        self._on_changed()

    def remove_layer(self) -> None:
        """Take the selected inner layer out (never the top or bottom)."""
        r = self.table.currentRow()
        n = self.table.rowCount()
        if not 0 < r < n - 1 or n <= sb.MIN_LAYERS:
            return
        self._filling = True
        try:
            self.table.removeRow(r)
            self._renumber_inner()
        finally:
            self._filling = False
        self._refresh_pour_layers()
        self._on_changed()

    def _renumber_inner(self) -> None:
        """Inner layers named "Inner n" (or the "Inner" just added) numbered
        in order again; layers given other names keep them."""
        k = 0
        for r in range(1, self.table.rowCount() - 1):
            k += 1
            item = self.table.item(r, _COL_NAME)
            if item is not None and (item.text() == "Inner" or _INNER_NAME.match(item.text())):
                item.setText(f"Inner {k}")

    def add_hole(self, hole: sb.SandboxHole | None = None) -> None:
        hole = hole or sb.SandboxHole(4.0, 4.0, 3.2)
        t = self.holes_table
        r = t.rowCount()
        t.insertRow(r)
        for c, (v, kind, hi) in enumerate(((hole.x_mm, du.LENGTH_BIG, sb.MAX_SIZE_MM),
                                           (hole.y_mm, du.LENGTH_BIG, sb.MAX_SIZE_MM),
                                           (hole.d_mm, du.LENGTH, 50.0))):
            s = UnitSpinBox(kind, -sb.MAX_SIZE_MM if c < 2 else 0.1, hi, 0.5, 2, self)
            s.setValue(v)
            s.valueChanged.connect(self._on_changed)
            t.setCellWidget(r, c, s)
        if not self._filling:
            t.selectRow(r)
            self._on_changed()

    def remove_hole(self) -> None:
        r = self.holes_table.currentRow()
        if r >= 0:
            self.holes_table.removeRow(r)
            self._on_changed()

    def add_pour(self, pour: sb.SandboxPour | None = None) -> None:
        names = [L.name for L in self.layers()]
        pour = pour or sb.SandboxPour(layer=names[0] if names else "", x_mm=0.0, y_mm=0.0,
                                      w_mm=20.0, h_mm=20.0)
        t = self.pours_table
        r = t.rowCount()
        t.insertRow(r)
        layer = QComboBox(self)
        layer.addItems(names)
        if pour.layer and pour.layer not in names:
            layer.addItem(pour.layer)
        layer.setCurrentText(pour.layer)
        layer.currentIndexChanged.connect(self._on_changed)
        t.setCellWidget(r, 0, layer)
        for c, v in enumerate((pour.x_mm, pour.y_mm, pour.w_mm, pour.h_mm), 1):
            s = UnitSpinBox(du.LENGTH_BIG, -sb.MAX_SIZE_MM if c < 3 else 0.0, sb.MAX_SIZE_MM,
                            1.0, 2, self)
            s.setValue(v)
            s.valueChanged.connect(self._on_changed)
            t.setCellWidget(r, c, s)
        net = QLineEdit(pour.net, self)
        net.setToolTip("The pour's net (for showing it; heat does not care)")
        net.textChanged.connect(self._on_changed)
        t.setCellWidget(r, 5, net)
        if not self._filling:
            t.selectRow(r)
            self._on_changed()

    def remove_pour(self) -> None:
        r = self.pours_table.currentRow()
        if r >= 0:
            self.pours_table.removeRow(r)
            self._on_changed()

    def _refresh_pour_layers(self) -> None:
        """Each pour's layer list as the stackup's layers now are."""
        names = [L.name for L in self.layers()]
        for r in range(self.pours_table.rowCount()):
            combo = self.pours_table.cellWidget(r, 0)
            assert isinstance(combo, QComboBox)
            current = combo.currentText()
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(names)
            if current and current not in names:
                combo.addItem(current)
            combo.setCurrentText(current)
            combo.blockSignals(False)

    # --- changes ------------------------------------------------------------------------

    def _on_preset(self, index: int) -> None:
        name = self.preset_combo.itemData(index)
        if not name:
            return
        self._set_stackup(sb.board_from_preset(name))
        self._refresh_pour_layers()
        self._on_changed()

    def _on_changed(self, *_a) -> None:
        if self._filling:
            return
        shape = str(self.shape_combo.currentData())
        polygon = shape == sb.OUTLINE_POLYGON
        self.width_spin.setEnabled(not polygon)
        self.height_spin.setEnabled(not polygon)
        self.corner_spin.setEnabled(shape == sb.OUTLINE_ROUNDED)
        self.points_edit.setEnabled(polygon)
        if self.table.item(0, _COL_NAME) is not None:
            self._refresh_pour_layers()
        b = self.board()
        if polygon and len(b.points) >= 3:
            w, h = b.size()
            for spin, v in ((self.width_spin, w), (self.height_spin, h)):
                spin.blockSignals(True)
                spin.setValue(v)
                spin.blockSignals(False)
        idx = self.preset_combo.findData(b.preset) if b.preset else \
            self.preset_combo.findData("")
        self.preset_combo.setCurrentIndex(idx)
        n = self.table.rowCount()
        for r in range(n):
            self._spin(r, _COL_GAP).setEnabled(r + 1 < n)
            fill = self._fill(r)
            self._spin(r, _COL_COVER).setEnabled(fill.currentData() == sb.FILL_PARTIAL)
            fill.setToolTip(plain(_FILL_TIPS.get(str(fill.currentData()), "")))
        self.part_copper_spin.setEnabled(self.part_copper_check.isChecked())
        self.thickness_label.setText(f"Board {du.fmt(b.thickness_mm, du.LENGTH, '.2f')} thick, "
                                     f"{b.n_layers} layers")
        bad = b.problems()
        if polygon:
            try:
                sb.parse_points(self.points_edit.toPlainText())
            except ValueError as e:
                bad.insert(0, str(e))
        self.problem_label.setText(plain(" ".join(bad)))
        self.problem_label.setVisible(bool(bad))
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(not bad)
        self._sync_buttons()

    def _sync_buttons(self) -> None:
        n = self.table.rowCount()
        r = self.table.currentRow()
        self.add_btn.setEnabled(n < sb.MAX_LAYERS)
        self.remove_btn.setEnabled(0 < r < n - 1 and n > sb.MIN_LAYERS)
        self.remove_hole_btn.setEnabled(self.holes_table.currentRow() >= 0)
        self.remove_pour_btn.setEnabled(self.pours_table.currentRow() >= 0)


def _percent_spin(parent) -> QDoubleSpinBox:
    s = QDoubleSpinBox(parent)
    s.setRange(sb.MIN_COVERAGE * 100, sb.MAX_COVERAGE * 100)
    s.setDecimals(0)
    s.setSingleStep(5.0)
    s.setSuffix(" %")
    return s


# --- entry points -----------------------------------------------------------------------

def new_sandbox_dialog(parent, start_dir: str = "") -> Path | None:
    """Ask for a new sandbox board's shape, stackup and copper, then where to
    save it (a ``.fyta``), and write it. Returns its path, or None when
    cancelled."""
    dlg = SandboxBoardDialog(parent)
    if dlg.exec() != QDialog.DialogCode.Accepted:
        return None
    board = dlg.board()
    w, h = board.size()
    stem = f"Sandbox_{board.preset or 'board'}_{w:g}x{h:g}"
    suggested = str(Path(start_dir or Path.home()) / f"{stem}.fyta")
    while True:
        picked, _ = QFileDialog.getSaveFileName(parent, "Save the Sandbox Board", suggested,
                                                "FYTA sandbox board (*.fyta)",
                                                options=_file_dialog_options())
        if not picked:
            return None
        target = Path(picked)
        if target.is_file() and not sb_is_sandbox(target):
            QMessageBox.warning(parent, "Save the Sandbox Board",
                                plain(f"{target.name} is another design's file; choose another name."))
            suggested = picked
            continue
        try:
            return sb.save_sandbox_design(target, board, keep_setup=False)
        except (OSError, ValueError) as e:
            QMessageBox.warning(parent, "Save the Sandbox Board", plain(f"Could not save: {e}"))
            return None


def sb_is_sandbox(path: Path) -> bool:
    from fyta.importers.design_source import is_sandbox_design_path
    return is_sandbox_design_path(path)


def edit_sandbox_board(parent, section: Mapping[str, Any],
                       overrides: Mapping[str, Mapping[str, float]] | None = None,
                       placed: Sequence[Mapping[str, Any]] = (),
                       name: str = "") -> sb.SandboxBoard | None:
    """The open sandbox board's window: *section* (the project's ``sandbox``)
    with the Stackup tab's ply thicknesses (*overrides*) written in. Asks
    before a smaller board leaves placed parts off it. Returns the board to
    save, or None when cancelled or unchanged."""
    old = sb.SandboxBoard.from_dict(section).with_overrides(overrides)
    old.preset = sb.matching_preset(old) or ""
    dlg = SandboxBoardDialog(parent, old, title=f"Edit Sandbox Board -- {name}".rstrip(" -"),
                             ok_text="Save")
    while True:
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return None
        new = dlg.board()
        off = sb.parts_off_board(new, placed)
        if off:
            shown = ", ".join(off[:8]) + (f" and {len(off) - 8} more" if len(off) > 8 else "")
            box = QMessageBox(QMessageBox.Icon.Warning, "Edit Sandbox Board",
                              plain(f"{len(off)} placed part(s) would be off the board ({shown}).\n\n"
                              "Save anyway? They stay in the project; move them back onto the "
                              "board in editor mode."),
                              QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Cancel,
                              parent)
            if box.exec() != QMessageBox.StandardButton.Save:
                continue
        if new.to_dict() == old.to_dict() and not overrides:
            return None
        return new


__all__ = ["SandboxBoardDialog", "new_sandbox_dialog", "edit_sandbox_board"]
