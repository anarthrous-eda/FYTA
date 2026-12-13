"""The sandbox board window: a board's size and stackup, for a new sandbox
board (File > New Sandbox Board…, the launcher's Sandbox card) or the one
open (File > Edit Sandbox Board…).

* **Size**: width and height of the rectangle.
* **Stackup**: one of the standard stackups (``fyta/data/stackups.json``),
  then changed as wanted, a row per copper layer: its name, copper
  thickness, the dielectric below it and whether it is solid copper over
  the board or bare. Add Layer puts a bare layer in above the bottom one;
  Remove Layer takes the selected inner layer out. The stackup's name reads
  *Custom* once it no longer matches one.
* **Soldermask**: one thickness for both faces (0: none).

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
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from fyta import display_units as du
from fyta.importers import sandbox as sb
from fyta.viewer.fypa_copies.theme import _file_dialog_options, _T
from fyta.viewer.unit_widgets import UnitSpinBox, headers

CUSTOM = "Custom"
_COL_NAME, _COL_COPPER, _COL_GAP, _COL_FILL = range(4)
_INNER_NAME = re.compile(r"^Inner \d+$")

_FILL_TIPS = {
    sb.FILL_BARE: "No copper modelled on this layer: a signal layer's tracks are left out, so "
                  "the board runs a little hotter than it will",
    sb.FILL_SOLID: "Copper over the whole board: a plane or a pour",
}


class SandboxBoardDialog(QDialog):
    """The board's size and stackup. :meth:`board` reads what the window
    holds."""

    def __init__(self, parent: QWidget | None = None, board: sb.SandboxBoard | None = None,
                 *, title: str = "New Sandbox Board", ok_text: str = "Create…") -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setObjectName("sandboxBoardDialog")
        self.resize(640, 520)
        self._presets = sb.presets()
        self._filling = False
        start = board or sb.board_from_preset()
        t = _T()

        lay = QVBoxLayout(self)
        form = QFormLayout()
        self.width_spin = UnitSpinBox(du.LENGTH_BIG, sb.MIN_SIZE_MM, sb.MAX_SIZE_MM, 1.0, 1,
                                      self)
        self.width_spin.setToolTip("The board's size along x")
        self.height_spin = UnitSpinBox(du.LENGTH_BIG, sb.MIN_SIZE_MM, sb.MAX_SIZE_MM, 1.0, 1,
                                       self)
        self.height_spin.setToolTip("The board's size along y")
        size = QHBoxLayout()
        size.addWidget(self.width_spin)
        size.addWidget(QLabel("×"))
        size.addWidget(self.height_spin)
        size.addStretch(1)
        form.addRow("Size", size)
        self.preset_combo = QComboBox(self)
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
        self.mask_spin = UnitSpinBox(du.THIN, 0.0, 0.1, 0.005, 3, self)
        self.mask_spin.setToolTip("Soldermask over both faces (0: none)")
        self.mask_spin.valueChanged.connect(self._on_changed)
        form.addRow("Soldermask", self.mask_spin)
        lay.addLayout(form)

        self.table = QTableWidget(0, 4, self)
        self.table.setObjectName("sandboxLayers")
        self.table.setHorizontalHeaderLabels(headers(
            ["Layer", ("Copper", du.THIN), ("Dielectric below", du.LENGTH), "Copper fill"]))
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.itemChanged.connect(self._on_changed)
        self.table.itemSelectionChanged.connect(self._sync_buttons)
        lay.addWidget(self.table, 1)

        row = QHBoxLayout()
        self.add_btn = QPushButton("Add Layer", self)
        self.add_btn.setToolTip("A bare copper layer above the bottom one, with the dielectric "
                                "below it the same as the one above")
        self.add_btn.clicked.connect(self.add_layer)
        self.remove_btn = QPushButton("Remove Layer", self)
        self.remove_btn.setToolTip("Take the selected inner layer and the dielectric below it out")
        self.remove_btn.clicked.connect(self.remove_layer)
        row.addWidget(self.add_btn)
        row.addWidget(self.remove_btn)
        row.addStretch(1)
        self.thickness_label = QLabel(self)
        self.thickness_label.setObjectName("sandboxThickness")
        self.thickness_label.setToolTip("Copper and laminate, top to bottom; the soldermask "
                                        "is on top of this")
        row.addWidget(self.thickness_label)
        lay.addLayout(row)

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

        self.width_spin.setValue(start.width_mm)
        self.height_spin.setValue(start.height_mm)
        self.width_spin.valueChanged.connect(self._on_changed)
        self.height_spin.valueChanged.connect(self._on_changed)
        self.set_board(start)

    # --- the rows ---------------------------------------------------------------------

    def set_board(self, board: sb.SandboxBoard) -> None:
        """Show *board*'s stackup (its size is left as it is)."""
        self._filling = True
        try:
            self.mask_spin.setValue(board.soldermask_top_mm)
            self.table.setRowCount(0)
            for L in board.layers:
                self._append_row(L)
        finally:
            self._filling = False
        self._on_changed()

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
        fill.setToolTip(_FILL_TIPS.get(L.fill, ""))
        fill.currentIndexChanged.connect(self._on_changed)
        self.table.setCellWidget(r, _COL_FILL, fill)

    def _spin(self, r: int, col: int) -> UnitSpinBox:
        w = self.table.cellWidget(r, col)
        assert isinstance(w, UnitSpinBox)
        return w

    def _fill(self, r: int) -> QComboBox:
        w = self.table.cellWidget(r, _COL_FILL)
        assert isinstance(w, QComboBox)
        return w

    def layers(self) -> list[sb.SandboxLayer]:
        out = []
        for r in range(self.table.rowCount()):
            item = self.table.item(r, _COL_NAME)
            fill = str(self._fill(r).currentData())
            net = str(item.data(Qt.ItemDataRole.UserRole) or "") if item else ""
            out.append(sb.SandboxLayer(
                name=item.text().strip() if item else "",
                copper_mm=float(self._spin(r, _COL_COPPER).value()),
                gap_below_mm=float(self._spin(r, _COL_GAP).value())
                if r + 1 < self.table.rowCount() else 0.0,
                fill=fill, net=net if fill == sb.FILL_SOLID else ""))
        return out

    def board(self) -> sb.SandboxBoard:
        mask = float(self.mask_spin.value())
        b = sb.SandboxBoard(width_mm=float(self.width_spin.value()),
                            height_mm=float(self.height_spin.value()), layers=self.layers(),
                            soldermask_top_mm=mask, soldermask_bottom_mm=mask)
        b.preset = sb.matching_preset(b) or ""
        return b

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

    # --- changes ------------------------------------------------------------------------

    def _on_preset(self, index: int) -> None:
        name = self.preset_combo.itemData(index)
        if not name:
            return
        b = sb.board_from_preset(name, float(self.width_spin.value()),
                                 float(self.height_spin.value()))
        self.set_board(b)

    def _on_changed(self, *_a) -> None:
        if self._filling:
            return
        b = self.board()
        idx = self.preset_combo.findData(b.preset) if b.preset else \
            self.preset_combo.findData("")
        self.preset_combo.setCurrentIndex(idx)
        for r in range(self.table.rowCount()):
            self._spin(r, _COL_GAP).setEnabled(r + 1 < self.table.rowCount())
            fill = self._fill(r)
            fill.setToolTip(_FILL_TIPS.get(str(fill.currentData()), ""))
        self.thickness_label.setText(f"Board {du.fmt(b.thickness_mm, du.LENGTH, '.2f')} thick, "
                                     f"{b.n_layers} layers")
        bad = b.problems()
        self.problem_label.setText(" ".join(bad))
        self.problem_label.setVisible(bool(bad))
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(not bad)
        self._sync_buttons()

    def _sync_buttons(self) -> None:
        n = self.table.rowCount()
        r = self.table.currentRow()
        self.add_btn.setEnabled(n < sb.MAX_LAYERS)
        self.remove_btn.setEnabled(0 < r < n - 1 and n > sb.MIN_LAYERS)


# --- entry points -----------------------------------------------------------------------

def new_sandbox_dialog(parent, start_dir: str = "") -> Path | None:
    """Ask for a new sandbox board's size and stackup, then where to save it
    (a ``.fyta``), and write it. Returns its path, or None when cancelled."""
    dlg = SandboxBoardDialog(parent)
    if dlg.exec() != QDialog.DialogCode.Accepted:
        return None
    board = dlg.board()
    stem = f"Sandbox_{board.preset or 'board'}_{board.width_mm:g}x{board.height_mm:g}"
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
                                f"{target.name} is another design's file; choose another name.")
            suggested = picked
            continue
        try:
            return sb.save_sandbox_design(target, board, fold_overrides=False)
        except (OSError, ValueError) as e:
            QMessageBox.warning(parent, "Save the Sandbox Board", f"Could not save: {e}")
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
                              f"{len(off)} placed part(s) would be off the board ({shown}).\n\n"
                              "Save anyway? They stay in the project; move them back onto the "
                              "board in editor mode.",
                              QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Cancel,
                              parent)
            if box.exec() != QMessageBox.StandardButton.Save:
                continue
        if new.to_dict() == old.to_dict() and not overrides:
            return None
        return new


__all__ = ["SandboxBoardDialog", "new_sandbox_dialog", "edit_sandbox_board"]
