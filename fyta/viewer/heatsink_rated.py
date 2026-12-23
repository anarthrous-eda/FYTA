"""A rated heatsink entered from its maker's data sheet.

Opened from the library browser's *Add Rated Heatsink…* (and its *Edit…* on
one of the user's rated sinks), and from the heatsink dialog's *Edit…* on a
rated sink. It takes what a data sheet gives: who makes the sink and its part
number, its size (and, for drawing, its fins), material and finish, θSA in
still air and its curve against air speed, what it is made for, how it is
attached, and where its data sheet and 3D model are. *Read Size from STEP…*
fills the size and fins from the maker's model.

Kept in the user's library (:func:`fyta.heatsinks.save_user`) under the
maker's own name: the sink is rated, so it is not listed as "Custom" (that
is for sinks made in the generator, whose θSA FYTA computes).
"""
from __future__ import annotations

import html
from dataclasses import replace

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QVBoxLayout,
)

from fyta import display_units as du
from fyta import heatsinks as hsm
from fyta.heatsinks import Heatsink
from fyta.settings import ThermalSettings
from fyta.thermal import materials as mt
from fyta.viewer.plain_text import plain
from fyta.viewer.unit_widgets import UnitLineEdit, headers, item_si, unit_item

#: Styles offered (the library's own words); any other can be typed.
STYLES = ("plate fin", "pin fin", "elliptical fin", "cross-cut fin", "folded fin", "extrusion",
          "stamped", "clip-on", "heat pipe")


def maker_combo(current: str = "") -> QComboBox:
    """A manufacturer box: pick one the library knows, or type a new one."""
    box = QComboBox()
    box.setEditable(True)
    box.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
    for name in hsm.manufacturers():
        box.addItem(name)
    box.setCurrentText(current or hsm.CUSTOM_MAKER)
    box.setToolTip("Pick a manufacturer the library knows, or type a new one")
    completer = box.completer()
    if completer is not None:
        completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
    return box


class RatedHeatsinkDialog(QDialog):
    """Enter or change a rated sink. *start* fills the form (its placement
    on a part is kept); *name* is the library entry it came from, for what
    the library says about it and for replacing it. *keep*: True always
    keeps it in the user's library (the browser's *Add*), None offers a tick
    box. After ``exec()`` accepted: :meth:`heatsink` and ``library_name``
    ("" when not kept)."""

    def __init__(self, start: Heatsink | None = None, parent=None, *, name: str = "",
                 keep: bool | None = None, settings: ThermalSettings | None = None,
                 start_dir: str = "") -> None:
        super().__init__(parent)
        self.setWindowTitle("Rated Heatsink")
        self.start = start or Heatsink()
        self.settings = settings or ThermalSettings()
        self.start_dir = start_dir
        self.name_in = name
        self.library_name = ""
        mine = name in hsm.user_library()
        meta = hsm.library_meta(name) if name else {}
        hs = self.start
        lay = QVBoxLayout(self)
        cols = QHBoxLayout()
        left, right = QVBoxLayout(), QVBoxLayout()
        cols.addLayout(left, 1)
        cols.addLayout(right, 1)
        lay.addLayout(cols, 1)
        from fyta.viewer.heatsink_dialog import _spin

        g = QGroupBox("Heatsink")
        f = QFormLayout(g)
        self.maker = maker_combo(meta.get("manufacturer", ""))
        f.addRow("Manufacturer", self.maker)
        self.part_number = QLineEdit(meta.get("part_number", "") or hs.label)
        self.part_number.setPlaceholderText("as the data sheet gives it")
        f.addRow("Part number", self.part_number)
        self.keep = QCheckBox("Keep in the heatsink library", self)
        self.keep.setToolTip("List it in Browse Library…, under its manufacturer, for other "
                             "parts and projects")
        self.keep.setChecked(True if keep else mine)
        self.keep.setVisible(keep is None)
        if keep is None:
            f.addRow(self.keep)
        self.style_box = QComboBox()
        self.style_box.setEditable(True)
        self.style_box.addItems(STYLES)
        self.style_box.setCurrentText(meta.get("style", "")
                                      or ("plate fin" if hs.fin_count >= 2 else ""))
        f.addRow("Style", self.style_box)
        self.fits = QLineEdit(meta.get("fits", ""))
        self.fits.setPlaceholderText("e.g. BGA 27 x 27 mm, TO-220")
        f.addRow("Made for", self.fits)
        self.attach = QLineEdit(meta.get("attach", ""))
        self.attach.setPlaceholderText("e.g. push pins, clip, adhesive tape")
        f.addRow("Attached by", self.attach)
        left.addWidget(g)

        g = QGroupBox("Size")
        f = QFormLayout(g)
        self.length_box = _spin(0.1, 2000, 1, 2, du.LENGTH_BIG, "Along the fins")
        self.width_box = _spin(0.1, 2000, 1, 2, du.LENGTH_BIG, "Across the fins")
        self.height_box = _spin(0.1, 500, 1, 2, du.LENGTH_BIG, "Overall, base included")
        self.base_box = _spin(0.05, 100, 0.5, 2, du.LENGTH_BIG,
                              "The base plate's thickness: the spreading under the part "
                              "depends on it")
        for w, v in ((self.length_box, hs.length_mm), (self.width_box, hs.width_mm),
                     (self.height_box, hs.height_mm), (self.base_box, hs.base_mm)):
            w.setValue(v)
        f.addRow("Length (along fins)", self.length_box)
        f.addRow("Width", self.width_box)
        f.addRow("Height", self.height_box)
        f.addRow("Base thickness", self.base_box)
        self.fin_count = QSpinBox()
        self.fin_count.setRange(0, 500)
        self.fin_count.setSpecialValueText("not given (drawn as a block)")
        self.fin_count.setValue(hs.fin_count if hs.fin_count >= 2 else 0)
        self.fin_count.setToolTip("For drawing; plate fins described can also be computed "
                                  "instead of rated, to check one against the other")
        self.fin_t = _spin(0.05, 20, 0.1, 2, du.LENGTH_BIG)
        self.fin_t.setValue(hs.fin_thickness_mm)
        f.addRow("Fins", self.fin_count)
        f.addRow("Fin thickness", self.fin_t)
        b = QPushButton("Read Size from STEP…")
        b.setToolTip("Take the size, base and fins from the maker's STEP model (z up from "
                     "its base)")
        b.clicked.connect(self._read_step)
        f.addRow("", b)
        self.material = QComboBox()
        for n, c in mt.conductors().items():
            self.material.addItem(f"{n} ({c.k:g} W/m·K)", n)
        self.material.setCurrentIndex(max(self.material.findData(hs.material), 0))
        self.material.setToolTip("The base's conductivity sets its spreading resistance")
        self.finish = QComboBox()
        for n, e in mt.emissivities().items():
            self.finish.addItem(f"{n} ({e.value:g})", n)
        self.finish.setCurrentIndex(max(self.finish.findData(hs.finish), 0))
        f.addRow("Material", self.material)
        f.addRow("Finish", self.finish)
        left.addWidget(g)
        left.addStretch(1)

        g = QGroupBox("Rating")
        f = QFormLayout(g)
        self.theta = UnitLineEdit(du.TRES, "{unit} in still air")
        self.theta.set_si(hs.theta_sa)
        f.addRow("θSA", self.theta)
        self.curve = QTableWidget(0, 2)
        self.curve.setHorizontalHeaderLabels(headers([("Air speed", du.SPEED),
                                                      ("θSA", du.TRES)]))
        self.curve.verticalHeader().setVisible(False)
        self.curve.setMinimumHeight(140)
        for sp, th in hs.curve:
            self._curve_row(sp, th)
        f.addRow("Curve", self.curve)
        row = QHBoxLayout()
        b = QPushButton("Add Point")
        b.clicked.connect(lambda: self._curve_row(None, None))
        row.addWidget(b)
        b = QPushButton("Remove Point")
        b.clicked.connect(lambda: self.curve.removeRow(self.curve.currentRow()))
        row.addWidget(b)
        row.addStretch(1)
        f.addRow("", row)
        self.note = QLineEdit(meta.get("note", ""))
        self.note.setPlaceholderText("what the data sheet leaves unstated, e.g. its test rise")
        f.addRow("Note", self.note)
        right.addWidget(g)

        g = QGroupBox("Links")
        f = QFormLayout(g)
        self.datasheet = QLineEdit(meta.get("datasheet", ""))
        self.product_url = QLineEdit(meta.get("product_url", ""))
        self.model_url = QLineEdit(meta.get("model_url", ""))
        for w in (self.datasheet, self.product_url, self.model_url):
            w.setPlaceholderText("https://…")
        f.addRow("Data sheet", self.datasheet)
        f.addRow("Product page", self.product_url)
        f.addRow("3D model (STEP)", self.model_url)
        right.addWidget(g)
        right.addStretch(1)

        self.readout = QLabel("")
        self.readout.setWordWrap(True)
        lay.addWidget(self.readout)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        self.ok_btn = buttons.addButton("Save to Library" if keep else "Use This Heatsink",
                                        QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)

        for w in (self.length_box, self.width_box, self.height_box, self.base_box,
                  self.fin_t):
            w.valueChanged.connect(self._update)
        self.fin_count.valueChanged.connect(self._update)
        self.theta.textChanged.connect(self._update)
        self.curve.itemChanged.connect(self._update)
        self.keep.toggled.connect(self._update)
        self._update()

    # --- the form ----------------------------------------------------------------------

    def _curve_row(self, speed: float | None, theta: float | None) -> None:
        r = self.curve.rowCount()
        self.curve.insertRow(r)
        self.curve.setItem(r, 0, unit_item(speed, du.SPEED))
        self.curve.setItem(r, 1, unit_item(theta, du.TRES))

    def set_curve(self, points: list[list[float]]) -> None:
        self.curve.setRowCount(0)
        for sp, th in points:
            self._curve_row(sp, th)
        self._update()

    def heatsink(self) -> Heatsink:
        """The rated sink entered, on the starting sink's placement."""
        curve = []
        for r in range(self.curve.rowCount()):
            try:
                sp = item_si(self.curve.item(r, 0), du.SPEED)
                th = item_si(self.curve.item(r, 1), du.TRES)
            except ValueError:
                continue
            if sp is not None and th is not None and sp >= 0 and th > 0:
                curve.append([sp, th])
        try:
            theta = self.theta.si()
        except ValueError:
            theta = None
        fins = self.fin_count.value()
        hs = replace(self.start, kind=hsm.KIND_RATED, theta_sa=theta, curve=sorted(curve),
                     length_mm=self.length_box.value(), width_mm=self.width_box.value(),
                     height_mm=self.height_box.value(), base_mm=self.base_box.value(),
                     fin_count=fins if fins >= 2 else 0,
                     fin_thickness_mm=self.fin_t.value(),
                     material=str(self.material.currentData()),
                     finish=str(self.finish.currentData()),
                     step_model=None, step_rotate=[], step_offset=[],
                     label=self.part_number.text().strip())
        hs.library = self.library_name
        return hs

    def meta(self) -> dict[str, str]:
        return {"style": self.style_box.currentText().strip(), "fits": self.fits.text(),
                "attach": self.attach.text(), "note": self.note.text(),
                "datasheet": self.datasheet.text(), "product_url": self.product_url.text(),
                "model_url": self.model_url.text()}

    def _read_step(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Heatsink STEP Model", self.start_dir,
                                              "STEP models (*.step *.stp *.STEP *.STP)")
        if path:
            self.read_step(path)

    def read_step(self, path) -> list[str]:
        """Fill the size and fins from the maker's STEP model; its notes."""
        try:
            got = hsm.from_step(path)
        except Exception as e:  # noqa: BLE001 - reported, the form is unchanged
            self.readout.setText(f"<b>Could not read it</b>: {html.escape(str(e))}")
            return [str(e)]
        s = got.heatsink
        for w, v in ((self.length_box, s.length_mm), (self.width_box, s.width_mm),
                     (self.height_box, s.height_mm), (self.base_box, s.base_mm)):
            w.setValue(v)
        if s.kind == hsm.KIND_PLATE:
            self.fin_count.setValue(s.fin_count)
            self.fin_t.setValue(s.fin_thickness_mm)
            self.style_box.setCurrentText("plate fin")
        elif s.kind == hsm.KIND_PIN:
            self.fin_count.setValue(0)
            self.style_box.setCurrentText("pin fin")
        self._update()
        if got.notes:
            self.readout.setText(self.readout.text() + "<br><i>"
                                 + html.escape(" ".join(got.notes)) + "</i>")
        return got.notes

    def _update(self, *_a) -> None:
        self.fin_t.setEnabled(self.fin_count.value() >= 2)
        hs = self.heatsink()
        probs = hs.problems()
        if self.fin_count.value() >= 2 and hsm.fin_gap_mm(hs) <= 0:
            probs.append("its fins fill the whole width")
        if probs:
            self.readout.setText("<b>Not complete</b>: " + html.escape("; ".join(probs)) + ".")
        else:
            parts = []
            if hs.theta_sa is not None:
                parts.append(f"θSA <b>{du.fmt(hs.theta_sa, du.TRES, '.3g')}</b> in still air")
            else:
                parts.append("no still-air θSA: in still air the curve's slowest point is "
                             "used, which over-credits the sink (the Checklist says so)")
            if hs.curve:
                parts.append(f"a curve of {len(hs.curve)} point"
                             f"{'s' if len(hs.curve) != 1 else ''}")
            self.readout.setText(", ".join(parts) + ".")
        self.ok_btn.setEnabled(not probs)

    # --- closing ---------------------------------------------------------------------

    def accept(self) -> None:
        hs = self.heatsink()
        if hs.problems():
            return
        if self.keep.isChecked():
            if not self.part_number.text().strip():
                QMessageBox.warning(self, "Rated Heatsink", "Give it a part number to keep "
                                    "it in the library.")
                return
            name = hsm.library_name(self.maker.currentText(), self.part_number.text())
            have = hsm.user_library()
            if name in have and name != self.name_in:
                ask = QMessageBox.question(self, "Replace Heatsink",
                                           plain(f"The library already has {name}. Replace it?"))
                if ask != QMessageBox.StandardButton.Yes:
                    return
            try:
                self.library_name = hsm.save_user(
                    hs, self.maker.currentText(), self.part_number.text(), meta=self.meta(),
                    replaces=self.name_in if self.name_in in have else "")
            except ValueError as e:
                QMessageBox.warning(self, "Rated Heatsink", plain(str(e)))
                return
        super().accept()


__all__ = ["STYLES", "RatedHeatsinkDialog", "maker_combo"]
