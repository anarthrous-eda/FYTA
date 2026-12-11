"""The heatsink editor: add, change or remove a part's heatsink.

Reached from the Parts tab (the Heatsink column, or Heatsink… with a part
selected) and from editor mode's part panel. The sink is described by its
data sheet's rating (θSA, optionally against air speed) or by its shape
(plate or pin fins), and drawn from that shape or a STEP model. The preview
line gives the sink-to-air resistance FYTA will use at the Conditions tab's
air, so a computed sink can be checked against a data sheet on the spot.
"""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTableWidget,
    QVBoxLayout,
    QWidget,
)

from fyta import display_units as du
from fyta import heatsinks as hsm
from fyta.heatsinks import Heatsink
from fyta.settings import ThermalSettings
from fyta.thermal import materials as mt
from fyta.viewer.unit_widgets import UnitLineEdit, UnitSpinBox, headers, item_si, unit_item


def _spin(lo: float, hi: float, step: float, dec: int, suffix: str, tip: str = ""
          ) -> QDoubleSpinBox:
    """*suffix* is the unit, or a fyta.display_units kind to show in the
    chosen units."""
    if suffix in du.KINDS:
        u = UnitSpinBox(suffix, lo, hi, step, dec)
        u.setToolTip(tip)
        u.setKeyboardTracking(False)
        return u
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setSingleStep(step)
    s.setDecimals(dec)
    s.setSuffix(suffix)
    s.setToolTip(tip)
    s.setKeyboardTracking(False)
    return s


def _opt_item(it, kind: str) -> float | None:
    try:
        return item_si(it, kind)
    except ValueError:
        return None


def _opt(text: str) -> float | None:
    try:
        return float(text.strip()) if text.strip() else None
    except ValueError:
        return None


class _FitScroll(QScrollArea):
    """A scroll area that asks for its whole content's size, so the dialog
    opens showing everything when the screen has room and scrolls when not."""

    def sizeHint(self) -> QSize:
        w = self.widget()
        if w is None:
            return super().sizeHint()
        hint = w.sizeHint()
        f = 2 * self.frameWidth()
        return QSize(hint.width() + f + self.verticalScrollBar().sizeHint().width(),
                     hint.height() + f)


class HeatsinkDialog(QDialog):
    """Edit *heatsink* (None: a new one) of part *designator*. After
    ``exec()``: ``removed`` when the user removed it, else ``heatsink()``."""

    def __init__(self, designator: str, heatsink: Heatsink | None,
                 settings: ThermalSettings | None = None, parent=None,
                 start_dir: str = "", part_size: tuple[float, float] | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Heatsink on {designator}")
        self.designator = designator
        #: The part's two sides (mm), for the library browser's size filter.
        self.part_size = part_size
        self.settings = settings or ThermalSettings()
        self.removed = False
        self.start_dir = start_dir
        hs = heatsink or Heatsink()
        lay = QVBoxLayout(self)
        self.setMinimumWidth(min(900, self._screen_width() - 16))
        intro = QLabel(
            "Describe the heatsink by its data sheet's rating (θSA, and its curve against "
            "air speed if given) or by its shape, and how it is attached. <b>On its case</b>: "
            "on the part's top through the interface. <b>Board-mounted</b>: the part itself "
            "is a heatsink soldered to the board (its pads' copper).")
        intro.setWordWrap(True)
        lay.addWidget(intro)

        # The groups sit in two columns (what the sink is on the left, its
        # rating or fins and its interface on the right) inside a scroll area,
        # so the dialog fits a short screen.
        body = QWidget()
        cols = QHBoxLayout(body)
        cols.setContentsMargins(0, 0, 0, 0)
        left = QVBoxLayout()
        right = QVBoxLayout()
        cols.addLayout(left, 1)
        cols.addLayout(right, 1)
        self.form_scroll = _FitScroll()
        self.form_scroll.setWidget(body)
        self.form_scroll.setWidgetResizable(True)
        self.form_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self.form_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        lay.addWidget(self.form_scroll, 1)

        g = QGroupBox("Kind")
        f = QFormLayout(g)
        self.library_name = hs.library
        row = QHBoxLayout()
        self.lib_label = QLabel()
        self.lib_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.lib_btn = QPushButton("Browse Library…")
        self.lib_btn.setToolTip(
            f"Manufacturers' rated heatsinks ({len(hsm.library())}, each with its source): "
            "find one by maker, style, size or rating; it fills the size and rating here")
        self.lib_btn.clicked.connect(self.browse_library)
        row.addWidget(self.lib_label, 1)
        row.addWidget(self.lib_btn)
        f.addRow("Library", row)
        self._show_library()
        self.kind = QComboBox()
        for label, k in (("Rated (data sheet θSA)", hsm.KIND_RATED),
                         ("Plate fins (computed)", hsm.KIND_PLATE),
                         ("Pin fins (computed)", hsm.KIND_PIN)):
            self.kind.addItem(label, k)
        self.kind.setCurrentIndex(max(self.kind.findData(hs.kind), 0))
        f.addRow("Heatsink", self.kind)
        self.mount = QComboBox()
        self.mount.addItem("On the part's case", hsm.MOUNT_CASE)
        self.mount.addItem("Board-mounted (this part is the heatsink)", hsm.MOUNT_BOARD)
        self.mount.setCurrentIndex(max(self.mount.findData(hs.mount), 0))
        f.addRow("Mounted", self.mount)
        self.label = QLineEdit(hs.label)
        self.label.setPlaceholderText("e.g. its part number")
        f.addRow("Name", self.label)
        self.also_on = QLineEdit(", ".join(hs.also_on))
        self.also_on.setPlaceholderText("other parts it sits on, e.g. Q2, Q3 (blank: none)")
        self.also_on.setToolTip("One sink across several parts (a bar along a row of "
                                "TO-220s): each is joined to it through its own interface; "
                                "the sink is centred over them all")
        f.addRow("Also on", self.also_on)
        left.addWidget(g)

        g = QGroupBox("Size")
        f = QFormLayout(g)
        self.size_l = _spin(0.1, 2000, 1, 2, du.LENGTH_BIG, "Along the fins")
        self.size_w = _spin(0.1, 2000, 1, 2, du.LENGTH_BIG, "Across the fins")
        self.size_h = _spin(0.1, 500, 1, 2, du.LENGTH_BIG, "Overall, base included")
        self.base = _spin(0.05, 100, 0.5, 2, du.LENGTH_BIG, "Base plate thickness")
        for w, v in ((self.size_l, hs.length_mm), (self.size_w, hs.width_mm),
                     (self.size_h, hs.height_mm), (self.base, hs.base_mm)):
            w.setValue(v)
        f.addRow("Length (along fins)", self.size_l)
        f.addRow("Width", self.size_w)
        f.addRow("Height", self.size_h)
        f.addRow("Base thickness", self.base)
        self.rotation = _spin(-360, 360, 90, 1, " °", "The fins' direction relative to the "
                              "part's x axis")
        self.rotation.setValue(hs.rotation_deg)
        f.addRow("Turned", self.rotation)
        off = list(hs.offset_mm) + [0.0, 0.0]
        self.off_x = _spin(-1000, 1000, 0.5, 2, du.LENGTH)
        self.off_y = _spin(-1000, 1000, 0.5, 2, du.LENGTH)
        self.off_x.setValue(off[0])
        self.off_y.setValue(off[1])
        row = QHBoxLayout()
        row.addWidget(self.off_x)
        row.addWidget(self.off_y)
        f.addRow("Offset x, y", row)
        left.addWidget(g)

        self.rated_box = QGroupBox("Rating")
        f = QFormLayout(self.rated_box)
        self.theta = UnitLineEdit(du.TRES, "{unit} in still air")
        self.theta.set_si(hs.theta_sa)
        f.addRow("θSA", self.theta)
        self.curve = QTableWidget(0, 2)
        self.curve.setHorizontalHeaderLabels(headers([("Air speed", du.SPEED),
                                                      ("θSA", du.TRES)]))
        self.curve.verticalHeader().setVisible(False)
        self.curve.setMaximumHeight(130)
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
        right.addWidget(self.rated_box)

        self.fins_box = QGroupBox("Fins")
        f = QFormLayout(self.fins_box)
        self.fin_count = QSpinBox()
        self.fin_count.setRange(1, 500)
        self.fin_count.setValue(hs.fin_count)
        self.fin_t = _spin(0.05, 20, 0.1, 2, du.LENGTH_BIG)
        self.fin_t.setValue(hs.fin_thickness_mm)
        self.pins_x = QSpinBox()
        self.pins_x.setRange(1, 200)
        self.pins_x.setValue(hs.pins_x)
        self.pins_y = QSpinBox()
        self.pins_y.setRange(1, 200)
        self.pins_y.setValue(hs.pins_y)
        self.pin_d = _spin(0.1, 50, 0.1, 2, du.LENGTH_BIG)
        self.pin_d.setValue(hs.pin_diameter_mm)
        self.fin_rows = [("Fins", self.fin_count), ("Fin thickness", self.fin_t)]
        self.pin_rows = [("Pins along", self.pins_x), ("Pins across", self.pins_y),
                         ("Pin diameter", self.pin_d)]
        for label, w in self.fin_rows + self.pin_rows:
            f.addRow(label, w)
        self.material = QComboBox()
        for name, c in mt.conductors().items():
            self.material.addItem(f"{name} ({c.k:g} W/m·K)", name)
        self.material.setCurrentIndex(max(self.material.findData(hs.material), 0))
        f.addRow("Material", self.material)
        self.finish = QComboBox()
        for name, e in mt.emissivities().items():
            self.finish.addItem(f"{name} ({e.value:g})", name)
        self.finish.setCurrentIndex(max(self.finish.findData(hs.finish), 0))
        f.addRow("Finish (emissivity)", self.finish)
        self.ducted = QCheckBox("Ducted: all the air goes between the fins")
        self.ducted.setChecked(hs.ducted)
        f.addRow(self.ducted)
        self.nat = _spin(0.1, 3.0, 0.05, 2, "", "A factor on the still-air coefficient: "
                         "below 1 for a sink lying flat or with its fins across gravity, if "
                         "you know by how much (published comparisons differ by geometry)")
        self.nat.setValue(hs.natural_factor)
        f.addRow("Still-air factor", self.nat)
        self.base_k = QLineEdit("" if hs.base_k is None else f"{hs.base_k:g}")
        self.base_k.setPlaceholderText("W/m·K (blank: the material's)")
        self.base_k.setToolTip("The base's own conductivity: a heat-pipe or vapour-chamber "
                               "base as its maker's effective in-plane value")
        f.addRow("Base conductivity", self.base_k)
        b = QPushButton("Read Shape from STEP…")
        b.setToolTip("Read the size, base and fins (or pins) from the sink's STEP model, z up "
                     "from its base")
        b.clicked.connect(self._read_step)
        f.addRow("", b)
        right.addWidget(self.fins_box)

        g = QGroupBox("Interface (between the part and the sink)")
        f = QFormLayout(g)
        self.tim_lib = QComboBox()
        self.tim_lib.addItem("Pick a material…", None)
        for name, e in hsm.interfaces().items():
            self.tim_lib.addItem(f"{name} ({du.fmt_g(e['r_k_cm2_w'], du.CONTACT_RES)})", name)
        self.tim_lib.setToolTip("Interface materials with their data sheets' resistance "
                                "(fyta/data/materials.json)")
        self.tim_lib.activated.connect(self._on_tim_library)
        f.addRow("Library", self.tim_lib)
        self.tim_r = UnitLineEdit(du.TRES, "{unit} (or give the material below)")
        self.tim_r.set_si(hs.tim_r_c_w)
        f.addRow("Resistance", self.tim_r)
        self.tim_area = UnitLineEdit(du.CONTACT_RES, "{unit}, over the contact area")
        self.tim_area.set_si(hs.tim_r_k_cm2_w)
        f.addRow("Area resistance", self.tim_area)
        self.tim_t = UnitLineEdit(
            du.LENGTH, f"{{unit}} (blank: {du.fmt_g(hsm.DEFAULT_TIM_MM, du.LENGTH)} assumed)")
        self.tim_t.set_si(hs.tim_thickness_mm)
        self.tim_k = QLineEdit("" if hs.tim_k is None else f"{hs.tim_k:g}")
        self.tim_k.setPlaceholderText(f"W/m·K (blank: {hsm.DEFAULT_TIM_K:g} assumed)")
        f.addRow("Thickness", self.tim_t)
        f.addRow("Conductivity", self.tim_k)
        right.addWidget(g)
        right.addStretch(1)

        g = QGroupBox("Drawing")
        f = QFormLayout(g)
        row = QHBoxLayout()
        self.step = QLineEdit(hs.step_model or "")
        self.step.setPlaceholderText("STEP model (blank: drawn from the size and fins)")
        b = QPushButton("…")
        b.setFixedWidth(28)
        b.clicked.connect(self._browse)
        row.addWidget(self.step, 1)
        row.addWidget(b)
        f.addRow("Model", row)
        #: How the model is turned and moved to sit as the sink does.
        self.step_rotate = list(hs.step_rotate)
        self.step_offset = list(hs.step_offset)
        self._fitted_path = self.step.text().strip()
        self.step.editingFinished.connect(self._on_step_edited)
        self.step.textChanged.connect(
            lambda text: self.fit_btn.setEnabled(bool(text.strip())))
        row = QHBoxLayout()
        self.fit_btn = QPushButton("Fit Model to Sink")
        self.fit_btn.setToolTip(
            "Makers draw their models about any origin with any axis up: stand the model "
            "on its base, centre it and lay its longer side along the sink's. Done when "
            "you choose a model; press again after changing the sink's size")
        self.fit_btn.clicked.connect(self.fit_model)
        self.model_link = QLabel("")
        self.model_link.setOpenExternalLinks(True)
        self.model_link.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        row.addWidget(self.fit_btn)
        row.addWidget(self.model_link, 1)
        f.addRow("", row)
        self.fit_note = QLabel("")
        self.fit_note.setWordWrap(True)
        f.addRow("", self.fit_note)
        self._show_model_link()
        self._show_fit()
        left.addWidget(g)
        left.addStretch(1)

        self.preview = QLabel("")
        self.preview.setWordWrap(True)
        lay.addWidget(self.preview)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                                   | QDialogButtonBox.StandardButton.Cancel)
        self.remove_btn = buttons.addButton("Remove Heatsink",
                                            QDialogButtonBox.ButtonRole.DestructiveRole)
        self.remove_btn.setVisible(heatsink is not None)
        self.remove_btn.clicked.connect(self._remove)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)

        for w in (self.kind, self.mount, self.material, self.finish):
            w.currentIndexChanged.connect(self._update)
        for w in (self.size_l, self.size_w, self.size_h, self.base, self.fin_t, self.pin_d):
            w.valueChanged.connect(self._update)
        for w in (self.fin_count, self.pins_x, self.pins_y):
            w.valueChanged.connect(self._update)
        for w in (self.theta, self.tim_r, self.tim_t, self.tim_k, self.tim_area, self.base_k):
            w.textChanged.connect(self._update)
        self.ducted.toggled.connect(self._update)
        self.curve.itemChanged.connect(self._update)
        self.kind.currentIndexChanged.connect(self._fit)
        # Long library names would otherwise widen the columns past the screen;
        # the drop-down list still shows them in full.
        for combo in body.findChildren(QComboBox):
            combo.setSizeAdjustPolicy(
                QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(18)
        self._update()
        self._fit()

    # --- reading the form -----------------------------------------------------------

    def _curve_row(self, speed: float | None, theta: float | None) -> None:
        r = self.curve.rowCount()
        self.curve.insertRow(r)
        self.curve.setItem(r, 0, unit_item(speed, du.SPEED))
        self.curve.setItem(r, 1, unit_item(theta, du.TRES))

    def _browse(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Heatsink STEP Model", self.start_dir,
                                              "STEP models (*.step *.stp *.STEP *.STP)")
        if path:
            self.step.setText(path)
            self.fit_model()

    def _on_step_edited(self) -> None:
        """A path typed or pasted in: fitted like a chosen one."""
        path = self.step.text().strip()
        if path != self._fitted_path:
            if path:
                self.fit_model()
            else:
                self.step_rotate, self.step_offset, self._fitted_path = [], [], ""
                self._show_fit()

    def fit_model(self) -> bool:
        """Turn and move the STEP model to sit as the sink does
        (:func:`fyta.heatsinks.fit_step`). False when there is no model or it
        cannot be read."""
        path = self.step.text().strip()
        self._fitted_path = path
        if not path:
            self.step_rotate, self.step_offset = [], []
            self._show_fit()
            return False
        from pathlib import Path
        full = Path(path)
        if not full.is_absolute() and self.start_dir:
            full = Path(self.start_dir) / full
        try:
            fit = hsm.fit_step(full, self.heatsink())
        except Exception as e:  # noqa: BLE001 - reported, the form is unchanged
            self.step_rotate, self.step_offset = [], []
            self.fit_note.setText(f"<b>Could not read the model</b>: {e}")
            self.fit_note.setVisible(True)
            return False
        self.step_rotate, self.step_offset = fit.rotate, fit.offset
        self._show_fit(fit)
        return True

    def _show_fit(self, fit=None) -> None:
        if fit is None:
            text = ("Fitted to the sink." if self.step.text().strip()
                    and (any(self.step_rotate) or any(self.step_offset)) else "")
        else:
            text = f"Fitted: the model is {du.fmt_dims(fit.size_mm)}."
            if fit.notes:
                text += " <i>" + " ".join(fit.notes) + "</i>"
        self.fit_note.setText(text)
        self.fit_note.setVisible(bool(text))
        self.fit_btn.setEnabled(bool(self.step.text().strip()))

    def _show_model_link(self) -> None:
        """Where the library's maker publishes this sink's STEP model."""
        entry = hsm.library().get(self.library_name) if self.library_name else None
        url = str((entry or {}).get("model_url") or "")
        if url:
            import html
            self.model_link.setText(
                f'<a href="{html.escape(url, quote=True)}">Get the maker’s STEP model</a>, '
                "then choose it above")
            self.model_link.setToolTip(url)
        else:
            self.model_link.setText("")

    def _remove(self) -> None:
        self.removed = True
        self.accept()

    def heatsink(self) -> Heatsink:
        curve = []
        for r in range(self.curve.rowCount()):
            a, b = self.curve.item(r, 0), self.curve.item(r, 1)
            sp, th = _opt_item(a, du.SPEED), _opt_item(b, du.TRES)
            if sp is not None and th is not None and sp >= 0 and th > 0:
                curve.append([sp, th])
        hs = Heatsink(
            kind=str(self.kind.currentData()), mount=str(self.mount.currentData()),
            theta_sa=self.theta.si_or_none(), curve=sorted(curve),
            length_mm=self.size_l.value(), width_mm=self.size_w.value(),
            height_mm=self.size_h.value(), base_mm=self.base.value(),
            fin_count=self.fin_count.value(), fin_thickness_mm=self.fin_t.value(),
            pin_diameter_mm=self.pin_d.value(), pins_x=self.pins_x.value(),
            pins_y=self.pins_y.value(), rotation_deg=self.rotation.value(),
            offset_mm=[self.off_x.value(), self.off_y.value()]
            if (self.off_x.value() or self.off_y.value()) else [],
            material=str(self.material.currentData()), finish=str(self.finish.currentData()),
            ducted=self.ducted.isChecked(), tim_r_c_w=self.tim_r.si_or_none(),
            tim_thickness_mm=self.tim_t.si_or_none(), tim_k=_opt(self.tim_k.text()),
            step_model=self.step.text().strip() or None,
            step_rotate=list(self.step_rotate) if self.step.text().strip() else [],
            step_offset=list(self.step_offset) if self.step.text().strip() else [],
            label=self.label.text().strip(),
            also_on=[x.strip() for x in self.also_on.text().replace(";", ",").split(",")
                     if x.strip()],
            natural_factor=self.nat.value(), base_k=_opt(self.base_k.text()),
            tim_r_k_cm2_w=self.tim_area.si_or_none(), library=self.library_name)
        return hs

    def _set_from(self, hs: Heatsink) -> None:
        """Fill the form from *hs* (a library entry, or a STEP model's shape)."""
        self.kind.setCurrentIndex(max(self.kind.findData(hs.kind), 0))
        for w, v in ((self.size_l, hs.length_mm), (self.size_w, hs.width_mm),
                     (self.size_h, hs.height_mm), (self.base, hs.base_mm),
                     (self.fin_t, hs.fin_thickness_mm), (self.pin_d, hs.pin_diameter_mm)):
            w.setValue(v)
        self.fin_count.setValue(max(hs.fin_count, 1))
        self.pins_x.setValue(hs.pins_x)
        self.pins_y.setValue(hs.pins_y)
        self.theta.set_si(hs.theta_sa)
        self.curve.setRowCount(0)
        for sp, th in hs.curve:
            self._curve_row(sp, th)
        self.material.setCurrentIndex(max(self.material.findData(hs.material), 0))
        self.finish.setCurrentIndex(max(self.finish.findData(hs.finish), 0))
        if hs.step_model:
            self.step.setText(hs.step_model)
        self._update()

    def _show_library(self) -> None:
        name = self.library_name
        self.lib_label.setText(name if name else "<i>none picked</i>")
        self.lib_label.setToolTip(
            f"Filled from the library's {name}; what you change here is yours" if name else "")

    def browse_library(self) -> None:
        """Open the library browser and fill the form from what is picked."""
        from fyta.viewer.heatsink_library import HeatsinkLibraryDialog
        dlg = HeatsinkLibraryDialog(self.settings, self, part_size=self.part_size,
                                    part_name=self.designator, current=self.library_name)
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.picked:
            self.use_library(dlg.picked)

    def use_library(self, name: str) -> bool:
        """Fill the form from the library's *name*. False when it has none."""
        hs = hsm.from_library(name)
        if hs is None:
            return False
        # The name follows the library unless the user gave their own.
        if self.label.text().strip() in ("", self.library_name):
            self.label.setText(name)
        self.library_name = name
        self._show_library()
        self._show_model_link()
        self._set_from(hs)
        if hs.fin_count < 2:
            self.fin_count.setValue(1)
        return True

    def _on_tim_library(self, index: int) -> None:
        name = self.tim_lib.itemData(index)
        entry = hsm.interfaces().get(name) if name else None
        if entry is None:
            return
        self.tim_r.set_si(None)
        self.tim_area.set_si(float(entry["r_k_cm2_w"]))

    def _read_step(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Heatsink STEP Model", self.start_dir,
                                              "STEP models (*.step *.stp *.STEP *.STP)")
        if not path:
            return
        try:
            got = hsm.from_step(path)
        except Exception as e:  # noqa: BLE001 - reported, the form is unchanged
            self.preview.setText(f"<b>Could not read it</b>: {e}")
            return
        self._set_from(got.heatsink)
        self.step.setText(path)
        self.fit_model()
        if got.notes:
            self.preview.setText(self.preview.text() + "<br><i>" + " ".join(got.notes)
                                 + "</i>")

    def _update(self, *_a) -> None:
        kind = self.kind.currentData()
        self.rated_box.setVisible(kind == hsm.KIND_RATED)
        self.fins_box.setVisible(kind != hsm.KIND_RATED)
        form = self.fins_box.layout()
        assert isinstance(form, QFormLayout)
        for _label, w in self.fin_rows:
            form.setRowVisible(w, kind == hsm.KIND_PLATE)
        for _label, w in self.pin_rows:
            form.setRowVisible(w, kind == hsm.KIND_PIN)
        self.preview.setText(self.preview_text())

    def _screen_width(self) -> int:
        screen = self.screen() or QGuiApplication.primaryScreen()
        return screen.availableGeometry().width() if screen is not None else 900

    def _fit(self, *_a) -> None:
        """Size the dialog to its content, but never past the screen's
        working area (the form scrolls instead), and keep it on screen."""
        screen = self.screen() or QGuiApplication.primaryScreen()
        if screen is None:
            self.adjustSize()
            return
        avail = screen.availableGeometry()
        for w in (self.rated_box, self.fins_box, self.form_scroll.widget()):
            if w is not None and (lay := w.layout()) is not None:
                lay.activate()
        self.form_scroll.updateGeometry()     # its hint follows the content's
        if (lay := self.layout()) is not None:
            lay.activate()
        frame_h = (self.frameGeometry().height() - self.geometry().height()
                   if self.isVisible() else 40)
        want = self.sizeHint()
        w = min(max(want.width(), self.minimumWidth()), avail.width() - 16)
        h = min(want.height(), avail.height() - frame_h - 16)
        self.resize(w, h)
        if self.isVisible():
            g = self.frameGeometry()
            x = min(max(g.x(), avail.left()), avail.right() - g.width())
            y = min(max(g.y(), avail.top()), avail.bottom() - g.height())
            self.move(x, y)

    def preview_text(self) -> str:
        """θSA at a 40 K rise in still air and in the Conditions tab's air."""
        hs = self.heatsink()
        probs = hs.problems()
        if probs:
            return "<b>Not complete</b>: " + "; ".join(probs) + "."
        st = self.settings
        from fyta.thermal.convection import pressure_ratio
        p = pressure_ratio(st.altitude_m)
        vertical = st.orientation == "vertical"
        still = hsm.theta_sa(hs, dt_k=40.0, ambient_c=st.ambient_c,
                             air=hsm.AirState(base_vertical=vertical, p_ratio=p,
                                              radiation=st.radiation))
        rise = du.fmt(40.0, du.DTEMP, ".0f")
        out = f"θSA <b>{du.fmt(still, du.TRES, '.3g')}</b> in still air at a {rise} rise"
        if st.h_mode == "forced":
            moving = hsm.theta_sa(hs, dt_k=40.0, ambient_c=st.ambient_c,
                                  air=hsm.AirState(speed_m_s=st.top_speed_m_s, forced=True,
                                                   base_vertical=vertical, p_ratio=p,
                                                   radiation=st.radiation))
            out += (f", <b>{du.fmt(moving, du.TRES, '.3g')}</b> at "
                    f"{du.fmt(st.top_speed_m_s, du.SPEED, '.3g')} along the fins")
        r_tim = hsm.interface_resistance(hs, min(hs.base_area_mm2, 100.0))
        out += (f". Interface about {du.fmt(r_tim, du.TRES, '.3g')} over 1 cm²"
                + (" (assumed)" if hs.tim_assumed else "") + ".")
        if hs.kind != hsm.KIND_RATED:
            out += (" Computed from textbook correlations: check against the sink's data "
                    "sheet where there is one.")
        note = str((hsm.library().get(self.library_name) or {}).get("note") or "")
        if note:
            import html
            out += f"<br><i>Library, {html.escape(self.library_name)}: {html.escape(note)}</i>"
        return out


def part_size(window, designator: str) -> tuple[float, float] | None:
    """The two sides (mm) of *designator*'s body as the board view has it
    (its smallest enclosing rectangle), or None when it has no body."""
    view = getattr(window, "view", None)
    body = getattr(view, "part_bodies", {}).get(designator)
    if body is None:
        return None
    try:
        xs, ys = body[1].minimum_rotated_rectangle.exterior.coords.xy
    except (AttributeError, IndexError, ValueError):
        return None
    a = float(np.hypot(xs[1] - xs[0], ys[1] - ys[0]))
    b = float(np.hypot(xs[2] - xs[1], ys[2] - ys[1]))
    return (max(a, b), min(a, b)) if a > 0 and b > 0 else None


def edit_heatsink(window, designator: str) -> bool:
    """Open the editor for *designator*'s heatsink in *window* (the main
    window) and store the result. True when something changed."""
    from fyta.parts import PartSetup
    if window.project is None:
        return False
    setup = PartSetup.from_dict(window.project.parts.get(designator))
    current = Heatsink.from_dict(setup.heatsink) if setup.heatsink else None
    settings = ThermalSettings.from_dict(window.project.thermal_settings)
    start = str(window.design.parent) if getattr(window, "design", None) else ""
    dlg = HeatsinkDialog(designator, current, settings, window, start,
                         part_size=part_size(window, designator))
    if dlg.exec() != QDialog.DialogCode.Accepted:
        return False
    setup.heatsink = None if dlg.removed else dlg.heatsink().to_dict()
    parts = window.project.parts
    if setup.is_empty():
        parts.pop(designator, None)
    else:
        parts[designator] = setup.to_dict()
    window._on_parts_changed()
    window.notify(f"{designator}: heatsink "
                  + ("removed." if dlg.removed else f"set ({dlg.heatsink().describe()})."))
    return True


__all__ = ["HeatsinkDialog", "edit_heatsink", "part_size"]
