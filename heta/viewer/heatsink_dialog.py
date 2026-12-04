"""The heatsink editor: add, change or remove a part's heatsink.

Reached from the Parts tab (the Heatsink column, or Heatsink… with a part
selected) and from editor mode's part panel. The sink is described by its
data sheet's rating (θSA, optionally against air speed) or by its shape
(plate or pin fins), and drawn from that shape or a STEP model. The preview
line gives the sink-to-air resistance HETA will use at the Conditions tab's
air, so a computed sink can be checked against a data sheet on the spot.
"""
from __future__ import annotations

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
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from heta import heatsinks as hsm
from heta.heatsinks import Heatsink
from heta.settings import ThermalSettings
from heta.thermal import materials as mt


def _spin(lo: float, hi: float, step: float, dec: int, suffix: str, tip: str = ""
          ) -> QDoubleSpinBox:
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setSingleStep(step)
    s.setDecimals(dec)
    s.setSuffix(suffix)
    s.setToolTip(tip)
    s.setKeyboardTracking(False)
    return s


def _opt(text: str) -> float | None:
    try:
        return float(text.strip()) if text.strip() else None
    except ValueError:
        return None


class HeatsinkDialog(QDialog):
    """Edit *heatsink* (None: a new one) of part *designator*. After
    ``exec()``: ``removed`` when the user removed it, else ``heatsink()``."""

    def __init__(self, designator: str, heatsink: Heatsink | None,
                 settings: ThermalSettings | None = None, parent=None,
                 start_dir: str = "") -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Heatsink on {designator}")
        self.settings = settings or ThermalSettings()
        self.removed = False
        self.start_dir = start_dir
        hs = heatsink or Heatsink()
        lay = QVBoxLayout(self)
        self.setMinimumWidth(560)
        intro = QLabel(
            "Describe the heatsink by its data sheet's rating (θSA, and its curve against "
            "air speed if given) or by its shape, and how it is attached. <b>On its case</b>: "
            "on the part's top through the interface. <b>Board-mounted</b>: the part itself "
            "is a heatsink soldered to the board (its pads' copper).")
        intro.setWordWrap(True)
        lay.addWidget(intro)

        g = QGroupBox("Kind")
        f = QFormLayout(g)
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
        lay.addWidget(g)

        g = QGroupBox("Size")
        f = QFormLayout(g)
        self.size_l = _spin(0.1, 2000, 1, 2, " mm", "Along the fins")
        self.size_w = _spin(0.1, 2000, 1, 2, " mm", "Across the fins")
        self.size_h = _spin(0.1, 500, 1, 2, " mm", "Overall, base included")
        self.base = _spin(0.05, 100, 0.5, 2, " mm", "Base plate thickness")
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
        self.off_x = _spin(-1000, 1000, 0.5, 2, " mm")
        self.off_y = _spin(-1000, 1000, 0.5, 2, " mm")
        self.off_x.setValue(off[0])
        self.off_y.setValue(off[1])
        row = QHBoxLayout()
        row.addWidget(self.off_x)
        row.addWidget(self.off_y)
        f.addRow("Offset x, y", row)
        lay.addWidget(g)

        self.rated_box = QGroupBox("Rating")
        f = QFormLayout(self.rated_box)
        self.theta = QLineEdit("" if hs.theta_sa is None else f"{hs.theta_sa:g}")
        self.theta.setPlaceholderText("°C/W in still air")
        f.addRow("θSA", self.theta)
        self.curve = QTableWidget(0, 2)
        self.curve.setHorizontalHeaderLabels(["Air speed (m/s)", "θSA (°C/W)"])
        self.curve.verticalHeader().setVisible(False)
        self.curve.setMaximumHeight(130)
        for sp, th in hs.curve:
            self._curve_row(f"{sp:g}", f"{th:g}")
        f.addRow("Curve", self.curve)
        row = QHBoxLayout()
        b = QPushButton("Add Point")
        b.clicked.connect(lambda: self._curve_row("", ""))
        row.addWidget(b)
        b = QPushButton("Remove Point")
        b.clicked.connect(lambda: self.curve.removeRow(self.curve.currentRow()))
        row.addWidget(b)
        row.addStretch(1)
        f.addRow("", row)
        lay.addWidget(self.rated_box)

        self.fins_box = QGroupBox("Fins")
        f = QFormLayout(self.fins_box)
        self.fin_count = QSpinBox()
        self.fin_count.setRange(1, 500)
        self.fin_count.setValue(hs.fin_count)
        self.fin_t = _spin(0.05, 20, 0.1, 2, " mm")
        self.fin_t.setValue(hs.fin_thickness_mm)
        self.pins_x = QSpinBox()
        self.pins_x.setRange(1, 200)
        self.pins_x.setValue(hs.pins_x)
        self.pins_y = QSpinBox()
        self.pins_y.setRange(1, 200)
        self.pins_y.setValue(hs.pins_y)
        self.pin_d = _spin(0.1, 50, 0.1, 2, " mm")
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
        lay.addWidget(self.fins_box)

        g = QGroupBox("Interface (between the part and the sink)")
        f = QFormLayout(g)
        self.tim_r = QLineEdit("" if hs.tim_r_c_w is None else f"{hs.tim_r_c_w:g}")
        self.tim_r.setPlaceholderText("°C/W (or give the material below)")
        f.addRow("Resistance", self.tim_r)
        self.tim_t = QLineEdit("" if hs.tim_thickness_mm is None else f"{hs.tim_thickness_mm:g}")
        self.tim_t.setPlaceholderText(f"mm (blank: {hsm.DEFAULT_TIM_MM:g} assumed)")
        self.tim_k = QLineEdit("" if hs.tim_k is None else f"{hs.tim_k:g}")
        self.tim_k.setPlaceholderText(f"W/m·K (blank: {hsm.DEFAULT_TIM_K:g} assumed)")
        f.addRow("Thickness", self.tim_t)
        f.addRow("Conductivity", self.tim_k)
        lay.addWidget(g)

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
        lay.addWidget(g)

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
        for w in (self.theta, self.tim_r, self.tim_t, self.tim_k):
            w.textChanged.connect(self._update)
        self.ducted.toggled.connect(self._update)
        self.curve.itemChanged.connect(self._update)
        self._update()

    # --- reading the form -----------------------------------------------------------

    def _curve_row(self, a: str, b: str) -> None:
        r = self.curve.rowCount()
        self.curve.insertRow(r)
        self.curve.setItem(r, 0, QTableWidgetItem(a))
        self.curve.setItem(r, 1, QTableWidgetItem(b))

    def _browse(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Heatsink STEP Model", self.start_dir,
                                              "STEP models (*.step *.stp *.STEP *.STP)")
        if path:
            self.step.setText(path)

    def _remove(self) -> None:
        self.removed = True
        self.accept()

    def heatsink(self) -> Heatsink:
        curve = []
        for r in range(self.curve.rowCount()):
            a, b = self.curve.item(r, 0), self.curve.item(r, 1)
            sp, th = _opt(a.text() if a else ""), _opt(b.text() if b else "")
            if sp is not None and th is not None and sp >= 0 and th > 0:
                curve.append([sp, th])
        hs = Heatsink(
            kind=str(self.kind.currentData()), mount=str(self.mount.currentData()),
            theta_sa=_opt(self.theta.text()), curve=sorted(curve),
            length_mm=self.size_l.value(), width_mm=self.size_w.value(),
            height_mm=self.size_h.value(), base_mm=self.base.value(),
            fin_count=self.fin_count.value(), fin_thickness_mm=self.fin_t.value(),
            pin_diameter_mm=self.pin_d.value(), pins_x=self.pins_x.value(),
            pins_y=self.pins_y.value(), rotation_deg=self.rotation.value(),
            offset_mm=[self.off_x.value(), self.off_y.value()]
            if (self.off_x.value() or self.off_y.value()) else [],
            material=str(self.material.currentData()), finish=str(self.finish.currentData()),
            ducted=self.ducted.isChecked(), tim_r_c_w=_opt(self.tim_r.text()),
            tim_thickness_mm=_opt(self.tim_t.text()), tim_k=_opt(self.tim_k.text()),
            step_model=self.step.text().strip() or None, label=self.label.text().strip())
        return hs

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
        self.adjustSize()

    def preview_text(self) -> str:
        """θSA at a 40 K rise in still air and in the Conditions tab's air."""
        hs = self.heatsink()
        probs = hs.problems()
        if probs:
            return "<b>Not complete</b>: " + "; ".join(probs) + "."
        st = self.settings
        from heta.thermal.convection import pressure_ratio
        p = pressure_ratio(st.altitude_m)
        vertical = st.orientation == "vertical"
        still = hsm.theta_sa(hs, dt_k=40.0, ambient_c=st.ambient_c,
                             air=hsm.AirState(base_vertical=vertical, p_ratio=p,
                                              radiation=st.radiation))
        out = f"θSA <b>{still:.3g} °C/W</b> in still air at a 40 K rise"
        if st.h_mode == "forced":
            moving = hsm.theta_sa(hs, dt_k=40.0, ambient_c=st.ambient_c,
                                  air=hsm.AirState(speed_m_s=st.top_speed_m_s, forced=True,
                                                   base_vertical=vertical, p_ratio=p,
                                                   radiation=st.radiation))
            out += (f", <b>{moving:.3g} °C/W</b> at {st.top_speed_m_s:.3g} m/s along the "
                    "fins")
        r_tim = hsm.interface_resistance(hs, min(hs.base_area_mm2, 100.0))
        out += (f". Interface about {r_tim:.3g} °C/W over 1 cm²"
                + (" (assumed)" if hs.tim_assumed else "") + ".")
        if hs.kind != hsm.KIND_RATED:
            out += (" Computed from textbook correlations: check against the sink's data "
                    "sheet where there is one.")
        return out


def edit_heatsink(window, designator: str) -> bool:
    """Open the editor for *designator*'s heatsink in *window* (the main
    window) and store the result. True when something changed."""
    from heta.parts import PartSetup
    if window.project is None:
        return False
    setup = PartSetup.from_dict(window.project.parts.get(designator))
    current = Heatsink.from_dict(setup.heatsink) if setup.heatsink else None
    settings = ThermalSettings.from_dict(window.project.thermal_settings)
    start = str(window.design.parent) if getattr(window, "design", None) else ""
    dlg = HeatsinkDialog(designator, current, settings, window, start)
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


__all__ = ["HeatsinkDialog", "edit_heatsink"]
