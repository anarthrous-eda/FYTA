"""The heatsink dialog: choose a part's heatsink and how it sits there.

Reached from the Parts tab (the Heatsink column, or Heatsink… with a part
selected) and from editor mode's part panel. The sink itself comes from the
library (*Browse Library…*: FYTA's sinks and the user's own) or from the
heatsink generator (*Create…*, :mod:`fyta.viewer.heatsink_generator`), and
*Edit…* changes it in the form it was made in: the generator for a sink whose
θSA FYTA computes, the data-sheet form (:mod:`fyta.viewer.heatsink_rated`)
for a rated one. What belongs to the part is set here: the mounting, turn and
offset, the parts it also sits on, the air and base, the interface, and the
STEP model it is drawn with. The preview line gives the sink-to-air
resistance FYTA will use at the Conditions tab's air.
"""
from __future__ import annotations

import html
from dataclasses import replace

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
    QVBoxLayout,
    QWidget,
)

from fyta import display_units as du
from fyta import heatsinks as hsm
from fyta.heatsinks import Heatsink
from fyta.settings import ThermalSettings
from fyta.viewer.plain_text import plain
from fyta.viewer.unit_widgets import UnitLineEdit, UnitSpinBox


def _spin(lo: float, hi: float, step: float, dec: int, suffix: str, tip: str = ""
          ) -> QDoubleSpinBox:
    """*suffix* is the unit, or a fyta.display_units kind to show in the
    chosen units."""
    if suffix in du.KINDS:
        u = UnitSpinBox(suffix, lo, hi, step, dec)
        u.setToolTip(plain(tip))
        u.setKeyboardTracking(False)
        return u
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setSingleStep(step)
    s.setDecimals(dec)
    s.setSuffix(suffix)
    s.setToolTip(plain(tip))
    s.setKeyboardTracking(False)
    return s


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
        # Wrapped text is taller at the width it gets than its plain hint says.
        h = w.heightForWidth(hint.width()) if w.hasHeightForWidth() else -1
        f = 2 * self.frameWidth()
        return QSize(hint.width() + f + self.verticalScrollBar().sizeHint().width(),
                     max(hint.height(), h) + f)


class HeatsinkDialog(QDialog):
    """Choose the heatsink on part *designator* (*heatsink*: the one it has,
    or None) and how it sits there. After ``exec()``: ``removed`` when the
    user removed it, else :meth:`heatsink`.

    The sink itself is not typed in here: it comes from the library (FYTA's,
    or the user's own) or from the heatsink generator, and *Edit…* changes it
    in the form it was made in -- the generator for a computed sink, the
    data-sheet form for a rated one. This dialog holds what belongs to the
    part: the mounting, turn and offset, the interface, the air the sink is
    in, and the model it is drawn with."""

    def __init__(self, designator: str, heatsink: Heatsink | None,
                 settings: ThermalSettings | None = None, parent=None,
                 start_dir: str = "", part_size: tuple[float, float] | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Heatsink on {designator}")
        self.designator = designator
        #: The part's two sides (mm), for the library browser and the generator.
        self.part_size = part_size
        self.settings = settings or ThermalSettings()
        self.removed = False
        self.start_dir = start_dir
        #: The sink chosen (its shape, rating and material); None: none yet.
        self._sink: Heatsink | None = replace(heatsink) if heatsink is not None else None
        self.library_name = heatsink.library if heatsink is not None else ""
        hs = heatsink or Heatsink()
        lay = QVBoxLayout(self)
        self.setMinimumWidth(min(900, self._screen_width() - 16))
        intro = QLabel(
            "Choose the heatsink from the library or create one, then say how it sits on "
            "the part. <b>On its case</b>: on the part's top through the interface. "
            "<b>Board-mounted</b>: the part itself is a heatsink soldered to the board (its "
            "pads' copper).")
        intro.setWordWrap(True)
        lay.addWidget(intro)

        # Two columns (the sink and where it sits on the left, the air and the
        # interface on the right) in a scroll area, so the dialog fits a short
        # screen.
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

        # --- the sink ---------------------------------------------------------------
        g = QGroupBox("Heatsink")
        v = QVBoxLayout(g)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        v.addWidget(self.summary)
        row = QHBoxLayout()
        self.lib_btn = QPushButton("Browse Library…")
        self.lib_btn.setToolTip(
            plain(f"Heatsinks with their sources ({len(hsm.library())}): find one by maker, style, "
            "size or rating; add a rated one from its data sheet"))
        self.lib_btn.clicked.connect(self.browse_library)
        self.create_btn = QPushButton("Create…")
        self.create_btn.setToolTip(
            "Design a plate, pin, elliptical-pin or cross-cut sink by its size and fins, "
            "with a 3D preview; export it as STEP and keep it in the library")
        self.create_btn.clicked.connect(self.create_new)
        self.edit_btn = QPushButton("Edit…")
        self.edit_btn.setToolTip("Change this sink: a computed one in the heatsink generator, "
                                 "a rated one in its data-sheet form")
        self.edit_btn.clicked.connect(self.edit)
        for b in (self.lib_btn, self.create_btn, self.edit_btn):
            row.addWidget(b)
        row.addStretch(1)
        v.addLayout(row)
        self.compute_box = QCheckBox("Compute θSA from its fins instead of its rating")
        self.compute_box.setToolTip("To check FYTA's correlations against the maker's rating: "
                                    "the sink's fins are described, so FYTA can compute it")
        self.compute_box.setChecked(hs.kind == hsm.KIND_PLATE)
        v.addWidget(self.compute_box)
        left.addWidget(g)

        # --- where it sits ----------------------------------------------------------
        g = QGroupBox(f"Placement on {designator}")
        f = QFormLayout(g)
        self.mount = QComboBox()
        self.mount.addItem("On the part's case", hsm.MOUNT_CASE)
        self.mount.addItem("Board-mounted (this part is the heatsink)", hsm.MOUNT_BOARD)
        self.mount.setCurrentIndex(max(self.mount.findData(hs.mount), 0))
        f.addRow("Mounted", self.mount)
        row = QHBoxLayout()
        self.rotation = _spin(-360, 360, 90, 1, " °", "The sink turned on the part: 0° lays "
                              "its fins (its length) along the part's X")
        self.rotation.setValue(hs.rotation_deg)
        self.turn_hint = QLabel("")
        self.turn_hint.setEnabled(False)
        row.addWidget(self.rotation)
        row.addWidget(self.turn_hint, 1)
        f.addRow("Turned", row)
        off = list(hs.offset_mm) + [0.0, 0.0]
        self.off_x = _spin(-1000, 1000, 0.5, 2, du.LENGTH)
        self.off_y = _spin(-1000, 1000, 0.5, 2, du.LENGTH)
        self.off_x.setValue(off[0])
        self.off_y.setValue(off[1])
        row = QHBoxLayout()
        row.addWidget(self.off_x)
        row.addWidget(self.off_y)
        f.addRow("Offset x, y", row)
        self.also_on = QLineEdit(", ".join(hs.also_on))
        self.also_on.setPlaceholderText("other parts it sits on, e.g. Q2, Q3 (blank: none)")
        self.also_on.setToolTip("One sink across several parts (a bar along a row of "
                                "TO-220s): each is joined to it through its own interface; "
                                "the sink is centred over them all")
        f.addRow("Also on", self.also_on)
        self.label = QLineEdit(hs.label)
        self.label.setPlaceholderText("as the report names it")
        f.addRow("Name", self.label)
        left.addWidget(g)

        g = QGroupBox("Drawing")
        f = QFormLayout(g)
        row = QHBoxLayout()
        self.step = QLineEdit(hs.step_model or "")
        self.step.setPlaceholderText("STEP model (blank: drawn from its size and fins)")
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
            "you choose a model")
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
        left.addWidget(g)
        left.addStretch(1)

        # --- the air and the interface -------------------------------------------------
        self.air_box = QGroupBox("Air and base")
        f = QFormLayout(self.air_box)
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
        right.addWidget(self.air_box)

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

        self.preview = QLabel("")
        self.preview.setWordWrap(True)
        lay.addWidget(self.preview)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                                   | QDialogButtonBox.StandardButton.Cancel)
        self.ok_btn = buttons.button(QDialogButtonBox.StandardButton.Ok)
        self.remove_btn = buttons.addButton("Remove Heatsink",
                                            QDialogButtonBox.ButtonRole.DestructiveRole)
        self.remove_btn.setVisible(heatsink is not None)
        self.remove_btn.clicked.connect(self._remove)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)

        self.mount.currentIndexChanged.connect(self._update)
        for w in (self.rotation, self.nat):
            w.valueChanged.connect(self._update)
        for w in (self.tim_r, self.tim_t, self.tim_k, self.tim_area, self.base_k):
            w.textChanged.connect(self._update)
        self.ducted.toggled.connect(self._update)
        self.compute_box.toggled.connect(self._update)
        for combo in body.findChildren(QComboBox):
            combo.setSizeAdjustPolicy(
                QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(18)
        self._show_model_link()
        self._show_fit()
        self._update()
        self._fit()

    # --- the sink ------------------------------------------------------------------------

    @property
    def has_sink(self) -> bool:
        return self._sink is not None

    def _can_compute(self) -> bool:
        """The chosen sink is rated and its plate fins are described, so FYTA
        could compute it instead."""
        s = self._sink
        return (s is not None and (s.theta_sa is not None or bool(s.curve))
                and s.kind in (hsm.KIND_RATED, hsm.KIND_PLATE)
                and s.fin_count >= 2 and hsm.fin_gap_mm(s) > 0)

    def _kind(self) -> str:
        s = self._sink
        if s is None:
            return hsm.KIND_RATED
        if self._can_compute():
            return hsm.KIND_PLATE if self.compute_box.isChecked() else hsm.KIND_RATED
        return s.kind

    def heatsink(self) -> Heatsink:
        """The sink chosen, as it sits on this part."""
        return replace(
            self._sink or Heatsink(), kind=self._kind(), mount=str(self.mount.currentData()),
            rotation_deg=self.rotation.value(),
            offset_mm=[self.off_x.value(), self.off_y.value()]
            if (self.off_x.value() or self.off_y.value()) else [],
            ducted=self.ducted.isChecked(), natural_factor=self.nat.value(),
            base_k=_opt(self.base_k.text()), tim_r_c_w=self.tim_r.si_or_none(),
            tim_thickness_mm=self.tim_t.si_or_none(), tim_k=_opt(self.tim_k.text()),
            tim_r_k_cm2_w=self.tim_area.si_or_none(),
            step_model=self.step.text().strip() or None,
            step_rotate=list(self.step_rotate) if self.step.text().strip() else [],
            step_offset=list(self.step_offset) if self.step.text().strip() else [],
            label=self.label.text().strip(),
            also_on=[x.strip() for x in self.also_on.text().replace(";", ",").split(",")
                     if x.strip()],
            library=self.library_name)

    def set_sink(self, hs: Heatsink, library_name: str = "", part_number: str = "") -> None:
        """Make *hs* (its shape, rating and material) the sink; what belongs
        to the part (mounting, turn, offset, interface) stays. A STEP model
        chosen for the sink before is dropped: it drew another sink."""
        old_names = ("", self.library_name, self._part_number())
        self._sink = replace(hs)
        self.library_name = library_name
        if self.label.text().strip() in old_names:
            self.label.setText(part_number or library_name)
        if self.step.text().strip():
            self.step.setText("")
            self.step_rotate, self.step_offset, self._fitted_path = [], [], ""
        self.compute_box.setChecked(hs.kind == hsm.KIND_PLATE and self._can_compute())
        self._show_model_link()
        self._show_fit()
        self._update()
        self._fit()

    def _part_number(self) -> str:
        if not self.library_name:
            return ""
        return hsm.library_meta(self.library_name).get("part_number", "")

    def browse_library(self) -> None:
        """Open the library browser and use what is picked."""
        from fyta.viewer.heatsink_library import HeatsinkLibraryDialog
        dlg = HeatsinkLibraryDialog(self.settings, self, part_size=self.part_size,
                                    part_name=self.designator, current=self.library_name)
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.picked:
            self.use_library(dlg.picked)

    def use_library(self, name: str) -> bool:
        """Use the library's *name*. False when it has none."""
        hs = hsm.from_library(name)
        if hs is None:
            return False
        self.set_sink(hs, name)
        return True

    def create_new(self) -> None:
        """A new sink from the heatsink generator, turned as this part's is."""
        from fyta.viewer.heatsink_generator import HeatsinkGeneratorDialog
        dlg = HeatsinkGeneratorDialog(self.heatsink(), self.settings, self,
                                      part_size=self.part_size, part_name=self.designator,
                                      start_dir=self.start_dir, fresh=True)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self.use_generated(dlg.heatsink(), dlg.part_number, dlg.library_name)

    def edit(self) -> None:
        """Change the sink in the form it was made in: a rated one in the
        data-sheet form, a computed one in the generator."""
        if self._sink is None:
            return
        if self._sink.theta_sa is not None or self._sink.curve:
            from fyta.viewer.heatsink_rated import RatedHeatsinkDialog
            dlg = RatedHeatsinkDialog(self.heatsink(), self, name=self.library_name,
                                      settings=self.settings, start_dir=self.start_dir)
            if dlg.exec() == QDialog.DialogCode.Accepted:
                self.use_rated(dlg.heatsink(), dlg.library_name)
            return
        from fyta.viewer.heatsink_generator import HeatsinkGeneratorDialog
        mine = self.library_name in hsm.user_library()
        meta = hsm.library_meta(self.library_name) if mine else {}
        gen = HeatsinkGeneratorDialog(
            self.heatsink(), self.settings, self, part_size=self.part_size,
            part_name=self.designator, start_dir=self.start_dir,
            name=self.library_name if mine else "", keep=mine,
            part_number=meta.get("part_number", "") or self.label.text().strip(),
            manufacturer=meta.get("manufacturer", ""))
        if gen.exec() == QDialog.DialogCode.Accepted:
            self.use_generated(gen.heatsink(), gen.part_number, gen.library_name)

    def use_generated(self, hs: Heatsink, part_number: str, library_name: str = "") -> None:
        """Use a sink from the generator, turned on the part as it was made."""
        self.set_sink(hs, library_name, part_number)
        self.rotation.setValue(hs.rotation_deg)

    def use_rated(self, hs: Heatsink, library_name: str = "") -> None:
        """Use a rated sink from its data-sheet form."""
        self.set_sink(hs, library_name, hs.label)

    def summary_html(self) -> str:
        """What the sink is, where it came from and where its θSA comes from."""
        s = self._sink
        if s is None:
            return ("<i>No heatsink chosen yet.</i> Pick one from the library, or create "
                    "one in the heatsink generator.")
        hs = self.heatsink()
        name = self.library_name or s.label or "This heatsink"
        if self.library_name in hsm.builtin_library():
            where = "from FYTA's library"
        elif self.library_name in hsm.user_library():
            where = "from your library"
        else:
            where = "not in the library (this part only)"
        L = du.LENGTH_BIG  # noqa: N806 - a unit kind
        size = du.fmt_dims((hs.length_mm, hs.width_mm, hs.height_mm))
        lines = [f"<b>{html.escape(name)}</b> &nbsp;<i>{where}</i>"]
        if hs.kind in (hsm.KIND_PLATE, hsm.KIND_CROSSCUT) or (
                hs.kind == hsm.KIND_RATED and hs.fin_count >= 2):
            shape = (f"{hs.fin_count} fins {du.fmt_g(hs.fin_thickness_mm, L)} thick"
                     + (f", cut {hs.cuts} times" if hs.kind == hsm.KIND_CROSSCUT else ""))
        elif hs.kind == hsm.KIND_PIN:
            shape = f"{hs.pins_x} x {hs.pins_y} pins ⌀{du.fmt_g(hs.pin_diameter_mm, L)}"
        elif hs.kind == hsm.KIND_ELLIPTIC:
            shape = (f"{hs.pins_x} x {hs.pins_y} elliptical pins "
                     f"{du.fmt_g(hs.pin_diameter_mm, L)} x {du.fmt_g(hs.pin_minor_mm, L)}")
        else:
            shape = "fins not described"
        lines.append(f"{size} (along the fins × across × high), {shape}, on a "
                     f"{du.fmt_g(hs.base_mm, L)} base; {html.escape(hs.material)}, "
                     f"{html.escape(hs.finish.lower())}")
        if hs.kind == hsm.KIND_RATED:
            rating = (f"{du.fmt(hs.theta_sa, du.TRES, '.3g')} in still air"
                      if hs.theta_sa is not None else "no still-air figure")
            if hs.curve:
                rating += f", a curve of {len(hs.curve)} point{'s' if len(hs.curve) > 1 else ''}"
            lines.append(f"θSA <b>rated</b>: {rating}")
        else:
            lines.append("θSA <b>computed</b> from its shape"
                         + (" (an approximation for this style)" if hs.approximated else ""))
        return "<br>".join(lines)

    def _turn_words(self) -> str:
        """What the turn does, in words."""
        kind = self._kind()
        if self._sink is None or kind == hsm.KIND_PIN:
            return ""
        if kind == hsm.KIND_ELLIPTIC:
            what = "the pins' long axis"
        elif self._sink.fin_count >= 2 or kind != hsm.KIND_RATED:
            what = "fins"
        else:
            what = "its length"
        a = self.rotation.value() % 180.0
        if abs(a) < 1e-6:
            return f"{what} along the part's X"
        if abs(a - 90.0) < 1e-6:
            return f"{what} along the part's Y"
        return f"{what} at {a:g}° to the part's X"

    # --- the drawing model -----------------------------------------------------------------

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
            self.fit_note.setText(f"<b>Could not read the model</b>: {html.escape(str(e))}")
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
                text += " <i>" + html.escape(" ".join(fit.notes)) + "</i>"
        self.fit_note.setText(text)
        self.fit_note.setVisible(bool(text))
        self.fit_btn.setEnabled(bool(self.step.text().strip()))

    def _show_model_link(self) -> None:
        """Where the library's maker publishes this sink's STEP model."""
        url = (hsm.library_meta(self.library_name).get("model_url", "")
               if self.library_name else "")
        if url:
            self.model_link.setText(
                f'<a href="{html.escape(url, quote=True)}">Get the maker’s STEP model</a>, '
                "then choose it above")
            self.model_link.setToolTip(plain(url))
        else:
            self.model_link.setText("")

    # --- the rest --------------------------------------------------------------------------

    def _remove(self) -> None:
        self.removed = True
        self.accept()

    def _on_tim_library(self, index: int) -> None:
        name = self.tim_lib.itemData(index)
        entry = hsm.interfaces().get(name) if name else None
        if entry is None:
            return
        self.tim_r.set_si(None)
        self.tim_area.set_si(float(entry["r_k_cm2_w"]))

    def _update(self, *_a) -> None:
        self.summary.setText(self.summary_html())
        self.edit_btn.setEnabled(self.has_sink)
        self.compute_box.setVisible(self._can_compute())
        computed = self._kind() in hsm.COMPUTED_KINDS
        for w in (self.ducted, self.nat):
            w.setEnabled(computed)
        self.turn_hint.setText(self._turn_words())
        self.ok_btn.setEnabled(self.has_sink)
        self.preview.setText(self.preview_text())

    def _screen_width(self) -> int:
        screen = self.screen() or QGuiApplication.primaryScreen()
        return screen.availableGeometry().width() if screen is not None else 900

    def showEvent(self, ev) -> None:  # noqa: N802 (Qt override)
        super().showEvent(ev)
        self._fit()                     # now the wrapped text has its real width

    def _fit(self, *_a) -> None:
        """Size the dialog to its content, but never past the screen's
        working area (the form scrolls instead), and keep it on screen."""
        screen = self.screen() or QGuiApplication.primaryScreen()
        if screen is None:
            self.adjustSize()
            return
        avail = screen.availableGeometry()
        w = self.form_scroll.widget()
        if w is not None and (lay := w.layout()) is not None:
            lay.activate()
        self.form_scroll.updateGeometry()     # its hint follows the content's
        if (lay := self.layout()) is not None:
            lay.activate()
        frame_h = (self.frameGeometry().height() - self.geometry().height()
                   if self.isVisible() else 40)
        want = self.sizeHint()
        width = min(max(want.width(), self.minimumWidth()), avail.width() - 16)
        h = min(want.height(), avail.height() - frame_h - 16)
        self.resize(width, h)
        if self.isVisible():
            g = self.frameGeometry()
            x = min(max(g.x(), avail.left()), avail.right() - g.width())
            y = min(max(g.y(), avail.top()), avail.bottom() - g.height())
            self.move(x, y)

    def preview_text(self) -> str:
        """θSA at a 40 K rise in still air and in the Conditions tab's air."""
        if self._sink is None:
            return ""
        hs = self.heatsink()
        probs = hs.problems()
        if probs:
            return "<b>Not complete</b>: " + html.escape("; ".join(probs)) + ". Press <i>Edit…</i>."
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
        if hs.approximated:
            out += f"<br><i>Approximation: {html.escape(hs.approximated)}.</i>"
        note = hsm.library_meta(self.library_name).get("note", "") if self.library_name else ""
        if note:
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


def edit_heatsink(window, designator: str, *, scenario=None) -> bool:
    """Open the editor for *designator*'s heatsink in *window* (the main
    window) and store the result. True when something changed."""
    from fyta.parts import PartSetup
    if window.project is None:
        return False
    from fyta.scenarios import scenario_settings
    base = window.project.parts.get(designator, {})
    setup = PartSetup.from_dict({**base, **scenario.parts.get(designator, {})}
                                if scenario else base)
    current = Heatsink.from_dict(setup.heatsink) if setup.heatsink else None
    settings = (scenario_settings(window.project.thermal_settings, scenario) if scenario
                else ThermalSettings.from_dict(window.project.thermal_settings))
    start = str(window.design.parent) if getattr(window, "design", None) else ""
    dlg = HeatsinkDialog(designator, current, settings, window, start,
                         part_size=part_size(window, designator))
    if dlg.exec() != QDialog.DialogCode.Accepted:
        return False
    setup.heatsink = None if dlg.removed else dlg.heatsink().to_dict()
    if scenario is not None:
        value = setup.heatsink
        if value == base.get("heatsink"):
            value = None
        elif value is None:
            value = {"kind": "none"}
        scenario.set_part(designator, "heatsink", value)
        window.scenarios_tab._save(scenario)
        window.parts_tab.fill(window.parts)
        return True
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
