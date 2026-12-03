"""Editor mode on the board view, in FYPA's fashion: a toggle pinned to the
view's top-left corner (key E), its tools under it, and a properties panel
floating on the view's right edge.

* **Place Part**: drag a rectangle on the board. It becomes a part on the
  shown side (the bottom layer shown: the bottom; else the top), whose pads
  are the copper under it (:mod:`heta.placed`). Placed parts can be moved by
  dragging them.
* **Select a part** (click): its power, package and theta values, its body
  height and standoff, and a STEP model for its body (offset and rotation in
  the part's own frame). A design part's position is the design's; a placed
  part's position and size can be edited too, or the part deleted.

Edits go into the project file (``placed_parts`` and ``parts``); the window
rebuilds its board with the placed parts and marks the results stale.

The layout and button style follow FYPA's fypa/viewer/editor/mode.py and
form.py at e37b443; the toggle's icon is FYPA's assets/icon_editmode.svg
(Font Awesome Free, CC BY 4.0).
"""
from __future__ import annotations

import logging
import math
from pathlib import Path

from PySide6.QtCore import QObject, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from heta.parts import PartSetup, parse_quantity
from heta.placed import PlacedPart, is_placed, placed_parts
from heta.thermal import materials as mt
from heta.viewer.fypa_copies.theme import _T
from heta.viewer.fypa_copies.widgets import _ClickAbsorbingPanel

log = logging.getLogger(__name__)

#: Designator prefix of a part placed in the editor.
PLACED_PREFIX = "PP"
_PANEL_W = 300
_BTN = 34

_BTN_QSS = (
    "QToolButton { border: 1px solid %(border)s; border-radius: 6px;"
    "  background-color: %(bg)s; }"
    "QToolButton:hover { background-color: %(hover)s; }"
    "QToolButton:checked { background-color: %(accent)s; border-color: %(accent)s; }")


def _editmode_icon() -> QIcon:
    """FYPA's editor toggle icon, tinted light (off) and dark (on)."""
    from heta.viewer.assets import _ASSETS
    path = Path(_ASSETS) / "icon_editmode.svg"
    icon = QIcon()
    try:
        from PySide6.QtSvg import QSvgRenderer
        r = QSvgRenderer(str(path))
        if not r.isValid():
            return icon
        for tint, state in (("#d8dee9", QIcon.State.Off), ("#1d2128", QIcon.State.On)):
            pm = QPixmap(40, 40)
            pm.fill(Qt.GlobalColor.transparent)
            p = QPainter(pm)
            r.render(p)
            p.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceIn)
            p.fillRect(pm.rect(), QColor(tint))
            p.end()
            icon.addPixmap(pm, QIcon.Mode.Normal, state)
    except ImportError:
        pass
    return icon


def _place_icon() -> QIcon:
    """A dashed rectangle with a corner handle: draw a part."""
    icon = QIcon()
    for tint, state in (("#d8dee9", QIcon.State.Off), ("#1d2128", QIcon.State.On)):
        pm = QPixmap(40, 40)
        pm.fill(Qt.GlobalColor.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        pen = QPen(QColor(tint), 3.0)
        p.setPen(pen)
        p.drawRect(QRectF(7, 10, 22, 18))
        p.setBrush(QColor(tint))
        p.drawEllipse(QPointF(29, 28), 4, 4)
        p.end()
        icon.addPixmap(pm, QIcon.Mode.Normal, state)
    return icon


def _num_edit(placeholder: str = "") -> QLineEdit:
    e = QLineEdit()
    e.setPlaceholderText(placeholder)
    return e


def _spin(lo: float, hi: float, step: float, decimals: int = 3) -> QDoubleSpinBox:
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(decimals)
    s.setSingleStep(step)
    s.setKeyboardTracking(False)
    return s


def _opt(text: str, unit: str) -> float | None:
    text = text.strip()
    if not text:
        return None
    v = parse_quantity(text, unit) if unit else None
    if v is None:
        try:
            v = float(text)
        except ValueError:
            return None
    return v


def _fmt(v: float | None) -> str:
    return "" if v is None else f"{v:g}"


class PartPanel(_ClickAbsorbingPanel):
    """The properties panel: one part's placement, thermal values and body."""

    applied = Signal()
    deleted = Signal()
    closed = Signal()

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent, enable_left_edge_resize=False)
        t = _T()
        self.setObjectName("partPanel")
        self.setStyleSheet(
            f"#partPanel {{ background-color: {t['bg']}; border: 1px solid {t['border']};"
            f" border-radius: 6px; }}")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(8, 8, 8, 8)
        head = QHBoxLayout()
        self.title = QLabel("")
        self.title.setStyleSheet("font-weight: bold;")
        head.addWidget(self.title, 1)
        close = QToolButton()
        close.setText("✕")
        close.setToolTip("Close (Esc)")
        close.clicked.connect(self.closed.emit)
        head.addWidget(close)
        outer.addLayout(head)
        self.origin = QLabel("")
        self.origin.setWordWrap(True)
        outer.addWidget(self.origin)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        body = QWidget()
        lay = QVBoxLayout(body)
        lay.setContentsMargins(0, 0, 0, 0)
        scroll.setWidget(body)
        outer.addWidget(scroll, 1)

        g = QGroupBox("Placement")
        f = QFormLayout(g)
        self.des = QLineEdit()
        self.side = QComboBox()
        self.side.addItems(["Top", "Bottom"])
        self.pos_x = _spin(-10000, 10000, 0.1)
        self.pos_y = _spin(-10000, 10000, 0.1)
        self.size_w = _spin(0.01, 1000, 0.1)
        self.size_h = _spin(0.01, 1000, 0.1)
        self.rot = _spin(-360, 360, 15, 1)
        for label, w in (("Designator", self.des), ("Side", self.side), ("X (mm)", self.pos_x),
                         ("Y (mm)", self.pos_y), ("Width (mm)", self.size_w), ("Height (mm)", self.size_h),
                         ("Rotation (deg)", self.rot)):
            f.addRow(label, w)
        self.placement = g
        lay.addWidget(g)

        g = QGroupBox("Thermal")
        f = QFormLayout(g)
        self.power = _num_edit("e.g. 0.8 or 800mW")
        self.package = QComboBox()
        self.package.addItem("(none)", "")
        for name in sorted(mt.packages()):
            self.package.addItem(name, name)
        self.theta_jc = _num_edit("C/W")
        self.theta_jb = _num_edit("C/W")
        self.theta_jc_bot = _num_edit("C/W (exposed pad)")
        self.tj_max = _num_edit("C")
        for label, w in (("Power", self.power), ("Package", self.package),
                         ("θJC", self.theta_jc), ("θJB", self.theta_jb),
                         ("θJC bottom", self.theta_jc_bot), ("Tj max", self.tj_max)):
            f.addRow(label, w)
        lay.addWidget(g)

        g = QGroupBox("Body")
        f = QFormLayout(g)
        self.body_h = _num_edit("mm (no 3D model)")
        self.standoff = _num_edit("mm (unknown: 0.1 assumed)")
        f.addRow("Body height", self.body_h)
        f.addRow("Standoff", self.standoff)
        row = QHBoxLayout()
        self.step = QLineEdit()
        self.step.setPlaceholderText("STEP model (.step / .stp)")
        browse = QPushButton("…")
        browse.setFixedWidth(28)
        browse.setToolTip("Choose a STEP model for the part's body")
        browse.clicked.connect(self._browse)
        row.addWidget(self.step, 1)
        row.addWidget(browse)
        f.addRow("STEP model", row)
        self.off = [_spin(-1000, 1000, 0.1) for _ in range(3)]
        self.rotm = [_spin(-360, 360, 90, 1) for _ in range(3)]
        for label, ws in (("Offset x, y, z", self.off), ("Rotate x, y, z", self.rotm)):
            r = QHBoxLayout()
            for w in ws:
                r.addWidget(w)
            f.addRow(label, r)
        note = QLabel("The model's origin is placed at the part's centre, z up from the "
                      "board; offset and rotate it in that frame.")
        note.setWordWrap(True)
        note.setStyleSheet(f"color: {t['fg_dim'] if 'fg_dim' in t else t['fg']};")
        f.addRow(note)
        lay.addWidget(g)
        lay.addStretch(1)

        btns = QHBoxLayout()
        self.delete_btn = QPushButton("Delete Part")
        self.delete_btn.clicked.connect(self.deleted.emit)
        apply_btn = QPushButton("Apply")
        apply_btn.setDefault(True)
        apply_btn.clicked.connect(self.applied.emit)
        btns.addWidget(self.delete_btn)
        btns.addStretch(1)
        btns.addWidget(apply_btn)
        outer.addLayout(btns)
        self.start_dir = ""

    def _browse(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "STEP Model", self.start_dir,
                                              "STEP models (*.step *.stp *.STEP *.STP)")
        if path:
            self.step.setText(path)

    def show_part(self, designator: str, placed: PlacedPart | None, comp,
                  setup: PartSetup) -> None:
        self.title.setText(designator)
        self.origin.setText("Placed by hand: its pads are the copper under it."
                            if placed is not None else
                            "From the design: its position is the design's.")
        self.placement.setEnabled(placed is not None)
        self.delete_btn.setVisible(placed is not None)
        if placed is not None:
            self.des.setText(placed.designator)
            self.side.setCurrentIndex(1 if placed.side == "BOTTOM" else 0)
            for w, v in ((self.pos_x, placed.x_mm), (self.pos_y, placed.y_mm), (self.size_w, placed.w_mm),
                         (self.size_h, placed.h_mm), (self.rot, placed.rotation_deg)):
                w.setValue(v)
        elif comp is not None:
            self.des.setText(designator)
            self.side.setCurrentIndex(1 if str(comp.layer_name).upper().startswith("B") else 0)
            self.pos_x.setValue(comp.center.x)
            self.pos_y.setValue(comp.center.y)
            self.rot.setValue(comp.rotation_deg)
        self.power.setText(_fmt(setup.power_w))
        i = self.package.findData(setup.package or "")
        self.package.setCurrentIndex(max(i, 0))
        self.theta_jc.setText(_fmt(setup.theta_jc))
        self.theta_jb.setText(_fmt(setup.theta_jb))
        self.theta_jc_bot.setText(_fmt(setup.theta_jc_bot))
        self.tj_max.setText(_fmt(setup.tj_max_c))
        self.body_h.setText(_fmt(setup.body_height_mm))
        self.standoff.setText(_fmt(setup.standoff_mm))
        self.step.setText(setup.step_model or "")
        for ws, vals in ((self.off, setup.step_offset), (self.rotm, setup.step_rotate)):
            for w, v in zip(ws, list(vals or ()) + [0.0] * (3 - len(vals or ())), strict=True):
                w.setValue(v)

    def placed_part(self, old: PlacedPart) -> PlacedPart:
        return PlacedPart(designator=self.des.text().strip() or old.designator,
                          x_mm=self.pos_x.value(), y_mm=self.pos_y.value(), w_mm=self.size_w.value(),
                          h_mm=self.size_h.value(), rotation_deg=self.rot.value(),
                          side="BOTTOM" if self.side.currentIndex() == 1 else "TOP",
                          footprint=old.footprint, value=old.value, mpn=old.mpn,
                          origin=old.origin)

    def setup(self, old: PartSetup) -> PartSetup:
        """*old* with the panel's values; a changed field loses its
        data-sheet mark (as on the Parts tab)."""
        s = PartSetup.from_dict(old.to_dict())
        new = {
            "power_w": _opt(self.power.text(), "W"),
            "package": self.package.currentData() or None,
            "theta_jc": _opt(self.theta_jc.text(), ""),
            "theta_jb": _opt(self.theta_jb.text(), ""),
            "theta_jc_bot": _opt(self.theta_jc_bot.text(), ""),
            "tj_max_c": _opt(self.tj_max.text(), ""),
            "body_height_mm": _opt(self.body_h.text(), ""),
            "standoff_mm": _opt(self.standoff.text(), ""),
            "step_model": self.step.text().strip() or None,
        }
        for k, v in new.items():
            if getattr(s, k) != v:
                setattr(s, k, v)
                s.auto.pop(k, None)
        off = [w.value() for w in self.off]
        rot = [w.value() for w in self.rotm]
        s.step_offset = off if any(off) else []
        s.step_rotate = rot if any(rot) else []
        return s


class PartEditor(QObject):
    """Editor mode for *window* (a :class:`heta.viewer.window.HetaWindow`)."""

    #: The project's placed parts or part setups changed.
    edited = Signal()

    def __init__(self, window) -> None:
        super().__init__(window)
        self.win = window
        v = window.view.viewer
        self.viewer = v
        self.active = False
        self.selected: str | None = None
        self._drag: tuple[str, float, float] | None = None
        t = _T()
        qss = _BTN_QSS % {"border": t["border"], "bg": t["bg"], "hover": t["border"],
                          "accent": "#9cc3ff"}
        self.toggle_btn = QToolButton(v)
        self.toggle_btn.setCheckable(True)
        self.toggle_btn.setIcon(_editmode_icon())
        self.toggle_btn.setIconSize(QSize(20, 20))
        self.toggle_btn.setFixedSize(_BTN, _BTN)
        self.toggle_btn.setToolTip("Editor mode (E): place parts by hand, and give any part "
                                   "a STEP model for its body")
        self.toggle_btn.setStyleSheet(qss)
        self.toggle_btn.toggled.connect(self.set_active)
        self.place_btn = QToolButton(v)
        self.place_btn.setCheckable(True)
        self.place_btn.setIcon(_place_icon())
        self.place_btn.setIconSize(QSize(20, 20))
        self.place_btn.setFixedSize(_BTN, _BTN)
        self.place_btn.setToolTip("Place Part (P): drag a rectangle on the board. Its pads "
                                  "are the copper under it, on the side shown.")
        self.place_btn.setStyleSheet(qss)
        self.place_btn.toggled.connect(self._on_place_armed)
        self.place_btn.hide()
        self.panel = PartPanel(v)
        self.panel.hide()
        self.panel.applied.connect(self.apply)
        self.panel.deleted.connect(self.delete)
        self.panel.closed.connect(lambda: self.select(None))
        v.editorMarqueeSelected.connect(self._on_marquee)
        v.editorDragStarted.connect(self._on_drag_start)
        v.editorDragMoved.connect(self._on_drag_move)
        v.editorDragReleased.connect(self._on_drag_end)
        v.set_editor_drag_hit_test(self._hit_placed)
        window.view.redrawn.connect(self.position)
        self.position()

    # --- layout ---------------------------------------------------------------------

    def _chip_bottom(self) -> int:
        """Where the viewer's top-left text chip ends (px), laid out as the
        viewer lays it out (gl_mesh_viewer._draw_overlay_chip)."""
        from PySide6.QtGui import QFont, QTextDocument
        html = getattr(self.viewer, "_overlay_top_left_html", "")
        if not html:
            return 0
        doc = QTextDocument()
        doc.setDefaultFont(QFont("Segoe UI", 9))
        doc.setHtml(html)
        doc.adjustSize()
        return int(8 + doc.size().height() + 6)

    def position(self) -> None:
        """FYPA pins its editor buttons to the view's top-left corner; HETA
        keeps its text chip there, so they go just under it."""
        v = self.viewer
        top = self._chip_bottom() + 8
        self.toggle_btn.move(8, top)
        self.place_btn.move(8, top + _BTN + 6)
        self.toggle_btn.raise_()
        self.place_btn.raise_()
        h = max(v.height() - 20, 200)
        self.panel.setGeometry(max(v.width() - _PANEL_W - 10, 0), 10, _PANEL_W, h)
        self.panel.raise_()

    # --- mode -----------------------------------------------------------------------

    def set_active(self, on: bool) -> None:
        on = bool(on)
        if self.toggle_btn.isChecked() != on:
            self.toggle_btn.setChecked(on)
            return
        self.active = on
        self.viewer.set_editor_mode(on)
        self.place_btn.setVisible(on)
        if not on:
            self.place_btn.setChecked(False)
            self.select(None)
        else:
            self.win.notify("Editor mode: drag a rectangle with Place Part (P) to add a part; "
                          "click a part to set its values or STEP model.", 8000)
        self.position()

    def toggle(self) -> None:
        if self.win.board is not None:
            self.set_active(not self.active)

    def arm_place(self) -> None:
        if self.active:
            self.place_btn.toggle()

    def _on_place_armed(self, on: bool) -> None:
        if on:
            self.viewer.setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.viewer.unsetCursor()

    # --- selection ------------------------------------------------------------------

    def _placed(self) -> list[PlacedPart]:
        return placed_parts(self.win.project.placed_parts) if self.win.project else []

    def _placed_by_name(self, des: str) -> PlacedPart | None:
        return next((p for p in self._placed() if p.designator == des), None)

    def select(self, designator: str | None) -> None:
        self.selected = designator
        self.win.view.set_selected(designator)
        if designator is None or self.win.board is None or self.win.project is None:
            self.panel.hide()
            return
        comp = next((c for c in self.win.board.extract.pcb_components
                     if c.designator == designator), None)
        setup = PartSetup.from_dict(self.win.project.parts.get(designator))
        if self.win.design is not None:
            self.panel.start_dir = str(self.win.design.parent)
        self.panel.show_part(designator, self._placed_by_name(designator), comp, setup)
        self.position()
        self.panel.show()

    def click(self, x: float, y: float) -> bool:
        """A click in editor mode: select the part under it (True: handled)."""
        if not self.active:
            return False
        self.select(self.win.view.part_at(x, y))
        return True

    # --- placing and moving -----------------------------------------------------------

    def next_designator(self) -> str:
        taken = {c.designator.upper() for c in self.win.board.extract.pcb_components} \
            if self.win.board is not None else set()
        n = 1
        while f"{PLACED_PREFIX}{n}" in taken:
            n += 1
        return f"{PLACED_PREFIX}{n}"

    def place(self, x0: float, y0: float, x1: float, y1: float) -> str | None:
        """Add a part over the rectangle (mm) on the shown side."""
        if self.win.project is None or self.win.board is None:
            return None
        w, h = abs(x1 - x0), abs(y1 - y0)
        if w < 0.2 or h < 0.2:
            return None
        n_layers = len(self.win.view.layers)
        side = "BOTTOM" if n_layers > 1 and self.win.view.layer_index == n_layers - 1 else "TOP"
        des = self.next_designator()
        pp = PlacedPart(des, 0.5 * (x0 + x1), 0.5 * (y0 + y1), w, h, side=side)
        self.win.project.placed_parts.append(pp.to_dict())
        self.place_btn.setChecked(False)
        self.edited.emit()
        self.select(des)
        return des

    def _on_marquee(self, x0: float, y0: float, x1: float, y1: float,
                    _additive: bool, _toggle: bool) -> None:
        if not self.active:
            return
        if self.place_btn.isChecked():
            self.place(x0, y0, x1, y1)
        else:
            self.select(self.win.view.part_at(0.5 * (x0 + x1), 0.5 * (y0 + y1)))

    def _hit_placed(self, x: float, y: float) -> bool:
        if not self.active or self.place_btn.isChecked():
            return False
        return any(_inside(p, x, y) for p in self._placed())

    def _on_drag_start(self, x: float, y: float) -> None:
        p = next((p for p in self._placed() if _inside(p, x, y)), None)
        self._drag = (p.designator, x - p.x_mm, y - p.y_mm) if p is not None else None

    def _on_drag_move(self, x: float, y: float) -> None:
        if self._drag is None:
            return
        des, dx, dy = self._drag
        self._move(des, x - dx, y - dy, commit=False)

    def _on_drag_end(self, x: float, y: float) -> None:
        if self._drag is None:
            return
        des, dx, dy = self._drag
        self._drag = None
        self._move(des, x - dx, y - dy, commit=True)
        self.select(des)

    def _move(self, des: str, x: float, y: float, *, commit: bool) -> None:
        if self.win.project is None:
            return
        for d in self.win.project.placed_parts:
            if d.get("designator") == des:
                d["x_mm"], d["y_mm"] = round(x, 4), round(y, 4)
        self.edited.emit() if commit else self.win.preview_placed_parts()

    # --- apply / delete -------------------------------------------------------------

    def apply(self) -> None:
        des = self.selected
        proj = self.win.project
        if des is None or proj is None:
            return
        old = self._placed_by_name(des)
        new_des = des
        if old is not None:
            new = self.panel.placed_part(old)
            taken = {c.designator.upper() for c in self.win.board.extract.pcb_components
                     if c.designator != des}
            if new.designator.upper() in taken:
                self.win.notify(f"{new.designator} is already used: the designator is kept.")
                new.designator = des
            new_des = new.designator
            proj.placed_parts = [new.to_dict() if d.get("designator") == des else d
                                 for d in proj.placed_parts]
        setup = self.panel.setup(PartSetup.from_dict(proj.parts.get(des)))
        proj.parts.pop(des, None)
        if not setup.is_empty():
            proj.parts[new_des] = setup.to_dict()
        self.selected = new_des
        self.edited.emit()
        self.select(new_des)

    def delete(self) -> None:
        des = self.selected
        proj = self.win.project
        if des is None or proj is None or self._placed_by_name(des) is None:
            return
        proj.placed_parts = [d for d in proj.placed_parts if d.get("designator") != des]
        proj.parts.pop(des, None)
        self.select(None)
        self.edited.emit()


def _inside(p: PlacedPart, x: float, y: float) -> bool:
    c, s = math.cos(math.radians(-p.rotation_deg)), math.sin(math.radians(-p.rotation_deg))
    dx, dy = x - p.x_mm, y - p.y_mm
    lx, ly = c * dx - s * dy, s * dx + c * dy
    return abs(lx) <= 0.5 * p.w_mm and abs(ly) <= 0.5 * p.h_mm


def placed_in(board) -> set[str]:
    return {c.designator for c in board.extract.pcb_components if is_placed(c.parameters)}
