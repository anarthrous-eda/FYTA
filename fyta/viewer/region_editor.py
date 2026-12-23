"""Editor mode's air region (:mod:`fyta.cfd.region`): select it, drag its
walls, type its clearances and size.

* **Select**: click one of the region's walls in the plan view (in 3D, one
  of its edges). In editor mode the editor panel shows the region's form:
  its six clearances from the board, its size along x, y and z (typing a
  size keeps the two clearances on that axis in their ratio), each face's
  condition, and the snap step. Out of editor mode the same values show
  read only, as a part's do, with an Edit button into editor mode; the
  selection goes across either way.
* **Drag a wall** (plan view): press on the left, right, front or back wall
  and drag. The wall lands on the snap grid (multiples of the step from the
  board's origin, the grid editor mode draws); hold Alt to drag freely. A
  wall cannot be dragged past the board's edge.
* **Drag a face in 3D**: in the 3D view each face of the region carries a
  square handle at its centre. Press one and drag: the face moves along
  its own axis (the mouse's movement along the axis as it looks on
  screen), snapped as above (the top and floor by their clearance). A
  face looking straight at the camera cannot be dragged from that view.
* Every change goes into the project's thermal settings: the region, and
  the box's outside size and standoff it makes (:func:`fyta.cfd.region.
  sync_box`), which the Conditions tab shows.
"""
from __future__ import annotations

import logging
import math

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFormLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from fyta import display_units as du
from fyta.cfd.region import (
    FACE_KINDS,
    FACE_LABELS,
    SIDE_LABELS,
    SIDES,
    AirRegion,
    Envelope,
    envelope_of,
    follow_box,
    gravity,
    region_for,
    sync_box,
)
from fyta.viewer.plain_text import plain
from fyta.viewer.unit_widgets import UnitSpinBox

log = logging.getLogger(__name__)

#: The size fields' axes and names.
_AXES = (("X", 0), ("Y", 1), ("Z", 2))


def snap(v: float, step: float) -> float:
    """*v* to the nearest multiple of *step* (step <= 0: unchanged)."""
    return v if step <= 0 else round(v / step) * step


def dragged(region: AirRegion, env: Envelope, side: str, x: float, y: float) -> AirRegion:
    """*region* with the plan wall *side* moved to the point (x, y) (mm):
    its clearance from the board's edge, never below 0."""
    pos = {"left": env.x0 - x, "right": x - env.x1,
           "front": env.y0 - y, "back": y - env.y1}[side]
    return region.with_clear(side, max(pos, 0.0))


def snap_clear(side: str, clear: float, env: Envelope, step: float) -> float:
    """A clearance snapped: a side wall onto the grid (its x or y a multiple
    of *step* from the board's origin, as editor mode draws the grid); the
    top and floor by the clearance itself (a multiple of *step* from the
    board's face)."""
    if step <= 0:
        return clear
    if side == "right":
        return snap(env.x1 + clear, step) - env.x1
    if side == "left":
        return env.x0 - snap(env.x0 - clear, step)
    if side == "back":
        return snap(env.y1 + clear, step) - env.y1
    if side == "front":
        return env.y0 - snap(env.y0 - clear, step)
    return snap(clear, step)


def handle_moved(region: AirRegion, env: Envelope, side: str, outward_mm: float,
                 step: float) -> AirRegion:
    """*region* with face *side* moved *outward_mm* (negative: inward) from
    where it is, snapped by *step* (0: free), never past the board."""
    c = snap_clear(side, region.clear(side) + outward_mm, env, step)
    return region.with_clear(side, max(c, 0.0))


#: Each wall's clearance as the readout beside the cursor names it.
CLEAR_NAMES = {"left": "Left of the board", "right": "Right of the board",
               "front": "In front of the board", "back": "Behind the board",
               "above": "Above the top face", "below": "Below the bottom face"}


def dimension_text(region: AirRegion, env: Envelope, side: str) -> str:
    """The readout beside the cursor while *side*'s wall is dragged: its
    clearance from the board, and the region's size along that axis."""
    from fyta.viewer import air_region_view as arv
    axis, _sign = arv.axis_of(side)
    size = region.size(env)[axis]
    return (f"{CLEAR_NAMES[side]}: {du.fmt(region.clear(side), du.LENGTH)}\n"
            f"Region in {'xyz'[axis]}: {du.fmt(size, du.LENGTH)}")


_VIEW_HINT = ("Read only. Edit (or E) opens editor mode with the air region selected, to "
              "change it.")
_VIEW_EDIT_TIP = "Editor mode (E) with the air region selected, to change it"


def region_details(region: AirRegion, env: Envelope) -> list[tuple[str, list[tuple[str, str]]]]:
    """The region's values as the panel shows them read only: ``(heading,
    [(label, value), ...])`` sections, the form's own."""
    size = region.size(env)
    return [
        ("Clearance from the board",
         [(SIDE_LABELS[s], du.fmt(region.clear(s), du.LENGTH_BIG)) for s in SIDES]),
        ("Size", [(name, du.fmt(size[axis], du.LENGTH_BIG)) for name, axis in _AXES]),
        ("Faces", [(SIDE_LABELS[s], FACE_LABELS.get(region.face(s), region.face(s)))
                   for s in SIDES]),
    ]


class RegionForm(QWidget):
    """The editor panel's form for the air region."""

    #: The region as the form now has it (a field finished editing).
    edited = Signal(object)
    #: The snap settings changed: (on, step mm).
    snapChanged = Signal(bool, float)
    #: Reset: back to the box's own size (or open air's), the region unset.
    resetRequested = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        lay.addWidget(QLabel("<b>Clearance from the board</b>"))
        f = QFormLayout()
        f.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        self.clear: dict[str, UnitSpinBox] = {}
        tips = {"left": "From the board's lowest x to the region's left wall",
                "right": "From the board's highest x to the region's right wall",
                "front": "From the board's lowest y to the region's front wall",
                "back": "From the board's highest y to the region's back wall",
                "above": "From the board's top face to the region's top",
                "below": "From the board's bottom face to the region's floor (the "
                         "board's standoff in a box)"}
        for side in SIDES:
            w = UnitSpinBox(du.LENGTH_BIG, 0.0, 10000.0, 1.0, 1)
            w.setToolTip(plain(tips[side]))
            w.editingFinished.connect(self._emit)
            self.clear[side] = w
            f.addRow(SIDE_LABELS[side], w)
        lay.addLayout(f)
        lay.addWidget(QLabel("<b>Size</b>"))
        f = QFormLayout()
        f.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        self.size_fields: dict[int, UnitSpinBox] = {}
        for name, axis in _AXES:
            w = UnitSpinBox(du.LENGTH_BIG, 0.0, 100000.0, 1.0, 1)
            w.setToolTip(plain(f"The region's extent along {name.lower()}: typing it keeps the "
                         "two clearances on that axis in their ratio"))
            w.editingFinished.connect(lambda a=axis: self._emit_size(a))
            self.size_fields[axis] = w
            f.addRow(name, w)
        lay.addLayout(f)
        lay.addWidget(QLabel("<b>Faces</b>"))
        f = QFormLayout()
        f.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        self.faces: dict[str, QComboBox] = {}
        for side in SIDES:
            c = QComboBox()
            for k in FACE_KINDS:
                if k == "next_board" and side != "above":
                    continue              # (only over the board's parts side)
                c.addItem(FACE_LABELS[k], k)
            c.setToolTip("What the solved air meets at this face: the box's wall (held at the "
                         "box's inside temperature, or the ambient in open air), the room's "
                         "still air, air driven in, an insulated wall (no heat through it), or "
                         "over the board the next of a stack of identical boards one pitch "
                         "away (a card cage: set the clearance above to the gap between the "
                         "boards and the one below to 0). The correlations' box has walls all "
                         "round whatever is set here.")
            c.currentIndexChanged.connect(lambda _i: self._emit())
            self.faces[side] = c
            f.addRow(SIDE_LABELS[side], c)
        lay.addLayout(f)
        lay.addWidget(QLabel("<b>Snap</b>"))
        f = QFormLayout()
        f.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        self.snap_on = QCheckBox("Snap dragged walls to the grid")
        self.snap_on.setToolTip("Walls land on multiples of the step from the board's "
                                "origin; hold Alt while dragging to place one freely")
        self.snap_step = UnitSpinBox(du.LENGTH, 0.001, 1000.0, 0.5, 2)
        self.snap_step.setToolTip("The snap grid's step (editor mode draws the grid at it)")
        self.snap_on.toggled.connect(lambda _on: self._emit_snap())
        self.snap_step.editingFinished.connect(self._emit_snap)
        f.addRow(self.snap_on)
        f.addRow("Step", self.snap_step)
        lay.addLayout(f)
        self.reset_btn = QPushButton("Reset")
        self.reset_btn.setToolTip("Forget the region's own size: the Conditions tab's box "
                                  "places it again (open air: the default reach)")
        self.reset_btn.clicked.connect(self.resetRequested.emit)
        lay.addWidget(self.reset_btn)
        lay.addStretch(1)
        self._env: Envelope | None = None
        self._region: AirRegion | None = None
        self._filling = False

    def show_region(self, region: AirRegion, env: Envelope, snap_on: bool,
                    snap_mm: float) -> None:
        self._filling = True
        try:
            self._region, self._env = region, env
            for side, w in self.clear.items():
                w.setValue(region.clear(side))
            for axis, w in self.size_fields.items():
                w.setMinimum(env.size[axis])
                w.setValue(region.size(env)[axis])
            for side, c in self.faces.items():
                c.setCurrentIndex(max(c.findData(region.face(side)), 0))
            self.snap_on.setChecked(snap_on)
            self.snap_step.setValue(snap_mm)
        finally:
            self._filling = False

    def region(self) -> AirRegion | None:
        if self._region is None:
            return None
        r = AirRegion(tuple(self.clear[s].value() for s in SIDES),
                      tuple(str(self.faces[s].currentData()) for s in SIDES))
        return r

    def _emit(self) -> None:
        if self._filling:
            return
        r = self.region()
        if r is not None and r != self._region:
            self.edited.emit(r)

    def _emit_size(self, axis: int) -> None:
        if self._filling or self._region is None or self._env is None:
            return
        r = self.region()
        if r is None:
            return
        r = r.with_size(self._env, axis, self.size_fields[axis].value())
        if r != self._region:
            self.edited.emit(r)

    def _emit_snap(self) -> None:
        if not self._filling:
            self.snapChanged.emit(self.snap_on.isChecked(), self.snap_step.value())


class RegionEditor(QObject):
    """The air region in editor mode: the board view's drawing of it, its
    selection and walls dragged, and its form in the editor panel."""

    def __init__(self, window, part_editor) -> None:
        super().__init__(window)
        self.win = window
        self.ed = part_editor
        self.view = window.view
        from fyta.viewer.prefs import load_editor_snap
        self.snap_on, self.snap_mm = load_editor_snap()
        self.selected = False
        #: (side, the region as the drag began) while a wall is dragged.
        self._drag: tuple[str, AirRegion] | None = None
        #: A 3D handle being dragged: (side, the region as it began, the press
        #: pixel, the screen vector of 10 mm outward, its squared length).
        self._hdrag: tuple[str, AirRegion, tuple[float, float],
                           tuple[float, float], float] | None = None
        self.form = RegionForm()
        self.form.edited.connect(lambda r: self.commit(r))
        self.form.snapChanged.connect(self._on_snap)
        self.form.resetRequested.connect(self.reset)
        part_editor.panel.add_extra_form(self.form)
        v = self.view.viewer
        v.set_editor_handle_hit_test(self.handle_hit)
        v.editorHandleDragStarted.connect(self.handle_start)
        v.editorHandleDragMoved.connect(self.handle_move)
        v.editorHandleDragReleased.connect(self.handle_end)

    # --- the region now -----------------------------------------------------------

    def _settings(self):
        from fyta.settings import ThermalSettings
        p = self.win.project
        return ThermalSettings.from_dict(p.thermal_settings if p is not None else None)

    def env(self) -> Envelope | None:
        if self.win.board is None or getattr(self.win, "outline", None) is None:
            return None
        try:
            return envelope_of(self.win.board, self.win.outline)
        except Exception:  # noqa: BLE001 - a picture, not a result
            log.exception("The board's envelope for the air region")
            return None

    def region(self) -> AirRegion | None:
        env = self.env()
        from fyta.viewer.scenario_setup import editing_settings
        return None if env is None else region_for(editing_settings(self.win), env)

    def follow_selection(self) -> None:
        """Preview the selected orientation and box without writing back to the base."""
        from fyta.viewer.scenario_setup import editing_settings
        env = self.env()
        if env is None:
            return
        settings = editing_settings(self.win)
        bounds = region_for(settings, env).bounds(env)
        direction = gravity(settings.orientation)
        if bounds != self.view.air_region or direction != self.view.gravity_dir:
            self.view.set_air_region(bounds, direction)
            self.refresh()

    def push(self, region: AirRegion | None = None) -> None:
        """Draw *region* (default: the settings') on the board view."""
        env = self.env()
        if env is None:
            self.view.air_region = None
            return
        s = self._settings()
        r = region if region is not None else region_for(s, env)
        self.view.set_air_region(r.bounds(env), gravity(s.orientation))

    def preview(self, region: AirRegion, side: str | None = None) -> None:
        """*region* drawn while a wall is dragged (the light redraw); with
        *side*, that wall's clearance and the region's size along it beside
        the cursor."""
        env = self.env()
        if env is not None:
            self.view.refresh_region(region.bounds(env))
            if side is not None:
                self.view.viewer.set_cursor_readout(dimension_text(region, env, side))

    def sync_on_open(self) -> None:
        """A design opened: a saved region's box follows the board (its
        outline may have changed since), quietly."""
        p, env = self.win.project, self.env()
        if p is None or env is None:
            self.push()
            return
        s = self._settings()
        if s.air_region:
            before = dict(p.thermal_settings)
            sync_box(s, region_for(s, env), env)
            p.thermal_settings = s.to_dict()
            if p.thermal_settings != before:
                self.win._save_project()
        self.push()

    def follow_conditions(self) -> None:
        """The Conditions tab changed: a box size or standoff typed there
        moves a saved region (:func:`fyta.cfd.region.follow_box`)."""
        p, env = self.win.project, self.env()
        if p is None or env is None:
            return
        s = self._settings()
        if s.air_region:
            r = follow_box(s, region_for(s, env), env)
            sync_box(s, r, env)
            if s.to_dict() != p.thermal_settings:
                p.thermal_settings = s.to_dict()
                self.win.conditions_tab.fill()
        self.push()
        if self.selected:
            self._show_form()

    def commit(self, region: AirRegion) -> None:
        """Write *region* into the project and redraw."""
        p, env = self.win.project, self.env()
        if p is None or env is None:
            return
        s = self._settings()
        sync_box(s, region, env)
        p.thermal_settings = s.to_dict()
        self.win.conditions_tab.fill()
        if s.enclosure:
            self.win._on_conditions_changed()      # the correlations' box changed
        else:
            self.win._save_project()
        self.push(region)
        if self.selected:
            self._show_form()

    def reset(self) -> None:
        p = self.win.project
        if p is None:
            return
        ts = dict(p.thermal_settings)
        ts["air_region"] = {}
        p.thermal_settings = ts
        self.win._save_project()
        self.push()
        if self.selected:
            self._show_form()

    # --- selection ----------------------------------------------------------------

    def _show_form(self) -> None:
        """The region in the editor panel: its form in editor mode, else its
        values read only."""
        r, env = self.region(), self.env()
        if r is None or env is None:
            return
        if self.ed.active:
            self.form.show_region(r, env, self.snap_on, self.snap_mm)
            self.ed.panel.show_extra(self.form, "<b>Air Region</b>")
        else:
            self.ed.panel.show_details("<b>Air Region</b>", _VIEW_HINT, "<b>Air region</b>",
                                       region_details(r, env), _VIEW_EDIT_TIP)
        self.ed.position()

    def select(self, on: bool) -> None:
        self.selected = bool(on)
        self.view.region_selected = self.selected
        if on:
            if not self.ed.active:
                # Out of editor mode the region takes the place of a part
                # shown read only (and of its highlight).
                w = self.win
                self.ed.viewing = None
                if self.view.highlight is not None:
                    self.view.highlight = None
                    w.select_in_part_list(None)
            self._show_form()
        elif not self.ed.active:
            self.ed.panel.hide_view()
            self.ed.position()
        self.view.redraw()

    def refresh(self) -> None:
        """Out of editor mode: show the selected region's values again (the
        units or the design changed); let it go once there is none."""
        if not self.selected:
            return
        if self.view.air_region is None or self.region() is None:
            self.select(False)
        else:
            self._show_form()

    def hit_click(self, x: float, y: float) -> bool:
        """Whether a click at (x, y) mm is on the region: one of its walls in
        the plan view, one of its edges (by the cursor's pixel) in 3D."""
        if self.view.air_region is None:
            return False
        if self.view.three_d:
            px = self.view.viewer.last_hover_pixel()
            return self.view.region_under_px(px[0], px[1])
        return self.view.region_side_at(x, y) is not None

    def click(self, x: float, y: float) -> bool:
        """A click, in editor mode or out of it: on the region selects it
        (True); anywhere else lets it go (False: the part editor, or the
        window, goes on)."""
        if not self.hit_click(x, y):
            if self.selected:
                self.select(False)
            return False
        if self.ed.selected is not None or self.ed.multi:
            self.ed.select(None)
        self.select(True)
        return True

    # --- dragging a wall ----------------------------------------------------------

    def hit(self, x: float, y: float) -> bool:
        return self.view.air_region is not None and self.view.region_side_at(x, y) is not None

    def drag_start(self, x: float, y: float) -> bool:
        side = self.view.region_side_at(x, y)
        r = self.region()
        if side is None or r is None:
            return False
        self._drag = (side, r)
        self.view.region_active_side = side
        env = self.env()
        if env is not None:
            self.view.viewer.set_cursor_readout(dimension_text(r, env, side))
        if not self.selected:
            if self.ed.selected is not None or self.ed.multi:
                self.ed.select(None)
            self.select(True)
        return True

    def _snapped(self, x: float, y: float) -> tuple[float, float]:
        free = bool(QApplication.keyboardModifiers() & Qt.KeyboardModifier.AltModifier)
        if self.snap_on and not free:
            return snap(x, self.snap_mm), snap(y, self.snap_mm)
        return x, y

    def drag_move(self, x: float, y: float) -> bool:
        if self._drag is None:
            return False
        env = self.env()
        if env is None:
            return True
        side, start = self._drag
        r = dragged(start, env, side, *self._snapped(x, y))
        self.preview(r, side)
        return True

    def drag_end(self, x: float, y: float) -> bool:
        if self._drag is None:
            return False
        env = self.env()
        side, start = self._drag
        self._drag = None
        self.view.region_active_side = None
        self.view.viewer.set_cursor_readout(None)
        if env is not None:
            self.commit(dragged(start, env, side, *self._snapped(x, y)))
        return True

    # --- 3D handles (a square on each face's centre) ------------------------------

    #: A handle is under the cursor within this many pixels of its centre.
    HANDLE_PICK_PX = 9.0

    def handle_at_px(self, px: float, py: float) -> str | None:
        v = self.view.viewer
        best, side = self.HANDLE_PICK_PX, None
        for s, p in self.view.region_handles().items():
            sx, sy = v.world_to_screen(*p)
            d = math.hypot(sx - px, sy - py)
            if d <= best:
                best, side = d, s
        return side

    def handle_hit(self, px: float, py: float) -> bool:
        return self.handle_at_px(px, py) is not None

    def handle_start(self, px: float, py: float) -> None:
        from fyta.viewer import air_region_view as arv
        side = self.handle_at_px(px, py)
        r = self.region()
        if side is None or r is None:
            return
        # How the face's outward direction looks on screen: 10 mm of it.
        v = self.view.viewer
        p = self.view.region_handles()[side]
        axis, sign = arv.axis_of(side)
        q = list(p)
        q[axis] += 10.0 * sign
        a = v.world_to_screen(*p)
        b = v.world_to_screen(q[0], q[1], q[2])
        s = (b[0] - a[0], b[1] - a[1])
        self._hdrag = (side, r, (px, py), s, s[0] * s[0] + s[1] * s[1])
        self.view.region_active_side = side
        env = self.env()
        if env is not None:
            self.view.viewer.set_cursor_readout(dimension_text(r, env, side))
        if not self.selected:
            if self.ed.selected is not None or self.ed.multi:
                self.ed.select(None)
            self.select(True)
        else:
            self.view.push_markers()

    def _handle_region(self, px: float, py: float) -> AirRegion | None:
        env = self.env()
        if self._hdrag is None or env is None:
            return None
        side, start, (x0, y0), s, len2 = self._hdrag
        if len2 < 4.0:
            # The face looks straight at the camera: its handle cannot be
            # dragged along it from this view.
            return start
        outward = ((px - x0) * s[0] + (py - y0) * s[1]) / len2 * 10.0
        free = bool(QApplication.keyboardModifiers() & Qt.KeyboardModifier.AltModifier)
        step = self.snap_mm if self.snap_on and not free else 0.0
        return handle_moved(start, env, side, outward, step)

    def handle_move(self, px: float, py: float) -> None:
        r = self._handle_region(px, py)
        if r is not None and self._hdrag is not None:
            self.preview(r, self._hdrag[0])

    def handle_end(self, px: float, py: float) -> None:
        r = self._handle_region(px, py)
        self._hdrag = None
        self.view.region_active_side = None
        self.view.viewer.set_cursor_readout(None)
        if r is not None:
            self.commit(r)
        else:
            self.view.push_markers()

    # --- snapping -----------------------------------------------------------------

    def _on_snap(self, on: bool, step: float) -> None:
        from fyta.viewer.prefs import save_editor_snap
        self.snap_on, self.snap_mm = bool(on), float(step) if step > 0 else self.snap_mm
        save_editor_snap(self.snap_on, self.snap_mm)
        self.apply_grid()

    def apply_grid(self) -> None:
        """Editor mode's grid on the snap step while snapping is on (the
        viewer draws a multiple of it when zoomed out), else its own."""
        v = self.view.viewer
        v.editor_snap_mm = self.snap_mm if self.snap_on and self.snap_mm > 0 else None
        v.update()
