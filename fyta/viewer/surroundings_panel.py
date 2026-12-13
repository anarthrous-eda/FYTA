"""The sidebar's Surroundings control: what is round the board rather than
on it. A row per item with an eye, a colour swatch, its name, transparency
and (the air region) wire / solid, as the Board Features rows.

* **Air region** (:mod:`fyta.cfd.region`): the box of air round the board,
  the enclosure's inside or, in open air, how far round the board the air
  is solved. Solid draws its faces faintly in 3D; the edges always.
* **Gravity**: an arrow beside the region pointing down (3D; in the plan
  view only for a vertical board, whose "down" lies in it).
* **Air slice** (after a run with solved air, 3D): the air's temperature on
  a level plane through the region, at the height given above the board's
  top face, coloured on the board's temperature scale.
* **Air velocity** (after a run with solved air, 2D and 3D, over any colour
  mode): arrows on a plane through the region, each along the air's
  direction there, its length and colour its speed (the Air speed scale
  under the colour scale). The plane is level at a height over the top face
  (the plan view shows that one), or upright along x or along y at an
  offset from the board's middle.
"""
from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QVBoxLayout,
    QWidget,
)

from fyta.viewer.fypa_copies.widgets import (
    EyeButton,
    FillToggleButton,
    OverlayColorButton,
    TransparencyButton,
    _transparency_alpha,
)
from fyta.viewer.layers_panel import _row_item, style_list
from fyta.viewer.live_theme import themed_style

#: The project's viewer-settings key for this panel's state.
SURROUNDINGS_KEY = "surroundings"

AIR_REGION = "air_region"
GRAVITY = "gravity"
AIR_SLICE = "air_slice"
AIR_VELOCITY = "air_velocity"
#: (key, label, has a wire / solid choice)
ROWS: tuple[tuple[str, str, bool], ...] = ((AIR_REGION, "Air region", True),
                                           (GRAVITY, "Gravity", False),
                                           (AIR_SLICE, "Air slice", False),
                                           (AIR_VELOCITY, "Air velocity", False))
DEFAULT_COLOURS: dict[str, tuple[float, float, float]] = {
    AIR_REGION: (0.55, 0.80, 1.00),
    GRAVITY: (0.92, 0.92, 0.92),
    AIR_SLICE: (1.0, 1.0, 1.0),
    AIR_VELOCITY: (1.0, 1.0, 1.0)}
DEFAULT_SHOWN = {AIR_REGION: True, GRAVITY: True, AIR_SLICE: False, AIR_VELOCITY: False}
#: The air slice's height over the board's top face by default (mm).
DEFAULT_SLICE_MM = 5.0
#: The velocity arrows' planes (fyta.viewer.air_region_view.ARROW_PLANES),
#: as the row's choice names them.
ARROW_PLANE_NAMES = (("level", "Level"), ("along_x", "Upright, along x"),
                     ("along_y", "Upright, along y"))


@dataclass(frozen=True)
class SurroundStyle:
    shown: bool
    rgb: tuple[float, float, float]
    alpha: float = 1.0
    solid: bool = True
    #: The air slice's height over the top face (mm), and the velocity
    #: arrows' when their plane is level; unused by the others.
    height_mm: float = DEFAULT_SLICE_MM
    #: The velocity arrows' plane (:data:`ARROW_PLANE_NAMES`) and, upright,
    #: its offset from the board's middle (mm).
    plane: str = "level"
    offset_mm: float = 0.0


def default_styles() -> dict[str, SurroundStyle]:
    return {k: SurroundStyle(DEFAULT_SHOWN[k], DEFAULT_COLOURS[k]) for k, _l, _s in ROWS}


class SurroundingsPanel(QWidget):
    """The Surroundings rows; :meth:`styles` says how to draw each."""

    changed = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.list = QListWidget()
        self.list.setSelectionMode(QListWidget.SelectionMode.NoSelection)
        style_list(self.list)
        lay.addWidget(self.list)
        self.st: dict[str, dict] = {}
        self.reset_state()

    def reset_state(self) -> None:
        self.st = {k: {"shown": DEFAULT_SHOWN[k], "rgb": list(DEFAULT_COLOURS[k]),
                       "alpha_step": 0, "solid": True, "height_mm": DEFAULT_SLICE_MM,
                       "plane": "level", "offset_mm": 0.0}
                   for k, _l, _s in ROWS}
        self.rebuild()

    # --- persistence -------------------------------------------------------------

    def state(self) -> dict:
        return {k: dict(v) for k, v in self.st.items()}

    def set_state(self, d: dict | None) -> None:
        """Restore :meth:`state`; unknown keys and bad values are ignored."""
        for key, entry in (d or {}).items():
            if key not in self.st or not isinstance(entry, dict):
                continue
            cur = self.st[key]
            if isinstance(entry.get("shown"), bool):
                cur["shown"] = entry["shown"]
            if isinstance(entry.get("solid"), bool):
                cur["solid"] = entry["solid"]
            try:
                cur["alpha_step"] = int(entry.get("alpha_step", cur["alpha_step"]))
            except (TypeError, ValueError):
                pass
            for name, default in (("height_mm", DEFAULT_SLICE_MM), ("offset_mm", 0.0)):
                try:
                    h = float(entry.get(name, cur.get(name, default)))
                    if -1e4 < h < 1e4:
                        cur[name] = h
                except (TypeError, ValueError):
                    pass
            if entry.get("plane") in dict(ARROW_PLANE_NAMES):
                cur["plane"] = entry["plane"]
            try:
                rgb = entry.get("rgb")
                if rgb is not None:
                    cur["rgb"] = [float(rgb[0]), float(rgb[1]), float(rgb[2])]
            except (TypeError, ValueError, IndexError):
                pass
        self.rebuild()

    # --- rows --------------------------------------------------------------------

    def rebuild(self) -> None:
        self.list.clear()
        for key, label, fill in ROWS:
            _row_item(self.list, self._row(key, label, fill))
        total = 0
        for i in range(self.list.count()):
            item = self.list.item(i)
            row = self.list.itemWidget(item)
            row.ensurePolished()
            item.setSizeHint(row.sizeHint())
            total += row.sizeHint().height()
        self.list.setFixedHeight(total + 2 * self.list.frameWidth() + 6)

    def _row(self, key: str, label: str, fill: bool) -> QWidget:
        sub = self.st[key]
        w = QWidget()
        h = QHBoxLayout(w)
        h.setContentsMargins(2, 1, 6, 1)
        h.setSpacing(4)
        what = label.lower()
        eye = EyeButton(visible=bool(sub["shown"]), tip_show=f"Show the {what}",
                        tip_hide=f"Hide the {what}")
        eye.toggled_visible.connect(lambda on: self._set(key, "shown", bool(on)))
        h.addWidget(eye)
        colour = OverlayColorButton(rgb=tuple(sub["rgb"]))
        colour.setToolTip(f"Colour of the {what}")
        colour.colorChanged.connect(lambda rgb: self._set(key, "rgb", list(rgb)))
        h.addWidget(colour)
        name = QLabel(label)
        themed_style(name, lambda t: f"QLabel {{ color: {t['fg']}; }}")
        h.addWidget(name)
        if key == AIR_SLICE:
            colour.hide()                      # coloured by temperature
            from fyta import display_units as du
            from fyta.viewer.unit_widgets import UnitSpinBox
            hb = UnitSpinBox(du.LENGTH, -1000.0, 1000.0, 1.0, 1)
            hb.setValue(float(sub.get("height_mm", DEFAULT_SLICE_MM)))
            hb.setToolTip("The slice's height over the board's top face (negative: under "
                          "the bottom face). After a run with solved air, in 3D")
            hb.setKeyboardTracking(False)
            hb.valueChanged.connect(lambda v: self._set(key, "height_mm", float(v)))
            self.slice_height = hb
            h.addWidget(hb)
        if key == AIR_VELOCITY:
            colour.hide()                      # coloured by speed
            self._velocity_controls(h, sub)
        h.addStretch(1)
        if key != AIR_VELOCITY:                # (lines: no transparency)
            tr = TransparencyButton(step=int(sub.get("alpha_step", 0) or 0))
            tr.toggled_transparency.connect(lambda s: self._set(key, "alpha_step", int(s)))
            h.addWidget(tr)
        if fill:
            f = FillToggleButton(solid=bool(sub.get("solid", True)))
            f.setToolTip("Wire: the region's edges only. Solid: its faces shaded faintly "
                         "too (3D)")
            f.toggled_fill.connect(lambda s: self._set(key, "solid", bool(s)))
            h.addWidget(f)
        return w

    def _velocity_controls(self, h: QHBoxLayout, sub: dict) -> None:
        """The arrows' plane and where it is: a level plane's height over
        the top face, an upright one's offset from the board's middle."""
        from fyta import display_units as du
        from fyta.viewer.unit_widgets import UnitSpinBox
        pick = QComboBox()
        for data, label in ARROW_PLANE_NAMES:
            pick.addItem(label, data)
        pick.setCurrentIndex(max(pick.findData(sub.get("plane", "level")), 0))
        pick.setToolTip("The plane the arrows are on: level, or upright along x or along y "
                        "(3D; the plan view shows the level plane)")
        at = UnitSpinBox(du.LENGTH, -1000.0, 1000.0, 1.0, 1)
        at.setKeyboardTracking(False)

        def show_at() -> None:
            level = pick.currentData() == "level"
            at.blockSignals(True)
            at.setValue(float(sub.get("height_mm" if level else "offset_mm",
                                      DEFAULT_SLICE_MM if level else 0.0)))
            at.blockSignals(False)
            at.setToolTip("The level plane's height over the board's top face (negative: "
                          "under the bottom face)" if level else
                          "The upright plane's offset from the board's middle (across it)")

        def on_pick(_i: int) -> None:
            sub["plane"] = str(pick.currentData())
            show_at()
            self.changed.emit()

        def on_at(v: float) -> None:
            self._set(AIR_VELOCITY, "height_mm" if pick.currentData() == "level"
                      else "offset_mm", float(v))

        show_at()
        pick.currentIndexChanged.connect(on_pick)
        at.valueChanged.connect(on_at)
        self.velocity_plane, self.velocity_at = pick, at
        h.addWidget(pick)
        h.addWidget(at)

    def _set(self, key: str, k: str, v) -> None:
        self.st[key][k] = v
        self.changed.emit()

    # --- what to draw ------------------------------------------------------------

    def styles(self) -> dict[str, SurroundStyle]:
        return {k: SurroundStyle(bool(v["shown"]), (float(v["rgb"][0]), float(v["rgb"][1]),
                                                    float(v["rgb"][2])),
                                 _transparency_alpha(int(v.get("alpha_step", 0) or 0)),
                                 bool(v.get("solid", True)),
                                 float(v.get("height_mm", DEFAULT_SLICE_MM)),
                                 str(v.get("plane", "level")),
                                 float(v.get("offset_mm", 0.0)))
                for k, v in self.st.items()}
