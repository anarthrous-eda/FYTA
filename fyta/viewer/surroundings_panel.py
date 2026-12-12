"""The sidebar's Surroundings control: what is round the board rather than
on it. A row per item with an eye, a colour swatch, its name, transparency
and (the air region) wire / solid, as the Board Features rows.

* **Air region** (:mod:`fyta.cfd.region`): the box of air round the board,
  the enclosure's inside or, in open air, how far round the board the air
  is solved. Solid draws its faces faintly in 3D; the edges always.
* **Gravity**: an arrow beside the region pointing down (3D; in the plan
  view only for a vertical board, whose "down" lies in it).
"""
from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QListWidget, QVBoxLayout, QWidget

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
#: (key, label, has a wire / solid choice)
ROWS: tuple[tuple[str, str, bool], ...] = ((AIR_REGION, "Air region", True),
                                           (GRAVITY, "Gravity", False))
DEFAULT_COLOURS: dict[str, tuple[float, float, float]] = {
    AIR_REGION: (0.55, 0.80, 1.00),
    GRAVITY: (0.92, 0.92, 0.92)}
DEFAULT_SHOWN = {AIR_REGION: True, GRAVITY: True}


@dataclass(frozen=True)
class SurroundStyle:
    shown: bool
    rgb: tuple[float, float, float]
    alpha: float = 1.0
    solid: bool = True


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
                       "alpha_step": 0, "solid": True} for k, _l, _s in ROWS}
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
        h.addStretch(1)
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

    def _set(self, key: str, k: str, v) -> None:
        self.st[key][k] = v
        self.changed.emit()

    # --- what to draw ------------------------------------------------------------

    def styles(self) -> dict[str, SurroundStyle]:
        return {k: SurroundStyle(bool(v["shown"]), (float(v["rgb"][0]), float(v["rgb"][1]),
                                                    float(v["rgb"][2])),
                                 _transparency_alpha(int(v.get("alpha_step", 0) or 0)),
                                 bool(v.get("solid", True)))
                for k, v in self.st.items()}
