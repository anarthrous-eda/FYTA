"""The snap grid for drawing on the board by hand in editor mode.

Its points are whole multiples of the spacing from the board origin (0 mm,
0 mm), the origin every coordinate shown is measured from. While it is on,
a part drawn with Place Part has its corners on grid points, and a placed
part dragged moves in whole grid steps (so one on the grid stays on it, and
one placed off it by typed values keeps its offset). Holding Ctrl suspends
it for as long as it is held, as in Altium.

The spacing is kept in mm whatever units are shown; the presets offered are
round values in the shown units (0.1 ... 5 mm, or 5 ... 100 mil). The grid's
on/off and its spacing are app preferences (:mod:`fyta.viewer.prefs`), in
exported settings too.

:class:`SnapGrid` is the grid alone (no Qt), :class:`GridControl` the grid
with its saved state, its menu (Ctrl+G) and a change signal, for any tool
that draws on the board: Place Part now, others (an enclosure, the air)
later.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from PySide6.QtCore import QObject, QPoint, Qt, Signal
from PySide6.QtGui import QAction, QActionGroup
from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QMenu,
    QWidget,
    QWidgetAction,
)

from fyta import display_units as du
from fyta.viewer.plain_text import plain

#: The spacing a new install starts with.
DEFAULT_PITCH_MM = 1.0
#: The finest and coarsest spacing taken.
MIN_PITCH_MM = 0.01
MAX_PITCH_MM = 100.0
#: Round spacings offered, in the shown units.
METRIC_PRESETS_MM = (0.1, 0.25, 0.5, 1.0, 2.0, 2.5, 5.0)
IMPERIAL_PRESETS_MIL = (5.0, 10.0, 25.0, 50.0, 100.0)


def valid_pitch(pitch_mm: float) -> bool:
    """*pitch_mm* is a spacing the grid takes."""
    return (isinstance(pitch_mm, (int, float)) and math.isfinite(pitch_mm)
            and MIN_PITCH_MM - 1e-12 <= pitch_mm <= MAX_PITCH_MM + 1e-12)


def presets_mm() -> list[float]:
    """The spacings offered, in mm, for the units shown now."""
    if du.current().distance == du.IMPERIAL:
        return [du.from_display(v, du.LENGTH) for v in IMPERIAL_PRESETS_MIL]
    return list(METRIC_PRESETS_MM)


def describe_pitch(pitch_mm: float) -> str:
    """A spacing in the shown units: ``"1 mm"``, ``"50 mil"``."""
    return du.fmt_g(pitch_mm, du.LENGTH)


def snap_suspended() -> bool:
    """Ctrl is held: draw and move freely for now."""
    app = QApplication.instance()
    if app is None:
        return False
    return bool(QApplication.keyboardModifiers() & Qt.KeyboardModifier.ControlModifier)


def _clean(v: float) -> float:
    """A multiple of the spacing without float noise (0.30000000000000004)."""
    return round(v, 9) + 0.0      # + 0.0: no -0.0


@dataclass
class SnapGrid:
    """A square grid of *pitch_mm* from *origin*; *on* says whether it
    snaps. Neither method looks at *on* or at Ctrl: the caller does
    (:meth:`GridControl.active`)."""
    pitch_mm: float = DEFAULT_PITCH_MM
    on: bool = True
    origin: tuple[float, float] = (0.0, 0.0)

    def snap(self, x: float, y: float) -> tuple[float, float]:
        """The grid point nearest (*x*, *y*)."""
        p = self.pitch_mm
        ox, oy = self.origin
        return (_clean(ox + round((x - ox) / p) * p),
                _clean(oy + round((y - oy) / p) * p))

    def snap_step(self, dx: float, dy: float) -> tuple[float, float]:
        """A move (*dx*, *dy*) rounded to whole grid steps."""
        p = self.pitch_mm
        return _clean(round(dx / p) * p), _clean(round(dy / p) * p)


class GridControl(QObject):
    """The app's snap grid, read from the preferences, with its Ctrl+G
    menu. :attr:`changed` follows any change to it, from here or
    :meth:`reload` (settings imported)."""

    changed = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        from fyta.viewer.prefs import load_grid_pitch_mm, load_snap_grid
        self.grid = SnapGrid(load_grid_pitch_mm(), load_snap_grid())

    # --- state ----------------------------------------------------------------------

    @property
    def on(self) -> bool:
        return self.grid.on

    @property
    def pitch_mm(self) -> float:
        return self.grid.pitch_mm

    def active(self) -> bool:
        """It snaps now: on, and Ctrl not held."""
        return self.grid.on and not snap_suspended()

    def snap(self, x: float, y: float) -> tuple[float, float]:
        """(*x*, *y*) on the grid while it snaps; as given otherwise."""
        return self.grid.snap(x, y) if self.active() else (x, y)

    def snap_step(self, dx: float, dy: float) -> tuple[float, float]:
        """A move in whole grid steps while it snaps; as given otherwise."""
        return self.grid.snap_step(dx, dy) if self.active() else (dx, dy)

    def set_on(self, on: bool) -> None:
        on = bool(on)
        if on == self.grid.on:
            return
        from fyta.viewer.prefs import save_snap_grid
        self.grid.on = on
        save_snap_grid(on)
        self.changed.emit()

    def set_pitch(self, pitch_mm: float) -> bool:
        """Take *pitch_mm* as the spacing (False: out of range, unchanged)."""
        if not valid_pitch(pitch_mm):
            return False
        pitch_mm = float(pitch_mm)
        if pitch_mm != self.grid.pitch_mm:
            from fyta.viewer.prefs import save_grid_pitch_mm
            self.grid.pitch_mm = pitch_mm
            save_grid_pitch_mm(pitch_mm)
            self.changed.emit()
        return True

    def choose(self, pitch_mm: float) -> bool:
        """A spacing picked from the menu: taken, and snapping turned on
        (False: out of range, nothing changed)."""
        if not self.set_pitch(pitch_mm):
            return False
        self.set_on(True)
        return True

    def reload(self) -> None:
        """Read the preferences again (Import Settings changed them)."""
        from fyta.viewer.prefs import load_grid_pitch_mm, load_snap_grid
        new = (load_grid_pitch_mm(), load_snap_grid())
        if new != (self.grid.pitch_mm, self.grid.on):
            self.grid.pitch_mm, self.grid.on = new
            self.changed.emit()

    def status(self) -> str:
        """In words, for a readout: ``"Grid 1 mm"``, ``"Grid off"``,
        ``"Grid 1 mm: free while Ctrl is held"``."""
        if not self.grid.on:
            return "Grid off"
        text = f"Grid {describe_pitch(self.grid.pitch_mm)}"
        return text + (": free while Ctrl is held" if snap_suspended() else "")

    # --- the Ctrl+G menu ------------------------------------------------------------

    def menu(self, parent: QWidget | None = None) -> QMenu:
        """The grid's menu: snap on or off, the preset spacings in the shown
        units, and a field for any other spacing (Enter takes it)."""
        from fyta.viewer.unit_widgets import UnitLineEdit
        m = QMenu(parent)
        m.setObjectName("snapGridMenu")
        m.setToolTipsVisible(True)
        title = m.addAction("Placement grid")
        title.setEnabled(False)
        snap = m.addAction("Snap to Grid")
        snap.setCheckable(True)
        snap.setChecked(self.grid.on)
        snap.setToolTip("Corners of a part drawn, and moves of a placed part, go to the grid. "
                        "Hold Ctrl to place freely.")
        snap.toggled.connect(self.set_on)
        m.addSeparator()
        group = QActionGroup(m)
        group.setExclusive(True)
        for p in presets_mm():
            act = QAction(describe_pitch(p), m)
            act.setCheckable(True)
            act.setChecked(math.isclose(p, self.grid.pitch_mm, rel_tol=1e-6))
            act.setData(p)
            act.triggered.connect(lambda _=False, v=p: self.choose(v))
            group.addAction(act)
            m.addAction(act)
        # Any other spacing, typed (a unit may follow: "0.635 mm", "20mil").
        row = QWidget(m)
        lay = QHBoxLayout(row)
        lay.setContentsMargins(12, 2, 8, 2)
        lay.addWidget(QLabel("Other:", row))
        field = UnitLineEdit(du.LENGTH, "{unit}", row)
        field.setObjectName("snapGridOther")
        field.setFixedWidth(90)
        field.setToolTip(plain(f"Any spacing from {describe_pitch(MIN_PITCH_MM)} to "
                         f"{describe_pitch(MAX_PITCH_MM)}; Enter to use it"))
        if not any(math.isclose(p, self.grid.pitch_mm, rel_tol=1e-6) for p in presets_mm()):
            field.set_si(self.grid.pitch_mm)
        lay.addWidget(field)
        wa = QWidgetAction(m)
        wa.setDefaultWidget(row)
        m.addAction(wa)

        def take() -> None:
            v = field.si_or_none()
            if v is not None and self.choose(v):
                m.close()
            else:
                field.setStyleSheet("QLineEdit { border: 1px solid #e05050; }")
                if v is not None:
                    from fyta.viewer.input_limits import show_notice
                    show_notice(field, f"Maximum is {describe_pitch(MAX_PITCH_MM)}."
                                if v > MAX_PITCH_MM else
                                f"Minimum is {describe_pitch(MIN_PITCH_MM)}.")
        field.returnPressed.connect(take)
        return m

    def popup(self, at: QPoint, parent: QWidget | None = None) -> QMenu:
        """Open :meth:`menu` at the global point *at* (not blocking)."""
        m = self.menu(parent)
        m.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        m.popup(at)
        return m
