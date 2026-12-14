"""The view toolbar: a row of icon buttons pinned to the top centre of the
board view, for the view switches used most.

It holds no state of its own. Each button mirrors a window action (the
View menu's 3D View, Realistic Board, Part Bodies in 3D and Orthographic 3D)
or the sidebar's Relief list, so a button, the menu entry and the hotkey
always agree. The buttons shown depend on the view: in 2D the 2D / 3D switch
and the board's style (layers or realistic); in 3D also relief, part bodies
and projection, which have no meaning in 2D.
Relief is shown only once a solve has run: it raises the board by its
heatmap, and before a run there is none.

A button shows which of its modes is current, not an on or off: every icon
is drawn in the one colour, each mode has its own icon, and a row of pips
under it (one per mode) has the current one lit.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QAbstractButton, QHBoxLayout, QWidget

#: Gap between the buttons, and from the view's top edge.
_GAP = 4
_TOP = 8

#: A button's size, the icon's side, the gap to its pips, a pip's diameter
#: and the gap between pips (px).
_W, _H = 38, 42
_ICON = 20
_ICON_GAP = 5
_PIP = 4
_PIP_GAP = 3

#: The colours, the same in both themes as the board view is dark in either:
#: the icons, the scrim behind a button (at rest, and under the cursor), the
#: current mode's pip and the other pips.
_INK = QColor("#d8dee9")
_SCRIM = QColor(24, 26, 31, 153)
_SCRIM_HOVER = QColor(24, 26, 31, 225)
_PIP_ON = QColor("#9cc3ff")
_PIP_OFF = QColor(216, 222, 233, 77)

_RELIEF_NAMES = ("off", "per layer", "ignoring layers")

#: Draws one icon with *painter*, on a 40 unit square, in the colour given.
#: The painter comes with the icon pen set and no brush.
IconDraw = Callable[[QPainter, QColor], None]


def _peak(base: float, top: float) -> QPainterPath:
    """A bell curve across the icon, from *base* up to *top* and back."""
    path = QPainterPath(QPointF(4, base))
    path.cubicTo(QPointF(12, base), QPointF(15, top), QPointF(20, top))
    path.cubicTo(QPointF(25, top), QPointF(28, base), QPointF(36, base))
    return path


def _board(p: QPainter) -> None:
    """A board seen at an angle, for a part body to stand on."""
    p.drawPolygon(QPolygonF([QPointF(4, 29), QPointF(14, 22), QPointF(36, 22),
                             QPointF(26, 29)]))


def _screen(p: QPainter) -> None:
    """The screen that sight lines meet, on edge."""
    p.drawRect(QRectF(26, 8, 8, 24))


def draw_view2d(p: QPainter, _tint: QColor) -> None:
    """A flat sheet: the 2D view."""
    p.drawRect(QRectF(8, 9, 24, 22))


def draw_view3d(p: QPainter, _tint: QColor) -> None:
    """A wire cube: the 3D view."""
    front = QRectF(7, 14, 19, 19)
    p.drawRect(front)
    back = front.translated(QPointF(8, -7))
    p.drawLine(front.topLeft(), back.topLeft())
    p.drawLine(front.topRight(), back.topRight())
    p.drawLine(front.bottomRight(), back.bottomRight())
    p.drawLine(back.topLeft(), back.topRight())
    p.drawLine(back.topRight(), back.bottomRight())


def draw_style_layers(p: QPainter, _tint: QColor) -> None:
    """Three sheets offset from one another: the board's layers, each in its
    own colour."""
    for i in range(3):
        o = 6 * i
        p.drawPolygon(QPolygonF([QPointF(6 + o, 30 - o), QPointF(14 + o, 24 - o),
                                 QPointF(28 + o, 24 - o), QPointF(20 + o, 30 - o)]))


def draw_style_realistic(p: QPainter, tint: QColor) -> None:
    """A board with a pad row and a trace: the board as made."""
    p.drawRoundedRect(QRectF(5, 9, 30, 22), 3, 3)
    p.setBrush(tint)
    for x in (10, 16, 22, 28):
        p.drawRect(QRectF(x - 1.6, 12, 3.2, 4.5))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawPolyline(QPolygonF([QPointF(10, 17), QPointF(10, 23), QPointF(17, 27),
                              QPointF(30, 27)]))


def draw_relief_off(p: QPainter, _tint: QColor) -> None:
    """Two flat layers: no relief."""
    p.drawLine(QPointF(4, 14), QPointF(36, 14))
    p.drawLine(QPointF(4, 30), QPointF(36, 30))


def draw_relief_per_layer(p: QPainter, _tint: QColor) -> None:
    """Two layers, each raised from its own plane."""
    p.drawPath(_peak(18, 6))
    p.drawPath(_peak(34, 22))


def draw_relief_ignoring_layers(p: QPainter, _tint: QColor) -> None:
    """One tall peak over a single base line: every layer raised from one base."""
    p.drawPath(_peak(29, 6))
    p.drawLine(QPointF(4, 34), QPointF(36, 34))


def draw_bodies_hidden(p: QPainter, _tint: QColor) -> None:
    """The board with a part's outline dashed: part bodies hidden."""
    _board(p)
    pen = QPen(p.pen())
    pen.setDashPattern([0.8, 1.9])        # in pen widths
    p.setPen(pen)
    p.drawPolyline(QPolygonF([QPointF(13, 24), QPointF(13, 13), QPointF(23, 13),
                              QPointF(23, 24)]))
    p.drawPolyline(QPolygonF([QPointF(13, 13), QPointF(17, 9), QPointF(27, 9),
                              QPointF(23, 13)]))
    p.drawLine(QPointF(27, 9), QPointF(27, 21))


def draw_bodies_shown(p: QPainter, tint: QColor) -> None:
    """The board with a filled part standing on it: part bodies shown."""
    _board(p)
    p.setBrush(tint)
    # The part: a box whose foot sits on the board.
    p.drawPolygon(QPolygonF([QPointF(13, 25), QPointF(13, 13), QPointF(23, 13),
                             QPointF(23, 25)]))
    p.drawPolygon(QPolygonF([QPointF(13, 13), QPointF(17, 9), QPointF(27, 9),
                             QPointF(23, 13)]))
    p.drawPolygon(QPolygonF([QPointF(23, 13), QPointF(27, 9), QPointF(27, 21),
                             QPointF(23, 25)]))


def draw_perspective(p: QPainter, _tint: QColor) -> None:
    """Sight lines from one eye point fanning out to a screen: perspective."""
    _screen(p)
    for y in (12, 20, 28):
        p.drawLine(QPointF(5, 20), QPointF(22, y))


def draw_orthographic(p: QPainter, _tint: QColor) -> None:
    """Parallel sight lines meeting a screen: orthographic projection."""
    _screen(p)
    for y in (12, 20, 28):
        p.drawLine(QPointF(5, y), QPointF(22, y))


class ModeButton(QAbstractButton):
    """A button for a control with a few modes, one icon per mode.

    It draws the current mode's icon over a row of pips, one per mode, with
    the current one lit. ``state`` is the current mode's index; a click does
    not change it (the toolbar sets it from the window)."""

    def __init__(self, parent: QWidget, icons: Sequence[IconDraw]) -> None:
        super().__init__(parent)
        self._icons = tuple(icons)
        self.state = 0
        self.setFixedSize(_W, _H)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover)     # repaint on enter / leave

    def set_state(self, state: int) -> None:
        state = max(0, min(int(state), len(self._icons) - 1))
        if state != self.state:
            self.state = state
            self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802 (Qt override)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(_SCRIM_HOVER if self.isDown() or self.underMouse() else _SCRIM)
        p.drawRoundedRect(QRectF(self.rect()), 8, 8)

        top = (_H - _ICON - _ICON_GAP - _PIP) / 2
        p.save()
        p.translate((_W - _ICON) / 2, top)
        p.scale(_ICON / 40, _ICON / 40)
        pen = QPen(_INK, 2.6)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        self._icons[self.state](p, _INK)
        p.restore()

        n = len(self._icons)
        x = (_W - n * _PIP - (n - 1) * _PIP_GAP) / 2
        y = top + _ICON + _ICON_GAP
        p.setPen(Qt.PenStyle.NoPen)
        for i in range(n):
            p.setBrush(_PIP_ON if i == self.state else _PIP_OFF)
            p.drawEllipse(QRectF(x + i * (_PIP + _PIP_GAP), y, _PIP, _PIP))
        p.end()


class ViewToolbar(QWidget):
    """The icon row over the board view of *window* (a :class:`FytaWindow`)."""

    def __init__(self, window) -> None:
        super().__init__(window.view.viewer)
        self.win = window
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(_GAP)

        def button(*icons: IconDraw) -> ModeButton:
            b = ModeButton(self, icons)
            row.addWidget(b)
            return b

        # Each button's icons are in the order of its modes (its state).
        self.view3d_btn = button(draw_view2d, draw_view3d)
        self.style_btn = button(draw_style_layers, draw_style_realistic)
        self.relief_btn = button(draw_relief_off, draw_relief_per_layer,
                                 draw_relief_ignoring_layers)
        self.bodies_btn = button(draw_bodies_hidden, draw_bodies_shown)
        self.ortho_btn = button(draw_perspective, draw_orthographic)

        # Click: drive the action / list. The buttons' states follow them
        # back (sync), so a click never leaves a button out of step.
        self.view3d_btn.clicked.connect(lambda _on: window.view3d_act.toggle())
        self.style_btn.clicked.connect(lambda _on: window.realistic_act.toggle())
        self.bodies_btn.clicked.connect(lambda _on: window.bodies_act.toggle())
        self.ortho_btn.clicked.connect(lambda _on: window.ortho_act.toggle())
        self.relief_btn.clicked.connect(lambda _on: self._cycle_relief())
        window.view3d_act.toggled.connect(lambda _on: self.sync())
        window.realistic_act.toggled.connect(lambda _on: self.sync())
        window.bodies_act.toggled.connect(lambda _on: self.sync())
        window.ortho_act.toggled.connect(lambda _on: self.sync())
        window.relief_combo.currentIndexChanged.connect(lambda _i: self.sync())
        self.sync()

    def _cycle_relief(self) -> None:
        """As Z: Off, Per layer, Ignoring layers in turn."""
        self.win._hotkey_toggle_relief()
        self.sync()

    def sync(self) -> None:
        """States and tooltips from the window's state; in 2D only the
        2D / 3D switch, in 3D the 3D-only buttons as well. Relief only once
        there are results: before a run the board has no heatmap to raise."""
        w = self.win
        in_3d = w.view3d_act.isChecked()
        solved = getattr(w, "analysis", None) is not None
        bodies = w.bodies_act.isChecked()
        ortho = w.ortho_act.isChecked()
        relief = max(0, w.relief_combo.currentIndex())
        realistic = w.realistic_act.isChecked()
        self.view3d_btn.set_state(int(in_3d))
        self.style_btn.set_state(int(realistic))
        self.relief_btn.set_state(relief)
        self.bodies_btn.set_state(int(bodies))
        self.ortho_btn.set_state(int(ortho))
        self.view3d_btn.setToolTip(
            f"View (2 / 3): {'3D' if in_3d else '2D'}. Click for {'2D' if in_3d else '3D'}. "
            "3D shows every layer stacked and pulled apart.")
        self.style_btn.setToolTip(
            f"Board style (R): {'realistic' if realistic else 'layers'}. Click for "
            + ("the layers, each in its own colour." if realistic else
               "the realistic board: solder mask, bare copper in its finish, silkscreen "
               "and holes, as it is made.")
            + " The realistic board shows before a run and in the Copper view.")
        self.relief_btn.setToolTip(
            f"Relief (Z): {_RELIEF_NAMES[min(relief, 2)]}. Click for the next: Off, Per layer, "
            "Ignoring layers. Raises the board by its heatmap value, so a hotspot is a peak.")
        self.bodies_btn.setToolTip(
            f"Part bodies in 3D (Shift+Z): {'shown' if bodies else 'hidden'}. Click to "
            f"{'hide' if bodies else 'show'} the parts' bodies, coloured by their temperature "
            "(grey before a run).")
        self.ortho_btn.setToolTip(
            f"Projection: {'orthographic' if ortho else 'perspective'}. Click for "
            f"{'perspective' if ortho else 'orthographic'}, which "
            + ("shrinks sizes with distance, as the eye sees them." if ortho else
               "has no perspective, so sizes don't shrink with distance and side views "
               "read as true elevations."))
        self.relief_btn.setVisible(in_3d and solved)
        self.bodies_btn.setVisible(in_3d)
        self.ortho_btn.setVisible(in_3d)
        self.position()

    def position(self) -> None:
        """Centred along the top of the board view, clear of the editor's
        panel when it is open."""
        v = self.parentWidget()
        if v is None:
            return
        self.adjustSize()
        width = v.width()
        editor = getattr(self.win, "editor", None)
        if editor is not None and editor.panel.isVisible():
            width -= editor.panel.width()
        self.move(max(0, (width - self.width()) // 2), _TOP)
        self.raise_()
