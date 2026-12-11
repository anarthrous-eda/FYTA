"""The view toolbar: a row of icon buttons pinned to the top centre of the
board view, for the view toggles used most.

It holds no state of its own. Each button mirrors a window action (the
View menu's 3D View, Part Bodies in 3D and Orthographic 3D) or the
sidebar's Relief list, so a button, the menu entry and the hotkey always
agree. The buttons shown depend on the view: in 2D only the 2D / 3D toggle;
in 3D also relief, part bodies and orthographic, which have no meaning in 2D.
"""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import QHBoxLayout, QToolButton, QWidget

from fyta.viewer.live_theme import themed_style
from fyta.viewer.part_editor import _BTN, _BTN_QSS

#: Gap between the buttons, and from the view's top edge.
_GAP = 6
_TOP = 8

#: Tints for an icon on an unchecked (light on dark) and checked (dark on
#: the accent) button, as the editor's buttons use.
_TINTS = (("#d8dee9", QIcon.State.Off), ("#1d2128", QIcon.State.On))

_RELIEF_NAMES = ("off", "per layer", "ignoring layers")


def _icon(draw) -> QIcon:
    """An icon drawn by *draw(painter, tint)* on a 40 px square, in both tints."""
    icon = QIcon()
    for tint, state in _TINTS:
        pm = QPixmap(40, 40)
        pm.fill(Qt.GlobalColor.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        pen = QPen(QColor(tint), 2.6)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        draw(p, QColor(tint))
        p.end()
        icon.addPixmap(pm, QIcon.Mode.Normal, state)
    return icon


def view3d_icon() -> QIcon:
    """A wire cube: the 3D view."""
    def draw(p: QPainter, _tint: QColor) -> None:
        front = QRectF(7, 14, 19, 19)
        p.drawRect(front)
        d = QPointF(8, -7)
        back = front.translated(d)
        p.drawLine(front.topLeft(), back.topLeft())
        p.drawLine(front.topRight(), back.topRight())
        p.drawLine(front.bottomRight(), back.bottomRight())
        p.drawLine(back.topLeft(), back.topRight())
        p.drawLine(back.topRight(), back.bottomRight())
    return _icon(draw)


def bodies_icon() -> QIcon:
    """A board seen at an angle with a filled part standing on it: part bodies."""
    def draw(p: QPainter, tint: QColor) -> None:
        p.drawPolygon(QPolygonF([QPointF(4, 29), QPointF(14, 22), QPointF(36, 22),
                                 QPointF(26, 29)]))
        p.setBrush(tint)
        # The part: a box whose foot sits on the board.
        p.drawPolygon(QPolygonF([QPointF(13, 25), QPointF(13, 13), QPointF(23, 13),
                                 QPointF(23, 25)]))
        p.drawPolygon(QPolygonF([QPointF(13, 13), QPointF(17, 9), QPointF(27, 9),
                                 QPointF(23, 13)]))
        p.drawPolygon(QPolygonF([QPointF(23, 13), QPointF(27, 9), QPointF(27, 21),
                                 QPointF(23, 25)]))
    return _icon(draw)


def relief_icon() -> QIcon:
    """A peak over a base line: the board raised by its heatmap."""
    def draw(p: QPainter, _tint: QColor) -> None:
        path = QPainterPath(QPointF(4, 30))
        path.cubicTo(QPointF(12, 30), QPointF(15, 8), QPointF(20, 8))
        path.cubicTo(QPointF(25, 8), QPointF(28, 30), QPointF(36, 30))
        p.drawPath(path)
        p.drawLine(QPointF(4, 34), QPointF(36, 34))
    return _icon(draw)


def ortho_icon() -> QIcon:
    """Parallel sight lines meeting a screen: orthographic projection."""
    def draw(p: QPainter, _tint: QColor) -> None:
        p.drawRect(QRectF(26, 8, 8, 24))
        for y in (12, 20, 28):
            p.drawLine(QPointF(5, y), QPointF(22, y))
    return _icon(draw)


class ViewToolbar(QWidget):
    """The icon row over the board view of *window* (a :class:`FytaWindow`)."""

    def __init__(self, window) -> None:
        super().__init__(window.view.viewer)
        self.win = window
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        def qss(t: dict[str, str]) -> str:
            return _BTN_QSS % {"border": t["border"], "bg": t["bg"], "hover": t["border"],
                               "accent": "#9cc3ff"}
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(_GAP)

        def button(icon: QIcon) -> QToolButton:
            b = QToolButton(self)
            b.setCheckable(True)
            b.setIcon(icon)
            b.setIconSize(QSize(20, 20))
            b.setFixedSize(_BTN, _BTN)
            themed_style(b, qss)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            row.addWidget(b)
            return b

        self.view3d_btn = button(view3d_icon())
        self.view3d_btn.setToolTip("3D view (2 / 3): every layer stacked and pulled apart")
        self.relief_btn = button(relief_icon())
        self.bodies_btn = button(bodies_icon())
        self.bodies_btn.setToolTip("Part bodies in 3D (Shift+Z): the parts' bodies, coloured "
                                   "by their temperature (grey before a run)")
        self.ortho_btn = button(ortho_icon())
        self.ortho_btn.setToolTip("Orthographic 3D: no perspective, so sizes don't shrink with "
                                  "distance and side views read as true elevations")

        # Click: drive the action / list. The buttons' checked state follows
        # them back (sync), so a click never leaves a button out of step.
        self.view3d_btn.clicked.connect(lambda on: window.view3d_act.setChecked(on))
        self.bodies_btn.clicked.connect(lambda on: window.bodies_act.setChecked(on))
        self.ortho_btn.clicked.connect(lambda on: window.ortho_act.setChecked(on))
        self.relief_btn.clicked.connect(lambda _on: self._cycle_relief())
        window.view3d_act.toggled.connect(lambda _on: self.sync())
        window.bodies_act.toggled.connect(lambda _on: self.sync())
        window.ortho_act.toggled.connect(lambda _on: self.sync())
        window.relief_combo.currentIndexChanged.connect(lambda _i: self.sync())
        self.sync()

    def _cycle_relief(self) -> None:
        """As Z: Off, Per layer, Ignoring layers in turn."""
        self.win._hotkey_toggle_relief()
        self.sync()

    def sync(self) -> None:
        """Checked states and tooltips from the window's state; in 2D only the
        2D / 3D toggle, in 3D the 3D-only buttons as well."""
        w = self.win
        in_3d = w.view3d_act.isChecked()
        relief = w.relief_combo.currentIndex()
        self.view3d_btn.setChecked(in_3d)
        self.bodies_btn.setChecked(w.bodies_act.isChecked())
        self.ortho_btn.setChecked(w.ortho_act.isChecked())
        self.relief_btn.setChecked(relief != 0)
        self.relief_btn.setToolTip(
            f"Relief (Z): {_RELIEF_NAMES[relief]}. Click for the next: Off, Per layer, "
            "Ignoring layers. Raises the board by its heatmap value, so a hotspot is a peak.")
        self.relief_btn.setVisible(in_3d)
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
