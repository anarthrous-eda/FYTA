"""The air model chip, beside Run at the right-hand end of the tab row.

An icon for the air model the next run will use, since the two differ so much
in what they solve and how long they take: equal arrows rising off a board
face for the correlations (one coefficient for the face), air curving over a
part on the board for solved air (CFD). Both are drawn as the board view's
buttons are (:mod:`fyta.viewer.view_toolbar`): line glyphs on a 40 unit
square, in the one ink.

A click drops the same choice the Analysis menu has, each with its icon and
its name, and "Air model settings…" for the grid and turbulence on the
Conditions tab. The tooltip names the model. When a 3D model around the board
will make a run use the correlations though solved air is set, the icon
carries a warning triangle and the tooltip says so (the Checklist has it too).
"""
from __future__ import annotations

import math

from PySide6.QtCore import QEvent, QPointF, QRect, QRectF, QSize, Qt
from PySide6.QtGui import (
    QColor,
    QIcon,
    QPainter,
    QPainterPath,
    QPalette,
    QPen,
    QPixmap,
    QPolygonF,
)
from PySide6.QtWidgets import (
    QMenu,
    QStyle,
    QStyleOptionToolButton,
    QStylePainter,
    QToolButton,
    QWidget,
)

from fyta.cfd.quality import AIR_QUALITIES
from fyta.settings import AIR_MODEL_LABELS
from fyta.viewer.plain_text import plain

#: The icon's side on the chip and in the menu (px), as the board view's buttons.
ICON_PX = 20
#: The chip's layout (px): the margin each side, the gap between the icon and
#: the drop-down chevron, and the chevron's width.
_PAD = 7
_GAP = 6
_MARK_W = 7
#: The warning triangle's fill (a run that will use the correlations instead).
WARN_AMBER = "#f5a100"


def _arrow_head(p: QPainter, tip: QPointF, dx: float, dy: float, size: float = 4.0) -> None:
    """A V at *tip* for a line arriving in the direction (dx, dy)."""
    n = math.hypot(dx, dy) or 1.0
    ux, uy = dx / n, dy / n
    px, py = -uy, ux
    a = QPointF(tip.x() - ux * size + px * size * 0.8, tip.y() - uy * size + py * size * 0.8)
    b = QPointF(tip.x() - ux * size - px * size * 0.8, tip.y() - uy * size - py * size * 0.8)
    p.drawPolyline(QPolygonF([a, tip, b]))


def draw_correlations(p: QPainter, _tint: QColor) -> None:
    """Equal arrows rising off a board face: one coefficient for the face."""
    p.drawRect(QRectF(5, 29, 30, 4))
    for x in (11, 20, 29):
        p.drawLine(QPointF(x, 24), QPointF(x, 9))
        _arrow_head(p, QPointF(x, 9), 0, -1)


def draw_solved(p: QPainter, tint: QColor) -> None:
    """Air curving over a part on the board: the air itself solved."""
    p.drawRect(QRectF(5, 29, 30, 4))
    p.setBrush(tint)
    p.drawRect(QRectF(15, 21, 10, 8))
    p.setBrush(Qt.BrushStyle.NoBrush)
    path = QPainterPath(QPointF(4, 19))
    path.cubicTo(QPointF(10, 19), QPointF(11, 9), QPointF(20, 9))
    path.cubicTo(QPointF(28, 9), QPointF(29, 17), QPointF(35, 17))
    p.drawPath(path)
    _arrow_head(p, QPointF(35, 17), 1, 0.25)


_DRAW = {"correlations": draw_correlations, "solved": draw_solved}


def _draw_warning(p: QPainter) -> None:
    """A warning triangle over the icon's bottom right corner, the icon
    cleared round it so it stands apart."""
    tri = QPolygonF([QPointF(29.5, 21), QPointF(39.5, 38.5), QPointF(19.5, 38.5)])
    p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Clear)
    clear = QPen(QColor(0, 0, 0), 5.0)
    clear.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    p.setPen(clear)
    p.setBrush(QColor(0, 0, 0))
    p.drawPolygon(tri)
    p.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
    edge = QPen(QColor(WARN_AMBER), 1.6)
    edge.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    p.setPen(edge)
    p.setBrush(QColor(WARN_AMBER))
    p.drawPolygon(tri)
    mark = QPen(QColor("#1d1d1d"), 2.4)
    mark.setCapStyle(Qt.PenCapStyle.RoundCap)
    p.setPen(mark)
    p.drawLine(QPointF(29.5, 27.5), QPointF(29.5, 32))
    p.drawPoint(QPointF(29.5, 35.6))


def _pixmap(model: str, ink: QColor, px: int, warn: bool,
            tile: tuple[QColor, QColor] | None = None) -> QPixmap:
    """*tile*: a (fill, edge) rounded square behind the glyph, for the menu
    item that is the current choice."""
    pm = QPixmap(px, px)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.scale(px / 40, px / 40)
    if tile is not None:
        p.setPen(QPen(tile[1], 2.0))
        p.setBrush(tile[0])
        p.drawRoundedRect(QRectF(1, 1, 38, 38), 7, 7)
        # The glyph a little smaller, clear of the tile's edge.
        p.translate(5, 5)
        p.scale(0.75, 0.75)
    pen = QPen(ink, 2.6 if tile is None else 3.2)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    p.setPen(pen)
    p.setBrush(Qt.BrushStyle.NoBrush)
    _DRAW.get(model, draw_correlations)(p, ink)
    if warn:
        _draw_warning(p)
    p.end()
    return pm


def air_model_icon(model: str, ink: QColor, *, selected: QColor | None = None,
                   warn: bool = False,
                   checked: tuple[QColor, QColor, QColor] | None = None) -> QIcon:
    """The icon of *model* ("correlations" or "solved") in *ink*, greyed when
    its widget is off; *selected*: its colour on a menu's highlighted row.
    *warn* adds the warning triangle. *checked*, for a menu's checkable item:
    the (ink, fill, edge) of the tile its icon sits on while it is the
    current choice."""
    icon = QIcon()
    off = QColor(ink)
    off.setAlphaF(0.4)
    on, off_state = QIcon.State.On, QIcon.State.Off
    for px in (16, ICON_PX, 24, ICON_PX * 3 // 2, 32, ICON_PX * 2, ICON_PX * 3):
        icon.addPixmap(_pixmap(model, ink, px, warn), QIcon.Mode.Normal, off_state)
        icon.addPixmap(_pixmap(model, off, px, warn), QIcon.Mode.Disabled, off_state)
        if selected is not None:
            for mode in (QIcon.Mode.Active, QIcon.Mode.Selected):
                icon.addPixmap(_pixmap(model, selected, px, warn), mode, off_state)
        if checked is not None:
            c_ink, fill, edge = checked
            faded = tuple(QColor(c.red(), c.green(), c.blue(), 110) for c in checked)
            for mode in (QIcon.Mode.Normal, QIcon.Mode.Active, QIcon.Mode.Selected):
                icon.addPixmap(_pixmap(model, c_ink, px, warn, (fill, edge)), mode, on)
            icon.addPixmap(_pixmap(model, faded[0], px, warn, (faded[1], faded[2])),
                           QIcon.Mode.Disabled, on)
    return icon


def menu_icon_colours(menu: QMenu) -> dict:
    """:func:`air_model_icon`'s colours for an item of *menu*, from the
    theme: the menu's text, its highlighted text, and the accent tile of the
    current choice."""
    from fyta.viewer.fypa_copies.theme import _T
    t = _T()
    pal = menu.palette()
    return {"ink": pal.color(QPalette.ColorRole.Text),
            "selected": pal.color(QPalette.ColorRole.HighlightedText),
            "checked": (QColor("#ffffff"), QColor(t["accent_btn"]), QColor(t["accent"]))}


_TIPS = {
    "correlations": "textbook formulas for each face and part (seconds).",
    "solved": "the air round the board solved on a 3D grid over the air region, exchanged "
              "with the board model (minutes).",
}


class AirModelChip(QToolButton):
    """The air model of the next run, as an icon; a click picks another."""

    # Set before __init__ runs: Qt sends change events while it builds.
    _model = ""
    _overridden = False
    _icon_key: tuple | None = None

    def __init__(self, menu: QMenu, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMenu(menu)
        self.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        self.setIconSize(QSize(ICON_PX, ICON_PX))
        # The icon, a gap, then the drop-down mark: laid out here
        # (paintEvent), as the style puts its own mark over the icon's corner.
        self.setFixedWidth(_PAD + ICON_PX + _GAP + _MARK_W + _PAD)
        self.setAutoRaise(False)
        self.setProperty("airModelChip", True)
        self.set_model("correlations")

    @property
    def model(self) -> str:
        return self._model

    @property
    def overridden(self) -> bool:
        return self._overridden

    def set_model(self, model: str, overridden: bool = False, quality: str = "standard") -> None:
        """Show *model*; *overridden*: a 3D model will make the run use the
        correlations instead."""
        self._model, self._overridden = model, bool(overridden)
        label = AIR_MODEL_LABELS.get(model, model)
        # Not drawn (the chip is its icon), but what a screen reader says.
        self.setText(label)
        self.setAccessibleName(f"Air model: {label}")
        self._set_icon()
        tip = f"Air model: {label}, {_TIPS.get(model, '')}"
        if model == "solved" and not overridden:
            tip += f"\n\nSolve quality: {AIR_QUALITIES[quality].label}."
        if overridden:
            tip += ("\n\nThe 3D model around the board makes the run use the correlations "
                    "instead (see the Checklist).")
        self.setToolTip(plain(f"{tip}\n\nClick to choose the air model for the next run."))

    def _set_icon(self) -> None:
        ink = self.palette().color(QPalette.ColorRole.ButtonText)
        key = (self._model, self._overridden, ink.rgba())
        if key != self._icon_key:           # set_model is called on every refresh
            self._icon_key = key
            self.setIcon(air_model_icon(self._model, ink, warn=self._overridden))

    def paintEvent(self, _e) -> None:  # noqa: N802 - Qt override
        """The button's frame from the style, then the icon at the left and
        a chevron at the right, a clear gap between them."""
        p = QStylePainter(self)
        opt = QStyleOptionToolButton()
        self.initStyleOption(opt)
        # The frame alone: no icon, and not the style's own menu mark.
        opt.features &= ~(QStyleOptionToolButton.ToolButtonFeature.HasMenu
                          | QStyleOptionToolButton.ToolButtonFeature.MenuButtonPopup)
        opt.icon = QIcon()
        opt.text = ""
        p.drawComplexControl(QStyle.ComplexControl.CC_ToolButton, opt)
        on = self.isEnabled()
        top = (self.height() - ICON_PX) // 2
        self.icon().paint(p, QRect(_PAD, top, ICON_PX, ICON_PX), Qt.AlignmentFlag.AlignCenter,
                          QIcon.Mode.Normal if on else QIcon.Mode.Disabled)
        ink = QColor(self.palette().color(QPalette.ColorRole.ButtonText))
        if not on:
            ink.setAlphaF(0.4)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        pen = QPen(ink, 1.5)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        cx = _PAD + ICON_PX + _GAP + _MARK_W / 2
        cy = self.height() / 2 + 0.5
        p.drawPolyline(QPolygonF([QPointF(cx - _MARK_W / 2, cy - 1.75), QPointF(cx, cy + 1.75),
                                  QPointF(cx + _MARK_W / 2, cy - 1.75)]))

    def changeEvent(self, e) -> None:  # noqa: N802 - Qt override
        super().changeEvent(e)
        if e.type() in (QEvent.Type.PaletteChange, QEvent.Type.StyleChange):
            self._set_icon()            # the theme switched: the ink follows
