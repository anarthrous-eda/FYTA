# pencil_icon is FYPA's (github.com/anarthrous-eda/FYPA)
# fypa/viewer/tabs/capacitors.py _pencil_icon at commit 9e500dd, unchanged but
# for its name and the enums written in full. AGPL-3.0-or-later; see NOTICE.
"""The mark of a value changed by hand: FYPA's pencil, drawn to the left of
the cell's text, and the outline FYPA puts round such a cell."""
from __future__ import annotations

import functools

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap, QPolygonF

from fyta.viewer.fypa_copies.theme import _T


@functools.lru_cache(maxsize=4)
def pencil_icon(color: str) -> QIcon:
    """A small pencil in ``color``, drawn here rather than typed as the
    U+270E glyph: fonts render that one as anything from a pencil to a
    smudge, and worse in bold."""
    scale = 4                       # drawn large, shown at 16 px
    pm = QPixmap(16 * scale, 16 * scale)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.scale(scale, scale)
    p.translate(8.0, 8.0)
    p.rotate(45.0)                  # tip towards the bottom left
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(color))
    p.drawRoundedRect(QRectF(-2.25, -8.0, 4.5, 2.5), 0.8, 0.8)   # eraser
    p.drawRect(QRectF(-2.25, -4.5, 4.5, 7.0))                    # body
    p.drawPolygon(QPolygonF([QPointF(-2.25, 3.5), QPointF(2.25, 3.5),
                             QPointF(0.0, 8.5)]))                # tip
    p.end()
    return QIcon(pm)


def edited_icon() -> QIcon:
    """The pencil in the theme's accent colour."""
    return pencil_icon(_T()["accent"])


def draw_edited_outline(painter: QPainter, rect) -> None:
    """The accent outline round an edited cell (FYPA's
    ``_OverrideOutlineDelegate``)."""
    painter.save()
    pen = QPen(QColor(_T()["accent"]))
    pen.setWidth(2)
    pen.setJoinStyle(Qt.PenJoinStyle.MiterJoin)
    painter.setPen(pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawRect(rect.adjusted(1, 1, -2, -2))
    painter.restore()
