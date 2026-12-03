"""HETA's logo drawn as vectors: the mark and the wordmark.

* :func:`paint_mark` - ``assets/logo/heta_mark.svg`` (option 06e) transcribed
  into QPainter calls: Qt's SVG renderer ignores the clip path that keeps
  the outer isotherm inside the die (checked with PySide6 6.11), which is why
  TYSA draws its eye the same way (:mod:`tysa.viewer.logo`). Every shape,
  colour and stroke width is the SVG's.
* :func:`wordmark_pixmap` - ``assets/logo/heta_wordmark.svg`` (option h3),
  which uses no clip paths, rendered by Qt's SVG renderer. On a dark theme
  its black letters are drawn in the theme's text colour (the fins keep their
  ramp and outline colour swapped likewise), as TYSA's wordmark does. With
  an *outline* its shape is first stamped in that colour round a small circle,
  so light letters keep a dark edge.
"""
from __future__ import annotations

import math
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QBrush,
    QColor,
    QGuiApplication,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QRadialGradient,
)

_LOGO = Path(__file__).resolve().parents[2] / "assets" / "logo"

#: The mark's SVG canvas (450 x 450).
MARK_BOUNDS = QRectF(0, 0, 450, 450)
_PIN = "#b9bfc8"
_BODY = "#2a2e35"
_RAMP = ((0.0, "#e8261b"), (0.26, "#ff7a1a"), (0.48, "#ffe14d"), (0.72, "#00a6d6"),
         (1.0, "#1b2a8c"))


def _pen(width: float, colour: str = "#000", alpha: float = 1.0) -> QPen:
    c = QColor(colour)
    c.setAlphaF(alpha)
    p = QPen(c, width)
    p.setJoinStyle(Qt.PenJoinStyle.MiterJoin)
    return p


def paint_mark(p: QPainter) -> None:
    """Draw the mark in its SVG coordinates (0..450)."""
    p.save()
    p.translate(225, 225)
    p.scale(1.3667, 1.3667)
    p.translate(-225, -225)
    # Pins: six a side, 16 x 28, radius 4, 6 px black outline.
    p.setPen(_pen(6))
    p.setBrush(QColor(_PIN))
    for i in range(6):
        a = 127.0 + 36.0 * i
        for r in (QRectF(a, 75, 16, 28), QRectF(a, 347, 16, 28),
                  QRectF(75, a, 28, 16), QRectF(347, a, 28, 16)):
            p.drawRoundedRect(r, 4, 4)
    # Body.
    p.setPen(_pen(12))
    p.setBrush(QColor(_BODY))
    p.drawRoundedRect(QRectF(95, 95, 260, 260), 24, 24)
    # Die: the thermal plot, isotherms clipped to it.
    die = QRectF(135, 135, 180, 180)
    g = QRadialGradient(QPointF(225, 225), 140)
    for pos, col in _RAMP:
        g.setColorAt(pos, QColor(col))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QBrush(g))
    p.drawRoundedRect(die, 12, 12)
    clip = QPainterPath()
    clip.addRoundedRect(die, 12, 12)
    p.save()
    p.setClipPath(clip)
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(_pen(4, alpha=0.42))
    for r in (36, 67, 101):
        p.drawEllipse(QPointF(225, 225), r, r)
    p.restore()
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(_pen(8))
    p.drawRoundedRect(die, 12, 12)
    # Pin-1 dot.
    p.setPen(_pen(4))
    p.setBrush(QColor(_PIN))
    p.drawEllipse(QPointF(118, 118), 9, 9)
    p.restore()


def mark_image(size: int) -> QImage:
    """The mark on a transparent *size* x *size* image."""
    img = QImage(size, size, QImage.Format.Format_ARGB32_Premultiplied)
    img.fill(Qt.GlobalColor.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.scale(size / MARK_BOUNDS.width(), size / MARK_BOUNDS.height())
    paint_mark(p)
    p.end()
    return img


def _dpr() -> float:
    app = QGuiApplication.instance()
    return app.devicePixelRatio() if isinstance(app, QGuiApplication) else 1.0


def mark_pixmap(size: int) -> QPixmap:
    dpr = _dpr()
    pm = QPixmap.fromImage(mark_image(round(size * dpr)))
    pm.setDevicePixelRatio(dpr)
    return pm


def _silhouette(svg: str, colour: str) -> str:
    """*svg* with every stroke in *colour*: the letters' solid shape."""
    import re
    return re.sub(r'stroke="[^"]*"', f'stroke="{colour}"', svg)


def wordmark_pixmap(height: int, letter_colour: str = "#000000",
                    outline: str | None = None, outline_px: float = 1.5) -> QPixmap | None:
    """The wordmark *height* px high, its black drawn in *letter_colour*;
    with *outline*, an *outline_px* edge of that colour round every stroke."""
    try:
        from PySide6.QtSvg import QSvgRenderer
    except ImportError:
        return None
    path = _LOGO / "heta_wordmark.svg"
    if not path.is_file():
        return None
    svg = path.read_text(encoding="utf-8")
    if letter_colour.lower() not in ("#000", "#000000"):
        svg = svg.replace('stroke="#000"', f'stroke="{letter_colour}"')
    r = QSvgRenderer(svg.encode("utf-8"))
    if not r.isValid():
        return None
    size = r.defaultSize()
    dpr = _dpr()
    w = round(height * size.width() / size.height())
    pm = QPixmap(round(w * dpr), round(height * dpr))
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    target = QRectF(0, 0, w * dpr, height * dpr)
    if outline:
        # The letters' shape in the outline colour, stamped round a circle of
        # outline_px: an even edge everywhere, the strokes' square ends too.
        # The viewBox's margin (10-12 of 260 units) leaves room for it.
        under = QSvgRenderer(_silhouette(svg, outline).encode("utf-8"))
        if under.isValid():
            shape = QPixmap(pm.size())
            shape.fill(Qt.GlobalColor.transparent)
            sp = QPainter(shape)
            sp.setRenderHint(QPainter.RenderHint.Antialiasing)
            under.render(sp, target)
            sp.end()
            rad = outline_px * dpr
            for k in range(16):
                a = 2.0 * math.pi * k / 16
                p.drawPixmap(QPointF(rad * math.cos(a), rad * math.sin(a)), shape)
    r.render(p, target)
    p.end()
    pm.setDevicePixelRatio(dpr)
    return pm


# --- the run controls' icons ----------------------------------------------------------
# Copied from TYSA (github.com/anarthrous-eda/TYSA) tysa/viewer/prelayout/window.py at
# commit 4999f4b (_shape_icon, run_icon, stop_icon). AGPL-3.0-or-later; see NOTICE.

#: The run controls' colours: a green play, a red stop.
RUN_GREEN = "#2fb344"
STOP_RED = "#d63939"


def _shape_icon(colour: str, draw):
    """A small icon of one shape, drawn at 16, 24 and 32 px: shaded from a
    lighter top to *colour*, with a thin near-black outline."""
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QBrush, QColor, QIcon, QLinearGradient

    icon = QIcon()
    base = QColor(colour)
    for size in (16, 24, 32):
        pm = QPixmap(size, size)
        pm.fill(Qt.GlobalColor.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        grad = QLinearGradient(QPointF(0, size * 0.2), QPointF(0, size * 0.8))
        grad.setColorAt(0.0, base.lighter(135))
        grad.setColorAt(1.0, base.darker(110))
        p.setBrush(QBrush(grad))
        pen = QPen(QColor("#111111"), max(1.0, size / 22))
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        p.setPen(pen)
        draw(p, size)
        p.end()
        icon.addPixmap(pm)
    return icon


def run_icon():
    """Run: a green play triangle."""
    from PySide6.QtCore import QPointF
    from PySide6.QtGui import QPolygonF

    def draw(p, n):
        p.drawPolygon(QPolygonF([QPointF(n * 0.28, n * 0.21), QPointF(n * 0.80, n * 0.5),
                                 QPointF(n * 0.28, n * 0.79)]))
    return _shape_icon(RUN_GREEN, draw)


def stop_icon():
    """Stop: a red square."""
    from PySide6.QtCore import QRectF

    def draw(p, n):
        p.drawRoundedRect(QRectF(n * 0.24, n * 0.24, n * 0.52, n * 0.52), n * 0.07, n * 0.07)
    return _shape_icon(STOP_RED, draw)
