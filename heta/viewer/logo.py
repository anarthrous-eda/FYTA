"""HETA's logo drawn as vectors: the mark and the wordmark.

* :func:`paint_mark` - ``assets/logo/heta_mark.svg`` (option 06e) transcribed
  into QPainter calls: Qt's SVG renderer ignores the clip path that keeps
  the outer isotherm inside the die (checked with PySide6 6.11), which is why
  TYSA draws its eye the same way (:mod:`tysa.viewer.logo`). Every shape,
  colour and stroke width is the SVG's.
* :func:`wordmark_pixmap` - ``assets/logo/heta_wordmark.svg`` (option h3),
  which uses no clip paths, rendered by Qt's SVG renderer. On a dark theme
  its black letters are drawn in the theme's text colour (the fins keep their
  ramp and outline colour swapped likewise), as TYSA's wordmark does.
"""
from __future__ import annotations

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


def wordmark_pixmap(height: int, letter_colour: str = "#000000") -> QPixmap | None:
    """The wordmark *height* px high, its black drawn in *letter_colour*."""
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
    r.render(p, QRectF(0, 0, w * dpr, height * dpr))
    p.end()
    pm.setDevicePixelRatio(dpr)
    return pm
