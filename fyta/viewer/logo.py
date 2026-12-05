"""The logo drawn as vectors: the mark and the wordmark (the FYTA family logo
chosen on 4 Dec 2026: mark "Diamondback", wordmark "D").

* :func:`paint_mark` - ``assets/logo/fyta_mark.svg`` transcribed into
  QPainter calls, as FYSA draws its eye (:mod:`fysa.viewer.logo`): nine
  diamond scales shaded as a thermal map, hot at the centre and cooling
  outwards. Every shape, colour and stroke width is the SVG's.
* :func:`wordmark_pixmap` - ``assets/logo/fyta_wordmark.svg``: "FYTA" in
  plain heavy letters (FYPA's Y and letter spacing), rendered by Qt's SVG
  renderer. On a dark theme its black letters are drawn in the theme's text
  colour, as FYSA's wordmark does. With an *outline* its shape is first
  stamped in that colour round a small circle, so light letters keep a dark
  edge.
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
    QPen,
    QPixmap,
    QRadialGradient,
)

_LOGO = Path(__file__).resolve().parents[2] / "assets" / "logo"

#: The mark's SVG canvas (450 x 450).
MARK_CANVAS = QRectF(0, 0, 450, 450)
#: The part of the canvas the scales cover (outer corner 185.5 units from the
#: centre, the pen's half-width included), so the drawn mark fills its pixmap
#: as FYSA's eye and FYPA's fangs fill theirs.
MARK_BOUNDS = QRectF(37, 37, 376, 376)
_RAMP = ((0.0, "#e8261b"), (0.26, "#ff7a1a"), (0.48, "#ffe14d"), (0.72, "#00a6d6"),
         (1.0, "#1b2a8c"))
#: The scales: 84-unit squares, radius 17, on a 92-unit pitch, 3 x 3, turned
#: 45 degrees about the canvas centre, outlined 6 wide (thinned from 10 on
#: 5 Dec 2026 to FYPA's outline weight, the outer edge kept where it was).
_SCALE, _PITCH, _CORNER, _OUTLINE = 84.0, 92.0, 17.0, 6.0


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
    p.rotate(45)
    g = QRadialGradient(QPointF(0, 0), 176)
    for pos, col in _RAMP:
        g.setColorAt(pos, QColor(col))
    p.setBrush(QBrush(g))
    p.setPen(_pen(_OUTLINE))
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            x = i * _PITCH - _SCALE / 2
            y = j * _PITCH - _SCALE / 2
            p.drawRoundedRect(QRectF(x, y, _SCALE, _SCALE), _CORNER, _CORNER)
    p.restore()


def mark_image(size: int) -> QImage:
    """The mark on a transparent *size* x *size* image."""
    img = QImage(size, size, QImage.Format.Format_ARGB32_Premultiplied)
    img.fill(Qt.GlobalColor.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.scale(size / MARK_BOUNDS.width(), size / MARK_BOUNDS.height())
    p.translate(-MARK_BOUNDS.x(), -MARK_BOUNDS.y())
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
    """*svg* with every stroke and fill in *colour*: the letters' solid shape
    (the Y is a filled shape, the rest strokes)."""
    import re
    svg = re.sub(r'stroke="[^"]*"', f'stroke="{colour}"', svg)
    return re.sub(r'fill="#[0-9a-fA-F]+"', f'fill="{colour}"', svg)


def wordmark_pixmap(height: int, letter_colour: str = "#000000",
                    outline: str | None = None, outline_px: float = 1.5) -> QPixmap | None:
    """The wordmark *height* px high, its black drawn in *letter_colour*;
    with *outline*, an *outline_px* edge of that colour round every stroke."""
    try:
        from PySide6.QtSvg import QSvgRenderer
    except ImportError:
        return None
    path = _LOGO / "fyta_wordmark.svg"
    if not path.is_file():
        return None
    svg = path.read_text(encoding="utf-8")
    if letter_colour.lower() not in ("#000", "#000000"):
        svg = svg.replace('stroke="#000"', f'stroke="{letter_colour}"')
        svg = svg.replace('fill="#000"', f'fill="{letter_colour}"')
    r = QSvgRenderer(svg.encode("utf-8"))
    if not r.isValid():
        return None
    size = r.defaultSize()
    dpr = _dpr()
    w = round(height * size.width() / size.height())
    # The viewBox is tight round the letters (as FYSA's), so *height* is the
    # letters' height; an outline gets its own margin round the pixmap.
    pad = math.ceil(outline_px) if outline else 0
    pm = QPixmap(round((w + 2 * pad) * dpr), round((height + 2 * pad) * dpr))
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    target = QRectF(pad * dpr, pad * dpr, w * dpr, height * dpr)
    if outline:
        # The letters' shape in the outline colour, stamped round a circle of
        # outline_px: an even edge everywhere, the strokes' square ends too.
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
# Copied from FYSA (github.com/anarthrous-eda/FYSA) fysa/viewer/prelayout/window.py at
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
