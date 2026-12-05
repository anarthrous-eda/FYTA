# Adapted from FYSA (github.com/anarthrous-eda/FYSA) tools/build_logo_assets.py at
# commit 4999f4b. AGPL-3.0-or-later; see NOTICE.
"""Build the app icon.

    uv run python tools/build_logo_assets.py

Writes ``assets/icon.ico``: ``assets/icon.svg`` (the TA tile, style D3) at
16-256 px for the window and taskbar icon, as FYPA's and FYSA's
``assets/icon.ico``. Each size is drawn at that size, not scaled down from a
large one, so small icons stay crisp. The smallest sizes (``BOLD_SIZES``, the
title bar's icon) draw the letters bolder, their outer edges unmoved. At
every size each letter is nudged (under half a pixel) so its axis of symmetry
falls on a pixel edge or centre: both sides then render alike, and a small A
no longer looks like an R from one leg being sharper than the other.
"""
from __future__ import annotations

import io
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ICON_SIZES = (16, 20, 24, 32, 40, 48, 64, 96, 128, 256)
#: Sizes drawn with ``BOLD_WEIGHT`` letter strokes instead of the SVG's 46
#: (chosen 5 Dec 2026: the title bar icon was too thin; taskbar sizes unchanged).
BOLD_SIZES = (16, 20)
BOLD_WEIGHT = 62

_T_PATH = 'd="M0,23 H200 M100,23 V230"'
_A_PATH = 'd="M23,230 V53 Q23,23 53,23 H137 Q167,23 167,53 V230 M23,140 H167"'


def _bold_svg(svg: str, w: float) -> str:
    """*svg* with the letters stroked *w* wide instead of 46, each path moved
    inward by the extra half-width so the letters keep their outer size."""
    h, r = w / 2, 30
    t = f'd="M0,{h:g} H200 M100,{h:g} V230"'
    a = (f'd="M{h:g},230 V{h + r:g} Q{h:g},{h:g} {h + r:g},{h:g} H{190 - h - r:g} '
         f'Q{190 - h:g},{h:g} {190 - h:g},{h + r:g} V230 M{h:g},140 H{190 - h:g}"')
    if _T_PATH not in svg or _A_PATH not in svg:
        raise SystemExit("assets/icon.svg letter paths changed: update _bold_svg")
    svg = svg.replace(_T_PATH, t).replace(_A_PATH, a)
    return svg.replace('stroke-width="46"', f'stroke-width="{w:g}"')


#: Each letter's axis of symmetry in its own path units: T's stem, A's middle.
_LETTER_AXES = (100.0, 95.0)
_LETTER_G = re.compile(r'<g transform="translate\(([-\d.]+) ([-\d.]+)\) scale\(([\d.]+)\)">')


#: Sizes drawn with the tile filling the whole square (its outline's outer
#: edge, 8 units in, on the image edge) instead of the SVG's margin, so the
#: taskbar icon is as big as its neighbours' (chosen 5 Dec 2026). The
#: taskbar scales these down; the title bar's 16-24 px keep the margin.
FILL_SIZES = tuple(s for s in ICON_SIZES if s >= 32)
_TILE_EDGE = 8.0


def _view(size: int) -> tuple[float, float]:
    """(pixels per SVG unit, SVG unit at the image's left/top edge)."""
    if size in FILL_SIZES:
        return size / (256.0 - 2 * _TILE_EDGE), _TILE_EDGE
    return size / 256.0, 0.0


def _snap_letters(svg: str, size: int) -> str:
    """*svg* with each letter moved sideways so that, drawn at *size* px, its
    axis of symmetry lands on a whole or half pixel."""
    groups = list(_LETTER_G.finditer(svg))
    if len(groups) != len(_LETTER_AXES):
        raise SystemExit("assets/icon.svg letter groups changed: update _snap_letters")
    px, edge = _view(size)
    for m, axis in reversed(list(zip(groups, _LETTER_AXES, strict=True))):
        x, y, sc = (float(v) for v in m.groups())
        centre = (x + axis * sc - edge) * px
        x += (round(centre * 2) / 2 - centre) / px
        svg = (svg[:m.start()] + f'<g transform="translate({x:.4f} {y}) scale({sc})">'
               + svg[m.end():])
    return svg


def _png_bytes(img) -> bytes:
    from PySide6.QtCore import QBuffer, QIODevice
    buf = QBuffer()
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    img.save(buf, "PNG")
    return bytes(buf.data().data())


def _icon(size: int):
    """``assets/icon.svg`` on a transparent *size* x *size* image."""
    from PySide6.QtCore import QByteArray, QRectF, Qt
    from PySide6.QtGui import QImage, QPainter
    from PySide6.QtSvg import QSvgRenderer

    svg = (ROOT / "assets" / "icon.svg").read_text(encoding="utf-8")
    if size in BOLD_SIZES:
        svg = _bold_svg(svg, BOLD_WEIGHT)
    svg = _snap_letters(svg, size)
    r = QSvgRenderer(QByteArray(svg.encode("utf-8")))
    img = QImage(size, size, QImage.Format.Format_ARGB32_Premultiplied)
    img.fill(Qt.GlobalColor.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    px, edge = _view(size)
    r.render(p, QRectF(-edge * px, -edge * px, 256 * px, 256 * px))
    p.end()
    return img


def main() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    sys.path.insert(0, str(ROOT))
    from PIL import Image
    from PySide6.QtGui import QGuiApplication

    _app = QGuiApplication.instance() or QGuiApplication([])
    frames = [Image.open(io.BytesIO(_png_bytes(_icon(s)))).convert("RGBA")
              for s in ICON_SIZES]
    out = ROOT / "assets" / "icon.ico"
    frames[-1].save(out, sizes=[(s, s) for s in ICON_SIZES], append_images=frames[:-1])
    print("wrote", out)


if __name__ == "__main__":
    main()
