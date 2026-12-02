# Adapted from TYSA (github.com/anarthrous-eda/TYSA) tools/build_logo_assets.py at
# commit 4999f4b. AGPL-3.0-or-later; see NOTICE.
"""Build the app icon from the vector mark (heta/viewer/logo.py).

    uv run python tools/build_logo_assets.py

Writes ``assets/icon.ico``: the mark (assets/logo/heta_mark.svg, option 06e,
transcribed in :mod:`heta.viewer.logo`) at 16-256 px for the window and
taskbar icon, as FYPA's and TYSA's ``assets/icon.ico``. Each size is drawn at
that size, not scaled down from a large one, so small icons stay crisp.
"""
from __future__ import annotations

import io
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ICON_SIZES = (16, 20, 24, 32, 40, 48, 64, 96, 128, 256)


def _png_bytes(img) -> bytes:
    from PySide6.QtCore import QBuffer, QIODevice
    buf = QBuffer()
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    img.save(buf, "PNG")
    return bytes(buf.data().data())


def main() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    sys.path.insert(0, str(ROOT))
    from PIL import Image
    from PySide6.QtGui import QGuiApplication

    from heta.viewer.logo import mark_image
    _app = QGuiApplication.instance() or QGuiApplication([])
    frames = [Image.open(io.BytesIO(_png_bytes(mark_image(s)))).convert("RGBA")
              for s in ICON_SIZES]
    out = ROOT / "assets" / "icon.ico"
    frames[-1].save(out, sizes=[(s, s) for s in ICON_SIZES], append_images=frames[:-1])
    print("wrote", out)


if __name__ == "__main__":
    main()
