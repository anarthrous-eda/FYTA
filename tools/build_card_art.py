# Adapted from FYPA (github.com/anarthrous-eda/FYPA) tools/build_card_art.py at commit
# e56d595, with names changed for FYTA. AGPL-3.0-or-later; see NOTICE.
"""Draw the launcher's mode-card pictures: ``assets/modes/*.svg`` to a PNG
beside each.

Qt takes about 0.25 s to draw the four SVGs, on every start, so FYTA shows the
PNGs. Run this on Windows after changing one of the SVGs:

    uv run python tools/build_card_art.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PySide6.QtGui import QGuiApplication  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from fyta.viewer import assets  # noqa: E402


def main() -> None:
    _app = QApplication.instance() or QApplication([])
    # The pictures may have words in Segoe UI, and Qt's offscreen platform has
    # no fonts: it would draw boxes.
    if QGuiApplication.platformName() != "windows":
        sys.exit("Run this on Windows, without QT_QPA_PLATFORM set.")
    for name, width in assets.CARD_ART_WIDTHS.items():
        source = assets.ASSETS / name
        target = source.with_suffix(".png")
        image = assets.draw_svg(source, width * assets.CARD_ART_SCALE)
        if image is None:
            sys.exit(f"Couldn't draw {source}.")
        # Lets a test tell when the SVG has changed since.
        image.setText(assets.CARD_ART_HASH_KEY, assets.card_art_hash(source))
        if not image.save(str(target)):
            sys.exit(f"Couldn't write {target}.")
        print(target.name, f"{image.width()} x {image.height()}")


if __name__ == "__main__":
    main()
