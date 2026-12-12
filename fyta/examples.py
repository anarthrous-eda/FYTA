# Copied from FYSA (github.com/anarthrous-eda/FYSA) fysa/examples.py at commit
# 4999f4b, with names changed for FYTA. AGPL-3.0-or-later; see NOTICE.
"""The example designs that ship with FYTA.

``ExampleDesigns/`` holds the QFN 10 W board as an Altium project and its
KiCad twin (``tools/make_thermal_example.py`` writes both). FYPA's sandboxes
sit there too, for the tests, but are not offered as examples. The examples
sit beside the ``fyta`` package: at the repository root in
a working copy, and in the application folder of a packaged build
(``packaging/FYTA.spec`` copies them). The launcher's Board card and the
board window's File menu open them, so FYTA can be tried without a design
of one's own.
"""
from __future__ import annotations

import sys
from pathlib import Path

#: ``(label, path under ExampleDesigns, what it is)``
_EXAMPLES = (
    ("QFN 10 W (Altium)", "QFN_10W/QFN_10W.PrjPcb",
     "A 100 x 100 mm four-layer board with one 10 W QFN-68 in the middle"),
    ("QFN 10 W (KiCad)", "KiCad_QFN_10W/KiCad_QFN_10W.kicad_pcb",
     "The same board as a KiCad project"),
)


def _roots() -> list[Path]:
    roots = [Path(__file__).resolve().parents[1]]
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        roots.append(Path(meipass))
    roots.append(Path(sys.executable).resolve().parent)
    return roots


def example_designs() -> list[tuple[str, Path, str]]:
    """``(label, path, description)`` of each example that is present."""
    out = []
    for label, rel, desc in _EXAMPLES:
        for root in _roots():
            p = root / "ExampleDesigns" / rel
            if p.is_file():
                out.append((label, p, desc))
                break
    return out
