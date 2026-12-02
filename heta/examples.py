# Copied from TYSA (github.com/anarthrous-eda/TYSA) tysa/examples.py at commit
# 4999f4b, with names changed for HETA. AGPL-3.0-or-later; see NOTICE.
"""The example designs that ship with HETA.

``ExampleDesigns/`` holds a small Altium board and its KiCad twin (FYPA's
sandboxes). They sit beside the ``heta`` package: at the repository root in
a working copy, and in the application folder of a packaged build
(``packaging/HETA.spec`` copies them). The launcher's Board card and the
board window's File menu open them, so HETA can be tried without a design
of one's own.
"""
from __future__ import annotations

import sys
from pathlib import Path

#: ``(label, path under ExampleDesigns, what it is)``
_EXAMPLES = (
    ("Sandbox (Altium)", "Sandbox/Sandbox.PrjPcb",
     "A four-layer Altium board of test traces, pours and vias"),
    ("Sandbox (KiCad)", "KiCad_Sandbox/KiCad_Sandbox.kicad_pcb",
     "The same kind of test board as a KiCad project"),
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
