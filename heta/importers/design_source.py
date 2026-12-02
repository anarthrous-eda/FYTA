# Copied from TYSA (github.com/anarthrous-eda/TYSA) tysa/importers/design_source.py at commit
# 4999f4b, with names changed for HETA. AGPL-3.0-or-later; see NOTICE.
# Adapted from FYPA (github.com/anarthrous-eda/FYPA) fypa/design_source.py at
# commit a2c931c: the path tests only. FYPA's solve-metadata helpers and
# wording are left out until HETA has saved results to describe.
# AGPL-3.0-or-later; see NOTICE.
"""Which CAD tool a design path came from.

Code asks here rather than testing suffixes itself, so the kinds are told
apart in one place. Gerber is not read yet.
"""
from __future__ import annotations

from pathlib import Path

from heta.importers.kicad import is_kicad_path

ALTIUM = "altium"
KICAD = "kicad"

BOARD_ONLY_SUFFIX = ".pcbdoc"
ALTIUM_PROJECT_SUFFIX = ".prjpcb"


def kind_of_path(path: str | Path | None) -> str:
    """``"kicad"`` for a KiCad board / project path, else ``"altium"``."""
    return KICAD if is_kicad_path(path) else ALTIUM


def is_board_only_path(path: str | Path | None) -> bool:
    """True when *path* names an Altium ``.PcbDoc`` used as the design itself
    (imported without its ``.PrjPcb``)."""
    if not path:
        return False
    return Path(path).suffix.lower() == BOARD_ONLY_SUFFIX


def is_design_path(path: str | Path | None) -> bool:
    """True for a file HETA can read: an Altium ``.PrjPcb`` or ``.PcbDoc``,
    or a KiCad ``.kicad_pcb`` / ``.kicad_pro``."""
    if not path:
        return False
    return (Path(path).suffix.lower() == ALTIUM_PROJECT_SUFFIX
            or is_board_only_path(path) or is_kicad_path(path))


def kicad_schematic_path(board: str | Path) -> Path:
    """The root schematic read for a KiCad board: ``<board>.kicad_sch``
    beside it (KiCad names the root sheet after the project)."""
    return Path(board).with_suffix(".kicad_sch")
