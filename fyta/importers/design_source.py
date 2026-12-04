# Copied from FYSA (github.com/anarthrous-eda/FYSA) fysa/importers/design_source.py at commit
# 4999f4b, with names changed for FYTA. AGPL-3.0-or-later; see NOTICE.
# Adapted from FYPA (github.com/anarthrous-eda/FYPA) fypa/design_source.py at
# commit a2c931c: the path tests only. FYPA's solve-metadata helpers and
# wording are left out until FYTA has saved results to describe.
# AGPL-3.0-or-later; see NOTICE.
"""Which CAD tool a design path came from.

Code asks here rather than testing suffixes itself, so the kinds are told
apart in one place. FYTA: a Gerber design is a ``.fyta`` file whose
``source_kind`` is ``"gerber"`` (:mod:`fyta.importers.gerber.design`); a
``.fyta`` beside an Altium or KiCad design is that design's project file,
not a design.
"""
from __future__ import annotations

import json
from pathlib import Path

from fyta.importers.kicad import is_kicad_path

ALTIUM = "altium"
KICAD = "kicad"
GERBER = "gerber"

BOARD_ONLY_SUFFIX = ".pcbdoc"
ALTIUM_PROJECT_SUFFIX = ".prjpcb"
#: FYTA: a Gerber design's suffix (fyta.project_file.PROJECT_FILE_SUFFIX).
GERBER_DESIGN_SUFFIX = ".fyta"
#: Also read: ``.heta``, a Gerber design saved before the rename from HETA.
GERBER_DESIGN_SUFFIXES = (GERBER_DESIGN_SUFFIX, ".heta")


def kind_of_path(path: str | Path | None) -> str:
    """``"kicad"`` for a KiCad board / project path, ``"gerber"`` for a
    ``.fyta`` (a Gerber design), else ``"altium"``."""
    if is_kicad_path(path):
        return KICAD
    if path and Path(path).suffix.lower() in GERBER_DESIGN_SUFFIXES:
        return GERBER
    return ALTIUM


def is_board_only_path(path: str | Path | None) -> bool:
    """True when *path* names an Altium ``.PcbDoc`` used as the design itself
    (imported without its ``.PrjPcb``)."""
    if not path:
        return False
    return Path(path).suffix.lower() == BOARD_ONLY_SUFFIX


def is_gerber_design_path(path: str | Path | None) -> bool:
    """FYTA: True for a ``.fyta`` file that is a Gerber design (its
    ``source_kind`` is ``"gerber"``). Reads the file."""
    if not path or Path(path).suffix.lower() not in GERBER_DESIGN_SUFFIXES:
        return False
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(doc, dict) and doc.get("source_kind") == GERBER


def is_design_path(path: str | Path | None) -> bool:
    """True for a file FYTA can read: an Altium ``.PrjPcb`` or ``.PcbDoc``,
    a KiCad ``.kicad_pcb`` / ``.kicad_pro``, or a Gerber design ``.fyta``."""
    if not path:
        return False
    return (Path(path).suffix.lower() == ALTIUM_PROJECT_SUFFIX
            or is_board_only_path(path) or is_kicad_path(path)
            or is_gerber_design_path(path))


def kicad_schematic_path(board: str | Path) -> Path:
    """The root schematic read for a KiCad board: ``<board>.kicad_sch``
    beside it (KiCad names the root sheet after the project)."""
    return Path(board).with_suffix(".kicad_sch")
