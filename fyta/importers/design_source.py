# Copied from FYSA (github.com/anarthrous-eda/FYSA) fysa/importers/design_source.py at commit
# 4999f4b, with names changed for FYTA. AGPL-3.0-or-later; see NOTICE.
# Adapted from FYPA (github.com/anarthrous-eda/FYPA) fypa/design_source.py at
# commit a2c931c: the path tests only. FYPA's solve-metadata helpers and
# wording are left out until FYTA has saved results to describe.
# AGPL-3.0-or-later; see NOTICE.
# The file checks and size limits are from FYPA's fix/security-audit branch (from
# commit a0b699c).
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

from fyta.importers.allegro import is_allegro_path
from fyta.importers.kicad import is_kicad_path

ALTIUM = "altium"
KICAD = "kicad"
GERBER = "gerber"
#: FYTA: a Cadence Allegro board (``.brd``), fyta.importers.allegro.
ALLEGRO = "allegro"
#: A board made in FYTA (fyta.importers.sandbox): a ``.fyta`` whose
#: ``source_kind`` is ``"sandbox"``.
SANDBOX = "sandbox"

BOARD_ONLY_SUFFIX = ".pcbdoc"
ALTIUM_PROJECT_SUFFIX = ".prjpcb"
#: FYTA: a Gerber design's suffix (fyta.project_file.PROJECT_FILE_SUFFIX).
GERBER_DESIGN_SUFFIX = ".fyta"
#: Also read: ``.heta``, a Gerber design saved before the rename from HETA.
GERBER_DESIGN_SUFFIXES = (GERBER_DESIGN_SUFFIX, ".heta")


def kind_of_path(path: str | Path | None) -> str:
    """``"kicad"`` for a KiCad board / project path, ``"allegro"`` for an
    Allegro ``.brd``, ``"sandbox"`` for a sandbox board's ``.fyta``,
    ``"gerber"`` for any other ``.fyta`` (a Gerber design), else
    ``"altium"``. Reads a ``.fyta``, and the first bytes of a ``.brd``."""
    if is_kicad_path(path):
        return KICAD
    if is_allegro_path(path):
        return ALLEGRO
    if path and Path(path).suffix.lower() in GERBER_DESIGN_SUFFIXES:
        return SANDBOX if _source_kind(path) == SANDBOX else GERBER
    return ALTIUM


def _source_kind(path: str | Path) -> str | None:
    """A ``.fyta``'s ``source_kind``; None when it can't be read."""
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return doc.get("source_kind") if isinstance(doc, dict) else None


def is_sandbox_design_path(path: str | Path | None) -> bool:
    """True for a ``.fyta`` file that is a sandbox board (its
    ``source_kind`` is ``"sandbox"``). Reads the file."""
    if not path or Path(path).suffix.lower() not in GERBER_DESIGN_SUFFIXES:
        return False
    return _source_kind(path) == SANDBOX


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
    return _source_kind(path) == GERBER


def is_design_path(path: str | Path | None) -> bool:
    """True for a file FYTA can read: an Altium ``.PrjPcb`` or ``.PcbDoc``,
    a KiCad ``.kicad_pcb`` / ``.kicad_pro``, an Allegro ``.brd``, or a Gerber
    design or sandbox board ``.fyta``."""
    if not path:
        return False
    return (Path(path).suffix.lower() == ALTIUM_PROJECT_SUFFIX
            or is_board_only_path(path) or is_kicad_path(path) or is_allegro_path(path)
            or is_gerber_design_path(path) or is_sandbox_design_path(path))


def kicad_schematic_path(board: str | Path) -> Path:
    """The root schematic read for a KiCad board: ``<board>.kicad_sch``
    beside it (KiCad names the root sheet after the project)."""
    return Path(board).with_suffix(".kicad_sch")


def design_source_files(path: str | Path) -> list[Path]:
    """The files a design is read from: an Altium project and every
    document it lists (or a lone board), or a KiCad board with its project
    and schematic sheets beside it."""
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix in (".fyta", ".heta"):
        # An imported Gerber design: its Gerber files, not the .fyta (which
        # every setup change rewrites). A sandbox board has no files but its
        # .fyta: none.
        if is_sandbox_design_path(p):
            return []
        from fyta.importers.gerber.design import gerber_source_files
        return sorted(gerber_source_files(p), key=lambda q: str(q).lower())
    files = {p}
    if suffix == ".prjpcb":
        for ext in (".PrjPcbStructure", ".Annotation", ".PrjPcbVariants"):
            files.add(p.with_suffix(ext))
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            text = ""
        from fyta.limits import key_values
        from fyta.safe_paths import on_other_share
        for name in key_values(text, "DocumentPath"):
            if not on_other_share(name, p):
                files.add((p.parent / name).resolve())
    elif suffix in (".kicad_pcb", ".kicad_pro"):
        board = p.with_suffix(".kicad_pcb")
        files |= {board, p.with_suffix(".kicad_pro")}
        files |= set(p.parent.glob("*.kicad_sch"))
    return sorted(files, key=lambda q: str(q).lower())
