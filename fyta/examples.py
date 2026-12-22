# Copied from FYSA (github.com/anarthrous-eda/FYSA) fysa/examples.py at commit
# 4999f4b, with names changed for FYTA. working_copy() and _hashes() are from
# FYPA (github.com/anarthrous-eda/FYPA) fypa/examples.py, from the
# feature/velopack-installer working tree based on commit 31298a6, with names
# changed for FYTA. AGPL-3.0-or-later; see NOTICE.
"""The example designs that ship with FYTA.

``ExampleDesigns/`` holds the QFN 10 W board as an Altium project and its
KiCad twin (``tools/make_thermal_example.py`` writes both), a sandbox board
(``tools/make_sandbox_example.py``) and the boards FYTA was validated on
(``tools/make_validation_examples.py``). FYPA's test boards, for the tests,
are in ``InternalTestDesigns/`` instead and are not offered. The examples
sit beside the ``fyta`` package: at the repository root in
a working copy, and in the application folder of a packaged build
(``packaging/FYTA.spec`` copies them). The launcher's Design card and the
board window's File menu open them, so FYTA can be tried without a design
of one's own.

A packaged FYTA opens a copy of the example (:func:`working_copy`), because an
update replaces the program folder and anything saved in it.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

from fyta.app_dirs import user_data_dir

#: ``(label, path under ExampleDesigns, what it is)``
_EXAMPLES = (
    ("QFN 10 W (Altium)", "QFN_10W/QFN_10W.PrjPcb",
     "A 100 x 100 mm four-layer board with one 10 W QFN-68 in the middle"),
    ("QFN 10 W (KiCad)", "KiCad_QFN_10W/KiCad_QFN_10W.kicad_pcb",
     "The same board as a KiCad project"),
    # The boards FYTA was checked against measurements on
    # (docs/validation-report.md; tools/make_validation_examples.py writes
    # them): each with the conditions it was measured in and a README of the
    # measured values.
    # A board made in FYTA (tools/make_sandbox_example.py): its .fyta is the design.
    ("Sandbox board (4-layer)", "Sandbox_Board/Sandbox_Board.fyta",
     "A 100 x 80 mm sandbox board with three parts placed by hand, before there is a "
     "layout"),
    ("Validation: PQFP on the SEMI test board", "Validation_SEMI_PQFP/SEMI_PQFP.kicad_pcb",
     "A 3 W PQFP-160 on a vertical test board in still air, measured 80.6 C (Eveloy 2003)"),
    ("Validation: PQFP in a wind tunnel", "Validation_SEMI_PQFP/SEMI_PQFP_wind_tunnel.fyta",
     "The same board in 2 m/s air (scenarios for 1 and 4 m/s), measured 58.8 C"),
    ("Validation: fifteen PQFPs", "Validation_Populated_15PQFP/Populated_15PQFP.kicad_pcb",
     "Fifteen 3 W PQFPs on a vertical board in still air, measured 77 - 96 C (Eveloy 2003)"),
    ("Validation: vented multi-board module", "Validation_Vented_Module/Vented_Module.kicad_pcb",
     "One board of a stack of eight in a chimney chassis, measured 67.2 K mean rise "
     "(Beckermann et al. 1994)"),
    ("Validation: JEDEC test board", "Validation_JEDEC_PowerPAD/JEDEC_PowerPAD.kicad_pcb",
     "An HTSSOP-16 PowerPAD on the JESD51-7 high-k board, against its data-sheet theta_JA"),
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


#: Beside each copied example: the SHA-256 of every file as it was copied.
_COPIED = ".fyta-example.json"


def _hashes(folder: Path) -> dict[str, str]:
    return {p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.rglob("*")) if p.is_file() and p.name != _COPIED}


def working_copy(path: Path, root: Path | None = None) -> Path:
    """The file to open for the example at *path*.

    In a source checkout that is *path* itself. A packaged build copies the
    example's whole folder (the files in it refer to one another by relative
    name) to ``ExampleDesigns`` in the user's own FYTA folder, or *root*, and
    opens it there. A copy that differs in any way from what was put there (a
    file edited, added or removed) is the user's work and is left exactly as
    it is; an untouched one is brought up to date with the example this
    version ships.
    """
    if not getattr(sys, "frozen", False):
        return path
    source = path.parent
    folder = (root or user_data_dir() / "ExampleDesigns") / source.name
    target = folder / path.name
    shipped = _hashes(source)
    if folder.exists():
        try:
            copied = json.loads((folder / _COPIED).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            copied = None
        present = _hashes(folder)
        if present and (present != copied or present == shipped):
            if not target.is_file():
                raise FileNotFoundError(
                    f"{target} is missing. Restore it, or delete the folder "
                    f"{folder} to get a fresh copy of the example.")
            return target
        # Untouched, but from another version: drop the files we copied.
        for rel in present:
            (folder / rel).unlink()
    folder.mkdir(parents=True, exist_ok=True)
    for rel in shipped:
        (folder / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / rel, folder / rel)
    # Last, so a copy cut short is never taken for an untouched one.
    (folder / _COPIED).write_text(json.dumps(shipped, indent=1), encoding="utf-8")
    return target
