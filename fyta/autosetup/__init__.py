"""Auto setup: each part's supply sinks, regulator losses and thermal values
from the design and a folder of data sheets.

Like FYPA's auto setup, it reads the design (pin names, nets, part
numbers) and, when given one, a data-sheet folder, and returns
suggestions for the user to review; nothing is applied here. An accepted
suggestion becomes an ordinary part setup (:class:`fyta.parts.PartSetup`)
with its values marked as auto setup's.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from fyta.autosetup.classify import (
    DEFAULT_SMPS_EFFICIENCY,
    ROLE_LDO,
    ROLE_LOAD,
    ROLE_SMPS,
    ROLE_THERMAL,
    AutoSetupResult,
    PartSuggestion,
    suggest,
)
from fyta.autosetup.datasheets import DatasheetLibrary, pdf_support_available
from fyta.autosetup.design import design_parts

__all__ = [
    "DEFAULT_SMPS_EFFICIENCY",
    "ROLE_LDO",
    "ROLE_LOAD",
    "ROLE_SMPS",
    "ROLE_THERMAL",
    "AutoSetupResult",
    "DatasheetLibrary",
    "PartSuggestion",
    "apply_suggestions",
    "pdf_support_available",
    "run_autosetup",
]


def run_autosetup(board, *, datasheet_dir: Path | str | None = None,
                  progress: Callable[[float, str], None] | None = None,
                  cancelled: Callable[[], bool] | None = None,
                  text_reader: Callable[[Path], str] | None = None,
                  setups: Mapping[str, Mapping[str, Any]] | None = None) -> AutoSetupResult:
    """Suggestions for every part of *board*. *setups* (the project's part
    setups) give the part numbers the user entered. Raises
    ``InterruptedError`` when ``cancelled()`` turns true."""
    if progress is not None:
        progress(0.02, "Reading the design")
    parts = design_parts(board, setups)
    library = None
    if datasheet_dir:
        if progress is not None:
            progress(0.05, "Indexing data sheets")
        library = DatasheetLibrary(datasheet_dir, text_reader=text_reader)
    result = suggest(parts, datasheets=library, progress=progress, cancelled=cancelled)
    if datasheet_dir and library is not None and not len(library):
        result.notes.insert(0, f"No PDF files found under {datasheet_dir}.")
    if datasheet_dir and text_reader is None and not pdf_support_available():
        result.notes.insert(0, "PDF reading is unavailable (pypdf is not installed); "
                               "data sheets were not read.")
    if not any(p.name != p.pad for part in parts for p in part.pins):
        result.notes.insert(0, "The design has no pin names (no compiled schematic "
                               "netlist), so no supply pins could be found.")
    if progress is not None:
        progress(1.0, "Done")
    return result


def apply_suggestions(setups: Mapping[str, Mapping[str, Any]],
                      suggestions: list[PartSuggestion], *, overwrite: bool = False
                      ) -> dict[str, dict[str, Any]]:
    """The project's part setups with *suggestions* applied (a new dict)."""
    from fyta.parts import PartSetup
    out = {k: dict(v) for k, v in setups.items()}
    for s in suggestions:
        cur = PartSetup.from_dict(out.get(s.designator))
        new = s.apply(cur, overwrite=overwrite)
        if new.is_empty():
            out.pop(s.designator, None)
        else:
            out[s.designator] = new.to_dict()
    return out
