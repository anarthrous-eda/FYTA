# Adapted from FYPA (github.com/anarthrous-eda/FYPA) fypa/gerber/loader.py at
# commit e37b443: the empty-stackup warning only. FYTA has no LoadedProject or
# PDN annotations, so loading a Gerber design here is reading the .fyta design
# file and extracting its Gerber files. AGPL-3.0-or-later; see NOTICE.
"""Read a Gerber design (a ``.fyta`` with ``source_kind`` ``"gerber"``)."""
from __future__ import annotations

import logging
from pathlib import Path

from fyta.importers.altium.extract import ExtractedProject

log = logging.getLogger(__name__)


def load_gerber_design(path: str | Path, *, cache_dir: str | Path | None = None,
                       read_cache: bool = True, progress_cb=None) -> ExtractedProject:
    """The board record of the Gerber design at ``path``
    (:func:`fyta.importers.gerber.design.extract_gerber_design`)."""
    from fyta.importers.gerber.design import SOURCE_KIND, extract_gerber_design
    from fyta.project_file import ProjectFile

    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Gerber design not found: {p}")
    pf = ProjectFile.load(p)
    if pf.source_kind != SOURCE_KIND:
        raise ValueError(f"{p.name} is a project file, not a Gerber design.")
    extracted = extract_gerber_design(p, pf.gerber, cache_dir=cache_dir,
                                      read_cache=read_cache, progress_cb=progress_cb)
    if not extracted.enabled_copper_layer_ids():
        log.warning("Gerber design %s has no enabled copper layers - was the stackup "
                    "empty? The board won't solve.", p.name)
    return extracted
