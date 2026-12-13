"""Where a report is saved, what it is called, and which design it is of.

A report is a record kept and passed round a team, so its name says what it
is (``<board>_FYTA_Rev<revision>_<date>.<ext>``), it goes in a ``Reports``
folder beside the design unless the user chose another, a new one never
takes an older one's name, and it carries a fingerprint of the design files
and of the setup in place of the path they had on one person's machine.

No Qt: the CLI and the viewer both use it.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

#: The tool's name in a report's file name.
TOOL = "FYTA"
#: The folder beside the design that reports go in by default.
REPORTS_DIR = "Reports"
FORMATS = ("html", "pdf", "both")
#: How many characters of a fingerprint a report shows.
SHORT = 12

#: The project file's sections a solve depends on (the viewer's and the
#: report's own settings, and the scenarios, are not the setup).
_SETUP_KEYS = ("source_kind", "variant", "thermal_settings", "parts", "stackup_overrides",
               "ply_materials", "placed_parts", "gerber", "sandbox")


# --- names and places -----------------------------------------------------------

def _clean(text: str) -> str:
    """*text* as part of a file name."""
    return re.sub(r"[^\w.+-]+", "-", text.strip()).strip("-.")


def report_file_name(board: str, revision: str = "", ext: str = "html",
                     date: _dt.date | None = None) -> str:
    """``<board>_FYTA_Rev<revision>_<YYYY-MM-DD>.<ext>``; without a revision
    that part is left out."""
    rev = _clean(revision)
    if rev and not rev.lower().startswith("rev"):
        rev = "Rev" + rev
    parts = [_clean(board) or "design", TOOL, rev, (date or _dt.date.today()).isoformat()]
    return "_".join(p for p in parts if p) + "." + ext.lstrip(".")


def report_dir(design: str | Path, folder: str = "") -> Path:
    """The folder reports go in: *folder* (the one the user chose, taken
    from the design's folder when relative), else ``Reports`` beside the
    design."""
    base = Path(design).resolve().parent
    if not folder:
        return base / REPORTS_DIR
    p = Path(folder)
    return p if p.is_absolute() else base / p


def folder_setting(design: str | Path, folder: str | Path) -> str:
    """*folder* as the project file keeps it: empty for the default,
    relative to the design when under its folder (so the project file moves
    with the design), else absolute."""
    base = Path(design).resolve().parent
    f = Path(folder).resolve()
    if f == base / REPORTS_DIR:
        return ""
    try:
        return f.relative_to(base).as_posix() or "."
    except ValueError:
        return str(f)


def unused_path(path: str | Path, exts: tuple[str, ...] = ()) -> Path:
    """*path*, or with ``_2``, ``_3`` … before its suffix when a file of
    that name (or with one of *exts*) is already there: a new report never
    replaces an older one."""
    path = Path(path)
    suffixes = {path.suffix, *("." + e.lstrip(".") for e in exts)}
    n = 1
    while True:
        cand = path if n == 1 else path.with_name(f"{path.stem}_{n}{path.suffix}")
        if not any(cand.with_suffix(s).exists() for s in suffixes):
            return cand
        n += 1


def format_exts(fmt: str) -> tuple[str, ...]:
    """The file types of a report format: ``both`` is HTML and PDF."""
    if fmt == "both":
        return ("html", "pdf")
    if fmt not in ("html", "pdf"):
        raise ValueError(f"Unknown report format {fmt!r} (use html, pdf or both)")
    return (fmt,)


def default_report_path(design: str | Path, revision: str = "", fmt: str = "html",
                        folder: str = "", date: _dt.date | None = None) -> Path:
    """Where the next report of *design* goes when nobody says otherwise: a
    name not yet taken in :func:`report_dir`. For ``both`` it is the HTML
    file's (the PDF takes the same name)."""
    exts = format_exts(fmt)
    name = report_file_name(Path(design).stem, revision, exts[0], date)
    return unused_path(report_dir(design, folder) / name, exts)


# --- fingerprints ---------------------------------------------------------------

def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def design_fingerprint(design: str | Path) -> tuple[str, list[dict[str, Any]]]:
    """``(fingerprint, files)`` of the files *design* is read from
    (:func:`fyta.importers.design_source.design_source_files`). Each file is
    ``{"name", "sha256", "modified", "size"}``, its name relative to the
    design's folder; the fingerprint is a SHA-256 over the names and
    contents, so it is the same on every machine and changes when any of
    them does."""
    from fyta.importers.design_source import design_source_files
    base = Path(design).resolve().parent
    files: list[dict[str, Any]] = []
    for p in design_source_files(design):
        try:
            st = p.stat()
            digest = _sha256(p)
        except OSError:
            continue                    # listed by the project but not there
        try:
            name = Path(os.path.relpath(p.resolve(), base)).as_posix()
        except ValueError:              # on another drive
            name = p.name
        files.append({"name": name, "sha256": digest, "size": st.st_size,
                      "modified": _dt.datetime.fromtimestamp(st.st_mtime)
                      .strftime("%Y-%m-%d %H:%M")})
    files.sort(key=lambda f: f["name"].lower())
    h = hashlib.sha256()
    for f in files:
        h.update(f["name"].lower().encode("utf-8") + b"\0" + f["sha256"].encode("ascii") + b"\n")
    return h.hexdigest(), files


def setup_fingerprint(project, design: str | Path) -> str:
    """A SHA-256 of what *project* sets up for a solve: the conditions, the
    parts' powers and models, the stackup and materials, the placed parts
    and the variant. The same setup gives the same fingerprint wherever the
    design is kept (paths are taken from the design's folder)."""
    if project is None:
        doc: dict[str, Any] = {}
    else:
        full = project.to_dict(Path(design).resolve().parent)
        doc = {k: full.get(k) for k in _SETUP_KEYS}
    text = json.dumps(doc, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
