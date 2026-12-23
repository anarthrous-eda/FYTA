# Copied from FYSA (github.com/anarthrous-eda/FYSA) fysa/report/__init__.py at commit
# 4999f4b, with names changed for FYTA. AGPL-3.0-or-later; see NOTICE.
"""Design report: an HTML or PDF record of a board's thermal review.

:func:`build_report` gathers the numbers into a :class:`Report`;
:func:`write_report` renders it; :mod:`fyta.report.files` names it, says
where it goes and fingerprints the design it is of. The viewer's Reports >
Generate Report… and the ``FYTA report`` CLI command are both thin wrappers
over these (as in FYPA's :mod:`fypa.report`).
"""
from __future__ import annotations

from pathlib import Path

from fyta.report.collect import build_report
from fyta.report.model import Report, ReportSettings, report_to_json

__all__ = ["Report", "ReportSettings", "build_report", "report_to_json", "write_report"]


def write_report(report: Report, path: str | Path, fmt: str | None = None,
                 *, json_sidecar: bool = False) -> list[Path]:
    """Render ``report`` to ``path`` as ``"html"``, ``"pdf"`` or ``"both"``
    (from the suffix when ``fmt`` is omitted). ``both`` writes the HTML and
    the PDF under the same name. With ``json_sidecar`` the numbers are also
    written beside it as ``<name>.json``. The folder is made when it is not
    there. Returns the files written."""
    from fyta.atomic_write import write_bytes, write_text
    from fyta.report.files import format_exts
    path = Path(path)
    fmt = (fmt or path.suffix.lstrip(".") or "html").lower()
    if fmt == "htm":
        fmt = "html"
    exts = format_exts(fmt)
    path.parent.mkdir(parents=True, exist_ok=True)
    written = []
    for ext in exts:
        # The name as given when it already says the type (".htm" stays).
        out = path if path.suffix.lower().lstrip(".") in (ext, ext[:3]) else \
            path.with_suffix("." + ext)
        if ext == "html":
            from fyta.report.html import render_html
            write_text(out, render_html(report))
        else:
            from fyta.report.pdf import render_pdf
            write_bytes(out, render_pdf(report))
        written.append(out)
    if json_sidecar:
        j = path.with_suffix(".json")
        write_text(j, report_to_json(report))
        written.append(j)
    return written
