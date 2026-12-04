# Copied from FYSA (github.com/anarthrous-eda/FYSA) fysa/report/__init__.py at commit
# 4999f4b, with names changed for FYTA. AGPL-3.0-or-later; see NOTICE.
"""Design report: an HTML or PDF record of a board's thermal review.

:func:`build_report` gathers the numbers into a :class:`Report`;
:func:`write_report` renders it. The viewer's Reports > Generate Report… and
the ``FYTA report`` CLI command are both thin wrappers over these (as in
FYPA's :mod:`fypa.report`).
"""
from __future__ import annotations

from pathlib import Path

from fyta.report.collect import build_report
from fyta.report.model import Report, ReportSettings, report_to_json

__all__ = ["Report", "ReportSettings", "build_report", "report_to_json", "write_report"]


def write_report(report: Report, path: str | Path, fmt: str | None = None,
                 *, json_sidecar: bool = False) -> list[Path]:
    """Render ``report`` to ``path`` as ``"html"`` or ``"pdf"`` (from the
    suffix when ``fmt`` is omitted). With ``json_sidecar`` the numbers are
    also written beside it as ``<name>.json``. Returns the files written."""
    path = Path(path)
    fmt = (fmt or path.suffix.lstrip(".") or "html").lower()
    if fmt == "html":
        from fyta.report.html import render_html
        path.write_text(render_html(report), encoding="utf-8")
    elif fmt == "pdf":
        from fyta.report.pdf import render_pdf
        path.write_bytes(render_pdf(report))
    else:
        raise ValueError(f"Unknown report format {fmt!r} (use html or pdf)")
    written = [path]
    if json_sidecar:
        j = path.with_suffix(".json")
        j.write_text(report_to_json(report), encoding="utf-8")
        written.append(j)
    return written
