"""Tables as people keep them: a CSV or tab-separated file, an Excel
workbook, or a block copied out of a spreadsheet.

Everything is read to a :class:`Table`, a grid of cell texts, which
:mod:`fyta.importers.part_data` then finds headings and values in. Nothing
here knows what the columns mean.

Workbooks (``.xlsx`` / ``.xlsm``) are read with openpyxl, imported only when
one is opened. A formula cell gives the value Excel last saved for it; a
workbook written by a tool and never opened in Excel has none, which is
noted. The older ``.xls`` and ``.ods`` are not read.
"""
from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from pathlib import Path

from fyta.importers.placement import read_text, sniff_delimiter

WORKBOOK_SUFFIXES = (".xlsx", ".xlsm")
_OLD_WORKBOOK_SUFFIXES = (".xls", ".ods", ".xlsb")
#: For a file dialog.
FILE_FILTER = ("Tables (*.csv *.tsv *.txt *.xlsx *.xlsm);;Excel workbooks (*.xlsx *.xlsm);;"
               "Text (*.csv *.tsv *.txt);;All files (*)")


@dataclass
class Table:
    """A grid of cell texts, every row as long as the widest."""
    rows: list[list[str]]
    #: Where it came from, for messages: the file's name, or "Clipboard".
    name: str = ""
    #: The worksheet read, and all the workbook has (empty for text).
    sheet: str = ""
    sheets: tuple[str, ...] = ()
    #: What the reader had to assume or could not read.
    notes: tuple[str, ...] = ()

    @property
    def n_cols(self) -> int:
        return len(self.rows[0]) if self.rows else 0

    def column(self, index: int) -> list[str]:
        return [r[index] if index < len(r) else "" for r in self.rows]


def clean_cell(text: str) -> str:
    """A cell's text: trimmed, non-breaking spaces as spaces, and the
    ``="+3V3"`` form FYTA's own export protects text with unwrapped."""
    t = str(text).replace(" ", " ").strip()
    if len(t) >= 4 and t.startswith('="') and t.endswith('"'):
        t = t[2:-1].replace('""', '"').strip()
    return t


def _square(rows: list[list[str]]) -> list[list[str]]:
    """Trailing empty rows and columns dropped, every row the same length."""
    rows = [[clean_cell(c) for c in r] for r in rows]
    while rows and not any(rows[-1]):
        rows.pop()
    width = max((max((i + 1 for i, c in enumerate(r) if c), default=0) for r in rows),
                default=0)
    return [r[:width] + [""] * (width - len(r)) for r in rows]


def is_workbook(path: str | Path) -> bool:
    return Path(path).suffix.lower() in WORKBOOK_SUFFIXES


def parse_text(text: str, *, name: str = "") -> Table:
    """A table from delimited text: commas, tabs or semicolons, whichever the
    first lines use most. Quoted cells may hold the delimiter and line
    breaks."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    counts: dict[str, int] = {}
    for line in [ln for ln in text.split("\n") if ln.strip()][:10]:
        d = sniff_delimiter(line)
        if d is not None:
            counts[d] = counts.get(d, 0) + 1
    if not counts:
        # One column (a package name may hold spaces, so they do not split).
        return Table(_square([[ln] for ln in text.split("\n")]), name=name)
    # A tie prefers tab, then semicolon, then comma (as sniff_delimiter).
    delimiter = max(("\t", ";", ","), key=lambda d: counts.get(d, 0))
    rows = list(csv.reader(io.StringIO(text), delimiter=delimiter))
    return Table(_square(rows), name=name)


def _cell_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, float):
        if value.is_integer() and abs(value) < 1e15:
            return str(int(value))
        return format(value, ".12g")
    return str(value)


def _check_workbook(path: Path) -> None:
    import zipfile

    from fyta.limits import MAX_WORKBOOK_BYTES, check_zip
    try:
        with zipfile.ZipFile(path) as zf:
            check_zip(zf, MAX_WORKBOOK_BYTES, path.name)
    except zipfile.BadZipFile:
        pass        # openpyxl says so


def sheet_names(path: str | Path) -> tuple[str, ...]:
    """A workbook's worksheets, in order (none for a text file)."""
    p = Path(path)
    if not is_workbook(p):
        return ()
    from openpyxl import load_workbook
    _check_workbook(p)
    wb = load_workbook(p, read_only=True)
    try:
        return tuple(wb.sheetnames)
    finally:
        wb.close()


def read_workbook(path: str | Path, sheet: str | None = None) -> Table:
    """One worksheet of a workbook (*sheet*, or the one that was open when it
    was saved)."""
    from openpyxl import load_workbook
    p = Path(path)
    _check_workbook(p)
    try:
        wb = load_workbook(p, read_only=True, data_only=True)
    except Exception as e:  # noqa: BLE001 - openpyxl raises many kinds
        raise ValueError(f"{p.name}: not a workbook Excel can open ({e})") from e
    try:
        names = tuple(wb.sheetnames)
        if not names:
            raise ValueError(f"{p.name}: the workbook has no worksheets")
        if sheet is not None and sheet not in names:
            raise ValueError(f"{p.name}: no worksheet called {sheet!r}")
        ws = wb[sheet] if sheet is not None else (wb.active or wb[names[0]])
        title = ws.title
        values = [list(r) for r in ws.iter_rows(values_only=True)]
    finally:
        wb.close()
    notes: list[str] = []
    unsaved = _unsaved_formulas(p, title, values)
    if unsaved:
        notes.append(f"{unsaved} formula cell(s) have no saved value and read as blank: "
                     "open the workbook in Excel and save it.")
    rows = [[_cell_text(v) for v in r] for r in values]
    return Table(_square(rows), name=p.name, sheet=title, sheets=names, notes=tuple(notes))


def _unsaved_formulas(path: Path, sheet: str, values: list[list]) -> int:
    """How many of the sheet's formulas have no value saved with them."""
    from openpyxl import load_workbook
    try:
        wb = load_workbook(path, read_only=True, data_only=False)
    except Exception:  # noqa: BLE001 - the values were read; this is only a note
        return 0
    try:
        n = 0
        for r, row in enumerate(wb[sheet].iter_rows(values_only=True)):
            for c, v in enumerate(row):
                if isinstance(v, str) and v.startswith("=") and len(v) > 1:
                    got = values[r][c] if r < len(values) and c < len(values[r]) else None
                    if got is None:
                        n += 1
        return n
    finally:
        wb.close()


def read_table(path: str | Path, sheet: str | None = None) -> Table:
    """A table from a file: a workbook's *sheet*, or delimited text."""
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix in _OLD_WORKBOOK_SUFFIXES:
        raise ValueError(f"{p.name}: {suffix} workbooks are not read; save it as .xlsx or "
                         "as CSV")
    if suffix in WORKBOOK_SUFFIXES:
        return read_workbook(p, sheet)
    return parse_text(read_text(p), name=p.name)
