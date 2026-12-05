"""Bills of materials: which part number goes on which designator.

A placement file (:mod:`fyta.importers.placement`) says where parts are but
rarely what they are; the BOM supplies the manufacturer part number so
Auto Setup can match each part to a data sheet. BOMs are spreadsheets first
and files second, so the reader takes comma, tab or semicolon separated text
with the header on any line (title blocks above it are skipped), finds its
columns by alias, and expands designator lists. Anything it had to skip or
found inconsistent is returned in :attr:`BomRead.notes`.

Excel workbooks are not read here (only Import Part Data reads them,
:mod:`fyta.importers.tables`): save the sheet as CSV or tab-separated text.
"""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path

from fyta.importers.placement import (
    decode_text,
    header_key,
    refuse_workbook,
    sniff_delimiter,
    split_fields,
)


@dataclass(frozen=True)
class BomLine:
    designators: tuple[str, ...]
    mpn: str = ""
    manufacturer: str = ""
    value: str = ""
    footprint: str = ""
    description: str = ""
    quantity: int | None = None


@dataclass(frozen=True)
class BomRead:
    lines: tuple[BomLine, ...]
    #: Skipped rows and inconsistencies, for the user to read.
    notes: tuple[str, ...]

    def by_designator(self) -> dict[str, BomLine]:
        """Each designator's line; a designator listed twice keeps its first."""
        out: dict[str, BomLine] = {}
        for line in self.lines:
            for d in line.designators:
                out.setdefault(d, line)
        return out


#: Header aliases per role as (key, rank); the lowest rank present wins.
#: Keys are header_key() forms: lower case, letters and digits only.
_ALIASES: dict[str, dict[str, int]] = {
    "designators": {"designator": 0, "designators": 0, "reference": 0, "references": 0,
                    "ref": 0, "refs": 0, "refdes": 0, "refdesignator": 0,
                    "refdesignators": 0, "partreference": 0, "partreferences": 0},
    "quantity": {"quantity": 0, "qty": 0, "qnty": 0},
    "value": {"value": 0, "val": 0, "comment": 1},
    "footprint": {"footprint": 0, "package": 0, "pcbfootprint": 0, "casepackage": 0,
                  "case": 1},
    "manufacturer": {"manufacturer": 0, "mfr": 0, "mfg": 0, "manufacturername": 0,
                     "mfrname": 0, "make": 1},
    # An explicit manufacturer part number beats a bare "Part Number", which
    # in many BOMs is the company's internal stock number.
    "mpn": {"mpn": 0, "mfrpn": 0, "mfgpn": 0, "manufacturerpartnumber": 0,
            "manufacturerpartno": 0, "manufacturerpn": 0, "mfrpartnumber": 0,
            "mfrpart": 0, "mfrpartno": 0, "mfgpartnumber": 0, "mfgpart": 0,
            "mfgpartno": 0, "partnumber": 1, "partno": 1, "pn": 1, "partnum": 1},
    "description": {"description": 0, "desc": 0, "partdescription": 1},
}
#: Columns from a distributor ("Supplier Part Number 1", "Digi-Key Part
#: Number", "Mouser #") hold order codes, never the manufacturer's number.
_DISTRIBUTOR_RE = re.compile(
    r"\b(supplier|digi-?key|mouser|farnell|newark|element\s*14|lcsc|arrow|avnet|rs|"
    r"tme|vendor|distributor|order)\b", re.IGNORECASE)


def _map_columns(fields: list[str]) -> dict[str, tuple[int, int]]:
    """role -> (column index, rank). Earlier columns win ties (``... 1`` before ``... 2``)."""
    found: dict[str, tuple[int, int]] = {}
    for i, cell in enumerate(fields):
        key = header_key(cell)[0]
        distributor = bool(_DISTRIBUTOR_RE.search(cell))
        for role, aliases in _ALIASES.items():
            rank = aliases.get(key)
            if rank is None:
                # Altium ActiveBOM numbers its sourcing columns: "Manufacturer 1".
                rank = aliases.get(re.sub(r"\d+$", "", key))
            if rank is None:
                continue
            if distributor and role in ("mpn", "manufacturer"):
                continue
            if role not in found or rank < found[role][1]:
                found[role] = (i, rank)
    return found


# One range token: same alphabetic prefix on both ends ("R1-R4") or none on
# the second ("R1-4"). Leading zeros are kept ("R01-R03" -> R01, R02, R03).
_RANGE_RE = re.compile(r"^([A-Za-z_]+)(\d+)-(?:([A-Za-z_]+))?(\d+)$")
#: A range longer than this is a typo, not a BOM line; keep it literal.
_MAX_RANGE = 10000


def expand_designators(text: str) -> tuple[str, ...]:
    """Designator list -> designators, in order, without repeats.

    Separators are commas, semicolons and whitespace. A token is expanded as
    a range only when it is ``<letters><n>-<letters><m>`` with the *same*
    letters on both sides, or ``<letters><n>-<m>``, and n <= m: ``R1-R4``,
    ``R1-4``, ``C10-C12``. Anything else containing a hyphen (``U1-A``,
    ``J1-R2``, ``TP-GND``, ``R4-R1``) is a designator in its own right and is
    kept as written. Spaces around a hyphen (``R1 - R4``) and en dashes are
    treated as a plain hyphen.
    """
    t = re.sub(r"\s*[-–]\s*", "-", text.strip())
    out: dict[str, None] = {}
    for tok in re.split(r"[,;\s]+", t):
        if not tok:
            continue
        m = _RANGE_RE.match(tok)
        if m and (m.group(3) is None or m.group(3) == m.group(1)):
            prefix, a, b = m.group(1), m.group(2), m.group(4)
            lo, hi = int(a), int(b)
            if lo <= hi and hi - lo < _MAX_RANGE:
                width = len(a) if a.startswith("0") else 0
                for n in range(lo, hi + 1):
                    out.setdefault(f"{prefix}{n:0{width}d}" if width else f"{prefix}{n}")
                continue
        out.setdefault(tok)
    return tuple(out)


def _parse_quantity(text: str) -> int | None:
    t = text.strip()
    if not t:
        return None
    try:
        q = float(t.replace(",", "."))
    except ValueError:
        return None
    return int(q) if q.is_integer() else None


def read_bom(path: str | Path) -> BomRead:
    """Read a BOM file from disk; see :func:`parse_bom`."""
    p = Path(path)
    refuse_workbook(p)
    return parse_bom(decode_text(p.read_bytes()), name=p.name)


def parse_bom(text: str, *, name: str = "") -> BomRead:
    """Parse BOM text. The header is the first line naming a designator column
    and at least one other known column; lines above it are a title block.

    Raises ValueError when no such header exists.
    """
    lines = text.splitlines()
    header_index = -1
    delimiter: str | None = None
    fields: list[str] = []
    cols: dict[str, tuple[int, int]] = {}
    for i, raw in enumerate(lines):
        if not raw.strip():
            continue
        d = sniff_delimiter(raw)
        f = split_fields(raw, d)
        c = _map_columns(f)
        if "designators" in c and len(c) >= 2:
            header_index, delimiter, fields, cols = i, d, f, c
            break
    if header_index < 0:
        raise ValueError(f"{name or 'BOM text'}: no header row with a designator column")

    notes: list[str] = []
    if "mpn" not in cols:
        notes.append("No manufacturer part number column; parts cannot be matched by MPN.")
    elif cols["mpn"][1] > 0:
        notes.append(f"No explicit manufacturer part number column; used "
                     f"'{fields[cols['mpn'][0]]}'.")

    # Line ends kept so csv can rebuild quoted cells that span lines.
    body = text.splitlines(keepends=True)[header_index + 1:]
    if delimiter is None:
        rows = ((n, split_fields(r, None)) for n, r in enumerate(body, header_index + 2))
    else:
        reader = csv.reader(body, delimiter=delimiter, skipinitialspace=True)
        # csv handles quoted cells spanning lines; line_num is the last line read.
        rows = ((header_index + 1 + reader.line_num, r) for r in reader)

    def cell(row: list[str], role: str) -> str:
        c = cols.get(role)
        return row[c[0]].strip() if c is not None and c[0] < len(row) else ""

    out: list[BomLine] = []
    seen: dict[str, int] = {}
    for lineno, row in rows:
        if not any(f.strip() for f in row):
            continue
        designators = expand_designators(cell(row, "designators"))
        if not designators:
            notes.append(f"Line {lineno}: no designator; skipped.")
            continue
        qty_text = cell(row, "quantity")
        quantity = _parse_quantity(qty_text)
        if qty_text and quantity is None:
            notes.append(f"Line {lineno}: quantity '{qty_text}' is not a whole number.")
        elif quantity is not None and quantity != len(designators):
            notes.append(f"Line {lineno}: quantity {quantity} but {len(designators)} "
                         f"designator(s) ({', '.join(designators)}).")
        for d in designators:
            if d in seen:
                notes.append(f"Line {lineno}: {d} already listed on line {seen[d]}; "
                             "the first is used.")
            else:
                seen[d] = lineno
        out.append(BomLine(
            designators=designators, mpn=cell(row, "mpn"),
            manufacturer=cell(row, "manufacturer"), value=cell(row, "value"),
            footprint=cell(row, "footprint"), description=cell(row, "description"),
            quantity=quantity))
    return BomRead(tuple(out), tuple(notes))
