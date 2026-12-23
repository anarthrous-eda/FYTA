"""Pick-and-place (centroid) files: where each part sits on the board.

FYTA reads one when the board itself carries no parts, as a board built from
Gerber files does: each row becomes a part at its position, and a BOM
(:mod:`fyta.importers.bom`) then gives those parts part numbers. The reader
is deliberately forgiving, because placement files come from many tools and
are often hand-edited in a spreadsheet; whatever it had to assume or skip is
returned in :attr:`PlacementRead.notes` for the user to read rather than
being silently guessed.

Formats recognised (layouts as the tools write them):

* **KiCad footprint position file, ASCII** (``.pos``; pcbnew *File >
  Fabrication Outputs > Component Placement*, ``kicad-cli pcb export pos``).
  A ``### Footprint positions`` (KiCad 6+) or ``### Module positions``
  (KiCad 5 and earlier) banner, ``## Unit = mm, Angle = deg.`` (or
  ``inches``), ``## Side : top|bottom|All``, then the column header as a
  comment, ``# Ref Val Package PosX PosY Rot Side``, whitespace-aligned rows
  and ``## End``.
* **KiCad footprint position file, CSV**: the same columns as a plain CSV
  header ``Ref,Val,Package,PosX,PosY,Rot,Side`` with quoted text fields. It
  states no units (KiCad writes mm unless the user picked inches), so mm is
  assumed and noted.
* **Altium Pick and Place** (``Pick Place for <board>.txt``/``.csv``,
  OutJob *Assembly Outputs > Generates pick and place files*). A preamble
  (``Altium Designer Pick and Place Locations``, the PcbDoc path, a rule of
  ``=``, ``Units used: mm``/``mil``, date and variant), then a quoted header
  such as ``"Designator","Comment","Layer","Footprint","Center-X(mm)",
  "Center-Y(mm)","Rotation","Description"``. Altium can also write
  ``Ref-X``/``Ref-Y`` (footprint origin) and ``Pad-X``/``Pad-Y`` (pin 1)
  columns, and older releases wrote ``Mid X``/``Ref X``/``Pad X`` with a
  ``TB`` side column and values such as ``1234.5mil``. The part centre
  (Center/Mid) is preferred, then the origin (Ref), then pin 1 (Pad).
* **Eagle mount files** (``.mnt`` top, ``.mnb`` bottom, from Eagle's
  ``mountsmd.ulp``): headerless rows ``name x y rotation value package`` in
  mm; the side comes from the extension.
* **Generic CSV / TSV / semicolon / whitespace tables** with a header row
  anywhere in the file (preamble lines are skipped until a line names a
  designator, X and Y column), recognised by header aliases; see
  ``_ALIASES``. Semicolon files may use a decimal comma.

Units come, in order of precedence, from a suffix on the value
(``12.5mm``, ``500mil``), a suffix on the column (``Center-X(mil)``), or a
header line (``Units used = mm``, ``Unit: mil``); otherwise mm is assumed and
noted. Coordinates are returned in mm, rotation in degrees as written.

Excel workbooks are not read here (only Import Part Data reads them,
:mod:`fyta.importers.tables`): export the sheet as CSV.
"""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path

from fyta.limits import MAX_TABLE_BYTES, check_size

#: Millimetres per unit, keyed by the canonical unit name.
_MM_PER_UNIT: dict[str, float] = {"mm": 1.0, "mil": 0.0254, "inch": 25.4}

_UNIT_WORD = r"mm|millimet(?:er|re)s?|mils?|thou|inch(?:es)?|in|\""


def unit_name(word: str) -> str | None:
    """Canonical unit (``mm``/``mil``/``inch``) for a unit word, else None."""
    w = word.strip().lower()
    if w in ("mm",) or w.startswith("millimet"):
        return "mm"
    if w in ("mil", "mils", "thou"):
        return "mil"
    if w in ("in", "inch", "inches", '"'):
        return "inch"
    return None


# "Units used: mm" (Altium), "## Unit = mm, Angle = deg." (KiCad), "Unit: mil".
_UNITS_LINE_RE = re.compile(
    rf"\bunits?\b(?:\s+used)?\s*[:=]\s*({_UNIT_WORD})\b", re.IGNORECASE)
# A unit in brackets on a column name: "Center-X(mm)", "X [mil]".
_COL_UNIT_RE = re.compile(rf"[\(\[]\s*({_UNIT_WORD})\s*[\)\]]", re.IGNORECASE)
# A number with an optional unit after it: "12.5", "-3e-1", "500mil", "1.2 in".
_NUMBER_RE = re.compile(
    rf"^\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s*({_UNIT_WORD})?\s*$",
    re.IGNORECASE)
_DECIMAL_COMMA_RE = re.compile(r"^\s*[+-]?\d+,\d+\s*$")
# Whitespace-delimited tokens; a double-quoted run is one token.
_TOKEN_RE = re.compile(r'"([^"]*)"|(\S+)')


# --- helpers shared with fyta.importers.bom ------------------------------------

def decode_text(data: bytes) -> str:
    """Decode a text export whatever tool wrote it.

    Excel's "Unicode Text" export is UTF-16 with a BOM; Altium and older
    Windows tools write the ANSI code page; everything else is UTF-8 (often
    with a BOM from Excel's "CSV UTF-8"). cp1252 never fails, so it is last.
    """
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")


def read_text(path: Path) -> str:
    """The text of a table the user picked."""
    check_size(path, MAX_TABLE_BYTES)
    return decode_text(path.read_bytes())


def refuse_workbook(path: Path) -> None:
    """Workbooks are binary; reading one as text gives a useless message."""
    if path.suffix.lower() in (".xlsx", ".xlsm", ".xls", ".ods"):
        raise ValueError(
            f"{path.name}: spreadsheet workbooks are not read; "
            "save the sheet as CSV (comma or tab separated) and load that")


def sniff_delimiter(line: str) -> str | None:
    """The field delimiter of *line*: ``,``, tab or ``;``; None = whitespace.

    Counted outside double quotes so a quoted ``"Res, 1%"`` does not make a
    tab file look comma-separated. A tie prefers tab, then semicolon, then
    comma, because the rarer delimiters are only present on purpose.
    """
    counts = {"\t": 0, ";": 0, ",": 0}
    in_quotes = False
    for ch in line:
        if ch == '"':
            in_quotes = not in_quotes
        elif not in_quotes and ch in counts:
            counts[ch] += 1
    best = max(counts, key=lambda d: counts[d])
    return best if counts[best] else None


def split_fields(line: str, delimiter: str | None) -> list[str]:
    """Split one line into stripped fields (quotes removed)."""
    if delimiter is None:
        return [m.group(1) if m.group(1) is not None else m.group(2)
                for m in _TOKEN_RE.finditer(line)]
    row = next(csv.reader([line], delimiter=delimiter, skipinitialspace=True), [])
    return [f.strip() for f in row]


def header_key(cell: str) -> tuple[str, str | None]:
    """A header cell as (key, unit): ``"Center-X(mm)"`` -> ``("centerx", "mm")``.

    The key is lower-case letters and digits only, so ``Mid X``, ``Mid-X``
    and ``mid_x`` all compare equal against the alias tables.
    """
    unit = None
    m = _COL_UNIT_RE.search(cell)
    if m:
        unit = unit_name(m.group(1))
        cell = cell[:m.start()] + cell[m.end():]
    return re.sub(r"[^a-z0-9]", "", cell.lower()), unit


def parse_number(text: str, *, decimal_comma: bool = False) -> tuple[float, str | None] | None:
    """``"12.5mm"`` -> ``(12.5, "mm")``; ``"3"`` -> ``(3.0, None)``; junk -> None."""
    t = text.strip()
    if decimal_comma and _DECIMAL_COMMA_RE.match(t):
        t = t.replace(",", ".")
    m = _NUMBER_RE.match(t)
    if not m:
        return None
    return float(m.group(1)), (unit_name(m.group(2)) if m.group(2) else None)


# --- placement ----------------------------------------------------------------------

@dataclass(frozen=True)
class Placement:
    designator: str
    x_mm: float
    y_mm: float
    rotation_deg: float
    side: str            # "top" | "bottom"
    footprint: str = ""
    value: str = ""
    description: str = ""


@dataclass(frozen=True)
class PlacementRead:
    placements: tuple[Placement, ...]
    #: e.g. "KiCad .pos (ASCII)", "Altium Pick Place", "CSV".
    source_format: str
    #: What the file said, or what was assumed: "mm", "mil" or "inch".
    units: str
    #: Assumptions made and lines skipped, for the user to read.
    notes: tuple[str, ...]


#: Header aliases per role, as (key, rank): the lowest rank present wins, so a
#: file with both Center-X and Pad-X uses the centre.
_ALIASES: dict[str, dict[str, int]] = {
    "designator": {"designator": 0, "ref": 0, "refdes": 0, "reference": 0,
                   "refdesignator": 0, "designators": 0, "part": 1, "name": 1},
    "x": {"centerx": 0, "centrex": 0, "midx": 0, "posx": 0, "x": 0, "xpos": 0,
          "positionx": 0, "locationx": 0, "xcoord": 0, "xcoordinate": 0,
          "refx": 1, "padx": 2},
    "y": {"centery": 0, "centrey": 0, "midy": 0, "posy": 0, "y": 0, "ypos": 0,
          "positiony": 0, "locationy": 0, "ycoord": 0, "ycoordinate": 0,
          "refy": 1, "pady": 2},
    "rotation": {"rotation": 0, "rot": 0, "angle": 0, "orientation": 0, "rotate": 0},
    "side": {"layer": 0, "side": 0, "tb": 0, "mountside": 0, "placementside": 0},
    "footprint": {"footprint": 0, "package": 0, "pattern": 0, "pcbfootprint": 0,
                  "case": 1},
    "value": {"value": 0, "val": 0, "comment": 1},
    "description": {"description": 0, "desc": 0},
}
_ALL_KEYS = {k for aliases in _ALIASES.values() for k in aliases}

_TOP = {"top", "toplayer", "t", "fcu", "front", "f", "topside", "component", "comp"}
_BOTTOM = {"bottom", "bottomlayer", "b", "bcu", "back", "bot", "bottomside", "solder"}

_KICAD_COLUMNS = ["ref", "val", "package", "posx", "posy", "rot", "side"]


def normalise_side(text: str) -> str | None:
    """``TopLayer``/``T``/``F.Cu``/``Front`` -> ``"top"``; bottom alike; else None."""
    k = re.sub(r"[^a-z]", "", text.lower())
    if k in _TOP:
        return "top"
    if k in _BOTTOM:
        return "bottom"
    return None


@dataclass
class _Column:
    index: int
    rank: int
    unit: str | None


def _map_columns(keys: list[tuple[str, str | None]]) -> dict[str, _Column]:
    found: dict[str, _Column] = {}
    for i, (key, unit) in enumerate(keys):
        for role, aliases in _ALIASES.items():
            rank = aliases.get(key)
            if rank is None:
                continue
            if role not in found or rank < found[role].rank:
                found[role] = _Column(i, rank, unit)
    return found


def _merge_spaced_header(fields: list[str]) -> list[str]:
    """Rejoin two-word column names split by whitespace (``Mid X`` -> one field).

    Old Altium text files separate columns with spaces yet name them
    ``Mid X``/``Ref X``/``Pad X``; any adjacent pair whose concatenation is a
    known alias is taken as one column.
    """
    out: list[str] = []
    i = 0
    while i < len(fields):
        if i + 1 < len(fields):
            joined = f"{fields[i]} {fields[i + 1]}"
            if header_key(joined)[0] in _ALL_KEYS:
                out.append(joined)
                i += 2
                continue
        out.append(fields[i])
        i += 1
    return out


def _side_from_name(name: str) -> str | None:
    """Side implied by the file name: ``.mnb``/``*-bottom.pos`` -> bottom."""
    n = Path(name).name.lower()
    if n.endswith(".mnb"):
        return "bottom"
    if n.endswith(".mnt"):
        return "top"
    stem = Path(n).stem
    if re.search(r"(^|[^a-z])(bottom|bot)([^a-z]|$)", stem):
        return "bottom"
    if re.search(r"(^|[^a-z])top([^a-z]|$)", stem):
        return "top"
    return None


def read_placement(path: str | Path) -> PlacementRead:
    """Read a placement file from disk; see :func:`parse_placement`."""
    p = Path(path)
    refuse_workbook(p)
    return parse_placement(read_text(p), name=p.name)


def parse_placement(text: str, *, name: str = "") -> PlacementRead:
    """Parse placement text; *name* (the file name) supplies side hints.

    Raises ValueError when no header row and no Eagle-style rows are found,
    since an empty result would otherwise look like a board with no parts.
    """
    lines = text.splitlines()
    notes: list[str] = []
    header_unit: str | None = None
    header_side: str | None = None
    preamble: list[str] = []

    for i, raw in enumerate(lines):
        line = raw.strip()
        if not line:
            continue
        m = _UNITS_LINE_RE.search(line)
        if m and header_unit is None:
            header_unit = unit_name(m.group(1))
        ms = re.match(r"^#+\s*side\s*:\s*(\w+)", line, re.IGNORECASE)
        if ms:
            header_side = normalise_side(ms.group(1))
        candidate = line.lstrip("#").strip() if line.startswith("#") else line
        delimiter = sniff_delimiter(candidate)
        fields = split_fields(candidate, delimiter)
        if delimiter is None:
            fields = _merge_spaced_header(fields)
        keys = [header_key(f) for f in fields]
        cols = _map_columns(keys)
        if {"designator", "x", "y"} <= cols.keys():
            fmt = _format_name(preamble, [k for k, _ in keys], cols, delimiter)
            return _parse_table(lines, i, fields, keys, cols, delimiter, fmt,
                                header_unit, header_side or _side_from_name(name),
                                notes, name)
        preamble.append(line.lower())

    return _parse_eagle(lines, name, notes)


def _format_name(preamble: list[str], keys: list[str], cols: dict[str, _Column],
                 delimiter: str | None) -> str:
    head = " ".join(preamble)
    if ("footprint positions" in head or "module positions" in head
            or keys[:7] == _KICAD_COLUMNS):
        return "KiCad .pos (ASCII)" if delimiter is None else "KiCad .pos (CSV)"
    if ("altium" in head or "pick and place locations" in head
            or any(k in keys for k in ("centerx", "midx", "refx", "padx"))):
        return "Altium Pick Place"
    return {",": "CSV", "\t": "TSV", ";": "CSV (semicolon)"}.get(
        delimiter or "", "whitespace-delimited text")


def _parse_table(lines: list[str], header_index: int, fields: list[str],
                 keys: list[tuple[str, str | None]], cols: dict[str, _Column],
                 delimiter: str | None, fmt: str, header_unit: str | None,
                 default_side: str | None, notes: list[str], name: str) -> PlacementRead:
    ncols = len(fields)
    decimal_comma = delimiter not in (",", None)
    file_unit = cols["x"].unit or cols["y"].unit or header_unit
    for role in ("x", "y"):
        if cols[role].rank > 0:
            notes.append(f"No part-centre {role.upper()} column; used "
                         f"'{fields[cols[role].index]}' instead.")
    if "rotation" not in cols:
        notes.append("No rotation column; rotation 0 assumed for every part.")
    if "side" not in cols:
        side_text = default_side or "top"
        why = "from the file name/header" if default_side else "assumed"
        notes.append(f"No side column; every part placed on the {side_text} ({why}).")

    placements: list[Placement] = []
    first_line: dict[str, int] = {}
    assumed_mm = False
    unit_seen: str | None = None
    side_assumed = 0

    def cell(row: list[str], role: str) -> str:
        c = cols.get(role)
        return row[c.index].strip() if c is not None and c.index < len(row) else ""

    for i in range(header_index + 1, len(lines)):
        lineno = i + 1
        line = lines[i].strip()
        if not line or line.startswith("#"):
            continue
        row = split_fields(line, delimiter)
        if delimiter is None and len(row) > ncols > 0:
            # Spaces inside the last column (usually a comment/description).
            row = row[:ncols - 1] + [" ".join(row[ncols - 1:])]
        designator = cell(row, "designator")
        if not designator:
            notes.append(f"Line {lineno}: no designator; skipped.")
            continue
        coords: list[float] = []
        for role in ("x", "y"):
            raw = cell(row, role)
            parsed = parse_number(raw, decimal_comma=decimal_comma)
            if parsed is None:
                break
            value, unit = parsed
            if unit is None:
                unit = file_unit
            if unit is None:
                unit, assumed_mm = "mm", True
            unit_seen = unit_seen or unit
            coords.append(value * _MM_PER_UNIT[unit])
        if len(coords) != 2:
            notes.append(f"Line {lineno} ({designator}): X/Y "
                         f"'{cell(row, 'x')}', '{cell(row, 'y')}' not numbers; skipped.")
            continue
        if designator in first_line:
            notes.append(f"Line {lineno}: duplicate designator {designator}; kept the "
                         f"first (line {first_line[designator]}).")
            continue
        first_line[designator] = lineno

        rotation = 0.0
        rot_text = cell(row, "rotation")
        if rot_text:
            rot = parse_number(re.sub(r"\s*(°|deg(rees)?)\s*$", "", rot_text,
                                      flags=re.IGNORECASE), decimal_comma=decimal_comma)
            if rot is None:
                notes.append(f"Line {lineno} ({designator}): rotation '{rot_text}' "
                             "not a number; 0 used.")
            else:
                rotation = rot[0]

        side = default_side or "top"
        if "side" in cols:
            side_text = cell(row, "side")
            got = normalise_side(side_text)
            if got is None:
                side_assumed += 1
            else:
                side = got

        placements.append(Placement(
            designator=designator, x_mm=coords[0], y_mm=coords[1],
            rotation_deg=rotation, side=side, footprint=cell(row, "footprint"),
            value=cell(row, "value"), description=cell(row, "description")))

    if side_assumed:
        notes.append(f"{side_assumed} row(s) had no recognisable side; placed on the "
                     f"{default_side or 'top'}.")
    if assumed_mm:
        notes.append("The file states no units; millimetres assumed.")
    units = file_unit or unit_seen or "mm"
    return PlacementRead(tuple(placements), fmt, units, tuple(notes))


def _parse_eagle(lines: list[str], name: str, notes: list[str]) -> PlacementRead:
    """Headerless ``name x y rotation value package`` rows (Eagle mountsmd.ulp)."""
    side = _side_from_name(name)
    if side is None:
        side = "top"
        notes.append("Eagle-style mount rows with no .mnt/.mnb extension; "
                     "parts placed on the top.")
    placements: list[Placement] = []
    first_line: dict[str, int] = {}
    rows = 0
    for i, raw in enumerate(lines):
        lineno = i + 1
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        tok = split_fields(line, None)
        nums = [parse_number(t) for t in tok[1:4]]
        if len(tok) < 4 or any(n is None for n in nums):
            notes.append(f"Line {lineno}: not a 'name x y rotation value package' row; "
                         "skipped.")
            continue
        rows += 1
        x, y, rot = (n[0] * _MM_PER_UNIT[n[1] or "mm"] for n in nums if n is not None)
        rest = tok[4:]
        value = " ".join(rest[:-1]) if len(rest) >= 2 else ""
        package = rest[-1] if rest else ""
        if tok[0] in first_line:
            notes.append(f"Line {lineno}: duplicate designator {tok[0]}; kept the "
                         f"first (line {first_line[tok[0]]}).")
            continue
        first_line[tok[0]] = lineno
        placements.append(Placement(tok[0], x, y, rot, side, package, value))
    if not rows:
        raise ValueError(
            f"{name or 'placement text'}: no placement header (designator, X and Y "
            "columns) and no Eagle mount rows found")
    notes.append("Eagle mount file: coordinates in mm (as mountsmd.ulp writes them).")
    return PlacementRead(tuple(placements), "Eagle mount (.mnt/.mnb)", "mm", tuple(notes))
