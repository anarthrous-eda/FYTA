"""Part data from a spreadsheet: each part's power, its supply rails and its
package values, as a power analysis or a parts list has them.

A table (:mod:`fyta.importers.tables`) is read in four steps, each of which
the Import Part Data window shows and lets the user correct:

1. **Headings.** Each parameter (:data:`PARAMS`) has a list of the headings
   it may go by; the lists are the user's (Settings > Import heading names)
   and no heading may belong to two parameters (:func:`heading_conflicts`).
   Headings compare by :func:`heading_key`: case, spaces and punctuation are
   ignored, and a unit in brackets (``Power (mW)``) is taken off and kept as
   the column's unit.
2. **Layout** (:func:`detect`). A sheet is one of three shapes: a row per
   part (:data:`LAYOUT_PART`), a row per part and rail with its voltage and
   current (:data:`LAYOUT_ROWS`), or a row per part with a column per rail
   (:data:`LAYOUT_COLUMNS`). All three become the same records
   (:func:`extract`): a part, its fields, its rails.
3. **Plan** (:func:`plan`). The records are matched to the design's parts by
   designator and each value is compared with what FYTA has now: new,
   changed, the same, or not readable. Nothing is written yet; the plan is
   what the review shows and edits (:func:`edit_field`, :func:`edit_sink`).
4. **Apply** (:func:`apply`). The ticked parts' new and changed values become
   ordinary part setups (:class:`fyta.parts.PartSetup`), as if typed in.

A blank cell leaves the part's value alone unless the user asks for blanks
to clear. A total power makes the part *simple*; rails become its supply
sinks, merged by net. When a sheet has both, the rails are used and the
total is checked against their sum.

**Spread power.** A row whose designator cell is one of the spread names
(:data:`DEFAULT_SPREAD_NAMES`: OTHER, MISC, REST ...; the user's list in
Settings) is not a part: its power (its total, or its rails' sum) is the
low-power parts' heat as one figure. All such rows are added up into one
line of the plan (:data:`SPREAD_PART`), reviewed like a part, and
:func:`spread_power` gives the value to write; :func:`apply` leaves it out.

The reading and the plan know nothing of Qt, and little of FYTA beyond
:data:`PARAMS` and :func:`apply`: FYPA's import is meant to be this file with
its own parameters and its own apply.
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from fyta import display_units as du
from fyta.importers.bom import expand_designators
from fyta.importers.tables import Table
from fyta.netclass import looks_like_rail, rail_voltage
from fyta.parts import (
    DEFAULT_PART_NUMBER_KEYS,
    POWER_SIMPLE,
    POWER_SINKS,
    PartSetup,
    ResolvedPart,
    Sink,
    guess_package,
)
from fyta.thermal import materials as mt

# --- parameters --------------------------------------------------------------------

TEXT = "text"
POWER = "power"
CURRENT = "current"
VOLTAGE = "voltage"
TRES = "thermal resistance"
TEMP = "temperature"
PACKAGE = "package"
FLAG = "flag"


@dataclass(frozen=True)
class Param:
    """Something a column can hold."""
    key: str
    label: str
    kind: str
    #: The headings it goes by until the user changes them.
    headings: tuple[str, ...]
    #: A value of one rail, not of the whole part.
    rail: bool = False
    tip: str = ""


DESIGNATOR = "designator"
PART_NUMBER = "part_number"
POWER_W = "power_w"
PKG = "package"
EXCLUDED = "excluded"
RAIL = "rail"
VOLTS = "voltage"
AMPS = "current"
RAIL_POWER = "rail_power"
OUTPUT = "output"

PARAMS: tuple[Param, ...] = (
    Param(DESIGNATOR, "Designator", TEXT,
          ("Designator", "Designators", "Part", "Ref", "RefDes", "Reference",
           "Reference designator", "Component"),
          tip="Which part the row is for. A cell may list several: U1, U3-U5."),
    Param(PART_NUMBER, "Part number", TEXT, DEFAULT_PART_NUMBER_KEYS,
          tip="The manufacturer part number. These are also the component parameters "
              "a part's number is read from in the design, first match wins."),
    Param(POWER_W, "Power", POWER,
          ("Power", "Total power", "Total", "Power dissipation", "Dissipation", "Pd",
           "Ptot", "P", "Watts"),
          tip="What the part dissipates in all."),
    Param(PKG, "Package", PACKAGE, ("Package", "Pkg", "Package type", "Thermal package"),
          tip="A package from FYTA's library, by name."),
    Param("theta_jc", "θJC", TRES,
          ("θJC", "Theta JC", "θJC top", "Theta JC top", "RθJC", "RthJC", "Rjc"),
          tip="Junction to the case top."),
    Param("theta_jb", "θJB", TRES, ("θJB", "Theta JB", "RθJB", "RthJB", "Rjb"),
          tip="Junction to the board."),
    Param("theta_jc_bot", "θJC bot", TRES,
          ("θJC bot", "θJC bottom", "Theta JC bot", "Theta JC bottom", "RθJC bot",
           "RthJC bot", "Rjc bot"),
          tip="Junction to the exposed pad."),
    Param("tj_max_c", "Tj max", TEMP,
          ("Tj max", "Max Tj", "Max junction temperature", "Maximum junction temperature",
           "Tj limit"),
          tip="The junction limit."),
    Param(EXCLUDED, "Exclude", FLAG, ("Exclude", "Excluded"),
          tip="Yes leaves the part out of the model."),
    Param(RAIL, "Rail", TEXT, ("Rail", "Rail (net)", "Net", "Supply", "Supply rail",
                               "Power rail"), rail=True,
          tip="The supply rail a row is for (one row per part and rail)."),
    Param(VOLTS, "Rail voltage", VOLTAGE,
          ("Voltage", "V", "Rail voltage", "Supply voltage", "Vsupply", "Volts"), rail=True,
          tip="The rail's voltage. Left out, it is read from the rail's name."),
    Param(AMPS, "Rail current", CURRENT,
          ("Current", "I", "Supply current", "Rail current", "Imax", "Max current", "Amps"),
          rail=True, tip="The worst-case current the part draws from the rail."),
    Param(RAIL_POWER, "Rail power", POWER, ("Rail power", "Power per rail", "Sink power"),
          rail=True, tip="The power drawn from the rail; the current is worked out from "
                         "the rail's voltage."),
    Param(OUTPUT, "Output", FLAG, ("Output", "Is output", "Delivers"), rail=True,
          tip="Yes for a rail the part feeds (a regulator's output), which is "
              "subtracted."),
)
PARAM: dict[str, Param] = {p.key: p for p in PARAMS}
#: The fields of a part (not of a rail), in the Parts tab's column order.
PART_FIELDS = (PART_NUMBER, POWER_W, PKG, "theta_jc", "theta_jb", "theta_jc_bot", "tj_max_c", EXCLUDED)

# --- units -------------------------------------------------------------------------

_LINEAR = {POWER: "w", CURRENT: "a", VOLTAGE: "v"}
_PREFIX = {"": 1.0, "m": 1e-3, "u": 1e-6, "µ": 1e-6, "k": 1e3}
_DU_KIND = {TRES: du.TRES, TEMP: du.TEMP}
_CHOICES = {POWER: ("W", "mW", "µW"), CURRENT: ("A", "mA", "µA"), VOLTAGE: ("V", "mV"),
            TRES: ("°C/W", "K/W", "°F/W"), TEMP: ("°C", "°F", "K")}
#: Marks a FYTA or FYPA table export may leave on a number.
_MARKS = str.maketrans("", "", "~≈≥≤✎")
_BLANKS = frozenset({"", "-", "--", "—", "n/a", "na", "tbd", "?", "none", "null"})
_YES = frozenset({"yes", "y", "true", "1", "x", "on", "checked", "✓", "✔"})
#: Designator cells that name the spread power, not a part (compared by
#: :func:`spread_key`: case, spaces and punctuation ignored).
DEFAULT_SPREAD_NAMES = ("OTHER", "OTHERS", "OTHER PARTS", "MISC", "MISCELLANEOUS", "REST",
                        "REMAINING", "REMAINDER", "SPREAD", "PEANUT BUTTER")
#: The plan's line for the spread power (as its designator).
SPREAD_PART = "Spread power"


def spread_key(text: str) -> str:
    """*text* as spread names compare: lower case, letters and digits only."""
    return "".join(ch for ch in str(text).lower() if ch.isalnum())
_NO = frozenset({"no", "n", "false", "0", "off", "unchecked"})


def is_blank(text: str) -> bool:
    return str(text).strip().lower() in _BLANKS


def _unit_key(text: str) -> str:
    t = str(text).strip().lower().replace(" ", "").replace("μ", "µ")
    return t.replace("°", "").replace("º", "").replace("deg", "").replace("/watt", "/w")


def _linear_factor(unit: str, kind: str) -> float | None:
    key = _unit_key(unit)
    base = _LINEAR[kind]
    if not key.endswith(base):
        return None
    return _PREFIX.get(key[: -len(base)])


def unit_kind(text: str) -> str | None:
    """Which kind of value a unit is for (``"mA"`` -> current), if any."""
    if not str(text).strip():
        return None
    for kind in _LINEAR:
        if _linear_factor(text, kind) is not None:
            return kind
    for kind, dk in _DU_KIND.items():
        if du.typed_unit(str(text), dk) is not None:
            return kind
    return None


def same_unit(a: str, b: str) -> bool:
    """Whether two unit texts name the same unit (``"mA"``, ``"ma"``)."""
    return _unit_key(a) == _unit_key(b)


def unit_choices(kind: str) -> tuple[str, ...]:
    """The units a column of *kind* can be in (none for text and flags)."""
    return _CHOICES.get(kind, ())


def default_unit(kind: str) -> str:
    """The unit a bare number of *kind* is in: W, A and V, and the shown unit
    for a thermal resistance or a temperature."""
    if kind in _DU_KIND:
        return du.unit(_DU_KIND[kind])
    return _CHOICES[kind][0] if kind in _CHOICES else ""


def parse_value(text: str, kind: str, unit: str = "") -> float:
    """A cell's number in SI. A unit after the number (``500mW``) wins over
    the column's *unit*, which wins over :func:`default_unit`. Raises
    ValueError saying why when it is not a value of *kind*."""
    got = du.split(str(text).translate(_MARKS))
    if got is None:
        raise ValueError(f"'{text}' is not a number")
    value, rest = got
    named = rest.strip() or unit
    if kind in _DU_KIND:
        u = du.typed_unit(named, _DU_KIND[kind])
        if u is None:
            raise ValueError(f"'{named}' is not a unit of {kind}")
        return u.to_si(value)
    factor = 1.0 if not named else _linear_factor(named, kind)
    if factor is None:
        raise ValueError(f"'{named}' is not a unit of {kind}")
    return value * factor


def parse_flag(text: str) -> bool:
    t = str(text).strip().lower()
    if t in _YES:
        return True
    if t in _NO:
        return False
    raise ValueError(f"'{text}' is not yes or no")


_SPEC = {POWER: ".4g", CURRENT: ".4g", VOLTAGE: ".4g", TRES: ".3g", TEMP: ".0f"}


def format_value(value: Any, kind: str) -> str:
    """A value as the Parts tab shows it (in the shown units)."""
    if value is None:
        return ""
    if kind == FLAG:
        return "yes" if value else "no"
    if kind in _DU_KIND:
        return du.number(float(value), _DU_KIND[kind], _SPEC[kind])
    if kind in _SPEC:
        return format(float(value), _SPEC[kind])
    return str(value)


def same_value(a: Any, b: Any, kind: str) -> bool:
    """Whether two values show the same, so a table exported and read back
    changes nothing."""
    if a is None or b is None:
        return a is None and b is None
    if kind in (TEXT, PACKAGE):
        return str(a) == str(b)
    if kind == FLAG:
        return bool(a) == bool(b)
    return format_value(a, kind) == format_value(b, kind)


# --- headings ------------------------------------------------------------------------

_GREEK = {"θ": "theta", "ϑ": "theta", "ϴ": "theta", "ψ": "psi", "Ω": "ohm", "ω": "ohm"}
_BRACKET = re.compile(r"[\(\[]([^\(\[\)\]]{0,200})[\)\]]\s{0,20}$")
_AFTER_COMMA = re.compile(r",\s*([^,]{1,200})$")


def heading_key(text: str) -> tuple[str, str]:
    """A heading as ``(key, unit)``: ``"Power (mW)"`` -> ``("power", "mW")``,
    ``"θJC, K/W"`` -> ``("thetajc", "K/W")``. The key is lower-case letters
    and digits only, so ``Tj max``, ``TJ(max)`` and ``tj_max`` are the same
    heading. Only a real unit is taken off: ``Rail (net)`` keeps its bracket."""
    t = str(text).strip()
    unit = ""
    for rx in (_BRACKET, _AFTER_COMMA):
        m = rx.search(t)
        if m and unit_kind(m.group(1)) is not None and t[: m.start()].strip():
            unit = m.group(1).strip()
            t = t[: m.start()]
            break
    t = t.lower()
    for g, word in _GREEK.items():
        t = t.replace(g.lower(), word).replace(g, word)
    return re.sub(r"[^a-z0-9]", "", t), unit


def default_headings() -> dict[str, list[str]]:
    return {p.key: list(p.headings) for p in PARAMS}


def clean_headings(headings: Mapping[str, Iterable[str]] | None) -> dict[str, list[str]]:
    """Every parameter's headings, in order, without blanks or repeats within
    a parameter. A parameter *headings* does not name gets its defaults."""
    out: dict[str, list[str]] = {}
    given = headings or {}
    for p in PARAMS:
        seen: set[str] = set()
        items: list[str] = []
        for h in (given[p.key] if p.key in given else p.headings):
            text = str(h).strip()
            key = heading_key(text)[0]
            if text and key and key not in seen:
                seen.add(key)
                items.append(text)
        out[p.key] = items
    return out


def heading_conflicts(headings: Mapping[str, Iterable[str]]) -> list[tuple[str, list[str]]]:
    """Headings claimed by more than one parameter: ``(heading, [parameter
    keys])``. Empty when the lists are sound."""
    owners: dict[str, list[str]] = {}
    shown: dict[str, str] = {}
    for param, items in headings.items():
        for h in items:
            key = heading_key(h)[0]
            if not key:
                continue
            shown.setdefault(key, str(h))
            if param not in owners.setdefault(key, []):
                owners[key].append(param)
    return [(shown[k], v) for k, v in owners.items() if len(v) > 1]


def heading_owner(headings: Mapping[str, Iterable[str]], text: str,
                  but: str | None = None) -> str | None:
    """The parameter (other than *but*) that already has heading *text*."""
    key = heading_key(text)[0]
    if not key:
        return None
    for param, items in headings.items():
        if param != but and any(heading_key(h)[0] == key for h in items):
            return param
    return None


def _index(headings: Mapping[str, Iterable[str]]) -> dict[str, str]:
    out: dict[str, str] = {}
    for param, items in headings.items():
        for h in items:
            out.setdefault(heading_key(h)[0], param)
    out.pop("", None)
    return out


# --- columns and layout ------------------------------------------------------------

LAYOUT_PART = "part"
LAYOUT_ROWS = "rows"
LAYOUT_COLUMNS = "columns"
LAYOUTS = (LAYOUT_PART, LAYOUT_ROWS, LAYOUT_COLUMNS)
LAYOUT_LABELS = {LAYOUT_PART: "One row per part",
                 LAYOUT_ROWS: "One row per part and rail",
                 LAYOUT_COLUMNS: "One row per part, one column per rail"}

#: Which of total and rails gives a part's power when a sheet has both.
POWER_AUTO = "auto"       # the rails, the total as a check
POWER_TOTAL = "total"
POWER_RAILS = "rails"

_HEADER_SEARCH_ROWS = 40


@dataclass
class Column:
    index: int
    heading: str = ""
    #: The parameter it holds (a :class:`Param` key); None = not imported.
    param: str | None = None
    #: The unit of a bare number; "" = :func:`default_unit`.
    unit: str = ""
    #: Columns layout: the rail this column is the current (or power) of.
    rail: str = ""
    #: Its heading is one the parameter's list has.
    known: bool = False
    samples: tuple[str, ...] = ()

    @property
    def letter(self) -> str:
        """A, B ... Z, AA, as a spreadsheet names it."""
        n, s = self.index, ""
        while True:
            n, r = divmod(n, 26)
            s = chr(65 + r) + s
            if n == 0:
                return s
            n -= 1

    @property
    def name(self) -> str:
        return f"{self.letter}: {self.heading}" if self.heading else f"Column {self.letter}"


@dataclass
class ColumnMap:
    """How a table is read: where its headings are, its layout, and what each
    column holds."""
    header_row: int | None
    layout: str
    columns: list[Column]
    power_from: str = POWER_AUTO

    def of(self, param: str) -> list[Column]:
        return [c for c in self.columns if c.param == param]

    def first(self, param: str) -> Column | None:
        return next(iter(self.of(param)), None)

    @property
    def first_data_row(self) -> int:
        return 0 if self.header_row is None else self.header_row + 1


def _is_number(text: str) -> bool:
    """A number, alone or with a unit after it (``3V3`` is a name)."""
    got = du.split(str(text).translate(_MARKS))
    return got is not None and (not got[1].strip() or unit_kind(got[1]) is not None)


def looks_like_headings(table: Table, row: int) -> bool:
    """A row of names over columns of numbers: no number in it, and a number
    under at least one of its cells."""
    cells = table.rows[row]
    if not any(cells) or any(_is_number(c) for c in cells if c):
        return False
    below = table.rows[row + 1: row + 6]
    return any(c and any(_is_number(r[i]) for r in below if i < len(r) and r[i])
               for i, c in enumerate(cells))


def find_header_row(table: Table, headings: Mapping[str, Iterable[str]]) -> int | None:
    """The row the headings are on: the first that names the designator
    column, else the first with two known headings, else the first row when
    it reads as names over numbers. None when the table has no headings."""
    index = _index(headings)
    second: int | None = None
    for r, row in enumerate(table.rows[:_HEADER_SEARCH_ROWS]):
        found = [index.get(heading_key(c)[0]) for c in row if c]
        found = [f for f in found if f]
        if DESIGNATOR in found:
            return r
        if second is None and len(set(found)) >= 2:
            second = r
    if second is not None:
        return second
    for r, row in enumerate(table.rows[:_HEADER_SEARCH_ROWS]):
        if any(row):
            return r if looks_like_headings(table, r) else None
    return None


def _net_key(name: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(name).upper())


def _rail_like(name: str, net_keys: set[str]) -> bool:
    return bool(name) and (_net_key(name) in net_keys or rail_voltage(name) is not None
                           or looks_like_rail(name))


def _samples(table: Table, col: int, first: int, n: int = 3) -> tuple[str, ...]:
    out: list[str] = []
    for row in table.rows[first:]:
        if col < len(row) and row[col] and row[col] not in out:
            out.append(row[col])
            if len(out) == n:
                break
    return tuple(out)


def fill_samples(table: Table, cmap: ColumnMap) -> None:
    """Give each column of a map made by hand its first values, for show."""
    for c in cmap.columns:
        c.samples = _samples(table, c.index, cmap.first_data_row)


def _varies_within_a_part(table: Table, first: int, des_col: int, col: int) -> bool:
    """Whether column *col* has different values on the rows of one part."""
    seen: dict[str, str] = {}
    des = ""
    for row in table.rows[first:]:
        des = (row[des_col] or des) if des_col < len(row) else des
        v = row[col] if col < len(row) else ""
        if not des or is_blank(v):
            continue
        if seen.setdefault(des.upper(), v) != v:
            return True
    return False


def _repeats(table: Table, first: int, col: int) -> bool:
    seen: set[str] = set()
    for row in table.rows[first:]:
        v = row[col].upper() if col < len(row) else ""
        if v and v in seen:
            return True
        seen.add(v)
    return False


def detect(table: Table, headings: Mapping[str, Iterable[str]] | None = None, *,
           nets: Iterable[str] = (), layout: str | None = None,
           header_row: int | None | str = "find") -> ColumnMap:
    """How to read *table*: its heading row, layout and columns, by the
    *headings* lists (default: the built-in ones) and the design's *nets*.
    *layout* and *header_row* force what would otherwise be found (a
    ``header_row`` of None means the table has no headings)."""
    heads = clean_headings(headings)
    index = _index(heads)
    hrow: int | None = None
    if header_row == "find":
        hrow = find_header_row(table, heads)
    elif isinstance(header_row, int) and 0 <= header_row < len(table.rows):
        hrow = header_row
    first = 0 if hrow is None else hrow + 1
    net_keys = {_net_key(n) for n in nets}

    cols: list[Column] = []
    taken: set[str] = set()
    for i in range(table.n_cols):
        text = table.rows[hrow][i] if hrow is not None else ""
        key, unit = heading_key(text)
        c = Column(i, heading=text, unit=unit, samples=_samples(table, i, first))
        param = index.get(key)
        # The first column with a heading takes the parameter; a second one
        # is left for the user to choose between.
        if param is not None and param not in taken:
            c.param, c.known = param, True
            taken.add(param)
            if unit and unit_kind(unit) != PARAM[param].kind:
                c.unit = ""
        cols.append(c)

    des = next((c for c in cols if c.param == DESIGNATOR), None)
    rail_cols = [c for c in cols if c.param is None and c.heading
                 and _rail_like(heading_key(c.heading)[0] and _strip_unit(c.heading),
                                net_keys)]
    if layout is None:
        if taken & {RAIL, VOLTS, AMPS, RAIL_POWER, OUTPUT} \
                or (des is not None and _repeats(table, first, des.index)):
            layout = LAYOUT_ROWS
        elif rail_cols:
            layout = LAYOUT_COLUMNS
        else:
            layout = LAYOUT_PART

    if layout == LAYOUT_COLUMNS:
        for c in rail_cols:
            c.rail = _strip_unit(c.heading)
            c.param = RAIL_POWER if unit_kind(c.unit) == POWER else AMPS
            if unit_kind(c.unit) not in (POWER, CURRENT):
                c.unit = ""
    elif layout == LAYOUT_ROWS:
        power = next((c for c in cols if c.param == POWER_W), None)
        # A "Power" column beside a rail on every row is the rail's power,
        # not the part's: it is, when there is no current to go by, or when it
        # differs between one part's rows.
        if power is not None and RAIL_POWER not in taken and (
                AMPS not in taken or (des is not None and _varies_within_a_part(
                    table, first, des.index, power.index))):
            power.param = RAIL_POWER
    allowed = {p.key for p in params_for(layout)}
    for c in cols:
        if c.param is not None and c.param not in allowed:
            c.param, c.known = None, False
    return ColumnMap(hrow, layout, cols)


def _strip_unit(heading: str) -> str:
    """A heading without its unit, as written (``"+3V3 (mA)"`` -> ``"+3V3"``)."""
    t = str(heading).strip()
    for rx in (_BRACKET, _AFTER_COMMA):
        m = rx.search(t)
        if m and unit_kind(m.group(1)) is not None and t[: m.start()].strip():
            return t[: m.start()].strip()
    return t


def params_for(layout: str) -> list[Param]:
    """The parameters a column can hold in *layout*."""
    if layout == LAYOUT_PART:
        return [p for p in PARAMS if not p.rail]
    if layout == LAYOUT_COLUMNS:
        return [p for p in PARAMS if not p.rail or p.key in (AMPS, RAIL_POWER)]
    return list(PARAMS)


def set_column(cmap: ColumnMap, column: Column, param: str | None) -> None:
    """Point *column* at *param* (None = not imported), keeping what follows
    from it in step: a rail column of the columns layout is named by its
    heading, and a unit of another kind is dropped."""
    column.param = param
    column.known = False
    column.rail = ""
    if param is None:
        return
    if unit_kind(column.unit) != PARAM[param].kind:
        column.unit = heading_key(column.heading)[1]
        if unit_kind(column.unit) != PARAM[param].kind:
            column.unit = ""
    if cmap.layout == LAYOUT_COLUMNS and param in (AMPS, RAIL_POWER):
        column.rail = _strip_unit(column.heading) or f"Column {column.letter}"


def map_problems(cmap: ColumnMap) -> list[str]:
    """What stops *cmap* being read; empty when it can be."""
    out: list[str] = []
    allowed = {p.key for p in params_for(cmap.layout)}
    used = [c for c in cmap.columns if c.param in allowed]
    if not any(c.param == DESIGNATOR for c in used):
        out.append("No column is the designator: choose the column that names each part.")
    by: dict[tuple[str, str], list[Column]] = {}
    for c in used:
        if c.param is not None:
            by.setdefault((c.param, c.rail.upper()), []).append(c)
    for (param, rail), cs in by.items():
        if len(cs) > 1:
            what = PARAM[param].label + (f" of {cs[0].rail}" if rail else "")
            out.append(f"{what} is mapped from {len(cs)} columns "
                       f"({', '.join(c.letter for c in cs)}): set all but one to "
                       "Not imported.")
    values = [c for c in used if c.param not in (DESIGNATOR, RAIL, None)]
    if not values:
        out.append("No column holds a value to import.")
    if cmap.layout == LAYOUT_ROWS and not any(c.param in (AMPS, RAIL_POWER) for c in used) \
            and not any(c.param in PART_FIELDS for c in used):
        out.append("A row per part and rail needs a current or a rail power column.")
    return out


# --- reading the rows ---------------------------------------------------------------

@dataclass
class Cell:
    """One value as read: its text, and its SI value or why it has none."""
    raw: str = ""
    value: Any = None
    error: str = ""

    @property
    def blank(self) -> bool:
        return not self.raw


@dataclass
class RailRow:
    rail: str
    #: The sheet row (1-based) it was read from.
    row: int
    voltage: Cell = field(default_factory=Cell)
    current: Cell = field(default_factory=Cell)
    power: Cell = field(default_factory=Cell)
    output: Cell = field(default_factory=Cell)


@dataclass
class PartRow:
    designator: str
    row: int
    #: By parameter key; a mapped column whose cell was blank is a blank Cell.
    fields: dict[str, Cell] = field(default_factory=dict)
    rails: list[RailRow] = field(default_factory=list)
    #: A spread-power row (its designator is the sheet's text, e.g. OTHER).
    spread: bool = False


@dataclass
class Extracted:
    parts: list[PartRow]
    #: The rails named, in the order met.
    rails: list[str]
    notes: list[str]


def _read(raw: str, param: Param, unit: str) -> Cell:
    if is_blank(raw):
        return Cell()
    try:
        if param.kind == FLAG:
            return Cell(raw, parse_flag(raw))
        if param.kind in (TEXT, PACKAGE):
            return Cell(raw, raw)
        v = parse_value(raw, param.kind, unit)
    except ValueError as e:
        return Cell(raw, None, str(e))
    if v < 0 and param.kind in (POWER, TRES) and param.key != RAIL_POWER:
        return Cell(raw, None, f"'{raw}' is negative")
    return Cell(raw, v)


#: Up to this many rails on more than one row are noted one by one; more
#: are noted in one line naming the first :data:`_DOUBLED_NAMED`.
_DOUBLED_ONE_BY_ONE = 5
_DOUBLED_NAMED = 8


def extract(table: Table, cmap: ColumnMap,
            spread_names: Iterable[str] = DEFAULT_SPREAD_NAMES) -> Extracted:
    """The parts and rails *table* holds, read by *cmap*. Cells that do not
    read keep their text and the reason; nothing is dropped silently. A row
    named by one of *spread_names* is a spread-power row (each its own
    :class:`PartRow`, ``spread`` set)."""
    spread_keys = {spread_key(n) for n in spread_names} - {""}
    allowed = {p.key for p in params_for(cmap.layout)}
    cols = [c for c in cmap.columns if c.param in allowed]
    des_col = next((c for c in cols if c.param == DESIGNATOR), None)
    notes: list[str] = []
    parts: dict[str, PartRow] = {}
    rails: dict[str, str] = {}
    if des_col is None:
        return Extracted([], [], ["No designator column."])
    field_cols = [c for c in cols if c.param in PART_FIELDS]
    rail_value_cols = [c for c in cols if c.param in (AMPS, RAIL_POWER)]
    by = {c.param: c for c in cols if c.param in (RAIL, VOLTS, AMPS, RAIL_POWER, OUTPUT)}
    carried: list[PartRow] = []
    doubled: dict[tuple[str, str], list[int]] = {}
    #: A part's rail given both as drawn from and as fed: (part, rail) -> rows.
    crossed: dict[tuple[str, str], list[int]] = {}

    def cell(row: list[str], c: Column | None) -> Cell:
        if c is None or c.param is None or c.index >= len(row):
            return Cell()
        return _read(row[c.index], PARAM[c.param], c.unit)

    for r in range(cmap.first_data_row, len(table.rows)):
        row = table.rows[r]
        if not any(row):
            continue
        lineno = r + 1
        text = row[des_col.index] if des_col.index < len(row) else ""
        targets: list[PartRow] = []
        if not is_blank(text) and spread_key(text) in spread_keys:
            # Not a part: the spread power (a key no designator can be).
            targets = [parts.setdefault(f"\0spread:{lineno}",
                                        PartRow(text.strip(), lineno, spread=True))]
        else:
            for name in (expand_designators(text) if not is_blank(text) else ()):
                part = parts.get(name.upper())
                if part is None:
                    part = parts[name.upper()] = PartRow(name, lineno)
                targets.append(part)
        if not targets:
            # A grouped sheet names the part once, over its rail rows.
            if cmap.layout == LAYOUT_ROWS and carried:
                targets = carried
            else:
                notes.append(f"Row {lineno}: no designator; skipped.")
                continue
        carried = targets
        for part in targets:
            name = part.designator
            for c in field_cols:
                assert c.param is not None
                got = cell(row, c)
                had = part.fields.get(c.param)
                if had is None or (not got.blank and had.blank):
                    part.fields[c.param] = got
                elif not got.blank and (got.value != had.value or got.error):
                    if cmap.layout != LAYOUT_ROWS:
                        notes.append(f"{name} is on more than one row; row {lineno}'s "
                                     f"{PARAM[c.param].label} is used.")
                        part.fields[c.param] = got
            if cmap.layout == LAYOUT_ROWS:
                rr = RailRow(row[by[RAIL].index].strip() if RAIL in by
                             and by[RAIL].index < len(row) else "", lineno,
                             voltage=cell(row, by.get(VOLTS)),
                             current=cell(row, by.get(AMPS)),
                             power=cell(row, by.get(RAIL_POWER)),
                             output=cell(row, by.get(OUTPUT)))
                if not (rr.current.blank and rr.power.blank and rr.voltage.blank):
                    _add_rail(part, rr, doubled, crossed)
                    rails.setdefault(rr.rail.upper(), rr.rail)
            elif cmap.layout == LAYOUT_COLUMNS:
                for c in rail_value_cols:
                    got = cell(row, c)
                    if got.blank:
                        continue
                    rr = RailRow(c.rail, lineno)
                    if c.param == AMPS:
                        rr.current = got
                    else:
                        rr.power = got
                    _add_rail(part, rr, doubled, crossed)
                    rails.setdefault(c.rail.upper(), c.rail)
    if len(doubled) > _DOUBLED_ONE_BY_ONE:
        # Many: one line, or the notes would bury the review.
        names = [f"{name} ({rail or 'a rail'})" for name, rail in doubled]
        more = len(names) - _DOUBLED_NAMED
        notes.append(f"{len(doubled)} rails are on more than one row of their part; their "
                     f"values are added: {', '.join(names[:_DOUBLED_NAMED])}"
                     + (f" and {more} more." if more > 0 else "."))
    else:
        for (name, rail), rows in doubled.items():
            notes.append(f"{name}: {rail or 'a rail'} is on rows "
                         f"{', '.join(str(n) for n in rows)}; their values are added.")
    if crossed:
        names = [f"{name} ({rail or 'a rail'})" for name, rail in crossed]
        more = len(names) - _DOUBLED_NAMED
        are = "is" if len(crossed) == 1 else "are"
        notes.append(f"{du.plural(len(crossed), 'rail')} {are} both drawn from and fed by "
                     "their part; "
                     f"what it draws less what it feeds is used: "
                     f"{', '.join(names[:_DOUBLED_NAMED])}"
                     + (f" and {more} more." if more > 0 else "."))
    return Extracted(list(parts.values()), list(rails.values()), notes)


def _row_power(rr: RailRow) -> float | None:
    """A rail row's power (W, positive), None when it does not read."""
    if rr.power.value is not None and not rr.power.error:
        return abs(float(rr.power.value))
    if rr.voltage.value is None or rr.current.value is None or rr.voltage.error \
            or rr.current.error:
        return None
    return abs(float(rr.voltage.value)) * abs(float(rr.current.value))


def _add_rail(part: PartRow, rr: RailRow, doubled: dict[tuple[str, str], list[int]],
              crossed: dict[tuple[str, str], list[int]] | None = None) -> None:
    """Add *rr* to *part*; a rail met twice has its currents (or powers)
    added, and is noted. A rail drawn from on one row and fed on another
    (a driver's output whose load is listed under the driver too) becomes
    one row of what is drawn less what is fed: adding their currents would
    count the drawn current as fed."""
    old = next((k for k in part.rails if k.rail.upper() == rr.rail.upper()), None)
    if old is None:
        part.rails.append(rr)
        return
    if bool(old.output.value) != bool(rr.output.value) and not (
            old.output.error or rr.output.error):
        pa, pb = _row_power(old), _row_power(rr)
        if pa is not None and pb is not None:
            net = (-pa if old.output.value else pa) + (-pb if rr.output.value else pb)
            if old.voltage.blank:
                old.voltage = rr.voltage
            old.current = Cell()
            old.power = Cell(f"{abs(net):.6g}", abs(net))
            old.output = Cell("yes" if net < 0 else "", net < 0)
            if crossed is not None:
                rows = crossed.setdefault((part.designator, rr.rail), [old.row])
                rows.append(rr.row)
            return
    rows = doubled.setdefault((part.designator, rr.rail), [old.row])
    if rr.row not in rows:
        rows.append(rr.row)
    for name in ("current", "power"):
        a, b = getattr(old, name), getattr(rr, name)
        if b.blank:
            continue
        if a.blank:
            setattr(old, name, b)
        elif a.error or b.error:
            setattr(old, name, a if a.error else b)
        else:
            setattr(old, name, Cell(f"{a.raw} + {b.raw}", a.value + b.value))
    if old.voltage.blank:
        old.voltage = rr.voltage
    if old.output.blank:
        old.output = rr.output


# --- rails and nets -------------------------------------------------------------------

@dataclass
class RailNet:
    """A rail as the sheet names it and the design net it is."""
    rail: str
    net: str
    #: The rail's voltage when the sheet's rows give none: from its name, or
    #: entered. None = not known.
    voltage: float | None = None
    #: *net* is a net of the design.
    in_design: bool = False
    #: The user typed *voltage*, so it wins over the voltage a sink has now.
    entered: bool = False


def match_rails(rails: Iterable[str], nets: Iterable[str]) -> dict[str, RailNet]:
    """Each sheet rail's design net, by rail name (upper case): the net of
    the same name ignoring case and punctuation (``3V3`` is ``+3V3``), else
    the design's only supply net of the same voltage. A rail with no match
    keeps its own name."""
    nets = [n for n in nets if n]
    by_key: dict[str, str] = {}
    for n in nets:
        by_key.setdefault(_net_key(n), n)
    by_volts: dict[float, list[str]] = {}
    for n in nets:
        v = rail_voltage(n)
        if v is not None:
            by_volts.setdefault(round(v, 4), []).append(n)
    out: dict[str, RailNet] = {}
    for rail in rails:
        net = by_key.get(_net_key(rail)) if _net_key(rail) else None
        v = rail_voltage(rail)
        if net is None and v is not None and len(by_volts.get(round(v, 4), [])) == 1:
            net = by_volts[round(v, 4)][0]
        out[rail.upper()] = RailNet(
            rail, net or rail,
            rail_voltage(net) if net and rail_voltage(net) is not None else v,
            in_design=net is not None)
    return out


def match_package(text: str) -> str | None:
    """The library package *text* names: by its name, ignoring case and
    punctuation, else as a footprint name is guessed (``SO8`` -> SOIC-8)."""
    lib = mt.packages()
    t = str(text).strip()
    if t in lib:
        return t
    key = _net_key(t)
    for name in lib:
        if _net_key(name) == key:
            return name
    return guess_package(t)


# --- the plan --------------------------------------------------------------------------

NEW = "new"
CHANGED = "changed"
SAME = "same"
CLEARED = "cleared"
ERROR = "error"
BLANK = "blank"
#: The statuses :func:`apply` writes.
WRITTEN = (NEW, CHANGED, CLEARED)


@dataclass
class Change:
    """One value of one part: what the sheet gives and what FYTA has."""
    key: str
    new: Any = None
    #: What the Parts tab shows now (the user's, the design's or the library's).
    old: Any = None
    #: Whether the user entered the value there is now (so a blank can clear it).
    old_user: bool = False
    status: str = BLANK
    raw: str = ""
    error: str = ""
    #: Changed by hand in the review.
    edited: bool = False

    @property
    def kind(self) -> str:
        return PARAM[self.key].kind


@dataclass
class SinkChange:
    """One rail of one part, as it will be written."""
    net: str
    rail: str = ""
    voltage: float | None = None
    current: float | None = None
    delivers: bool = False
    old: Sink | None = None
    status: str = NEW
    error: str = ""
    notes: list[str] = field(default_factory=list)
    #: "voltage" / "current" when changed by hand in the review.
    edited: set[str] = field(default_factory=set)

    @property
    def power_w(self) -> float | None:
        if self.voltage is None or self.current is None:
            return None
        p = abs(self.voltage) * self.current
        return -p if self.delivers else p


@dataclass
class PartPlan:
    designator: str
    row: int
    fields: dict[str, Change] = field(default_factory=dict)
    sinks: list[SinkChange] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    ticked: bool = True
    #: The part's power is one figure now and becomes the sum of its rails.
    to_sinks: bool = False
    #: Not a part: the spread power (:data:`SPREAD_PART`), from these sheet
    #: rows ``(row, text)``.
    spread_rows: list[tuple[int, str]] = field(default_factory=list)
    #: Under the small-parts figure (:func:`mark_small`): its power goes into
    #: the spread power and is not given to the part.
    to_spread: bool = False
    #: The part has a power of its own now (entered or imported), which
    #: going into the spread takes away so it is not counted twice.
    had_power: bool = False

    @property
    def spread(self) -> bool:
        return bool(self.spread_rows)

    @property
    def rails_power(self) -> float | None:
        """What the imported rails add up to (None when one is not known)."""
        total = 0.0
        for k in self.sinks:
            if k.power_w is None:
                return None
            total += k.power_w
        return total if self.sinks else None

    def writes(self) -> bool:
        """Whether applying this part changes the part. One going into the
        spread power changes it only by losing the power it had, and by its
        other values."""
        if self.to_spread:
            return self.had_power or any(c.status in WRITTEN for k, c in self.fields.items()
                                         if k != POWER_W)
        return (any(c.status in WRITTEN for c in self.fields.values())
                or any(k.status in (NEW, CHANGED) for k in self.sinks)
                or (self.to_sinks and any(k.status == SAME for k in self.sinks)))

    def power_after(self) -> float | None:
        """The part's power once applied, as far as the sheet says (W): its
        rails' sum, else its power; None when the sheet gives neither."""
        if self.sinks:
            return self.rails_power
        c = self.fields.get(POWER_W)
        if c is None or c.status in (ERROR, BLANK) or c.new is None:
            return None
        return float(c.new)


@dataclass
class Plan:
    parts: list[PartPlan]
    #: ``(designator, sheet row)`` of rows that match no part of the design.
    unmatched: list[tuple[str, int]]
    notes: list[str]

    def counts(self) -> dict[str, int]:
        out = dict.fromkeys((NEW, CHANGED, SAME, CLEARED, ERROR), 0)
        for p in self.parts:
            for c in p.fields.values():
                if c.status in out:
                    out[c.status] += 1
            for k in p.sinks:
                if k.status in out:
                    out[k.status] += 1
        return out


def _status(c: Change) -> str:
    if c.error:
        return ERROR
    if c.new is None:
        return BLANK
    if c.old is None or (c.kind in (PACKAGE, TEXT) and not c.old):
        return NEW
    return SAME if same_value(c.new, c.old, c.kind) else CHANGED


def _sink_status(k: SinkChange) -> str:
    if k.error:
        return ERROR
    if k.old is None:
        return NEW
    same = (same_value(k.voltage, k.old.voltage_v, VOLTAGE)
            and same_value(k.current, k.old.current_a, CURRENT)
            and k.delivers == k.old.delivers)
    return SAME if same else CHANGED


def _old(part: ResolvedPart, setup: PartSetup, key: str) -> tuple[Any, bool]:
    """``(what shows now, whether it is the user's)`` for field *key*."""
    if key == PKG:
        return (part.package.name if part.package is not None else (setup.package or "")), \
            bool(setup.package)
    if key == EXCLUDED:
        return setup.excluded, setup.excluded
    if key == POWER_W:
        return part.power_w, setup.power_w is not None
    return getattr(part, key), getattr(setup, key) is not None


def plan(data: Extracted, parts: Sequence[ResolvedPart],
         setups: Mapping[str, Mapping[str, Any]] | None = None, *,
         rails: Mapping[str, RailNet] | None = None, nets: Iterable[str] = (),
         part_nets: Mapping[str, Iterable[str]] | None = None,
         power_from: str = POWER_AUTO, blank_clears: bool = False,
         spread_now: float = 0.0) -> Plan:
    """What importing *data* would change, part by part (see the module doc).

    *parts* are the design's parts as resolved now and *setups* the
    project's part setups. *rails* (:func:`match_rails`, perhaps corrected)
    says which net each sheet rail is; *nets* are the design's and
    *part_nets* each part's, for the warnings about a rail that is not
    there. *spread_now* is the project's spread power (W, 0: none), which
    the sheet's spread rows are compared with."""
    setups = setups or {}
    by_des = {p.designator.upper(): p for p in parts}
    net_set = {n.upper() for n in nets}
    rails = rails if rails is not None else match_rails(data.rails, nets)
    out = Plan([], [], list(data.notes))
    spread_rows = []
    for row in data.parts:
        if row.spread and row.designator.upper() not in by_des:
            spread_rows.append(row)
            continue
        part = by_des.get(row.designator.upper())
        if part is None:
            out.unmatched.append((row.designator, row.row))
            continue
        setup = PartSetup.from_dict(setups.get(part.designator))
        pp = PartPlan(part.designator, row.row,
                      had_power=setup.power_w is not None or bool(setup.sinks))
        use_rails = bool(row.rails) and power_from != POWER_TOTAL
        for key in PART_FIELDS:
            got = row.fields.get(key)
            if got is None or (key == POWER_W and (use_rails or power_from == POWER_RAILS)):
                continue
            old, old_user = _old(part, setup, key)
            c = Change(key, got.value, old, old_user, raw=got.raw, error=got.error)
            if key == PKG and not got.blank:
                c.new = match_package(got.raw)
                if c.new is None:
                    c.error = f"'{got.raw}' is not in the package library"
            c.status = _status(c)
            if c.status == BLANK and blank_clears and old_user:
                c.status = CLEARED
            pp.fields[key] = c
        if use_rails:
            have = {k.net.upper(): k for k in setup.sinks}
            mine = {n.upper() for n in (part_nets or {}).get(part.designator, ())}
            for rr in row.rails:
                pp.sinks.append(_plan_sink(rr, rails, have, net_set, mine))
            pp.to_sinks = setup.mode != POWER_SINKS
            total = row.fields.get(POWER_W)
            summed = pp.rails_power
            if summed is not None and summed < -1e-12:
                pp.notes.append(f"Its rails give {format_value(summed, POWER)} W: it feeds "
                                "out more than it draws. Check its input rails.")
            if total is not None and total.value is not None and summed is not None \
                    and abs(summed - total.value) > max(0.01 * abs(total.value), 1e-3):
                pp.notes.append(f"The sheet's total is {format_value(total.value, POWER)} W "
                                f"but its rails add up to {format_value(summed, POWER)} W.")
        pp.ticked = pp.writes() or _has_errors(pp)
        out.parts.append(pp)
    if spread_rows:
        out.parts.insert(0, _plan_spread(spread_rows, rails, power_from, blank_clears,
                                         spread_now))
    return out


def _plan_spread(rows: list[PartRow], rails: Mapping[str, RailNet], power_from: str,
                 blank_clears: bool, spread_now: float) -> PartPlan:
    """The spread rows as one line: their powers (each row's total, or its
    rails' sum) added up, against the spread power there is now."""
    raws: list[str] = []
    errors: list[str] = []
    total: float | None = None
    for row in rows:
        got = row.fields.get(POWER_W)
        use_rails = bool(row.rails) and power_from != POWER_TOTAL
        if use_rails:
            for rr in row.rails:
                k = _plan_sink(rr, rails, {}, set(), set())
                if k.error or k.power_w is None:
                    errors.append(f"row {rr.row}: {k.error or 'no voltage'}")
                    continue
                raws.append(format_value(k.power_w, POWER))
                total = (total or 0.0) + k.power_w
        elif got is not None and got.error:
            errors.append(f"row {row.row}: {got.error}")
        elif got is not None and got.value is not None:
            raws.append(got.raw)
            total = (total or 0.0) + got.value
    old = spread_now if spread_now > 0 else None
    c = Change(POWER_W, None if errors else total, old, old is not None,
               raw=" + ".join(raws), error="; ".join(errors))
    c.status = _status(c)
    if c.status == BLANK and blank_clears and old is not None:
        c.status = CLEARED
    pp = PartPlan(SPREAD_PART, rows[0].row, {POWER_W: c},
                  spread_rows=[(r.row, r.designator) for r in rows])
    names = ", ".join(f"{text} (row {n})" for n, text in pp.spread_rows)
    pp.notes.append(f"Not a part: {names} "
                    + ("are added up into" if len(rows) > 1 else "is")
                    + " the spread power, spread over the board.")
    pp.ticked = pp.writes() or _has_errors(pp)
    return pp


def mark_small(the_plan: Plan, below_w: float | None) -> list[PartPlan]:
    """The small-parts rule: a part whose power after the import is under
    *below_w* (W) is not given that power; it goes into the spread power
    instead (:func:`spread_after`). None or 0: off. Returns those parts."""
    small: list[PartPlan] = []
    for pp in the_plan.parts:
        if pp.spread:
            continue
        w = pp.power_after()
        # Negative is not small: the part feeds out more than it draws,
        # which the review flags to be put right, not hidden in the spread.
        pp.to_spread = bool(below_w) and below_w > 0 and w is not None and 0.0 <= w < below_w
        if pp.to_spread:
            small.append(pp)
    return small


def spread_after(the_plan: Plan, spread_now: float, shares: Mapping[str, float]
                 ) -> tuple[float | None, dict[str, float]]:
    """The spread power applying *the_plan* writes (None: left alone), and
    the small parts' shares of it after (designator -> W;
    :attr:`fyta.settings.ThermalSettings.spread_parts`).

    Each ticked part the sheet gives a power has its old share taken out,
    and its new power put in if it is a small part (:func:`mark_small`), so
    importing again replaces a part's heat instead of adding it twice. The
    sheet's own spread rows (:func:`spread_power`) set the rest of the figure;
    the small parts' shares come on top."""
    new = {str(k): float(v) for k, v in shares.items()}
    delta = 0.0
    touched = False
    for pp in the_plan.parts:
        if pp.spread or not pp.ticked:
            continue
        w = pp.power_after()
        if w is None:
            continue
        old = new.pop(pp.designator, None)
        if old is not None:
            delta -= old
            touched = True
        if pp.to_spread and w > 0:
            new[pp.designator] = w
            delta += w
            touched = True
    sheet = spread_power(the_plan)
    if sheet is not None:
        return sheet + sum(new.values()), new
    if not touched:
        return None, new
    return max(spread_now + delta, 0.0), new


def spread_power(the_plan: Plan) -> float | None:
    """The spread power (W) applying *the_plan* writes: None when it leaves
    the spread alone (no spread rows, unticked, the same, or not read), 0
    when it clears it."""
    for pp in the_plan.parts:
        if not pp.spread or not pp.ticked:
            continue
        c = pp.fields.get(POWER_W)
        if c is None or c.status not in WRITTEN:
            return None
        return 0.0 if c.status == CLEARED else float(c.new)
    return None


def _has_errors(pp: PartPlan) -> bool:
    return (any(c.status == ERROR for c in pp.fields.values())
            or any(k.status == ERROR for k in pp.sinks))


def _plan_sink(rr: RailRow, rails: Mapping[str, RailNet], have: Mapping[str, Sink],
               net_set: set[str], part_nets: set[str]) -> SinkChange:
    rn = rails.get(rr.rail.upper()) or RailNet(rr.rail, rr.rail, rail_voltage(rr.rail))
    old = have.get(rn.net.upper())
    k = SinkChange(rn.net, rr.rail, old=old, delivers=old.delivers if old else False)
    errors = [c.error for c in (rr.voltage, rr.current, rr.power, rr.output) if c.error]
    # The sheet's own voltage, else one typed for the rail, else what the
    # sink has (the user may have set a worst case), else the rail's name.
    k.voltage = next((v for v in (rr.voltage.value, rn.voltage if rn.entered else None,
                                  old.voltage_v if old else None, rn.voltage)
                      if v is not None), None)
    current = rr.current.value
    if current is None and rr.power.value is not None:
        if k.voltage:
            current = rr.power.value / abs(k.voltage)
        else:
            errors.append("no voltage to work the current out from")
    if isinstance(rr.output.value, bool):
        k.delivers = rr.output.value
    if current is not None and current < 0:
        current, k.delivers = -current, True
    k.current = current
    if current is None and not errors:
        errors.append("no current")
    if k.voltage is None and not errors:
        k.notes.append("no voltage: enter it")
    if net_set and rn.net.upper() not in net_set:
        k.notes.append("not a net of this design")
    elif part_nets and rn.net.upper() not in part_nets:
        k.notes.append("the part has no pin on it")
    k.error = "; ".join(errors)
    k.status = _sink_status(k)
    return k


def edit_field(c: Change, text: str) -> None:
    """The review's edit of a value: *text* as typed (a bare number in the
    shown unit). Blank leaves the part's value alone."""
    c.edited = True
    c.raw = text.strip()
    c.error = ""
    c.new = None
    if is_blank(c.raw):
        c.raw = ""
    else:
        try:
            if c.kind == FLAG:
                c.new = parse_flag(c.raw)
            elif c.kind == TEXT:
                c.new = c.raw
            elif c.kind == PACKAGE:
                c.new = match_package(c.raw)
                if c.new is None:
                    c.error = f"'{c.raw}' is not in the package library"
            else:
                c.new = parse_value(c.raw, c.kind)
                if c.new < 0 and c.kind in (POWER, TRES):
                    c.new, c.error = None, f"'{c.raw}' is negative"
        except ValueError as e:
            c.error = str(e)
    c.status = _status(c)


def edit_sink(k: SinkChange, which: str, text: str) -> None:
    """The review's edit of a rail's ``"voltage"`` or ``"current"``."""
    kind = VOLTAGE if which == "voltage" else CURRENT
    k.edited.add(which)
    try:
        v = None if is_blank(text) else parse_value(text, kind)
    except ValueError as e:
        k.error = str(e)
        k.status = ERROR
        return
    if which == "current" and v is not None and v < 0:
        v, k.delivers = -v, True
    setattr(k, which, v)
    k.error = "" if k.current is not None else "no current"
    k.notes = [n for n in k.notes if not (n.startswith("no voltage") and k.voltage is not None)]
    k.status = _sink_status(k)


# --- applying ---------------------------------------------------------------------------

def apply(setups: Mapping[str, Mapping[str, Any]], the_plan: Plan, *,
          replace_sinks: bool = False) -> tuple[dict[str, dict[str, Any]], int]:
    """The project's part setups with the ticked parts of *the_plan* written
    in (a new dict), and how many parts changed. With *replace_sinks* an
    imported part's sinks become exactly the sheet's rails; otherwise the
    rails are merged into what it has, by net."""
    out = {k: dict(v) for k, v in setups.items()}
    changed = 0
    for pp in the_plan.parts:
        if not pp.ticked or pp.spread:          # the spread: spread_power()
            continue
        before = out.get(pp.designator)
        s = PartSetup.from_dict(before)
        if pp.to_spread:
            # Its heat is in the spread power (spread_after): the part gets
            # none, and loses any it had, so nothing is counted twice.
            s.power_w, s.sinks, s.power_mode = None, [], None
            for key in ("power_w", "sinks"):
                s.auto.pop(key, None)
        for key, c in pp.fields.items():
            if c.status not in WRITTEN or (pp.to_spread and key == POWER_W):
                continue
            value = None if c.status == CLEARED else c.new
            if key == EXCLUDED:
                s.excluded = bool(value)
                continue
            setattr(s, key, value)
            s.auto.pop(key, None)                # the user's now
            if key == POWER_W and value is not None and (s.sinks or s.power_mode):
                s.power_mode = POWER_SIMPLE
        good = [k for k in pp.sinks if k.status != ERROR] if not pp.to_spread else []
        if good and (replace_sinks or s.mode != POWER_SINKS
                     or any(k.status in (NEW, CHANGED) for k in good)):
            had = {m.net.upper(): m for m in s.sinks}
            merged = [] if replace_sinks else list(s.sinks)
            for k in good:
                old = next((m for m in merged if m.net.upper() == k.net.upper()), None)
                if old is None:
                    was = had.get(k.net.upper())
                    old = Sink(net=k.net, pins=was.pins if was else "", note="entered")
                    merged.append(old)
                if k.status != SAME or replace_sinks:
                    old.voltage_v, old.current_a, old.delivers = k.voltage, k.current, \
                        k.delivers
                    old.note = "entered"
            s.sinks = merged
            s.power_mode = POWER_SINKS
            s.auto.pop("sinks", None)
        after = s.to_dict()
        if after != (dict(before) if before else {}):
            changed += 1
            if after:
                out[pp.designator] = after
            else:
                out.pop(pp.designator, None)
    return out, changed


# --- one call ----------------------------------------------------------------------------

def remembered(headings: Mapping[str, Iterable[str]], cmap: ColumnMap
               ) -> dict[str, list[str]] | None:
    """*headings* with the columns the user pointed at a parameter added, so
    the same sheet reads by itself next time; None when nothing is new. A
    heading moves from the parameter that had it. Rail columns of the columns
    layout are rails, not headings, and are left out."""
    heads = clean_headings(headings)
    new = False
    for c in cmap.columns:
        if c.param is None or c.known or not c.heading or c.rail:
            continue
        text = _strip_unit(c.heading)
        key = heading_key(text)[0]
        if not key or heading_owner(heads, text) == c.param:
            continue
        for param, items in heads.items():
            heads[param] = [h for h in items if heading_key(h)[0] != key]
        heads[c.param].append(text)
        new = True
    return heads if new else None
