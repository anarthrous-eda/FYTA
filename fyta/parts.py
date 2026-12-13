"""Each part's heat and thermal model, and where every value came from.

A part's **power** (W), its two-resistor **package model** (theta_JC to the
case top, theta_JB to the board, C/W) and its **junction limit** (C) are
looked up in this order, the first one found winning:

1. what the user entered in FYTA (:class:`PartSetup`, saved in the project),
2. the part's own schematic / PCB parameters, written as FYPA's ``PDN_*``
   annotations are: ``FYTA_POWER``, ``FYTA_THETA_JC``, ``FYTA_THETA_JB``,
   ``FYTA_TJ_MAX``, ``FYTA_PACKAGE`` (a library package name) and, for an
  exposed-pad package, ``FYTA_THETA_JC_BOT``,
3. the package library (:mod:`fyta.thermal.materials`), for the package the
   user or a parameter named, or one **guessed from the footprint name**.

A part's power is either one figure (the **simple** mode) or the sum over
its **supply sinks**: each supply rail it draws from, with the rail's
voltage and the worst-case current it draws, so a part fed from several
rails at different voltages is added up rail by rail. A sink can also be
an output (a regulator's), whose power leaves the part: a regulator
dissipates what it draws less what it delivers. The ``power_mode`` switch
picks which (:class:`Sink`, :func:`sinks_power`). Values auto setup took
from a data sheet are marked as such (:data:`FROM_DATASHEET`).

Only the explicit ``FYTA_POWER`` parameter is read for power: a generic
``Power`` parameter is usually a rating (a resistor's 0.25 W), not what the
part dissipates, and reading it as dissipation would be wrong in a way the
user would not see.

Every resolved value carries its origin (:data:`FROM_USER` ...), so the
Checklist and the report can say which numbers are the user's, which are
the design's and which were guessed.

A part's **part number** is the user's (typed, or from Import Part Data),
else the first of its parameters named by :func:`part_number_keys` (as
FYPA reads a capacitor's part number). The names are the Part number list
of Settings > Import heading names: the same list a spreadsheet's part
number column is found by.
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

from fyta.thermal import materials as mt

PARAM_POWER = "FYTA_POWER"
PARAM_THETA_JC = "FYTA_THETA_JC"
PARAM_THETA_JB = "FYTA_THETA_JB"
PARAM_TJ_MAX = "FYTA_TJ_MAX"
PARAM_PACKAGE = "FYTA_PACKAGE"
PARAM_THETA_JC_BOT = "FYTA_THETA_JC_BOT"

FROM_USER = "entered"
FROM_DESIGN = "design parameter"
FROM_LIBRARY = "package library"
FROM_GUESS = "guessed from footprint"
FROM_DATASHEET = "data sheet"
FROM_SINKS = "supply rails"

POWER_SIMPLE = "simple"
POWER_SINKS = "sinks"
FROM_NONE = ""

_NUM = re.compile(r"^\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*([a-zA-Zµ°/]*)\s*$")
_PREFIX = {"": 1.0, "m": 1e-3, "u": 1e-6, "µ": 1e-6, "k": 1e3}


def parse_quantity(text: str, unit: str) -> float | None:
    """A number with an optional SI prefix and *unit*: ``"0.5"``, ``"500mW"``,
    ``"1.2 W"`` for ``unit="W"``; ``"45"``, ``"45C/W"``, ``"45 °C/W"`` and
    ``"45K/W"`` for ``unit="C/W"``; ``"125"``, ``"125C"``, ``"125 °C"`` for
    ``unit="C"``. ``None`` when it does not parse or the unit is wrong."""
    if text is None:
        return None
    m = _NUM.match(str(text).replace(",", "."))
    if not m:
        return None
    value = float(m.group(1))
    rest = m.group(2).replace("°", "")
    if unit == "C/W":
        if rest.upper() in ("", "C/W", "K/W"):
            return value
        return None
    if unit == "C":
        return value if rest.upper() in ("", "C") else None
    if not rest:
        return value
    if rest.endswith(unit):
        pre = rest[: -len(unit)]
        if pre in _PREFIX:
            return value * _PREFIX[pre]
    return None


@dataclass
class Sink:
    """One supply rail a part draws from (or, with *delivers*, an output it
    feeds). Its power is |V| x I: on a negative rail the current flows out
    of the part, so the power is still drawn."""
    net: str = ""
    voltage_v: float | None = None
    current_a: float | None = None
    #: An output: this power leaves the part (a regulator's output rail).
    delivers: bool = False
    #: The pins on this rail, for display ("VDD, VDDA").
    pins: str = ""
    #: Where the voltage and current came from (auto setup's evidence).
    note: str = ""

    @property
    def power_w(self) -> float | None:
        if self.voltage_v is None or self.current_a is None:
            return None
        return abs(self.voltage_v) * self.current_a

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v not in (None, False, "")}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Sink:
        def num(key: str) -> float | None:
            try:
                v = d.get(key)
                return None if v is None else float(v)
            except (TypeError, ValueError):
                return None
        return cls(net=str(d.get("net", "")), voltage_v=num("voltage_v"),
                   current_a=num("current_a"), delivers=bool(d.get("delivers", False)),
                   pins=str(d.get("pins", "")), note=str(d.get("note", "")))


def sinks_power(sinks: list[Sink]) -> tuple[float | None, list[str]]:
    """``(power, problems)``: what the sinks draw less what the outputs
    deliver, W; ``None`` with the reasons when a voltage or current is
    missing or the outputs exceed the inputs."""
    problems = []
    total = 0.0
    for k in sinks:
        pw = k.power_w
        if pw is None:
            what = " and ".join(w for w, v in (("voltage", k.voltage_v),
                                               ("current", k.current_a)) if v is None)
            problems.append(f"{k.net or 'a rail'} has no {what}")
            continue
        if k.current_a is not None and k.current_a < 0:
            problems.append(f"{k.net}: a negative current")
            continue
        total += -pw if k.delivers else pw
    if problems:
        return None, problems
    if total < -1e-12:
        return None, [f"its outputs deliver more than it draws ({total:.3g} W)"]
    return max(total, 0.0), []


@dataclass
class PartSetup:
    """What the user entered for a part (``None`` = not entered)."""
    power_w: float | None = None
    package: str | None = None
    theta_jc: float | None = None
    theta_jb: float | None = None
    tj_max_c: float | None = None
    #: theta_JC(bottom): junction to the exposed pad, C/W.
    theta_jc_bot: float | None = None
    #: Leave the part out of the model (its power and its model).
    excluded: bool = False
    #: The supply rails it draws from (the sinks mode).
    sinks: list[Sink] = field(default_factory=list)
    #: POWER_SIMPLE (one figure, *power_w*) or POWER_SINKS (the sum over
    #: *sinks*); ``None`` = sinks when there are any, else simple.
    power_mode: str | None = None
    #: Values auto setup took from a data sheet: field name -> evidence.
    #: Editing a value by hand removes its mark.
    auto: dict[str, str] = field(default_factory=dict)
    #: The data sheet auto setup read (a path).
    datasheet: str | None = None
    #: A STEP model for the part's body (a path), placed by ``step_offset``
    #: (dx, dy, dz mm) and ``step_rotate`` (about x, y, z, degrees) in the
    #: part's own frame (origin at its centre, z up from its mounting face).
    step_model: str | None = None
    step_offset: list[float] = field(default_factory=list)
    step_rotate: list[float] = field(default_factory=list)
    #: The body's height and standoff above the board (mm), for a part with
    #: no 3D model.
    body_height_mm: float | None = None
    standoff_mm: float | None = None
    #: The body's length and width (mm, along the part's own x and y), for a
    #: part with no 3D model: over its package's size, and over the pads'
    #: outline (a QFP's lands reach well past its body). [] = not entered.
    body_size_mm: list[float] = field(default_factory=list)
    #: Where the heat enters the board: ``None`` through the pads (or the
    #: exposed pad); a margin (mm) spreads it evenly over the body inset by
    #: that much on every side (the die's area, roughly: 10 x 10 mm with 2 mm
    #: is the central 6 x 6 mm). Placed parts only (:mod:`fyta.placed`); not
    #: used for a part with a package model.
    heat_margin_mm: float | None = None
    #: A heatsink on the part (:meth:`fyta.heatsinks.Heatsink.to_dict`), or
    #: ``{"kind": "none"}`` in a scenario to take the design's away.
    heatsink: dict[str, Any] | None = None
    #: The part number, over the one its parameters give.
    part_number: str | None = None

    @property
    def mode(self) -> str:
        if self.power_mode in (POWER_SIMPLE, POWER_SINKS):
            return self.power_mode
        return POWER_SINKS if self.sinks else POWER_SIMPLE

    def to_dict(self) -> dict[str, Any]:
        d = {k: v for k, v in asdict(self).items()
             if k != "sinks" and v not in (None, False, {}, [])}
        if self.sinks:
            d["sinks"] = [k.to_dict() for k in self.sinks]
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any] | None) -> PartSetup:
        d = d or {}

        def num(key: str) -> float | None:
            try:
                v = d.get(key)
                return None if v is None else float(v)
            except (TypeError, ValueError):
                return None
        pkg = d.get("package")
        sinks = [Sink.from_dict(k) for k in d.get("sinks") or () if isinstance(k, Mapping)]
        mode = d.get("power_mode")
        auto = d.get("auto") or {}
        ds = d.get("datasheet")
        step = d.get("step_model")
        pn = str(d.get("part_number") or "").strip()

        def vec(key: str, n: int = 3) -> list[float]:
            try:
                v = [float(x) for x in d.get(key) or ()]
            except (TypeError, ValueError):
                return []
            return v if len(v) == n and (n == 3 or all(x > 0 for x in v)) else []
        return cls(power_w=num("power_w"), package=str(pkg) if pkg else None,
                   theta_jc=num("theta_jc"), theta_jb=num("theta_jb"),
                   tj_max_c=num("tj_max_c"), theta_jc_bot=num("theta_jc_bot"),
                   excluded=bool(d.get("excluded", False)), sinks=sinks,
                   power_mode=mode if mode in (POWER_SIMPLE, POWER_SINKS) else None,
                   auto={str(k): str(v) for k, v in auto.items()}
                   if isinstance(auto, Mapping) else {},
                   datasheet=str(ds) if ds else None,
                   step_model=str(step) if step else None,
                   step_offset=vec("step_offset"), step_rotate=vec("step_rotate"),
                   body_height_mm=num("body_height_mm"), standoff_mm=num("standoff_mm"),
                   body_size_mm=vec("body_size_mm", 2),
                   heat_margin_mm=num("heat_margin_mm"),
                   heatsink=dict(d["heatsink"]) if isinstance(d.get("heatsink"), Mapping)
                   else None,
                   part_number=pn or None)

    def is_empty(self) -> bool:
        return not self.to_dict()


@dataclass
class ResolvedPart:
    """A part's thermal inputs with their origins (``*_from``)."""
    designator: str
    footprint: str
    side: str
    fitted: bool
    power_w: float | None = None
    power_from: str = FROM_NONE
    package: mt.Package | None = None
    package_from: str = FROM_NONE
    theta_jc: float | None = None
    theta_jc_from: str = FROM_NONE
    theta_jb: float | None = None
    theta_jb_from: str = FROM_NONE
    tj_max_c: float | None = None
    tj_max_from: str = FROM_NONE
    theta_jc_bot: float | None = None
    theta_jc_bot_from: str = FROM_NONE
    excluded: bool = False
    notes: list[str] = field(default_factory=list)
    power_mode: str = POWER_SIMPLE
    sinks: list[Sink] = field(default_factory=list)
    datasheet: str | None = None
    #: Why the sinks give no power (a rail without a voltage or current).
    sink_problems: list[str] = field(default_factory=list)
    #: The body as entered (see :class:`PartSetup`); the design's own 3D
    #: body is read by :mod:`fyta.bodies`.
    step_model: str | None = None
    step_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    step_rotate: tuple[float, float, float] = (0.0, 0.0, 0.0)
    body_height_mm: float | None = None
    standoff_mm: float | None = None
    #: The body's length and width as entered (mm), or None.
    body_size_mm: tuple[float, float] | None = None
    heat_margin_mm: float | None = None
    heat_margin_from: str = FROM_NONE
    #: Its heatsink (:class:`fyta.heatsinks.Heatsink`), or None.
    heatsink: Any = None
    #: Its part number ("" = none found) and where it came from.
    part_number: str = ""
    part_number_from: str = FROM_NONE

    @property
    def two_resistor(self) -> bool:
        return self.theta_jc is not None and self.theta_jb is not None

    @property
    def dissipates(self) -> bool:
        return (self.fitted and not self.excluded and self.power_w is not None
                and self.power_w > 0.0)

    @property
    def body_mm(self) -> tuple[float, float] | None:
        """The body's length and width (mm): as entered, else its package's;
        None: the pads' outline stands in for it."""
        if self.body_size_mm is not None:
            return self.body_size_mm
        return self.package.body_mm if self.package is not None else None


def _norm(s: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", s.upper())


#: Footprint-name prefixes that pick a library package (normalised: upper
#: case, letters and digits only). Longest match wins. A guess: the Checklist
#: asks the user to confirm it.
_FOOTPRINT_ALIASES: dict[str, tuple[str, ...]] = {
    "SOT-23-3": ("SOT233", "SOT23"),
    "SOT-23-5": ("SOT235", "SOT25", "SOT753"),
    "SOT-23-6": ("SOT236", "SOT26", "SOT457"),
    "SOT-223": ("SOT223",),
    "SOIC-8": ("SOIC8", "SO8"),
    "VSSOP-8": ("VSSOP8", "MSOP8"),
    "TSSOP-14": ("TSSOP14",),
    "TSSOP-16": ("TSSOP16",),
    "TSSOP-20": ("TSSOP20",),
    "HTSSOP-16 PowerPAD": ("HTSSOP16",),
    "TO-252 (DPAK)": ("TO252", "DPAK"),
    "TO-263 (D2PAK)": ("TO263", "D2PAK"),
    "LQFP-64 10x10": ("LQFP64",),
}


def guess_package(footprint: str) -> str | None:
    """The library package a footprint name most likely is, or ``None``."""
    fp = _norm(footprint)
    if not fp:
        return None
    best: tuple[int, str] | None = None
    lib = mt.packages()
    for key, prefixes in _FOOTPRINT_ALIASES.items():
        if key not in lib:
            continue
        for pre in prefixes:
            if fp.startswith(pre) and (best is None or len(pre) > best[0]):
                # "SOT23" must not swallow "SOT235": a following digit means
                # a different pin count.
                nxt = fp[len(pre):len(pre) + 1]
                if pre == "SOT23" and nxt.isdigit():
                    continue
                best = (len(pre), key)
    return best[1] if best else None


#: The parameter prefix from before the rename to FYTA (the tool was HETA).
#: A design's ``HETA_POWER`` and so on are still read when it has no
#: ``FYTA_`` parameter of the same name.
LEGACY_PARAM_PREFIX = "HETA_"


def _param(params: Mapping[str, str], key: str) -> str | None:
    keys = [key]
    if key.startswith("FYTA_"):
        keys.append(LEGACY_PARAM_PREFIX + key[len("FYTA_"):])
    for want in keys:
        for k, v in params.items():
            if str(k).strip().upper() == want:
                s = str(v).strip()
                return s or None
    return None


#: Parameter names a manufacturer part number is stored under, best first:
#: FYPA's (Settings > Capacitor part number), less the spellings that read
#: the same here (case, spaces and punctuation are ignored).
DEFAULT_PART_NUMBER_KEYS: tuple[str, ...] = (
    "Manufacturer Part Number", "Manufacturer Part Number 1", "Mfr Part Number", "MPN",
    "Manufacturer_PN", "Part Number", "MFR_PN", "PN",
    # Some Altium libraries keep the MPN here.
    "Part Name",
)
_part_number_keys: tuple[str, ...] = DEFAULT_PART_NUMBER_KEYS
#: Values that are not a part number: a library's placeholders, and an
#: Altium ``=Parameter`` reference left unresolved.
_NOT_A_PART_NUMBER = frozenset({"", "*", "-", "~", "?"})


def part_number_keys() -> tuple[str, ...]:
    """The parameter names a part number is read from, best first."""
    return _part_number_keys


def set_part_number_keys(keys) -> None:
    """Use *keys* (the user's list; ``None``: the built-in one) from now on.
    An empty list is honoured: no parameter is read as a part number."""
    global _part_number_keys
    _part_number_keys = (DEFAULT_PART_NUMBER_KEYS if keys is None
                         else tuple(str(k) for k in keys if str(k).strip()))


def _name_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def part_numbers_of(params: Mapping[str, str], keys=None) -> list[str]:
    """Every part number *params* hold under *keys* (default
    :func:`part_number_keys`), in the keys' order, without repeats. Names
    compare ignoring case, spaces and punctuation."""
    by: dict[str, str] = {}
    for k, v in params.items():
        by.setdefault(_name_key(k), str(v).strip())
    out: list[str] = []
    for k in (part_number_keys() if keys is None else keys):
        v = by.get(_name_key(k), "")
        if v not in _NOT_A_PART_NUMBER and not v.startswith("=") and v not in out:
            out.append(v)
    return out


def part_number_of(params: Mapping[str, str], keys=None) -> str:
    """The part number *params* give ("" for none): the first match wins."""
    found = part_numbers_of(params, keys)
    return found[0] if found else ""


def _triple(v) -> tuple[float, float, float]:
    return (float(v[0]), float(v[1]), float(v[2])) if v and len(v) == 3 else (0.0, 0.0, 0.0)


def resolve_part(designator: str, footprint: str, side: str, fitted: bool,
                 parameters: Mapping[str, str], setup: PartSetup | None) -> ResolvedPart:
    setup = setup or PartSetup()
    r = ResolvedPart(designator=designator, footprint=footprint, side=side,
                     fitted=fitted, excluded=setup.excluded, power_mode=setup.mode,
                     sinks=list(setup.sinks), datasheet=setup.datasheet,
                     step_model=setup.step_model,
                     step_offset=_triple(setup.step_offset),
                     step_rotate=_triple(setup.step_rotate),
                     body_height_mm=setup.body_height_mm, standoff_mm=setup.standoff_mm,
                     body_size_mm=(float(setup.body_size_mm[0]), float(setup.body_size_mm[1]))
                     if len(setup.body_size_mm) == 2 else None)
    if setup.part_number:
        r.part_number, r.part_number_from = setup.part_number, FROM_USER
    elif pn := part_number_of(parameters):
        r.part_number, r.part_number_from = pn, FROM_DESIGN
    if setup.heatsink:
        from fyta.heatsinks import Heatsink
        r.heatsink = Heatsink.from_dict(setup.heatsink)
        if r.heatsink is not None:
            r.notes.extend(f"Heatsink: {p}." for p in r.heatsink.problems())
    lib = mt.packages()

    # Heat area: placed parts only. A design part's heat goes in through its
    # real pads; a placed part's "pads" are only the copper under its
    # rectangle, so spreading the heat over its body can be the better guess.
    if setup.heat_margin_mm is not None:
        from fyta.placed import is_placed
        if is_placed(parameters):
            r.heat_margin_mm, r.heat_margin_from = setup.heat_margin_mm, FROM_USER
        else:
            r.notes.append("Heat margin not used: it is for parts placed by hand; a design "
                           "part's heat goes in through its pads.")

    # Power.
    if setup.mode == POWER_SINKS:
        p, problems = sinks_power(setup.sinks)
        if not setup.sinks:
            r.sink_problems.append("set to supply rails but none are entered")
        elif p is None:
            r.sink_problems.extend(problems)
        else:
            r.power_w, r.power_from = p, FROM_SINKS
    elif setup.power_w is not None:
        r.power_w = setup.power_w
        r.power_from = FROM_DATASHEET if "power_w" in setup.auto else FROM_USER
    else:
        raw = _param(parameters, PARAM_POWER)
        if raw is not None:
            v = parse_quantity(raw, "W")
            if v is None:
                r.notes.append(f"{PARAM_POWER} = {raw!r} is not a power (use e.g. 0.5 or 500mW).")
            else:
                r.power_w, r.power_from = v, FROM_DESIGN

    # Package.
    pkg_name, pkg_from = None, FROM_NONE
    if setup.package:
        pkg_name, pkg_from = setup.package, FROM_USER
    elif (p := _param(parameters, PARAM_PACKAGE)) is not None:
        pkg_name, pkg_from = p, FROM_DESIGN
    elif (g := guess_package(footprint)) is not None:
        pkg_name, pkg_from = g, FROM_GUESS
    if pkg_name is not None:
        if pkg_name in lib:
            r.package, r.package_from = lib[pkg_name], pkg_from
        else:
            r.notes.append(f"Package {pkg_name!r} is not in the package library.")

    # theta_JC, theta_JB, Tj max: user, then design, then the package.
    for attr, param, unit, lib_attr in (
            ("theta_jc", PARAM_THETA_JC, "C/W", "theta_jc_top"),
            ("theta_jb", PARAM_THETA_JB, "C/W", "theta_jb"),
            ("tj_max_c", PARAM_TJ_MAX, "C", "tj_max_c"),
            ("theta_jc_bot", PARAM_THETA_JC_BOT, "C/W", "theta_jc_bot")):
        from_attr = "tj_max_from" if attr == "tj_max_c" else f"{attr}_from"
        user = getattr(setup, attr)
        if user is not None:
            setattr(r, attr, user)
            setattr(r, from_attr, FROM_DATASHEET if attr in setup.auto else FROM_USER)
            continue
        raw = _param(parameters, param)
        if raw is not None:
            v = parse_quantity(raw, unit)
            if v is None:
                r.notes.append(f"{param} = {raw!r} does not parse (unit {unit}).")
            else:
                setattr(r, attr, v)
                setattr(r, from_attr, FROM_DESIGN)
                continue
        if r.package is not None and getattr(r.package, lib_attr) is not None:
            setattr(r, attr, float(getattr(r.package, lib_attr)))
            setattr(r, from_attr, FROM_GUESS if r.package_from == FROM_GUESS else FROM_LIBRARY)
    return r


def resolve_parts(board, setups: Mapping[str, Mapping[str, Any]] | None = None
                  ) -> list[ResolvedPart]:
    """Every component of *board* resolved (see module doc). *setups* is the
    project file's ``parts`` (designator -> :meth:`PartSetup.to_dict`)."""
    setups = setups or {}
    return [resolve_part(c.designator, c.footprint, c.side, c.fitted, c.parameters,
                         PartSetup.from_dict(setups.get(c.designator)))
            for c in board.components]
