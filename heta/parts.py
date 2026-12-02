"""Each part's heat and thermal model, and where every value came from.

A part's **power** (W), its two-resistor **package model** (theta_JC to the
case top, theta_JB to the board, C/W) and its **junction limit** (C) are
looked up in this order, the first one found winning:

1. what the user entered in HETA (:class:`PartSetup`, saved in the project),
2. the part's own schematic / PCB parameters, written as FYPA's ``PDN_*``
   annotations are: ``HETA_POWER``, ``HETA_THETA_JC``, ``HETA_THETA_JB``,
   ``HETA_TJ_MAX``, ``HETA_PACKAGE`` (a library package name),
3. the package library (:mod:`heta.thermal.materials`), for the package the
   user or a parameter named, or one **guessed from the footprint name**.

Only the explicit ``HETA_POWER`` parameter is read for power: a generic
``Power`` parameter is usually a rating (a resistor's 0.25 W), not what the
part dissipates, and reading it as dissipation would be wrong in a way the
user would not see.

Every resolved value carries its origin (:data:`FROM_USER` ...), so the
Checklist and the report can say which numbers are the user's, which are
the design's and which were guessed.
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

from heta.thermal import materials as mt

PARAM_POWER = "HETA_POWER"
PARAM_THETA_JC = "HETA_THETA_JC"
PARAM_THETA_JB = "HETA_THETA_JB"
PARAM_TJ_MAX = "HETA_TJ_MAX"
PARAM_PACKAGE = "HETA_PACKAGE"

FROM_USER = "entered"
FROM_DESIGN = "design parameter"
FROM_LIBRARY = "package library"
FROM_GUESS = "guessed from footprint"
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
class PartSetup:
    """What the user entered for a part (``None`` = not entered)."""
    power_w: float | None = None
    package: str | None = None
    theta_jc: float | None = None
    theta_jb: float | None = None
    tj_max_c: float | None = None
    #: Leave the part out of the model (its power and its model).
    excluded: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v not in (None, False)}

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
        return cls(power_w=num("power_w"), package=str(pkg) if pkg else None,
                   theta_jc=num("theta_jc"), theta_jb=num("theta_jb"),
                   tj_max_c=num("tj_max_c"), excluded=bool(d.get("excluded", False)))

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
    excluded: bool = False
    notes: list[str] = field(default_factory=list)

    @property
    def two_resistor(self) -> bool:
        return self.theta_jc is not None and self.theta_jb is not None

    @property
    def dissipates(self) -> bool:
        return (self.fitted and not self.excluded and self.power_w is not None
                and self.power_w > 0.0)

    @property
    def body_mm(self) -> tuple[float, float] | None:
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


def _param(params: Mapping[str, str], key: str) -> str | None:
    for k, v in params.items():
        if str(k).strip().upper() == key:
            s = str(v).strip()
            return s or None
    return None


def resolve_part(designator: str, footprint: str, side: str, fitted: bool,
                 parameters: Mapping[str, str], setup: PartSetup | None) -> ResolvedPart:
    setup = setup or PartSetup()
    r = ResolvedPart(designator=designator, footprint=footprint, side=side,
                     fitted=fitted, excluded=setup.excluded)
    lib = mt.packages()

    # Power.
    if setup.power_w is not None:
        r.power_w, r.power_from = setup.power_w, FROM_USER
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
            ("tj_max_c", PARAM_TJ_MAX, "C", "tj_max_c")):
        from_attr = "tj_max_from" if attr == "tj_max_c" else f"{attr}_from"
        user = getattr(setup, attr)
        if user is not None:
            setattr(r, attr, user)
            setattr(r, from_attr, FROM_USER)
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
