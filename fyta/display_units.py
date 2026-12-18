"""The units FYTA shows numbers in, and reads typed numbers in.

Everything inside FYTA is SI and stays so: lengths in mm, temperatures in
°C, temperature differences in K, air in m/s, m³/h and Pa. Project files
never change with the setting. Only what is shown, and what is typed in, goes
through here.

Two choices, app-wide:

* **distance**: ``metric`` (mm, µm, m/s, m³/h, Pa) or ``imperial`` (mil, in,
  LFM, CFM, inH2O). It covers the air as well as lengths.
* **temperature**: ``C``, ``F`` or ``K``.

Every number is tagged with a *kind*, because one unit name is not enough:

* an absolute temperature (:data:`TEMP`) converts with the offset
  (°F = °C x 9/5 + 32), a difference (:data:`DTEMP`: a rise, a change, a
  margin) without it (x 9/5);
* a length on a PCB is a feature or a coordinate (:data:`LENGTH`, mil in
  imperial), a box or a heatsink (:data:`LENGTH_BIG`, inches), or a ply's
  thickness (:data:`THIN`, µm in metric).

W, W/m·K, W/m²K, W/m and W/m² are SI in both systems and are not here.
"""
from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass

METRIC, IMPERIAL = "metric", "imperial"
DISTANCES = (METRIC, IMPERIAL)
CELSIUS, FAHRENHEIT, KELVIN = "C", "F", "K"
TEMPERATURES = (CELSIUS, FAHRENHEIT, KELVIN)

#: Kinds of quantity. The SI unit each is held in follows the name.
LENGTH = "length"            # mm: features, coordinates, thicknesses
LENGTH_BIG = "length_big"    # mm: boxes, ducts, heatsinks, channels
THIN = "thin"                # mm: a ply's thickness, shown in µm or mil
TEMP = "temp"                # °C, absolute
DTEMP = "dtemp"              # K, a difference
TRES = "thermal_res"         # K/W (°C/W)
CONTACT_RES = "contact_res"  # K·cm²/W
SPEED = "speed"              # m/s
FLOW = "flow"                # m³/h
PRESSURE = "pressure"        # Pa
KINDS = (LENGTH, LENGTH_BIG, THIN, TEMP, DTEMP, TRES, CONTACT_RES, SPEED, FLOW, PRESSURE)

_F = 1.8                       # °F per K
_IN2_CM2 = 6.4516              # cm² per in²
OZ_MM = 0.035                  # a copper ounce's thickness, as the Scenarios tab has it


@dataclass(frozen=True)
class Unit:
    """A unit of one kind: ``si = shown * scale + offset``."""
    label: str
    scale: float
    offset: float = 0.0

    def to_si(self, v: float) -> float:
        return v * self.scale + self.offset

    def from_si(self, v: float) -> float:
        return (v - self.offset) / self.scale


_MM = Unit("mm", 1.0)
_UM = Unit("µm", 1e-3)
_MIL = Unit("mil", 0.0254)
_IN = Unit("in", 25.4)
_DEG_C = Unit("°C", 1.0)
_DEG_F = Unit("°F", 1 / _F, -32 / _F)
_KELVIN_ABS = Unit("K", 1.0, -273.15)
_K = Unit("K", 1.0)
_DF = Unit("°F", 1 / _F)

#: What each kind is shown in: ``{kind: {system: Unit}}``. The system is the
#: distance choice for lengths and air, the temperature choice otherwise.
_SHOWN: dict[str, dict[str, Unit]] = {
    LENGTH: {METRIC: _MM, IMPERIAL: _MIL},
    LENGTH_BIG: {METRIC: _MM, IMPERIAL: _IN},
    THIN: {METRIC: _UM, IMPERIAL: _MIL},
    TEMP: {CELSIUS: _DEG_C, FAHRENHEIT: _DEG_F, KELVIN: _KELVIN_ABS},
    DTEMP: {CELSIUS: _K, FAHRENHEIT: _DF, KELVIN: _K},
    TRES: {CELSIUS: Unit("°C/W", 1.0), FAHRENHEIT: Unit("°F/W", 1 / _F),
           KELVIN: Unit("K/W", 1.0)},
    SPEED: {METRIC: Unit("m/s", 1.0), IMPERIAL: Unit("LFM", 0.00508)},
    FLOW: {METRIC: Unit("m³/h", 1.0), IMPERIAL: Unit("CFM", 1.6990108)},
    PRESSURE: {METRIC: Unit("Pa", 1.0), IMPERIAL: Unit("inH2O", 249.08891)},
}
_TEMPERATURE_KINDS = (TEMP, DTEMP, TRES)

#: What may be typed after a number, whatever is shown: normalised (lower
#: case, no spaces, no degree sign or "deg", ² and ³ as digits) to its unit.
_TYPED: dict[str, dict[str, Unit]] = {
    LENGTH: {"mm": _MM, "um": _UM, "µm": _UM, "μm": _UM, "micron": _UM, "cm": Unit("cm", 10),
             "mil": _MIL, "mils": _MIL, "thou": _MIL, "th": _MIL, "in": _IN, "inch": _IN,
             "inches": _IN, '"': _IN, "oz": Unit("oz", OZ_MM)},
    TEMP: {"c": _DEG_C, "f": _DEG_F, "k": _KELVIN_ABS},
    DTEMP: {"c": _K, "k": _K, "f": _DF},
    TRES: {"c/w": _K, "k/w": _K, "f/w": _DF},
    SPEED: {"m/s": _SHOWN[SPEED][METRIC], "lfm": _SHOWN[SPEED][IMPERIAL],
            "fpm": _SHOWN[SPEED][IMPERIAL], "ft/min": _SHOWN[SPEED][IMPERIAL],
            "ft/s": Unit("ft/s", 0.3048)},
    FLOW: {"m3/h": _SHOWN[FLOW][METRIC], "cfm": _SHOWN[FLOW][IMPERIAL],
           "ft3/min": _SHOWN[FLOW][IMPERIAL], "l/s": Unit("l/s", 3.6),
           "l/min": Unit("l/min", 0.06)},
    PRESSURE: {"pa": _SHOWN[PRESSURE][METRIC], "kpa": Unit("kPa", 1000.0),
               "mbar": Unit("mbar", 100.0), "inh2o": _SHOWN[PRESSURE][IMPERIAL],
               "inwc": _SHOWN[PRESSURE][IMPERIAL], '"h2o': _SHOWN[PRESSURE][IMPERIAL],
               "mmh2o": Unit("mmH2O", 9.80665)},
}
_TYPED[LENGTH_BIG] = _TYPED[LENGTH]
_TYPED[THIN] = _TYPED[LENGTH]
_TYPED[CONTACT_RES] = {
    f"{t}{a}2/w": Unit("", ts * sa)
    for t, ts in (("k", 1.0), ("c", 1.0), ("f", 1 / _F))
    for a, sa in (("cm", 1.0), ("in", _IN2_CM2), ("mm", 0.01))
}


@dataclass(frozen=True)
class Units:
    """The two choices."""
    distance: str = METRIC
    temperature: str = CELSIUS


_current = Units()
_listeners: list[Callable[[], None]] = []


def current() -> Units:
    return _current


def set_units(distance: str | None = None, temperature: str | None = None) -> None:
    """Change the shown units (either or both) and tell the listeners."""
    global _current
    d = distance if distance is not None else _current.distance
    t = temperature if temperature is not None else _current.temperature
    if d not in DISTANCES:
        raise ValueError(f"distance units: {DISTANCES}, not {d!r}")
    if t not in TEMPERATURES:
        raise ValueError(f"temperature units: {TEMPERATURES}, not {t!r}")
    new = Units(d, t)
    if new == _current:
        return
    _current = new
    for fn in list(_listeners):
        fn()


@contextmanager
def using(distance: str | None = None, temperature: str | None = None) -> Iterator[Units]:
    """The units within a ``with`` block, put back after it."""
    old = _current
    set_units(distance, temperature)
    try:
        yield _current
    finally:
        set_units(old.distance, old.temperature)


def add_listener(fn: Callable[[], None]) -> None:
    if fn not in _listeners:
        _listeners.append(fn)


def remove_listener(fn: Callable[[], None]) -> None:
    if fn in _listeners:
        _listeners.remove(fn)


# --- the shown unit ---------------------------------------------------------------

def _shown(kind: str) -> Unit:
    if kind == CONTACT_RES:
        t = "°F" if _current.temperature == FAHRENHEIT else "K"
        imperial = _current.distance == IMPERIAL
        scale = (1 / _F if _current.temperature == FAHRENHEIT else 1.0) * \
            (_IN2_CM2 if imperial else 1.0)
        return Unit(f"{t}·{'in' if imperial else 'cm'}²/W", scale)
    table = _SHOWN[kind]
    key = _current.temperature if kind in _TEMPERATURE_KINDS else _current.distance
    return table[key]


def unit(kind: str) -> str:
    """The shown unit's name: ``"°F"``, ``"mil"``."""
    return _shown(kind).label


def label(name: str, kind: str) -> str:
    """A column heading: ``"Tj (°F)"``."""
    return f"{name} ({unit(kind)})"


def to_display(v: float, kind: str) -> float:
    """An SI value in the shown unit."""
    return _shown(kind).from_si(float(v))


def from_display(v: float, kind: str) -> float:
    """A value in the shown unit, in SI."""
    return _shown(kind).to_si(float(v))


def shift(kind: str) -> int:
    """Decimal places the shown unit needs beyond the SI unit's for the same
    resolution (negative: fewer). mm to mil is -2, mm to in is +1."""
    return round(math.log10(_shown(kind).scale))


def decimals(kind: str, si_decimals: int) -> int:
    """*si_decimals* places in the SI unit, as places in the shown unit."""
    return max(0, si_decimals + shift(kind))


def nice_step(kind: str, si_step: float) -> float:
    """A spin box's step of *si_step* in SI, as a round 1, 2 or 5 x 10^n in
    the shown unit."""
    s = abs(si_step) / _shown(kind).scale
    if s <= 0 or not math.isfinite(s):
        return 1.0
    e = math.floor(math.log10(s))
    m = s / 10 ** e
    best = min((1.0, 2.0, 5.0, 10.0), key=lambda c: abs(math.log10(c / m)))
    return best * 10 ** e


_FIXED = re.compile(r"^(?P<pre>[^.]*)\.(?P<d>\d+)f$")


def _spec(spec: str, kind: str) -> str:
    """A fixed-point format (``".2f"``) re-pointed for the shown unit."""
    m = _FIXED.match(spec)
    if not m:
        return spec
    return f"{m.group('pre')}.{max(0, int(m.group('d')) + shift(kind))}f"


def number(v: float | None, kind: str, spec: str = ".1f", none: str = "") -> str:
    """An SI value as a number in the shown unit, without the unit. A
    fixed-point *spec* keeps its resolution in the new unit: ``".2f"`` mm
    reads ``".0f"`` mil."""
    if v is None:
        return none
    return format(to_display(v, kind), _spec(spec, kind))


def fmt(v: float | None, kind: str, spec: str = ".1f", none: str = "") -> str:
    """An SI value with its shown unit: ``"185.0 °F"``."""
    if v is None:
        return none
    return f"{number(v, kind, spec)} {unit(kind)}"


def fmt_xy(x: float, y: float, spec: str = ".1f", kind: str = LENGTH) -> str:
    """A point: ``"(12.3, 45.6) mm"``."""
    return f"({number(x, kind, spec)}, {number(y, kind, spec)}) {unit(kind)}"


def fmt_dims(values, kind: str = LENGTH_BIG, spec: str = "g", sep: str = " x ") -> str:
    """Sizes: ``"200 x 150 x 60 mm"``. *spec* ``"g"`` rounds to 4 figures in
    a converted unit, so 25.4 mm reads 1 in, not 1.000000."""
    s = spec if spec != "g" or _shown(kind).scale == 1.0 else ".4g"
    return sep.join(number(v, kind, s) for v in values) + f" {unit(kind)}"


def fmt_g(v: float | None, kind: str, none: str = "") -> str:
    """An SI value with up to 4 significant figures and its unit."""
    if v is None:
        return none
    return fmt(v, kind, "g" if _shown(kind).scale == 1.0 and _shown(kind).offset == 0 else ".4g")


# --- typed values -----------------------------------------------------------------

_NUMBER = re.compile(r"^\s*([+-]?(?:\d+(?:[.,]\d*)?|[.,]\d+)(?:[eE][+-]?\d+)?)\s*(.*?)\s*$")


def _norm(text: str) -> str:
    t = text.strip().lower().replace(" ", "").replace("°", "").replace("º", "")
    t = t.replace("deg", "").replace("²", "2").replace("³", "3").replace("^", "")
    t = t.replace("·", "").replace("*", "").replace("₂", "2")
    return t


def split(text: str) -> tuple[float, str] | None:
    """``(number, the text after it)``, or None when it starts with no number."""
    m = _NUMBER.match(str(text))
    if not m:
        return None
    try:
        return float(m.group(1).replace(",", ".")), m.group(2)
    except ValueError:
        return None


def typed_unit(rest: str, kind: str) -> Unit | None:
    """The unit *rest* names for *kind* (None if it names none). Blank is the
    shown unit."""
    if not rest.strip():
        return _shown(kind)
    key = _norm(rest)
    if kind == TRES:
        key = key.replace("/watt", "/w")
    return _TYPED[kind].get(key)


def parse(text: str, kind: str) -> float:
    """A typed value in SI. A bare number is in the shown unit; a number
    followed by a unit (``"10mil"``, ``"77 °F"``, ``"200 LFM"``, ``"1oz"``)
    is in that one. Raises ValueError otherwise."""
    got = split(text)
    if got is None:
        raise ValueError(f"{text!r} is not a number")
    v, rest = got
    u = typed_unit(rest, kind)
    if u is None:
        raise ValueError(f"{rest.strip()!r} is not a unit of {kind_name(kind)}")
    return u.to_si(v)


def try_parse(text: str, kind: str) -> float | None:
    """:func:`parse`, None when it does not parse."""
    try:
        return parse(text, kind)
    except ValueError:
        return None


_KIND_NAMES = {LENGTH: "length", LENGTH_BIG: "length", THIN: "thickness",
               TEMP: "temperature", DTEMP: "temperature difference",
               TRES: "thermal resistance", CONTACT_RES: "area resistance",
               SPEED: "air speed", FLOW: "air flow", PRESSURE: "pressure"}


def kind_name(kind: str) -> str:
    return _KIND_NAMES.get(kind, kind)


def describe() -> str:
    """The choices in words, for a report's header: ``"metric, °C"``."""
    return f"{_current.distance}, {unit(TEMP)}"


def plural(n: int, one: str, many: str | None = None) -> str:
    """*n* and the noun to suit it: "1 part", "3 parts" (*many* for an
    irregular plural)."""
    return f"{n} {one if n == 1 else (many or one + 's')}"


def watts(w: float) -> str:
    """A power in the unit that suits its size: "1.54 W", "6.8 mW", "68 µW"."""
    a = abs(w)
    if a == 0 or a >= 1.0:
        return f"{w:.3g} W"
    if a >= 1e-3:
        return f"{w * 1e3:.3g} mW"
    return f"{w * 1e6:.3g} µW"


__all__ = [
    "CELSIUS", "CONTACT_RES", "DISTANCES", "DTEMP", "FAHRENHEIT", "FLOW", "IMPERIAL", "KELVIN",
    "KINDS", "LENGTH", "LENGTH_BIG", "METRIC", "OZ_MM", "PRESSURE", "SPEED", "TEMP",
    "TEMPERATURES", "THIN", "TRES", "Unit", "Units", "add_listener", "current", "decimals",
    "describe", "fmt", "fmt_dims", "fmt_g", "fmt_xy", "from_display", "kind_name", "label",
    "nice_step", "number", "parse", "plural", "remove_listener", "set_units", "shift", "split",
    "to_display", "try_parse", "typed_unit", "unit", "using", "watts",
]
