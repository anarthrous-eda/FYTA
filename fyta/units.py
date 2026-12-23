# Copied from FYSA (github.com/anarthrous-eda/FYSA) fysa/units.py at commit
# 4999f4b, with names changed for FYTA. AGPL-3.0-or-later; see NOTICE.
# Copied from FYPA (github.com/anarthrous-eda/FYPA) fypa/altium/annotations.py
# at commit a2c931c: the SI value parser only. Keep in step with FYPA until the
# shared import package exists. AGPL-3.0-or-later; see NOTICE.
# The file checks and size limits are from FYPA's fix/security-audit branch (from
# commit a0b699c).
"""Component value strings to numbers: ``4k7`` -> 4700, ``100nF`` -> 1e-7."""
from __future__ import annotations

import re

_SI_PREFIXES: dict[str, float] = {
    # Both micro signs: U+00B5 MICRO SIGN is what Altium emits, U+03BC GREEK
    # SMALL LETTER MU is what datasheets, Word and several CAD exports produce.
    # They are visually identical, so accepting only one silently drops the part.
    "f": 1e-15, "p": 1e-12, "n": 1e-9, "u": 1e-6, "µ": 1e-6, "μ": 1e-6,
    "m": 1e-3, "":  1.0,    "k": 1e3,  "K": 1e3,
    "M": 1e6,  "G": 1e9,    "T": 1e12,
}
# Units we tolerate trailing (the unit suffix is informational; we don't enforce
# unit/role consistency - the user is responsible for putting volts on a SOURCE).
# "R" is the EE ohm shorthand (10R = 10 Ω, 10mR = 10 mΩ); without it a value
# like "10mR" left the milli prefix unapplied and parsed as 10 Ω (1000× high).
# The engineering form "0R01" (R as decimal point → 0.01 Ω) is handled
# separately by _VALUE_RE's eng_letter branch and is unaffected.
_TRAILING_UNITS: tuple[str, ...] = (
    "V", "A", "Ohm", "OHM", "ohm", "Ω", "R", "Hz", "S", "F", "H", "%", "W",
    "Ohms", "Volt", "Volts", "VDC", "Amp", "Amps", "Ampere", "Amperes", "ADC",
    "Watt", "Watts", "Farad", "Farads", "Henry", "Henrys", "Henries",
)

_VALUE_RE = re.compile(
    r"""^\s*
    (?P<sign>[+-]?)
    (?:
        (?P<int>\d+)
        (?:
            (?P<dotfrac>\.\d*)?          # 3.3
            |
            (?P<eng_letter>[a-zA-Zµμ])     # 3V3 form: int + unit-letter + frac
            (?P<eng_frac>\d+)?
        )?
        |
        (?P<leaddot>\.\d+)               # .001 - no leading integer digit
    )
    (?P<rest>[a-zA-Zµμ%Ω]*)            # SI prefix / unit suffix
    \s*$
    """,
    re.VERBOSE,
)

_SCI_VALUE_RE = re.compile(
    r"""^\s*
    (?P<mantissa>[+-]?(?:\d+(?:\.\d*)?|\.\d+)[eE][+-]?\d+)
    (?P<rest>[a-zA-Zµμ%Ω]*)
    \s*$
    """,
    re.VERBOSE,
)

_SPACE_BEFORE_SUFFIX_RE = re.compile(
    r"^([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s+(.+)$",
)

_MAX_VALUE_TEXT = 64      # characters; a real value is far shorter
_PARSE_VALUE_HINT = "; use forms like 100mA, 3V3, 1.5E-9"


def _normalize_si_text(text: str) -> str:
    """Collapse whitespace between numeric part and unit suffix (``100 mA`` → ``100mA``).

    Does not join a spaced exponent (``1.5 E-9`` stays as-is).
    """
    m = _SPACE_BEFORE_SUFFIX_RE.match(text)
    if m is None:
        return text
    suffix = m.group(2)
    if suffix and suffix[0] in "eE":
        return text
    return m.group(1) + suffix


_TRAILING_UNITS_LOWER = frozenset(u.lower() for u in _TRAILING_UNITS)


def _apply_si_suffix(magnitude: float, rest: str) -> float:
    if not rest:
        return magnitude
    # A trailing token that is itself a known unit (matched case-insensitively)
    # is a unit, never an SI prefix - so "F"/"f" are Farad, not femto, and the
    # two cases agree. Femto is still reachable when followed by a unit ("fF").
    if rest.lower() in _TRAILING_UNITS_LOWER:
        return magnitude
    first = rest[0]
    if first in _SI_PREFIXES and (
        len(rest) == 1
        or rest[1:].lower() in _TRAILING_UNITS_LOWER
    ):
        return magnitude * _SI_PREFIXES[first]
    # Never drop what was not understood: "1.5 mOhms" once read as 1.5 ohm.
    raise ValueError(f"unknown unit {rest!r}")


def parse_si_value(s: str) -> float:
    """Parse a value string with SI prefix and optional unit.

    Accepts:
        ``"500mA"``, ``"100 mA"``, ``"1.5k"``, ``"0.1"``, ``"3V3"`` (engineering form → 3.3),
        ``"1MΩ"``, ``"-2.7"``, ``"1.5E-9"``, ``"2.2e+6"``.

    Raises :class:`ValueError` on unparseable input.
    """
    if s is None:
        raise ValueError("empty value")
    text = str(s).strip()
    if len(text) <= _MAX_VALUE_TEXT:
        text = _normalize_si_text(text)
    if not text:
        raise ValueError("empty value")
    if len(text) > _MAX_VALUE_TEXT:
        raise ValueError(f"cannot parse value {text[:_MAX_VALUE_TEXT]!r}…")

    if re.search(r"\d[eE]", text):
        sci = _SCI_VALUE_RE.match(text)
        if sci:
            magnitude = float(sci.group("mantissa"))
            rest = sci.group("rest") or ""
            return _apply_si_suffix(magnitude, rest)

    m = _VALUE_RE.match(text)
    if not m:
        raise ValueError(f"cannot parse value {text!r}")

    sign = -1.0 if m.group("sign") == "-" else 1.0
    int_part = m.group("int")
    rest = m.group("rest") or ""

    if m.group("eng_letter") and not m.group("eng_frac"):
        # No digits after the letter, so it starts the unit: "10 mOhms".
        magnitude = _apply_si_suffix(float(int_part), m.group("eng_letter") + rest)
    elif m.group("eng_letter"):
        eng_letter = m.group("eng_letter")
        eng_frac = m.group("eng_frac")
        # Engineering form: digit + SI/unit letter + (digits) - e.g. 3V3, 4k7, 2u2
        # The letter is BOTH a unit/prefix indicator and the decimal point.
        magnitude = float(f"{int_part}.{eng_frac}")
        # Decide whether the letter is an SI prefix or just a unit.
        if eng_letter in _SI_PREFIXES:
            magnitude *= _SI_PREFIXES[eng_letter]
        # Allow trailing unit chars after eng form: 3V3, no _rest needed.
    else:
        if m.group("leaddot"):
            magnitude = float(m.group("leaddot"))   # ".001" → 0.001
        else:
            dotfrac = m.group("dotfrac") or ""
            magnitude = float(f"{int_part}{dotfrac}")
        magnitude = _apply_si_suffix(magnitude, rest)

    return sign * magnitude
