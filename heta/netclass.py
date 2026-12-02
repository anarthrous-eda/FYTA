# Copied from TYSA (github.com/anarthrous-eda/TYSA) tysa/netclass.py at commit
# 4999f4b, with names changed for HETA. AGPL-3.0-or-later; see NOTICE.
# Copied from FYPA (github.com/anarthrous-eda/FYPA) fypa/autosetup/nets.py at
# commit a2c931c: the ground / rail net-name rules and designator_prefix only.
# Keep in step with FYPA until the shared import package exists.
# AGPL-3.0-or-later; see NOTICE.
"""Net-name rules: ground, supply rail, designator prefix."""

from __future__ import annotations

import re

# Power-port symbol styles that mean ground (altium_monkey PowerObjectStyle):
# GND_POWER, GND_SIGNAL, GND_EARTH, GOST_GND_POWER, GOST_GND_EARTH.
GND_PORT_STYLES = frozenset({4, 5, 6, 8, 9})

_GND_RE = re.compile(
    r"^(?:[ADPSCE]|SYS|CHASSIS|EARTH)?_?GND(?:[_\-]?\w*)?$|^0V$|^GROUND\w*$|^VSS$",
    re.IGNORECASE,
)

# Name tokens that mark a control / switching net even when the name carries
# a voltage ("SW_P3V3", "FB_P1V8", "1V8D_REG_EN" are not rails).
_NON_RAIL_TOKENS = frozenset({
    "SW", "LX", "PH", "FB", "VFB", "EN", "ENA", "PG", "PGOOD", "PGD", "BST",
    "BOOT", "SNS", "SENSE", "SS", "TR", "COMP", "RT", "ILIM", "TRK", "MODE",
    "SYNC", "REG", "CTRL", "CTL", "ON", "OFF", "SHDN", "nEN", "RST", "RESET",
    "FLT", "FAULT", "ALERT", "SCL", "SDA", "CLK", "DATA", "TX", "RX", "ADJ",
})


def is_ground(name: str, port_styles: set[int] | frozenset[int] = frozenset()) -> bool:
    """Ground by power-port symbol style, or by name (GND, AGND, PGND_x, 0V…)."""
    if port_styles & GND_PORT_STYLES:
        return True
    return bool(name) and bool(_GND_RE.match(name.strip()))


def _tokens(name: str) -> list[str]:
    return [t for t in re.split(r"[_\-\s./]+", name.upper()) if t]


# A rail word fused with a status / enable suffix: PWRGD, PWROFF, VCCOEN,
# VDDIO_OK is two tokens but VDDIOOK is one. These are control signals.
_FUSED_CONTROL = re.compile(r"^(?:PWR|POWER|VCC\w*|VDD\w*)(?:GD|GOOD|OK|EN|ON|OFF|FAIL|FLT)$")


def has_control_token(name: str) -> bool:
    """True for a control / switching net. A trailing ``SW`` is the
    exception: ``+3V3_SW`` is a *switched* rail, while ``SW_P3V3`` is a
    converter's switch node."""
    toks = _tokens(name)
    if len(toks) > 1 and toks[-1] == "SW":
        toks = toks[:-1]
    return any(t in _NON_RAIL_TOKENS or _FUSED_CONTROL.match(t) for t in toks)


_V_SPLIT = re.compile(r"(?<![A-Z0-9])P?(\d{1,3})V(\d{1,3})(?!\d)")       # 1V8, 3V3, P1V8, 12V0
_P_SPLIT = re.compile(r"(?<![A-Z0-9])(\d{1,3})P(\d{1,3})V?(?![0-9])")       # 12P0V, 1P8
_PLAIN_V = re.compile(r"(?<![A-Z0-9.])(\d{1,3}(?:\.\d{1,3})?)V(?![A-Z0-9])")  # +12V, 5V, 3.3V


def rail_voltage(name: str) -> float | None:
    """Voltage spelled in a rail name: ``+1V8``→1.8, ``12P0V``→12, ``+5V``→5.

    ``None`` when the name carries no voltage, or when it is a control /
    switching net that merely mentions one (``SW_P3V3``, ``1V8D_REG_EN``).
    A leading ``-`` or ``N`` before the number gives a negative rail.
    """
    if not name or has_control_token(name):
        return None
    up = name.upper().strip()
    sign = -1.0 if up.startswith("-") or re.match(r"^[N]\d", up) else 1.0
    body = up.lstrip("+-")
    if re.match(r"^N\d", body):
        body = body[1:]
    for rx in (_V_SPLIT, _P_SPLIT):
        m = rx.search(body)
        if m:
            return sign * float(f"{int(m.group(1))}.{m.group(2)}")
    m = _PLAIN_V.search(body)
    if m:
        return sign * float(m.group(1))
    return None


_RAILISH = re.compile(
    r"^[+\-]?(?:V(?:CC|DD|IN|BUS|BAT|SYS|MAIN|IO|CORE|REF|PP|AUX|DDQ|CCIO|DDIO)"
    r"|P?VIN|VBATT?|PWR|POWER|SUPPLY)\w*$",
    re.IGNORECASE,
)


def looks_like_rail(name: str) -> bool:
    """A name a designer would give a supply rail (has a voltage, or reads
    like VCC / VDD / VIN / VBUS …) and not a control or switching net."""
    if not name or has_control_token(name) or is_ground(name):
        return False
    if rail_voltage(name) is not None:
        return True
    if _RAILISH.match(name.strip()):
        return True
    # A rail word as a later token: USB_VBUS, FPGA_VCCINT, MEZZ_VIN.
    return any(_RAILISH.fullmatch(t) for t in _tokens(name)[1:])


_DES_PREFIX = re.compile(r"^([A-Za-z]+)")


def designator_prefix(designator: str) -> str:
    m = _DES_PREFIX.match(designator or "")
    return m.group(1).upper() if m else ""
