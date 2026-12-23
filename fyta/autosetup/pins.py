# Pin-name rules copied from FYPA (github.com/anarthrous-eda/FYPA)
# fypa/autosetup/nets.py at commit e37b443 (pin_base, REG_*_PINS, SW_PINS,
# is_supply_pin and the designator-prefix sets), with FYTA's additions marked.
# AGPL-3.0-or-later; see NOTICE.
# The file checks and size limits are from FYPA's fix/security-audit branch (from
# commit a0b699c).
"""Pin and designator rules for auto setup: which pins draw supply current,
which are a regulator's input, output and switch node."""
from __future__ import annotations

import re


_MAX_PIN_NAME = 256


def pin_base(name: str) -> str:
    """Strip channel / instance suffixes: ``VIN_3`` -> VIN, ``VCC(A)`` -> VCC,
    ``OUT2`` -> OUT, ``SW_1`` -> SW."""
    n = re.sub(r"\s+", "", (name or "")[:_MAX_PIN_NAME]).upper()
    prev = None
    while prev != n:
        prev = n
        n = re.sub(r"\([A-Z0-9]*\)$", "", n)
        n = re.sub(r"[_\-]?\d+$", "", n)
        n = re.sub(r"[_\-]$", "", n)
    return n


REG_IN_PINS = frozenset({
    "VIN", "IN", "PVIN", "AVIN", "VI", "VCCIN", "VINA", "VIND", "INPUT",
    "PVDD", "VINP", "PIN", "SVIN", "DVIN",
})
REG_OUT_PINS = frozenset({"VOUT", "OUT", "VO", "OUTPUT", "OUTS", "VOS", "SENSE"})
SW_PINS = frozenset({"SW", "LX", "PH", "SWA", "SWB", "SW1", "SW2", "LX1", "LX2", "SWITCH"})
BOOT_PINS = frozenset({"BST", "BOOT", "CB", "BOOST"})
LDO_HINT_PINS = frozenset({"BYP", "NR", "NR/SS", "NRSS", "BYPASS"})

_SUPPLY_PREFIXES = (
    "VCC", "VDD", "AVDD", "DVDD", "AVCC", "DVCC", "PVDD", "VDDIO", "VCCIO",
    "VDDA", "VDDD", "VCCA", "VCCB", "VDDQ", "VCORE", "VBAT", "VIO", "VPP",
)
#: FYTA's addition: motor, LED and bridge supplies (VM on a motor driver).
_SUPPLY_EXACT = frozenset({"VS", "V+", "VP", "VSUP", "VSUPPLY", "VDD", "VCC", "PWR", "POWER",
                           "VM", "VMOT", "VBB", "VLED", "VSYS", "VEE", "VSS-", "V-", "VNEG"})


def is_supply_pin(name: str) -> bool:
    """Pin names that draw supply current on a load IC (VCC, VDD, VS, V+, VM ...)."""
    raw = re.sub(r"\s+", "", name or "").upper()
    if raw in ("V+", "V-", "VS+", "VS-", "VCC+", "VCC-"):
        return True                 # pin_base would strip the sign
    b = pin_base(name)
    if b in _SUPPLY_EXACT:
        return True
    return b.startswith(_SUPPLY_PREFIXES)


_DES_PREFIX = re.compile(r"^([A-Za-z]+)")


def designator_prefix(designator: str) -> str:
    m = _DES_PREFIX.match(designator or "")
    return m.group(1).upper() if m else ""


CONNECTOR_PREFIXES = frozenset({"J", "P", "CN", "CON", "X", "XS", "XP", "TB", "BT", "BAT", "PWR",
                                "DC", "JP"})
PASSIVE_PREFIXES = frozenset({"R", "RN", "C", "L", "FB", "FL", "D", "LED", "Q", "TP", "F",
                              "MH", "H", "FID", "SW", "S", "NT", "T", "K", "E"})
