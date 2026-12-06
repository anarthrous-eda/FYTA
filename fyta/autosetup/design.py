# The part-number keys and the pin-name join follow FYPA
# (github.com/anarthrous-eda/FYPA) fypa/autosetup/design.py at commit
# e37b443. AGPL-3.0-or-later; see NOTICE.
"""The design as auto setup sees it: each part's pins with their schematic
names (``VIN``, ``VDDIO``) and nets, and its part number.

Pin names come from the compiled schematic netlist (Altium) or the board
file itself (KiCad's ``pinfunction``); a pin without one is named by its
pad number, which no rule matches."""
from __future__ import annotations

from dataclasses import dataclass, field

from fyta.autosetup.pins import designator_prefix
from fyta.parts import part_number_of, part_numbers_of

# Tried after the part-number parameters (fyta.parts.part_number_keys) when
# matching a data sheet only: often the part number, but a resistor's
# "10k" too, so never shown as one.
_MPN_FALLBACK_KEYS = ("Comment", "Value")
_DESC_KEYS = ("description", "ds", "part description", "category", "comment")


@dataclass
class DesignPin:
    pad: str
    name: str
    net: str


@dataclass
class DesignPart:
    designator: str
    footprint: str
    fitted: bool
    params: dict[str, str]
    pins: list[DesignPin] = field(default_factory=list)
    #: The part number the user gave it (Parts tab, Import Part Data), over
    #: its parameters'.
    entered_part_number: str = ""

    @property
    def prefix(self) -> str:
        return designator_prefix(self.designator)

    def param(self, *keys: str) -> str:
        low = {k.lower(): v for k, v in self.params.items()}
        for k in keys:
            v = (low.get(k) or "").strip()
            if v and v not in ("*", "-", "~", "?") and not v.startswith("="):
                return v
        return ""

    @property
    def mpn(self) -> str:
        return self.entered_part_number or part_number_of(self.params)

    @property
    def part_numbers(self) -> list[str]:
        """Every value that may be a part number, best first."""
        out = [self.entered_part_number] if self.entered_part_number else []
        for v in part_numbers_of(self.params) + [self.param(k) for k in _MPN_FALLBACK_KEYS]:
            if v and v not in out:
                out.append(v)
        return out

    @property
    def description(self) -> str:
        return self.param(*_DESC_KEYS)

    @property
    def pin_count(self) -> int:
        return len({p.pad for p in self.pins})


def _netlist_pin_names(netlist) -> dict[tuple[str, str], str]:
    out: dict[tuple[str, str], str] = {}
    for net in getattr(netlist, "nets", None) or ():
        for t in getattr(net, "terminals", ()) or ():
            des = (getattr(t, "designator", "") or "").upper()
            pins = str(getattr(t, "pin", "") or "").upper()
            name = getattr(t, "pin_name", "") or ""
            if not (des and pins and name):
                continue
            # One schematic pin can map to several pads ("7,8,9").
            for pin in (p.strip() for p in pins.split(",")):
                if pin:
                    out.setdefault((des, pin), name)
    return out


def design_parts(board, setups=None) -> list[DesignPart]:
    """Every component of *board* with named pins. *setups* (the project's
    part setups) give the part numbers the user entered."""
    setups = setups or {}
    x = board.extract
    names = _netlist_pin_names(getattr(x, "compiled_netlist", None))
    pad_names: dict[tuple[int, str], str] = {}
    for pad in x.pads:
        if pad.component_index >= 0 and getattr(pad, "pin_name", ""):
            pad_names.setdefault((pad.component_index, pad.designator.upper()), pad.pin_name)
    logical = {i: (c.source_designator or c.designator).upper()
               for i, c in enumerate(x.pcb_components)}
    out = []
    for i, c in enumerate(board.components):
        part = DesignPart(c.designator, c.footprint, c.fitted, dict(c.parameters))
        entered = (setups.get(c.designator) or {}).get("part_number")
        part.entered_part_number = str(entered or "").strip()
        for p in c.pins:
            key = p.designator.upper()
            name = (names.get((c.designator.upper(), key))
                    or names.get((logical.get(i, ""), key))
                    or pad_names.get((i, key)) or p.designator)
            part.pins.append(DesignPin(p.designator, name, p.net))
        out.append(part)
    return out
