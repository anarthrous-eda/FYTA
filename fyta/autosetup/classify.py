"""Turn the design and its data sheets into per-part suggestions.

For each fitted part (passives, connectors and test points aside):

1. **Supply sinks.** Each rail the part has a supply-named pin on (VCC,
   VDD, VDDIO, VS, V+, VM, VEE ...) is one sink. Its voltage is the rail's
   name (``+3V3`` -> 3.3 V, ``-12V`` -> -12 V), else a regulator's fixed
   output feeding it. Its current is the **worst** (largest) value of the
   data sheet's supply-current rows that name that supply (``IVM``,
   ``ICC``, ``VDDIO supply current``); a row that names none goes to the
   part's highest positive rail and its most negative one (on a split
   supply the same current flows from one to the other). A per-channel
   figure is multiplied by the channels the title gives ("dual", "quad").
   Rows for sleep, shutdown and the like are not used.
2. **Regulators.** A part with input and output pins (VIN, VOUT ...) on
   different rails, or input and switch pins (SW / LX) with an inductor to
   the output rail, is a regulator. Its load current is the sum of the
   sinks on its output rail (and of the regulators fed from it); it
   dissipates what it draws less what it delivers: (Vin - Vout) x Iout +
   Vin x Iq for a linear regulator, Pout (1/eta - 1) + Vin x Iq for a
   switcher, eta from the data sheet or :data:`DEFAULT_SMPS_EFFICIENCY`.
3. **Thermal values.** theta_JC(top), theta_JB, theta_JC(bottom) from the
   data sheet's thermal information table, the column whose package name
   matches the footprint (and whose pin count matches the part's), and the
   junction limit (:func:`fyta.autosetup.datasheets.junction_limit`).

Every value says where it came from; values not found are left empty for
the user, never invented. The part's power is then the sum over its sinks
(:func:`fyta.parts.sinks_power`), which assumes everything a load draws is
dissipated in it: an upper bound for a part that drives an external load
(a motor or LED driver, a line driver), whose output power should be
entered as an output or the power set by hand.
"""
from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from fyta.autosetup.datasheets import (
    METRIC_LABELS,
    DatasheetFacts,
    DatasheetLibrary,
    Fact,
    ThermalColumn,
)
from fyta.autosetup.design import DesignPart
from fyta.autosetup.pins import (
    CONNECTOR_PREFIXES,
    LDO_HINT_PINS,
    PASSIVE_PREFIXES,
    REG_IN_PINS,
    REG_OUT_PINS,
    SW_PINS,
    is_supply_pin,
    pin_base,
)
from fyta.netclass import has_control_token, is_ground, looks_like_rail, rail_voltage
from fyta.parts import (
    POWER_SIMPLE,
    PartSetup,
    Sink,
    guess_package,
    sinks_power,
)

#: **Assumed** efficiency of a switcher whose data sheet gives none: a
#: middling value for a small converter at moderate load (data sheets
#: quote peaks of 90-95 %, which a real load seldom reaches).
DEFAULT_SMPS_EFFICIENCY = 0.85

#: Prefixes never looked up: passives, test points, mounting holes.
_NO_LOOKUP = frozenset({"R", "RN", "C", "L", "FB", "FL", "TP", "MH", "H", "FID", "NT", "E",
                        "F", "JP", "SW", "S", "K", "T"})

ROLE_LOAD = "load"
ROLE_LDO = "linear regulator"
ROLE_SMPS = "switching regulator"
ROLE_THERMAL = "thermal values only"

#: theta fields auto setup fills, with the data-sheet metric each comes from.
THERMAL_FIELDS = (("theta_jc", "theta_jc"), ("theta_jb", "theta_jb"),
                  ("theta_jc_bot", "theta_jc_bot"))


def _norm(s: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", (s or "").upper())


def _fmt_a(a: float) -> str:
    if a >= 1:
        return f"{a:.3g} A"
    if a >= 1e-3:
        return f"{a * 1e3:.3g} mA"
    if a >= 1e-6:
        return f"{a * 1e6:.3g} µA"
    return f"{a * 1e9:.3g} nA"


@dataclass
class PartSuggestion:
    designator: str
    mpn: str
    footprint: str
    role: str
    sinks: list[Sink] = field(default_factory=list)
    datasheet: Path | None = None
    thermal: list[ThermalColumn] = field(default_factory=list)
    thermal_index: int | None = None
    thermal_note: str = ""
    tj_max: Fact | None = None
    notes: list[str] = field(default_factory=list)
    #: For a regulator: its input and output rails.
    in_net: str = ""
    out_net: str = ""

    @property
    def column(self) -> ThermalColumn | None:
        if self.thermal_index is None or not 0 <= self.thermal_index < len(self.thermal):
            return None
        return self.thermal[self.thermal_index]

    @property
    def power_w(self) -> float | None:
        return sinks_power(self.sinks)[0] if self.sinks else None

    @property
    def problems(self) -> list[str]:
        return sinks_power(self.sinks)[1] if self.sinks else []

    def thermal_values(self) -> dict[str, tuple[float, str]]:
        """Field -> (value, evidence) this suggestion would set."""
        out: dict[str, tuple[float, str]] = {}
        col = self.column
        src = self.datasheet.name if self.datasheet else "data sheet"
        if col is not None:
            for fld, metric in THERMAL_FIELDS:
                if metric in col.values:
                    out[fld] = (col.values[metric],
                                f"{src}: {METRIC_LABELS[metric]} {col.values[metric]:g} °C/W, "
                                f"{col.label} column")
        if self.tj_max is not None:
            out["tj_max_c"] = (float(self.tj_max.value), f"{src}: {self.tj_max.evidence}")
        return out

    def apply(self, setup: PartSetup | None, *, overwrite: bool = False,
              power: bool = True, thermal: bool = True) -> PartSetup:
        """*setup* with this suggestion's values. A value the user entered
        by hand (not marked as auto setup's) is kept unless *overwrite*."""
        s = PartSetup.from_dict(setup.to_dict()) if setup is not None else PartSetup()
        if power and self.sinks:
            hand_sinks = bool(s.sinks) and "sinks" not in s.auto
            hand_simple = s.mode == POWER_SIMPLE and (
                s.power_mode == POWER_SIMPLE
                or (s.power_w is not None and "power_w" not in s.auto))
            if overwrite or not hand_sinks:
                s.sinks = [Sink(**vars(k)) for k in self.sinks]
                s.auto["sinks"] = "auto setup" + (f" ({self.datasheet.name})"
                                                  if self.datasheet else "")
            # The user's own single figure keeps winning; the sinks wait
            # behind the switch.
            s.power_mode = None if overwrite or not hand_simple else POWER_SIMPLE
        if thermal:
            for fld, (value, why) in self.thermal_values().items():
                if getattr(s, fld) is not None and fld not in s.auto and not overwrite:
                    continue
                setattr(s, fld, value)
                s.auto[fld] = why
        if self.datasheet is not None:
            s.datasheet = str(self.datasheet)
        return s


@dataclass
class AutoSetupResult:
    suggestions: list[PartSuggestion] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    datasheets: int = 0
    matched: int = 0


# --- the rules ---------------------------------------------------------------------------

def _choose_column(part: DesignPart, cols: list[ThermalColumn]) -> tuple[int | None, str]:
    if not cols:
        return None, ""
    fp = _norm(part.footprint)
    guess = _norm(guess_package(part.footprint) or "")
    n = part.pin_count

    def score(c: ThermalColumn) -> float:
        # "SSOP" is inside "TSSOP20": a name the footprint starts with, and
        # the longer name, win.
        name = _norm(c.package)
        s = 0.0
        if name and (name in fp or (guess and name in guess)):
            s += 2 + 0.01 * len(name)
            if fp.startswith(name) or (guess and guess.startswith(name)):
                s += 1
        if c.pins is not None and c.pins in (n, n - 1):
            s += 1.5
        return s

    scores = [score(c) for c in cols]
    best = max(scores)
    tops = [i for i, sc in enumerate(scores) if sc == best]
    if len(cols) == 1:
        return 0, ""
    if best == 0:
        return 0, (f"the data sheet has {len(cols)} package columns and none matched the "
                   f"footprint {part.footprint!r}: the first is used, choose the right one")
    if len(tops) > 1:
        return tops[0], (f"{len(tops)} package columns match the footprint equally: the "
                         "first is used, check it")
    return tops[0], ""


def _sink_bases(names: list[str]) -> set[str]:
    return {pin_base(n) for n in names}


def _assign_currents(sinks: list[Sink], bases: dict[str, set[str]],
                     facts: DatasheetFacts | None, notes: list[str]) -> None:
    """Each sink's worst-case current from the data sheet's rows."""
    if facts is None:
        for k in sinks:
            k.note = (k.note + "; " if k.note else "") + "current: no data sheet, enter it"
        return
    rows = facts.currents
    if not rows:
        notes.append("no supply-current row was found in the data sheet")
    channels = int(facts.channels.value) if facts.channels is not None else None

    def worst(cands, label) -> tuple[float, str] | None:
        if not cands:
            return None
        totals = [r for r in cands if not r.per_channel]
        use = totals or cands
        r = max(use, key=lambda r: r.worst_a)
        a = r.worst_a
        why = f"{label}: {_fmt_a(a)} worst of '{r.label}'"
        if r.per_channel and not totals:
            n = channels or 1
            a *= n
            why += (f" x {n} channels" if channels else
                    " (per channel; channel count not found, x 1)")
        if r.maybe_typical:
            why += " (one value given: may be typical)"
        return a, why

    matched: set[int] = set()
    used_rows: set[int] = set()
    for i, k in enumerate(sinks):
        mine = [r for r in rows if r.rails & bases[k.net]]
        got = worst(mine, "data sheet")
        if got is not None:
            k.current_a, why = got
            k.note = (k.note + "; " if k.note else "") + why
            matched.add(i)
            used_rows |= {id(r) for r in mine}
    all_bases = set().union(*bases.values()) if bases else set()
    generic = [r for r in rows if id(r) not in used_rows and not (r.rails & all_bases)]
    rest = [i for i in range(len(sinks)) if i not in matched]
    if rest and generic:
        pos = [i for i in rest if (sinks[i].voltage_v or 0) >= 0]
        neg = [i for i in rest if (sinks[i].voltage_v or 0) < 0]
        targets = []
        if pos:
            targets.append(max(pos, key=lambda i: sinks[i].voltage_v or 0))
        if neg:
            targets.append(min(neg, key=lambda i: sinks[i].voltage_v or 0))
        got = worst(generic, "data sheet")
        for i in targets:
            if got is not None:
                sinks[i].current_a, why = got
                if len(rest) > 1:
                    why += " (the row names no supply: put on this rail)"
                sinks[i].note = (sinks[i].note + "; " if sinks[i].note else "") + why
                matched.add(i)
    for i, k in enumerate(sinks):
        if i not in matched:
            k.note = (k.note + "; " if k.note else "") + "current: not found, enter it"


def _inductor_out(parts: list[DesignPart], sw_net: str) -> str:
    """The net on the far side of an inductor from a switch node."""
    for p in parts:
        if p.prefix != "L" or not p.fitted:
            continue
        nets = [x.net for x in p.pins]
        if sw_net in nets:
            other = [n for n in nets if n and n != sw_net]
            if other:
                return other[0]
    return ""


def suggest(parts: list[DesignPart], *, datasheets: DatasheetLibrary | None = None,
            progress: Callable[[float, str], None] | None = None,
            cancelled: Callable[[], bool] | None = None) -> AutoSetupResult:
    res = AutoSetupResult(datasheets=len(datasheets) if datasheets is not None else 0)
    cands = [p for p in parts if p.fitted and p.prefix not in _NO_LOOKUP]
    loads: list[PartSuggestion] = []
    regs: list[tuple[PartSuggestion, DatasheetFacts | None, list[str], list[str]]] = []
    for n, part in enumerate(cands):
        if cancelled is not None and cancelled():
            raise InterruptedError
        if progress is not None:
            progress(0.1 + 0.8 * n / max(len(cands), 1), f"Reading {part.designator}")
        facts = None
        path = None
        if datasheets is not None and len(datasheets):
            path = datasheets.find(part.part_numbers)
            if path is not None:
                facts = datasheets.facts(path)
                res.matched += 1
        bases = [(x, pin_base(x.name)) for x in part.pins]

        def rail_ok(net: str) -> bool:
            return bool(net) and not is_ground(net) and not has_control_token(net)

        # A regulator's input and output are rails (an op amp's IN1- / OUT1
        # are not).
        reg_in = sorted({x.net for x, b in bases if b in REG_IN_PINS and rail_ok(x.net)
                         and looks_like_rail(x.net)})
        reg_out = sorted({x.net for x, b in bases if b in REG_OUT_PINS and rail_ok(x.net)
                          and looks_like_rail(x.net)} - set(reg_in))
        sw_nets = sorted({x.net for x, b in bases if b in SW_PINS and x.net})
        if not reg_out and reg_in and sw_nets:
            out = _inductor_out(parts, sw_nets[0])
            if out and rail_ok(out) and looks_like_rail(out) and out not in reg_in:
                reg_out = [out]
        sug = PartSuggestion(part.designator, part.mpn, part.footprint, ROLE_LOAD,
                             datasheet=path)
        if facts is not None:
            sug.thermal = facts.thermal
            sug.thermal_index, sug.thermal_note = _choose_column(part, facts.thermal)
            if sug.thermal_note:
                sug.notes.append(sug.thermal_note)
            sug.tj_max = facts.tj_max
        elif datasheets is not None and len(datasheets):
            sug.notes.append("no data sheet matched its part number"
                             + (f" ({part.mpn})" if part.mpn else ""))
        is_reg = (part.prefix not in CONNECTOR_PREFIXES and part.prefix not in PASSIVE_PREFIXES
                  and bool(reg_in) and bool(reg_out))
        if is_reg:
            has_sw = bool(sw_nets)
            if has_sw:
                sug.role = ROLE_SMPS
            elif facts is not None and facts.kind is not None:
                sug.role = ROLE_SMPS if facts.kind.value == "SMPS" else ROLE_LDO
            elif any(b in LDO_HINT_PINS for _x, b in bases):
                sug.role = ROLE_LDO
            else:
                sug.role = ROLE_LDO
            sug.in_net, sug.out_net = reg_in[0], reg_out[0]
            regs.append((sug, facts, [x.name for x, b in bases if b in REG_IN_PINS],
                         [x.name for x, b in bases if b in REG_OUT_PINS]))
            res.suggestions.append(sug)
            continue
        if part.prefix in CONNECTOR_PREFIXES or part.prefix in PASSIVE_PREFIXES:
            if facts is not None and sug.column is not None:
                sug.role = ROLE_THERMAL
                res.suggestions.append(sug)
            continue
        supply: dict[str, list[str]] = defaultdict(list)
        for x, _b in bases:
            if rail_ok(x.net) and is_supply_pin(x.name):
                supply[x.net].append(x.name)
        for net, names in sorted(supply.items()):
            v = rail_voltage(net)
            sug.sinks.append(Sink(net=net, voltage_v=v, pins=", ".join(sorted(set(names))),
                                  note=(f"voltage: from the rail's name {net}" if v is not None
                                        else "voltage: the rail's name gives none, enter it")))
        if sug.sinks:
            _assign_currents(sug.sinks, {k.net: _sink_bases(k.pins.split(", "))
                                         for k in sug.sinks}, facts, sug.notes)
            loads.append(sug)
            res.suggestions.append(sug)
        elif facts is not None and sug.column is not None:
            sug.role = ROLE_THERMAL
            sug.notes.append("no supply pins found: set its power by hand")
            res.suggestions.append(sug)

    _regulators(loads, regs)
    if datasheets is not None:
        for p, why in sorted(datasheets.unreadable.items()):
            res.notes.append(f"Could not read {p.name}: {why}.")
    res.suggestions.sort(key=lambda s: _natural(s.designator))
    return res


def _natural(s: str) -> list:
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def _regulators(loads: list[PartSuggestion],
                regs: list[tuple[PartSuggestion, DatasheetFacts | None, list[str], list[str]]]
                ) -> None:
    """Each regulator's input and output, from the loads on its output."""
    fixed: dict[str, float] = {}
    for sug, facts, _i, _o in regs:
        if facts is not None and facts.vout_fixed is not None:
            fixed.setdefault(sug.out_net, float(facts.vout_fixed.value))
    # Rails named without a voltage get a regulator's fixed output.
    for sug in loads:
        for k in sug.sinks:
            if k.voltage_v is None and k.net in fixed:
                k.voltage_v = fixed[k.net]
                k.note = k.note.replace("voltage: the rail's name gives none, enter it",
                                        f"voltage: {fixed[k.net]:g} V, the fixed output of "
                                        "the regulator feeding it")

    by_in: dict[str, list] = defaultdict(list)
    for r in regs:
        by_in[r[0].in_net].append(r)
    memo: dict[str, tuple[float, int, int]] = {}

    def volts(net: str) -> float | None:
        v = rail_voltage(net)
        return v if v is not None else fixed.get(net)

    def load_on(net: str, stack: tuple[str, ...]) -> tuple[float, int, int]:
        """(current, sinks with a current, sinks without) drawn from *net*."""
        if net in memo:
            return memo[net]
        total, known, unknown = 0.0, 0, 0
        for sug in loads:
            for k in sug.sinks:
                if k.net == net and not k.delivers:
                    if k.current_a is None:
                        unknown += 1
                    else:
                        total += k.current_a
                        known += 1
        for r in by_in.get(net, ()):
            if r[0].designator in stack:
                continue
            i_in, kn, un = reg_input(r, stack + (r[0].designator,))
            if i_in is None:
                unknown += 1
            else:
                total += i_in
                known += 1 + kn
                unknown += un
        memo[net] = (total, known, unknown)
        return memo[net]

    done: dict[str, tuple[float | None, int, int]] = {}

    def reg_input(r, stack) -> tuple[float | None, int, int]:
        sug, facts, in_pins, out_pins = r
        if sug.designator in done:
            return done[sug.designator]
        vin, vout = volts(sug.in_net), volts(sug.out_net)
        i_out, known, unknown = load_on(sug.out_net, stack)
        iq, iq_why = 0.0, "no quiescent current found (0 used)"
        if facts is not None:
            rows = [c for c in facts.currents if not c.per_channel]
            if rows:
                best = max(rows, key=lambda c: c.worst_a)
                iq, iq_why = best.worst_a, f"{_fmt_a(best.worst_a)} worst of '{best.label}'"
            elif facts.quiescent is not None:
                iq = float(facts.quiescent.value)
                iq_why = f"{_fmt_a(iq)} ({facts.quiescent.evidence[:60]})"
        load_note = (f"{_fmt_a(i_out)}: the sum of {known} load(s) on {sug.out_net}"
                     + (f"; {unknown} more without a current are not counted" if unknown
                        else ""))
        if known == 0:
            sug.notes.append(f"no load with a known current on {sug.out_net}: its loss is "
                             "only its own supply current until the loads are set")
        elif unknown:
            sug.notes.append(f"{unknown} load(s) on {sug.out_net} have no current: its "
                             "output current, and so its loss, is low until they are set")
        i_in: float | None = None
        if sug.role == ROLE_SMPS:
            eff, eff_why = DEFAULT_SMPS_EFFICIENCY, (
                f"efficiency {DEFAULT_SMPS_EFFICIENCY:.0%} assumed (none in a data sheet)")
            if facts is not None and facts.efficiency is not None:
                eff = float(facts.efficiency.value)
                eff_why = (f"efficiency {eff:.0%} from the data sheet (a peak figure: "
                           "the loss at your load may be higher)")
            if vin and vout is not None:
                i_in = abs(vout) * i_out / (eff * abs(vin)) + iq
            in_note = f"input: Pout / efficiency / Vin + Iq; {eff_why}; Iq {iq_why}"
        else:
            i_in = i_out + iq
            in_note = f"input: Iout + Iq; Iq {iq_why}"
        sug.sinks = [
            Sink(net=sug.in_net, voltage_v=vin, current_a=i_in,
                 pins=", ".join(sorted(set(in_pins))), note=in_note
                 + ("" if vin is not None else "; voltage: enter it")),
            Sink(net=sug.out_net, voltage_v=vout, current_a=i_out, delivers=True,
                 pins=", ".join(sorted(set(out_pins))) or "via inductor",
                 note=f"output: {load_note}" + ("" if vout is not None else
                                                 "; voltage: enter it")),
        ]
        done[sug.designator] = (i_in, known, unknown)
        return done[sug.designator]

    for r in regs:
        reg_input(r, (r[0].designator,))
