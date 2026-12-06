"""The board's plated barrels as the thermal model takes them: every via and
plated hole, its kind, its copper wall and what fills its bore.

A barrel conducts heat along its axis through two things side by side:

* its **wall**, a copper tube of the plating thickness inside the drilled
  hole (a rod when the plating closes the hole). The thickness is a setting
  per kind of hole (:meth:`fyta.settings.ThermalSettings.plating_mm`):
  through vias and component holes, blind vias, buried vias, microvias. The
  kinds are FYPA's (:mod:`fyta.viewer.fypa_copies.via_kinds`), worked out
  from the layers a via ends on and its drill;
* its **fill**, whatever is in the bore
  (:func:`fyta.thermal.materials.via_fills`): nothing, a hole-plugging
  epoxy, a conductive paste, solder, or copper plated shut.

The model wants one number, so the two are added as the copper that would
conduct the same: ``A = A_wall + A_bore k_fill / k_Cu``
(:attr:`BarrelSpec.area_mm2`), which the finite-element model turns into
``k_Cu A / dz`` between the layers the barrel joins.

Which vias are filled (:attr:`~fyta.settings.ThermalSettings.via_fill_mode`):
as the design says (the default), all, or none. A design says so with a via's
IPC-4761 type (V, VI or VII: filled; tenting, covering, plugging and capping
leave the bore's conduction as it was) and, in Altium, a fill material as free
text, read by :func:`fill_material`. KiCad gives the type only and a Gerber
import neither, so there the fill is the settings' fallback or nothing.
FYPA reads the same data for the electrical resistance of a via
(fypa/altium/loader.py, ``_is_conductive_fill``); the thermal side differs in
that a "non-conductive" fill still conducts heat, though very little, and
that a conductive paste is far from copper.

Plated component holes (:data:`KIND_PTH`): the hole of a fitted through-hole
part holds its lead and solder. With
:attr:`~fyta.settings.ThermalSettings.pth_solder` its bore is taken as
solder throughout (:func:`soldered_components`); a part with one pad only (a
mounting hole, a test point) is left empty, as is a pad that belongs to no
part.
"""
from __future__ import annotations

import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from fyta.placed import is_placed
from fyta.settings import FILL_ALL, FILL_AUTO, ThermalSettings
from fyta.thermal import materials as mt
from fyta.viewer.fypa_copies.via_kinds import (
    BOARD_VIA_KINDS,
    VIA_KIND_LABELS,
    classify_via,
)

#: A plated hole of a pad (a component's lead, a mounting hole): not a via.
KIND_PTH = "pth"
KINDS: tuple[str, ...] = (*BOARD_VIA_KINDS, KIND_PTH)
KIND_LABELS: dict[str, str] = {**VIA_KIND_LABELS, KIND_PTH: "Component hole"}
#: What a barrel came from (:attr:`BarrelSpec.label`).
LABEL_VIA = "via"
LABEL_PAD = "pad"
SCENARIO_VIA = "scenario via"
#: IPC-4761 types whose bore is filled, as Altium numbers them (9: V filled,
#: 10 / 11: VI filled and covered, 12: VII filled and capped). Type III
#: (plugged) only seals the ends. The same set as FYPA's
#: ``_IPC4761_FILL_TYPES``; the KiCad importer maps its flags onto it.
IPC4761_FILL_TYPES = frozenset({9, 10, 11, 12})
#: A part with fewer pads than this is not taken as soldered in its holes
#: (a mounting hole or test point drawn as a part).
MIN_SOLDERED_PADS = 2


@dataclass(frozen=True, slots=True)
class BarrelSpec:
    """One plated barrel. ``top`` .. ``bottom`` are stack indices of the
    copper layers it joins (inclusive); ``hole_mm`` is its drill (a slot's
    width, with ``slot_mm`` its length)."""
    x_mm: float
    y_mm: float
    top: int
    bottom: int
    hole_mm: float
    kind: str
    label: str
    plating_mm: float
    #: Cross-sections of the copper wall and of the bore inside it (mm^2).
    wall_mm2: float
    bore_mm2: float
    #: The copper that conducts as the wall and the fill together (mm^2).
    area_mm2: float
    #: The fill's name in :func:`fyta.thermal.materials.via_fills`, "" for
    #: an empty bore; ``fill_assumed`` when the design says "filled" without
    #: naming a material FYTA knows (the settings' fallback was used).
    fill: str = ""
    fill_assumed: bool = False
    #: The part a component hole belongs to ("" for a via or a free pad).
    part: str = ""
    slot_mm: float = 0.0

    def describe(self) -> str:
        """In words, for the board view's readout."""
        from fyta import display_units as du
        what = ("added via" if self.label == SCENARIO_VIA
                else f"hole of {self.part}" if self.kind == KIND_PTH and self.part
                else "plated hole" if self.kind == KIND_PTH
                else f"{KIND_LABELS.get(self.kind, self.kind).lower()} via")
        size = du.fmt_g(self.hole_mm, du.LENGTH)
        if self.slot_mm > self.hole_mm:
            size += f" x {du.fmt_g(self.slot_mm, du.LENGTH)} slot"
        fill = "empty" if not self.fill else self.fill + (" (assumed)" if self.fill_assumed
                                                          else "")
        return f"{what}, {size}, {du.fmt_g(self.plating_mm, du.THIN)} wall, {fill}"


def section(hole_mm: float, plating_mm: float, slot_mm: float = 0.0) -> tuple[float, float]:
    """``(wall, bore)`` cross-sections (mm^2) of a plated hole: a round
    drill of *hole_mm*, or an obround slot that wide and *slot_mm* long. The
    wall is the *plating_mm* inside the drilled edge; plating thicker than
    the hole's half width closes it (no bore)."""
    r = 0.5 * max(hole_mm, 0.0)
    ri = max(r - max(plating_mm, 0.0), 0.0)
    straight = max(slot_mm - hole_mm, 0.0)
    outer = math.pi * r * r + 2.0 * r * straight
    bore = math.pi * ri * ri + 2.0 * ri * straight
    return outer - bore, bore


def fill_material(text: str) -> str | None:
    """The library fill a design's fill-material text names, or None when it
    names none FYTA knows ("", "Epoxy", "Polymer": then the settings'
    fallback applies).

    "Non-conductive" anything is the plugging epoxy; solder is solder; silver
    is always a paste (nobody plates a hole shut with it), as is copper with a
    binder word ("copper paste", "Cu epoxy") or the bare word "conductive";
    copper on its own is copper plated shut."""
    s = (text or "").lower()
    words = set(re.findall(r"[a-z0-9]+", s))
    if not words:
        return None
    if re.search(r"non[\s_-]*conductive", s):
        return mt.FILL_EPOXY
    if words & {"solder", "sac305", "sac"}:
        return mt.FILL_SOLDER
    binder = bool(words & {"paste", "epoxy", "ink", "resin", "polymer", "loaded"})
    copper = bool(words & {"copper", "cu"})
    if words & {"silver", "ag"} or (copper and binder) or "conductive" in words:
        return mt.FILL_PASTE
    if copper:
        return mt.FILL_COPPER
    return None


def via_fill(via, settings: ThermalSettings) -> tuple[str, bool]:
    """``(fill, assumed)`` of a design's via under *settings*: the fill's
    library name ("" for an empty bore) and whether the material was the
    settings' fallback for a via the design only says is filled."""
    mode = settings.via_fill_mode
    if mode == FILL_ALL:
        return settings.via_fill, False
    if mode != FILL_AUTO:
        return "", False
    if int(getattr(via, "ipc4761_via_type", 0) or 0) not in IPC4761_FILL_TYPES:
        return "", False
    named = fill_material(str(getattr(via, "fill_material", "") or ""))
    return (named, False) if named else (settings.via_fill, True)


def make_barrel(x_mm: float, y_mm: float, top: int, bottom: int, hole_mm: float, kind: str,
                label: str, settings: ThermalSettings, *, fill: str = "",
                fill_assumed: bool = False, part: str = "", slot_mm: float = 0.0
                ) -> BarrelSpec:
    """A barrel with its wall from the settings' plating for its *kind* and
    its copper-equivalent area with *fill* in the bore."""
    plating = settings.plating_mm(kind)
    wall, bore = section(hole_mm, plating, slot_mm)
    area = wall
    lib = mt.via_fills().get(fill) if fill else None
    if lib is None:
        fill = ""
    elif bore > 0.0:
        k_cu = mt.conductors()[settings.conductor].k
        area += bore * (1.0 if lib.k is None else lib.k / max(k_cu, 1e-9))
    return BarrelSpec(x_mm=float(x_mm), y_mm=float(y_mm), top=top, bottom=bottom,
                      hole_mm=float(hole_mm), kind=kind, label=label, plating_mm=plating,
                      wall_mm2=wall, bore_mm2=bore, area_mm2=area, fill=fill,
                      fill_assumed=bool(fill) and fill_assumed, part=part,
                      slot_mm=float(slot_mm))


def soldered_components(board) -> frozenset[int]:
    """Indices (into ``board.extract.pcb_components``) of the parts whose
    plated holes hold soldered leads: fitted, from the design (not placed by
    hand) and with at least :data:`MIN_SOLDERED_PADS` pads."""
    x = board.extract
    n_pads: dict[int, int] = {}
    for p in x.pads:
        if p.component_index >= 0:
            n_pads[p.component_index] = n_pads.get(p.component_index, 0) + 1
    not_fitted = board.not_fitted
    return frozenset(
        i for i, c in enumerate(x.pcb_components)
        if n_pads.get(i, 0) >= MIN_SOLDERED_PADS and c.designator.upper() not in not_fitted
        and not is_placed(c.parameters))


def board_barrels(board, layer_ids: Sequence[int], settings: ThermalSettings
                  ) -> list[BarrelSpec]:
    """Every plated barrel of *board* between the copper layers *layer_ids*
    (top to bottom): its vias, then its plated through-hole pads. Empty when
    the settings leave the vias out."""
    if not settings.include_vias:
        return []
    ids = list(layer_ids)
    index = {lid: i for i, lid in enumerate(ids)}
    x = board.extract
    out: list[BarrelSpec] = []
    for v in x.vias:
        a, b = index.get(v.layer_start), index.get(v.layer_end)
        if a is None or b is None or v.hole_diameter_mm <= 0:
            continue
        a, b = min(a, b), max(a, b)
        if b <= a:
            continue
        kind = classify_via(v.layer_start, v.layer_end, ids[a:b + 1], ids,
                            v.hole_diameter_mm)
        fill, assumed = via_fill(v, settings)
        out.append(make_barrel(v.center.x, v.center.y, a, b, v.hole_diameter_mm, kind,
                               LABEL_VIA, settings, fill=fill, fill_assumed=assumed))
    soldered = soldered_components(board) if settings.pth_solder else frozenset()
    comps = x.pcb_components
    for p in x.pads:
        if not (p.is_through_hole and getattr(p, "is_plated", True) and p.hole_mm > 0):
            continue
        ci = p.component_index
        slot = getattr(p, "slot_length_mm", 0.0)
        out.append(make_barrel(
            p.center.x, p.center.y, 0, len(ids) - 1, p.hole_mm, KIND_PTH, LABEL_PAD, settings,
            fill=mt.FILL_SOLDER if ci in soldered else "",
            part=comps[ci].designator if 0 <= ci < len(comps) else "",
            slot_mm=slot if getattr(p, "hole_shape", 0) == 2 and slot > p.hole_mm else 0.0))
    return out


def scenario_barrel(x_mm: float, y_mm: float, drill_mm: float, n_layers: int,
                    settings: ThermalSettings, fill: str = "") -> BarrelSpec:
    """A via a scenario adds, through the whole board: *fill* when the
    scenario gives one, else the settings' fill when every via is filled."""
    if not fill and settings.via_fill_mode == FILL_ALL:
        fill = settings.via_fill
    return make_barrel(x_mm, y_mm, 0, n_layers - 1, drill_mm, "through", SCENARIO_VIA,
                       settings, fill=fill)


def summary(specs: Iterable[BarrelSpec]) -> list[str]:
    """What the barrels are, in sentences for the run's notes and the
    report: how many of each kind with their wall, and what fills them."""
    from fyta import display_units as du
    specs = list(specs)
    if not specs:
        return []
    names = {"through": "through via", "blind": "blind via", "buried": "buried via",
             "micro": "microvia", KIND_PTH: "plated component hole"}
    counts: dict[tuple[str, float], int] = {}
    for s in specs:
        key = ("added" if s.label == SCENARIO_VIA else s.kind, s.plating_mm)
        counts[key] = counts.get(key, 0) + 1
    order = {k: i for i, k in enumerate((*KINDS, "added"))}
    bits = []
    for (kind, plating), n in sorted(counts.items(), key=lambda kv: (order[kv[0][0]],
                                                                    kv[0][1])):
        name = "via added by the scenario" if kind == "added" else names[kind]
        plural = name.replace("via", "vias", 1) if "via" in name else name + "s"
        bits.append(f"{n} {name if n == 1 else plural} ({du.fmt_g(plating, du.THIN)} wall)")
    out = ["Barrels: " + ", ".join(bits) + "."]
    soldered = sum(1 for s in specs if s.kind == KIND_PTH and s.fill)
    if soldered:
        out.append(f"{soldered} component hole(s) of fitted through-hole parts taken as "
                   f"filled with {mt.FILL_SOLDER} (their leads soldered in).")
    fills: dict[tuple[str, bool], int] = {}
    for s in specs:
        if s.kind != KIND_PTH and s.fill:
            fills[(s.fill, s.fill_assumed)] = fills.get((s.fill, s.fill_assumed), 0) + 1
    if fills:
        out.append("Filled vias: " + ", ".join(
            f"{n} {fill}" + (" (the design names no material FYTA knows)" if assumed else "")
            for (fill, assumed), n in sorted(fills.items())) + ".")
    return out


def resistance_k_per_w(spec: BarrelSpec, length_mm: float, k_copper: float) -> float:
    """The barrel's own end-to-end resistance over *length_mm* (K/W), for
    showing: ``L / (k_Cu A)``."""
    if spec.area_mm2 <= 0 or length_mm <= 0:
        return math.inf
    return length_mm * 1e-3 / (k_copper * spec.area_mm2 * 1e-6)


__all__ = ["IPC4761_FILL_TYPES", "KINDS", "KIND_LABELS", "KIND_PTH", "LABEL_PAD",
           "LABEL_VIA", "MIN_SOLDERED_PADS", "SCENARIO_VIA", "BarrelSpec", "board_barrels",
           "fill_material", "make_barrel", "resistance_k_per_w", "scenario_barrel",
           "section", "soldered_components", "summary", "via_fill"]
