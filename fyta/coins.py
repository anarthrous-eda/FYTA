"""Copper coins and pedestals: solid metal set into the board, under a hot
part, to carry its heat through the board's thickness.

A :class:`Coin` is one such block, given as

* a **rectangle** (``rect``, board mm), or
* a **polygon** (``polygon``, board mm: read from a drawing layer of the
  design, :mod:`fyta.coin_layers`), or
* a **part** (``designator``): its exposed pad (``fit`` :data:`FIT_PAD`, its
  body when it has none) or its body (:data:`FIT_BODY`), grown or shrunk by
  ``margin_mm``.

It is made of a solid metal from the library's ``coins`` (copper by
default) and is joined to the board one of two ways:

* **bonded** (:data:`BONDED`): plated over or soldered in, so the coin and
  the board's copper are one piece of metal at its edge;
* **press-fit** (:data:`PRESS_FIT`): pressed into a plated hole, so heat
  between the coin and the board's layers crosses its side wall through an
  area resistance ``r_k_cm2_w``.

A coin runs from the top copper to the bottom copper unless it is given a
span (``top`` .. ``bottom``, copper layer names): a recessed or blind coin.

A **pedestal** (``kind`` :data:`KIND_PEDESTAL`) is the metal base of an
insulated metal substrate board rising through the dielectric to the circuit
layer under a part, so the part's thermal pad sits on the base's metal. It
runs from the circuit layer (``top``, or its part's side) to the board's
metal base (``ThermalSettings.base_layer``) and is made of the base's metal;
without a metal base it is left out.

Saved in the settings (``ThermalSettings.coins``), so a scenario can add or
change them.

How the board model takes a coin (:mod:`fyta.thermal.build`): inside its
outline every copper layer is solid copper, the laminate's share of each
layer conducts as the coin's metal, and the layers are joined through the
thickness by the metal instead of the laminate. A press-fit coin's side
wall is a thin band inside its outline whose conductance across is that of
the interface (:func:`interface_band_mm`).

The design checks follow NCAB Group's coin design tips
(:func:`design_findings`) and pedestal design rules
(:func:`pedestal_findings`) (NCAB Group, "PCB design guidelines", Thermal
management: Coin technology - design tips; Material - pedestal design
rules).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

import shapely
from shapely.geometry.base import BaseGeometry

from fyta.thermal import materials as mt

BONDED = "bonded"
PRESS_FIT = "press-fit"
BONDS = (BONDED, PRESS_FIT)
BOND_LABELS = {BONDED: "Bonded (plated or soldered)", PRESS_FIT: "Press-fit"}

KIND_COIN = "coin"
KIND_PEDESTAL = "pedestal"
KINDS = (KIND_COIN, KIND_PEDESTAL)
KIND_LABELS = {KIND_COIN: "Coin", KIND_PEDESTAL: "Pedestal"}

FIT_PAD = "pad"
FIT_BODY = "body"
FITS = (FIT_PAD, FIT_BODY)
FIT_LABELS = {FIT_PAD: "Exposed pad", FIT_BODY: "Body"}

#: A press-fit coin's side-wall interface, K cm^2/W. No measured press-fit
#: value was found; this is the upper end of the coin-to-heatsink contact
#: resistance a PCB maker gives for thermal simulation, 20 - 50 mm^2 K/W
#: (0.2 - 0.5 K cm^2/W).
PRESS_FIT_R_K_CM2_W = 0.5
PRESS_FIT_SOURCE = (
    "AtlasPCB, 'PCB Copper Coin Technology' (coin-to-heatsink contact resistance for "
    "thermal simulation, 20 - 50 mm^2 K/W), "
    "https://www.atlaspcb.com/blog/pcb-copper-coin-thermal-management-high-power/ "
    "(search snippet read 18 Dec 2026)")
PRESS_FIT_ASSUMPTION = (
    "No measured value for a press-fit coin's side wall was found: the upper end of the "
    "coin-to-heatsink range (0.5 K cm^2/W) is taken, which errs towards a hotter part.")

#: The width (mm) of the band inside a press-fit coin's outline that stands
#: for its side-wall interface. The answer does not depend on it (the band's
#: conductance across is set from the interface, :func:`interface_band_mm`);
#: it is kept thin so the band takes little of the coin's own area.
INTERFACE_BAND_MM = 0.1

# --- NCAB Group's coin design tips (see the module docstring) ------------------------

#: Coins of different sizes on one board should differ by at least this (mm).
SIZE_STEP_MM = 1.0
#: A coin's long and short sides should differ by at least this (mm) ...
ASPECT_STEP_MM = 1.0
#: ... and under this they are taken as the same size (a square coin).
SAME_SIDE_MM = 0.3
#: Coins should be at least this far apart (mm), to keep the laminate between
#: them from cracking.
SPACING_MM = 1.0
#: At most this many coins of one size on a board.
MAX_SAME_SIZE = 32
#: Sizes closer than this (mm) are the same size.
_SIZE_TOL_MM = 1e-3

# --- NCAB Group's pedestal design rules (see the module docstring) ------------------

#: A: the dielectric between the circuit layer and the base (mm).
PEDESTAL_DIELECTRIC_MM = (0.08, 0.12)
#: B: a pedestal at least this far from a circuit pad (mm).
PEDESTAL_PAD_GAP_MM = 0.25
#: D: the circuit copper at most 3 oz (mm).
PEDESTAL_COPPER_MAX_MM = 0.105
#: E: the copper base's thicknesses (mm).
PEDESTAL_BASES_MM = (0.8, 1.0, 1.2, 1.5, 2.0)
#: F: the smallest pedestal (mm, each side).
PEDESTAL_MIN_MM = 0.6


@dataclass
class Coin:
    name: str = "Coin"
    #: ``[x0, y0, x1, y1]`` in board mm; used when ``designator`` and
    #: ``polygon`` are blank.
    rect: list[float] = field(default_factory=list)
    #: ``[[x, y], ...]`` in board mm (a coin read from a drawing layer).
    polygon: list[list[float]] = field(default_factory=list)
    designator: str = ""
    fit: str = FIT_PAD
    #: Grows (positive) or shrinks the part's pad or body, mm.
    margin_mm: float = 0.0
    material: str = mt.DEFAULT_COIN
    bond: str = BONDED
    #: The side wall's area resistance (press-fit), K cm^2/W.
    r_k_cm2_w: float = PRESS_FIT_R_K_CM2_W
    #: Where the coin came from when it was read from the design ("Mechanical
    #: 13", "User.2", a Gerber file's name); "" when entered.
    origin: str = ""
    kind: str = KIND_COIN
    #: Its span, copper layer names: "" for the board's top / bottom (a
    #: pedestal's ``top`` is its circuit layer, "" its part's side or the
    #: top; its far end is always the metal base).
    top: str = ""
    bottom: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = {k: v for k, v in asdict(self).items() if v not in (None, "", [])}
        if self.fit == FIT_PAD:
            d.pop("fit", None)
        if not self.margin_mm:
            d.pop("margin_mm", None)
        if self.bond == BONDED:
            d.pop("bond", None)
            d.pop("r_k_cm2_w", None)
        if self.kind == KIND_COIN:
            d.pop("kind", None)
        return d

    @classmethod
    def from_dict(cls, d: Any) -> Coin:
        c = cls()
        if not isinstance(d, dict):
            return c
        c.name = str(d.get("name") or c.name)
        c.designator = str(d.get("designator") or "")
        c.fit = d.get("fit") if d.get("fit") in FITS else FIT_PAD
        c.bond = d.get("bond") if d.get("bond") in BONDS else BONDED
        c.origin = str(d.get("origin") or "")
        c.kind = d.get("kind") if d.get("kind") in KINDS else KIND_COIN
        c.top = str(d.get("top") or "")
        c.bottom = str(d.get("bottom") or "")
        material = d.get("material")
        c.material = str(material) if material in mt.coin_materials() else mt.DEFAULT_COIN
        try:
            r = [float(x) for x in d.get("rect") or ()]
            c.rect = r if len(r) == 4 else []
        except (TypeError, ValueError):
            c.rect = []
        try:
            pts = [[float(p[0]), float(p[1])] for p in d.get("polygon") or ()]
            c.polygon = pts if len(pts) >= 3 else []
        except (TypeError, ValueError, IndexError):
            c.polygon = []
        for k in ("margin_mm", "r_k_cm2_w"):
            try:
                if d.get(k) is not None:
                    setattr(c, k, float(d[k]))
            except (TypeError, ValueError):
                pass
        c.r_k_cm2_w = max(c.r_k_cm2_w, 0.0)
        return c

    @property
    def k(self) -> float:
        """The coin's conductivity, W/(m K)."""
        lib = mt.coin_materials()
        return lib.get(self.material, lib[mt.DEFAULT_COIN]).k

    def where(self) -> str:
        from fyta import display_units as du
        if self.designator:
            what = FIT_LABELS.get(self.fit, self.fit).lower()
            grow = (f" {'+' if self.margin_mm > 0 else '-'}"
                    f"{du.fmt_g(abs(self.margin_mm), du.LENGTH)}" if self.margin_mm else "")
            return f"{self.designator}'s {what}{grow}"
        if self.polygon:
            return f"outline from {self.origin}" if self.origin else "outline"
        if self.rect:
            return "rectangle " + du.fmt_dims(self.rect, du.LENGTH, sep=" ")
        return "no region"

    def span_words(self) -> str:
        if self.kind == KIND_PEDESTAL:
            return f"{self.top or 'circuit layer'} to the metal base"
        if self.top or self.bottom:
            return f"{self.top or 'top'} to {self.bottom or 'bottom'}"
        return "whole thickness"

    def describe(self) -> str:
        from fyta import display_units as du
        bond = ("bonded" if self.bond == BONDED else
                f"press-fit, {du.fmt_g(self.r_k_cm2_w, du.CONTACT_RES)} side wall")
        if self.kind == KIND_PEDESTAL:
            return f"{self.name}: pedestal, {self.where()}, {self.span_words()}, {bond}"
        span = "" if not (self.top or self.bottom) else f", {self.span_words()}"
        return f"{self.name}: {self.where()}{span}, {self.material}, {bond}"

    def metal(self, settings=None) -> mt.Conductor:
        """The coin's metal: a pedestal's is the metal base's."""
        lib = mt.coin_materials()
        if self.kind == KIND_PEDESTAL and settings is not None:
            name = getattr(settings, "base_metal", "")
            if name in lib:
                return lib[name]
        return lib.get(self.material, lib[mt.DEFAULT_COIN])


def load_coins(settings) -> list[Coin]:
    return [Coin.from_dict(d) for d in getattr(settings, "coins", ()) or ()]


def base_index(board, settings) -> int | None:
    """The metal base's stack index (``ThermalSettings.base_layer``), or None."""
    name = getattr(settings, "base_layer", "") or ""
    names = [c.name for c in board.stackup.copper]
    return names.index(name) if name in names else None


def _part_side_index(board, coin: Coin, n: int) -> int:
    from fyta.thermal.build import _mount_index
    comps = board.extract.pcb_components
    c = next((c for c in comps if c.designator == coin.designator), None)
    return _mount_index(str(c.layer_name), n) if c is not None else 0


def coin_span(board, coin: Coin, settings=None) -> tuple[int, int] | None:
    """``(top, bottom)`` stack indices of the copper layers the coin runs
    between, or None when it has no span: a layer name the board does not
    have, a span of one layer, or a pedestal on a board with no metal base."""
    names = [c.name for c in board.stackup.copper]
    n = len(names)
    if n < 2:
        return None
    for name in (coin.top, coin.bottom):
        if name and name not in names:
            return None
    if coin.kind == KIND_PEDESTAL:
        kb = base_index(board, settings)
        if kb is None:
            return None
        circuit = (names.index(coin.top) if coin.top else
                   _part_side_index(board, coin, n) if coin.designator else 0)
        a, b = sorted((circuit, kb))
    else:
        a = names.index(coin.top) if coin.top else 0
        b = names.index(coin.bottom) if coin.bottom else n - 1
    return (a, b) if a < b else None


def _part_region(board, coin: Coin) -> BaseGeometry | None:
    from fyta.thermal.build import _mount_index, part_shapes
    comps = board.extract.pcb_components
    ci = next((i for i, c in enumerate(comps) if c.designator == coin.designator), None)
    if ci is None:
        return None
    layers = board.stackup.copper
    li = _mount_index(str(comps[ci].layer_name), len(layers))
    pads, body, ep = part_shapes(board, ci, layers[li].layer_id, None)
    g = ep if coin.fit == FIT_PAD and ep is not None and not ep.is_empty else body
    if g is None or g.is_empty:
        g = pads
    return g if g is not None and not g.is_empty else None


def coin_region(board, coin: Coin) -> BaseGeometry | None:
    """The coin's outline on the board (None when it has none: no
    rectangle or polygon and an unknown part, or a margin that leaves
    nothing). Not clipped to the board."""
    g: BaseGeometry | None = None
    if coin.designator:
        g = _part_region(board, coin)
        if g is not None and coin.margin_mm:
            g = g.buffer(coin.margin_mm, join_style="mitre")
    elif coin.polygon:
        g = shapely.make_valid(shapely.Polygon(coin.polygon))
    elif len(coin.rect) == 4:
        x0, y0, x1, y1 = coin.rect
        if x1 != x0 and y1 != y0:
            g = shapely.box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
    if g is None or g.is_empty or g.area <= 0:
        return None
    return g


def interface_band_mm(region: BaseGeometry) -> float:
    """The width of a press-fit coin's side-wall band: :data:`INTERFACE_BAND_MM`,
    or a tenth of the coin's short side when that is less."""
    _long, short = coin_size(region)
    return max(min(INTERFACE_BAND_MM, 0.1 * short), 1e-3)


def interface_band(region: BaseGeometry) -> BaseGeometry:
    """The band inside *region*'s outline standing for its side wall."""
    inner = region.buffer(-interface_band_mm(region), join_style="mitre")
    return region.difference(inner) if not inner.is_empty else region


def coin_size(region: BaseGeometry) -> tuple[float, float]:
    """``(long, short)`` sides of the smallest rectangle round *region* (mm):
    a rectangular coin's own sides, a round coin's diameter twice."""
    rect = shapely.minimum_rotated_rectangle(region)
    xy = list(rect.exterior.coords) if hasattr(rect, "exterior") else []
    if len(xy) < 4:
        x0, y0, x1, y1 = region.bounds
        a, b = x1 - x0, y1 - y0
    else:
        a = math.dist(xy[0], xy[1])
        b = math.dist(xy[1], xy[2])
    return max(a, b), min(a, b)


# --- design checks --------------------------------------------------------------------

@dataclass(frozen=True)
class Finding:
    """One design-tip finding: a Checklist item's id, title and detail, and
    the coins it names."""
    id: str
    title: str
    detail: str
    coins: tuple[str, ...]


def _holes_in(board, region: BaseGeometry) -> list[float]:
    """The drill diameters (mm) of the board's holes whose centres lie in
    *region*: vias, plated and non-plated holes."""
    from shapely import prepared
    pr = prepared.prep(region)
    ex = board.extract
    out = []
    for v in ex.vias:
        if pr.contains(shapely.Point(v.center.x, v.center.y)):
            out.append(round(float(v.hole_diameter_mm), 4))
    for p in ex.pads:
        hole = float(getattr(p, "hole_mm", 0.0) or 0.0)
        if hole > 0 and pr.contains(shapely.Point(p.center.x, p.center.y)):
            out.append(round(hole, 4))
    for h in getattr(ex, "npth_holes", ()) or ():
        d = float(h.diameter_mm)
        if d > 0 and pr.contains(shapely.Point(h.center.x, h.center.y)):
            out.append(round(d, 4))
    return out


def design_findings(board, placed: list[tuple[Coin, BaseGeometry]]) -> list[Finding]:
    """NCAB Group's coin design tips, checked on the coins *placed* (each
    with its region): hole sizes in a coin, sizes between coins, a coin's
    sides, spacing and the count of one size."""
    out: list[Finding] = []
    if not placed:
        return out
    sizes = [(c.name, *coin_size(g)) for c, g in placed]

    mixed = []
    for c, g in placed:
        holes = sorted(set(_holes_in(board, g)))
        if len(holes) > 1:
            mixed.append(f"{c.name} ({', '.join(f'{h:g}' for h in holes)} mm)")
    if mixed:
        out.append(Finding(
            "coin-hole-sizes", "Coins with holes of more than one size",
            "NCAB's coin design tips recommend the same hole size for all holes in a coin.",
            tuple(mixed)))

    close = []
    for i in range(len(sizes)):
        for j in range(i + 1, len(sizes)):
            a, b = sizes[i], sizes[j]
            step = max(abs(a[1] - b[1]), abs(a[2] - b[2]))
            if _SIZE_TOL_MM < step < SIZE_STEP_MM:
                close.append(f"{a[0]} / {b[0]}")
    if close:
        out.append(Finding(
            "coin-size-step", "Coin sizes closer than 1 mm",
            f"When coins of different sizes are used on one board, NCAB's coin design tips "
            f"ask for a difference of at least {SIZE_STEP_MM:g} mm; under that, make them "
            "the same size.", tuple(close)))

    square = []
    for name, long_, short in sizes:
        d = long_ - short
        if _SIZE_TOL_MM < d < SAME_SIDE_MM:
            square.append(f"{name} (taken as square)")
        elif SAME_SIDE_MM <= d < ASPECT_STEP_MM:
            square.append(f"{name} ({d:.2g} mm)")
    if square:
        out.append(Finding(
            "coin-near-square", "Coins whose long and short sides are nearly equal",
            f"NCAB's coin design tips prefer a coin's long and short sides to differ by at "
            f"least {ASPECT_STEP_MM:g} mm; under {SAME_SIDE_MM:g} mm they are taken as the "
            "same size (a square coin).", tuple(square)))

    near = []
    for i in range(len(placed)):
        for j in range(i + 1, len(placed)):
            gap = placed[i][1].distance(placed[j][1])
            if gap < SPACING_MM:
                near.append(f"{placed[i][0].name} / {placed[j][0].name} ({gap:.2g} mm)")
    if near:
        out.append(Finding(
            "coin-spacing", "Coins closer than 1 mm",
            f"NCAB's coin design tips ask for coins to be placed more than {SPACING_MM:g} mm "
            "apart, so the material between them does not crack.", tuple(near)))

    groups: list[tuple[float, float, list[str]]] = []
    for name, long_, short in sizes:
        for gl, gs, names in groups:
            if abs(gl - long_) <= _SIZE_TOL_MM and abs(gs - short) <= _SIZE_TOL_MM:
                names.append(name)
                break
        else:
            groups.append((long_, short, [name]))
    many = [f"{len(n)} of {gl:.3g} x {gs:.3g} mm" for gl, gs, n in groups
            if len(n) > MAX_SAME_SIZE]
    if many:
        out.append(Finding(
            "coin-count", "More than 32 coins of one size",
            f"NCAB's coin design tips allow at most {MAX_SAME_SIZE} coins of the same size on "
            "one board.", tuple(many)))
    return out


def _plies_between(board, a: int, b: int) -> list:
    """The non-copper plies between copper layers *a* and *b* (stack indices)."""
    from fyta.importers.altium.extract import STACK_PLY_COPPER
    plies = list(board.stackup.plies)
    cu = [i for i, p in enumerate(plies) if p.kind == STACK_PLY_COPPER]
    if b >= len(cu):
        return []
    return [p for p in plies[cu[a] + 1:cu[b]] if p.kind != STACK_PLY_COPPER]


def pedestal_findings(board, placed: list[tuple[Coin, BaseGeometry, tuple[int, int]]],
                      settings) -> list[Finding]:
    """NCAB Group's pedestal design rules, checked on the pedestals *placed*
    (each with its region and span): A the dielectric, B the gap to circuit
    pads, D the circuit copper, E the base and F the pedestal's size. (C, the
    pedestal's bump, is a process tolerance the design does not hold.)"""
    from fyta.geometry.altium_geometry import _pad_polygon
    out: list[Finding] = []
    peds = [(c, g, sp) for c, g, sp in placed if c.kind == KIND_PEDESTAL]
    if not peds:
        return out
    copper = list(board.stackup.copper)
    kb = base_index(board, settings)
    lo, hi = PEDESTAL_DIELECTRIC_MM
    thin, pads_near, thick_cu, small = [], [], [], []
    for c, g, (a, b) in peds:
        circuit = a if b == kb else b
        t = sum(p.thickness_mm for p in _plies_between(board, a, b))
        if not lo - 1e-6 <= t <= hi + 1e-6:
            thin.append(f"{c.name} ({t:.3g} mm)")
        lid = copper[circuit].layer_id
        near = []
        for p in board.extract.pads:
            if p.layer_id not in (lid, 74):
                continue
            pg = _pad_polygon(p, lid)
            if pg is None or pg.is_empty or pg.intersects(g):
                continue
            if pg.distance(g) < PEDESTAL_PAD_GAP_MM - 1e-6:
                comps = board.extract.pcb_components
                owner = (comps[p.component_index].designator
                         if 0 <= p.component_index < len(comps) else "")
                near.append(f"{owner}.{p.designator}" if owner else p.designator or "pad")
        if near:
            pads_near.append(f"{c.name} ({', '.join(sorted(set(near))[:4])})")
        if copper[circuit].thickness_mm > PEDESTAL_COPPER_MAX_MM + 1e-6:
            thick_cu.append(f"{c.name} ({copper[circuit].name}, "
                            f"{1000 * copper[circuit].thickness_mm:.0f} um)")
        if coin_size(g)[1] < PEDESTAL_MIN_MM - 1e-6:
            small.append(f"{c.name} ({coin_size(g)[1]:.2g} mm)")
    if thin:
        out.append(Finding(
            "pedestal-dielectric", "Pedestal boards' dielectric off NCAB's 0.1 mm",
            "NCAB's pedestal design rules prefer a dielectric of 0.1 ± 0.02 mm between the "
            "circuit layer and the base.", tuple(thin)))
    if pads_near:
        out.append(Finding(
            "pedestal-pad-gap", "Pedestals closer than 0.25 mm to a circuit pad",
            f"NCAB's pedestal design rules ask for at least {PEDESTAL_PAD_GAP_MM:g} mm "
            "between a pedestal and a circuit pad.", tuple(pads_near)))
    if thick_cu:
        out.append(Finding(
            "pedestal-copper", "Circuit copper over 3 oz on a pedestal board",
            "NCAB's pedestal design rules allow at most 3 oz (105 um) of circuit copper.",
            tuple(thick_cu)))
    if kb is not None:
        t_base = copper[kb].thickness_mm
        if not any(abs(t_base - x) <= 0.01 for x in PEDESTAL_BASES_MM):
            out.append(Finding(
                "pedestal-base", "Metal base not one of NCAB's thicknesses",
                "NCAB's pedestal design rules list copper bases of "
                + " / ".join(f"{x:g}" for x in PEDESTAL_BASES_MM) + " mm.",
                (f"{copper[kb].name} ({t_base:.3g} mm)",)))
    if small:
        out.append(Finding(
            "pedestal-size", "Pedestals smaller than 0.6 x 0.6 mm",
            f"NCAB's pedestal design rules give {PEDESTAL_MIN_MM:g} x {PEDESTAL_MIN_MM:g} mm "
            "as the smallest pedestal.", tuple(small)))
    return out
