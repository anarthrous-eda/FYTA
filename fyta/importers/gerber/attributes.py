"""Gerber X2 / X3 attributes: nets, component pads and parts from a Gerber set.

FYTA's own addition to the Gerber import copied from FYPA (which reads
geometry only). Written against the Ucamco *Gerber Layer Format
Specification*, revision 2026.05 (section 5, Attributes; 5.6.10
``.AperFunction``; 5.6.13 ``.N``; 5.6.14 ``.P``; 5.6.15 ``.C``; 5.6.16
``.Cxxx``; 6.9 component layers), read with gerbonara, which keeps each
object's ``%TO`` attributes (``obj.attrs``) and each aperture's ``%TA``
attributes (``aperture.attrs``) as it parses. gerbonara does not carry the
object attributes onto regions (G36/G37), so region copper gets its net from
the pads and tracks inside it (see :func:`apply_attributes`).

What is read:

* ``%TF.FileFunction`` (:func:`read_file_function`,
  :func:`role_from_file_function`) to classify files: ``Copper,L<p>,
  (Top|Inr|Bot)``, ``Plated`` / ``NonPlated`` drill, ``Profile``, ``Legend``,
  ``Component,L<p>,(Top|Bot)``. Also found in Excellon comments
  (``; #@! TF.FileFunction,...``, as KiCad writes them).
* On copper layers (:func:`harvest_copper`): flashes carrying ``.P,<refdes>,
  <pin>[,<function>]`` become component pads (the aperture's shape, the pin
  number, the pin function as the pin name, the ``.N`` net); flashes carrying
  only ``.C`` place a part; every flash, draw and arc with a single ``.N``
  net is a probe that names the copper under it. ``N/C`` and the empty net
  name are "no net" (spec 5.6.13).
* On component layers (:func:`harvest_components`, X3): the
  ``ComponentMain`` flash (reference point, ``.C``, ``.CRot``, ``.CFtp``,
  ``.CMfr``, ``.CMPN``, ``.CVal``, ``.CMnt``, ``.CHgt``, ``.CPgN``,
  ``.CPgD``, ``.CLbN``, ``.CLbD``, ``.CSup``), the ``ComponentOutline,
  (Body|Lead2Lead|Footprint|Courtyard)`` draws and the ``ComponentPin``
  flashes (``.P``, for pin names). ``.CHgt`` is in the file's unit and is
  converted to mm. ``.CRot`` is kept as given (counter-clockwise seen from
  the top; a bottom part's zero is the top zero flipped about X).

Field values are decoded from the spec's ``\\uXXXX`` / ``\\UXXXXXXXX``
escapes (section 3.4.3).
"""
from __future__ import annotations

import logging
import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import shapely
import shapely.affinity
import shapely.geometry

from fyta.importers.altium.extract import (
    NO_NET,
    ExtractedProject,
    Pt2D,
    RawComponentBody,
    RawNet,
    RawPad,
    RawPcbComponent,
    RawShapeBasedRegion,
    RawVia,
    via_connected_layers,
)

log = logging.getLogger(__name__)

# Pad shape codes, as fyta.geometry.altium_geometry reads RawPad.shape.
_SHAPE_ROUND = 1          # a circle, or an obround when w != h
_SHAPE_RECT = 2
_SHAPE_ROUNDRECT = 4

#: Parameter names given to a part's X3 characteristics. The part-number,
#: value and description keys are the ones fyta.board / fyta.autosetup read.
PARAM_MPN = "Manufacturer Part Number"
PARAM_MANUFACTURER = "Manufacturer"
PARAM_VALUE = "Value"
PARAM_PACKAGE = "Package"
PARAM_DESCRIPTION = "Description"
PARAM_MOUNT = "Mount Type"
PARAM_HEIGHT = "Height"
PARAM_LIBRARY = "Library"
PARAM_LIBRARY_DESCRIPTION = "Library Description"
PARAM_SUPPLIER = "Supplier"
PARAM_SUPPLIER_PN = "Supplier Part Number"

#: RawComponentBody.source of a body read from a component layer.
BODY_SOURCE = "gerber X3"
#: Outline types tried, in order, for a part's body.
BODY_OUTLINE_ORDER = ("Body", "Courtyard", "Footprint", "Lead2Lead")

#: Reserved net names meaning "no net" (spec 5.6.13).
_NO_NET_NAMES = frozenset({"", "N/C"})


# --- fields --------------------------------------------------------------------

_ESCAPE_RE = re.compile(r"\\u([0-9A-Fa-f]{4})|\\U([0-9A-Fa-f]{8})")


def decode_field(text: str) -> str:
    """A field value with its ``\\uXXXX`` / ``\\UXXXXXXXX`` escapes decoded."""
    if "\\" not in text:
        return text
    return _ESCAPE_RE.sub(lambda m: chr(int(m.group(1) or m.group(2), 16)), text)


def _fields(value) -> list[str]:
    """An attribute's fields, decoded. gerbonara stores ``%TO.P,R1,2*%`` as
    ``('R1', '2')``; an escaped comma stays inside its field."""
    if value is None:
        return []
    if isinstance(value, str):
        value = value.split(",")
    return [decode_field(str(v)) for v in value]


def _one(value) -> str:
    """A single-field attribute's value (fields re-joined if a writer left a
    comma unescaped)."""
    return ",".join(_fields(value)).strip()


def _object_attrs(obj) -> dict:
    """An object's ``%TO`` attributes. gerbonara leaves the class-level
    dataclass ``Field`` in place on objects built without them (regions)."""
    attrs = getattr(obj, "attrs", None)
    return attrs if isinstance(attrs, dict) else {}


def _aperture_function(obj) -> tuple[str, ...]:
    ap = getattr(obj, "aperture", None)
    for name, value in (getattr(ap, "attrs", None) or ()):
        if name == ".AperFunction":
            return tuple(_fields(value))
    return ()


def _single_net(value) -> str | None:
    """The net of a ``.N`` attribute naming exactly one net; ``""`` for the
    reserved "no net" names; ``None`` when absent or naming several."""
    names = _fields(value)
    if len(names) != 1:
        return None
    name = names[0]
    return "" if name in _NO_NET_NAMES else name


# --- file functions ------------------------------------------------------------

_FILE_FUNCTION_RE = re.compile(r"TF\.FileFunction,([^*\r\n%]*)")


def parse_file_function(text: str) -> tuple[str, ...]:
    """``"Copper,L1,Top"`` -> ``("Copper", "L1", "Top")``."""
    return tuple(f.strip() for f in _fields(text))


def read_file_function(path: Path, max_bytes: int = 16384) -> tuple[str, ...] | None:
    """The ``.FileFunction`` attribute in a file's header (a Gerber ``%TF``
    command or an Excellon ``; #@! TF...`` comment), or None."""
    try:
        with Path(path).open("r", encoding="utf-8", errors="replace") as f:
            head = f.read(max_bytes)
    except OSError:
        return None
    m = _FILE_FUNCTION_RE.search(head)
    return parse_file_function(m.group(1)) if m else None


def _layer_number(token: str) -> int | None:
    m = re.fullmatch(r"[Ll](\d+)", token.strip())
    return int(m.group(1)) if m else None


def copper_layer_id(position: int, side: str, n_copper: int | None = None) -> int | None:
    """The layer id (1 top, 32 bottom, 2..31 inner) of copper layer
    ``L<position>``. ``side`` is the file function's Top/Inr/Bot field."""
    side = side.strip().lower()
    if side == "top" or position == 1:
        return 1
    if side == "bot" or (n_copper is not None and position == n_copper):
        return 32
    if 2 <= position <= 31:
        return position
    return None


def role_from_file_function(ff: tuple[str, ...] | None,
                            n_copper: int | None = None) -> int | None:
    """A layer role (see :mod:`fyta.importers.gerber.design`) from a file
    function, or None when it says nothing usable."""
    from fyta.importers.gerber import design as d

    if not ff:
        return None
    kind = ff[0].strip().lower()
    if kind == "copper" and len(ff) >= 3:
        pos = _layer_number(ff[1])
        if pos is None:
            return None
        return copper_layer_id(pos, ff[2], n_copper)
    if kind in ("plated", "nonplated", "mixedplating"):   # FYTA: KiCad's merged PTH + NPTH
        return d.ROLE_DRILL
    if kind == "profile":
        return d.ROLE_OUTLINE
    if kind == "soldermask" and len(ff) >= 2:     # FYTA
        return d.ROLE_MASK_TOP if ff[1].strip().lower() == "top" else d.ROLE_MASK_BOT
    if kind == "legend" and len(ff) >= 2:
        return d.ROLE_SILK_TOP if ff[1].strip().lower() == "top" else d.ROLE_SILK_BOT
    if kind == "component" and len(ff) >= 3:
        return d.ROLE_COMPONENT_TOP if ff[2].strip().lower() == "top" else d.ROLE_COMPONENT_BOT
    return d.ROLE_IGNORE


# --- copper layers -------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class HarvestPad:
    """A component pad flashed on a copper layer (``.P``), in mm."""
    x: float
    y: float
    shape: int
    width_mm: float
    height_mm: float
    rotation_deg: float
    corner_radius_pct: int
    refdes: str
    pin: str
    function: str
    net: str | None             # None: no .N; "" no net
    aper_function: str


@dataclass
class CopperHarvest:
    """What one copper layer's attributes say."""
    pads: list[HarvestPad] = field(default_factory=list)
    #: ``(x, y, net)`` points on copper of a known net.
    probes: list[tuple[float, float, str]] = field(default_factory=list)
    #: ``.C`` references on flashes without a ``.P``: refdes -> points.
    refs: dict[str, list[tuple[float, float]]] = field(default_factory=dict)
    #: Objects carrying any X2 object attribute (0: a plain RS-274X layer).
    n_attributed: int = 0


def _mm(unit, value) -> float:
    from gerbonara.utils import MM
    return float(MM.convert_from(unit, value))


#: ``(shape, width, height, rotation_deg, corner_radius_pct)`` of a pad.
PadFit = tuple[int, float, float, float, int]


def fit_pad(geom) -> PadFit:
    """The pad record that draws ``geom`` (a flashed pad, centred on the
    origin): a rectangle, a circle / obround or a rounded rectangle, told
    apart by how much of its minimum rotated rectangle it fills. Other
    shapes (macro pads) get the rounded rectangle of the same area."""
    if geom is None or geom.is_empty:
        return _SHAPE_ROUND, 0.0, 0.0, 0.0, 0
    mrr = geom.minimum_rotated_rectangle
    c = list(mrr.exterior.coords) if mrr.geom_type == "Polygon" else []
    if len(c) < 4:
        x0, y0, x1, y1 = geom.bounds
        return _SHAPE_RECT, x1 - x0, y1 - y0, 0.0, 0
    w = math.dist(c[0], c[1])
    h = math.dist(c[1], c[2])
    if w <= 0 or h <= 0:
        return _SHAPE_ROUND, 0.0, 0.0, 0.0, 0
    ang = math.degrees(math.atan2(c[1][1] - c[0][1], c[1][0] - c[0][0]))
    ang = (ang + 90.0) % 180.0 - 90.0            # -90 <= ang < 90
    if abs(abs(ang) - 90.0) < 1e-6:
        w, h, ang = h, w, 0.0
    ang = round(ang, 6) + 0.0
    area = geom.area
    box = w * h
    if area >= 0.985 * box:
        return _SHAPE_RECT, w, h, ang, 0
    r = 0.5 * min(w, h)
    stadium = box - (4.0 - math.pi) * r * r
    if abs(area - stadium) <= 0.02 * stadium:
        if abs(w - h) <= 1e-3 * max(w, h):
            return _SHAPE_ROUND, w, w, 0.0, 0
        return _SHAPE_ROUND, w, h, ang, 0
    # Rounded rectangle: area = w h - (4 - pi) rc^2.
    rc = math.sqrt(max(box - area, 0.0) / (4.0 - math.pi))
    pct = max(1, min(100, round(100.0 * rc / r)))
    return _SHAPE_ROUNDRECT, w, h, ang, pct


def _flash_geometry(obj):
    """A flash's dark copper as one shapely geometry, in mm."""
    from fyta.importers.gerber.extract import _primitive_to_polygon

    from gerbonara.utils import MM
    polys = [_primitive_to_polygon(p) for p in obj.to_primitives(MM)
             if getattr(p, "polarity_dark", True)]
    polys = [p for p in polys if p is not None and not p.is_empty]
    if not polys:
        return None
    return shapely.union_all(polys) if len(polys) > 1 else polys[0]


def harvest_copper(gf) -> CopperHarvest:
    """The X2 object attributes of one parsed copper layer (a gerbonara
    ``GerberFile``)."""
    import gerbonara.graphic_objects as go
    from gerbonara.utils import MM

    out = CopperHarvest()
    shape_cache: dict[int, PadFit] = {}
    for obj in gf.objects:
        attrs = _object_attrs(obj)
        if not attrs:
            continue
        out.n_attributed += 1
        net = _single_net(attrs[".N"]) if ".N" in attrs else None
        if isinstance(obj, go.Flash):
            x, y = _mm(obj.unit, obj.x), _mm(obj.unit, obj.y)
            if net:
                out.probes.append((x, y, net))
            pin = _fields(attrs.get(".P"))
            if pin and pin[0].strip():
                key = id(obj.aperture)
                fit = shape_cache.get(key)
                if fit is None:
                    g = _flash_geometry(obj)
                    if g is not None:
                        g = shapely.affinity.translate(g, -x, -y)
                    fit = fit_pad(g)
                    shape_cache[key] = fit
                shape, w, h, rot, pct = fit
                if w <= 0 or h <= 0:
                    continue
                func = _aperture_function(obj)
                out.pads.append(HarvestPad(
                    x=x, y=y, shape=shape, width_mm=w, height_mm=h, rotation_deg=rot,
                    corner_radius_pct=pct,
                    refdes=pin[0].strip(), pin=pin[1].strip() if len(pin) > 1 else "",
                    function=",".join(pin[2:]).strip() if len(pin) > 2 else "",
                    net=net, aper_function=func[0] if func else ""))
                continue
            ref = _one(attrs.get(".C")) if ".C" in attrs else ""
            if ref:
                out.refs.setdefault(ref, []).append((x, y))
        elif net and isinstance(obj, (go.Line, go.Arc)):
            for p in obj.to_primitives(MM):
                if hasattr(p, "x1"):
                    out.probes.append((float(p.x1), float(p.y1), net))
                    out.probes.append((float(p.x2), float(p.y2), net))
                    break
    return out


# --- component layers (X3) ---------------------------------------------------

@dataclass
class X3Component:
    """One part from a component layer, in mm."""
    refdes: str
    x: float
    y: float
    side: str                                   # "TOP" / "BOTTOM"
    rotation_deg: float = 0.0
    footprint: str = ""
    parameters: dict[str, str] = field(default_factory=dict)
    height_mm: float | None = None
    mount: str = ""
    #: Outline type (Body, Courtyard, ...) -> closed ring.
    outlines: dict[str, tuple[tuple[float, float], ...]] = field(default_factory=dict)
    #: Pin number -> pin function, from the ComponentPin flashes.
    pins: dict[str, str] = field(default_factory=dict)


def _float(text: str) -> float | None:
    try:
        v = float(text)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _close_key(p: tuple[float, float]) -> tuple[int, int]:
    return (round(p[0] * 1e4), round(p[1] * 1e4))


def harvest_components(gf, side: str) -> list[X3Component]:
    """The parts of one parsed X3 component layer, in file order. ``side``
    is ``"TOP"`` or ``"BOTTOM"`` (from the file function)."""
    import gerbonara.graphic_objects as go
    from gerbonara.utils import MM

    from fyta.importers.gerber.extract import _discretise_arc_to_points

    comps: dict[str, X3Component] = {}
    order: list[str] = []
    rings: dict[tuple[str, str], list[tuple[float, float]]] = {}
    pins: dict[str, dict[str, str]] = {}

    def comp(ref: str) -> X3Component:
        c = comps.get(ref)
        if c is None:
            c = comps[ref] = X3Component(refdes=ref, x=0.0, y=0.0, side=side)
            order.append(ref)
        return c

    for obj in gf.objects:
        attrs = _object_attrs(obj)
        func = _aperture_function(obj)
        kind = func[0] if func else ""
        if isinstance(obj, go.Flash) and kind == "ComponentMain":
            ref = _one(attrs.get(".C"))
            if not ref:
                continue
            c = comp(ref)
            c.x, c.y = _mm(obj.unit, obj.x), _mm(obj.unit, obj.y)
            rot = _float(_one(attrs.get(".CRot")))
            c.rotation_deg = rot or 0.0
            c.footprint = _one(attrs.get(".CFtp"))
            c.mount = _one(attrs.get(".CMnt"))
            hgt = _float(_one(attrs.get(".CHgt")))
            if hgt is not None and hgt > 0:
                c.height_mm = _mm(obj.unit, hgt)
            params = {
                PARAM_MPN: _one(attrs.get(".CMPN")),
                PARAM_MANUFACTURER: _one(attrs.get(".CMfr")),
                PARAM_VALUE: _one(attrs.get(".CVal")),
                PARAM_PACKAGE: _one(attrs.get(".CPgN")),
                PARAM_DESCRIPTION: _one(attrs.get(".CPgD")),
                PARAM_MOUNT: c.mount,
                PARAM_LIBRARY: _one(attrs.get(".CLbN")),
                PARAM_LIBRARY_DESCRIPTION: _one(attrs.get(".CLbD")),
            }
            sup = _fields(attrs.get(".CSup"))
            if sup:
                params[PARAM_SUPPLIER] = sup[0].strip()
                params[PARAM_SUPPLIER_PN] = sup[1].strip() if len(sup) > 1 else ""
            if c.height_mm is not None:
                params[PARAM_HEIGHT] = f"{c.height_mm:g} mm"
            c.parameters = {k: v for k, v in params.items() if v}
        elif isinstance(obj, go.Flash) and kind == "ComponentPin":
            p = _fields(attrs.get(".P"))
            if len(p) >= 2 and p[0].strip():
                pins.setdefault(p[0].strip(), {})[p[1].strip()] = (
                    ",".join(p[2:]).strip() if len(p) > 2 else "")
        elif kind == "ComponentOutline" and isinstance(obj, (go.Line, go.Arc)):
            ref = _one(attrs.get(".C"))
            otype = func[1] if len(func) > 1 else "Body"
            if not ref:
                continue
            comp(ref)
            if otype in comps[ref].outlines:
                continue                     # the first closed ring of a type is kept
            pts: list[tuple[float, float]] = []
            for prim in obj.to_primitives(MM):
                if hasattr(prim, "cx"):
                    pts = _discretise_arc_to_points(prim.x1, prim.y1, prim.x2, prim.y2,
                                                    prim.cx, prim.cy, prim.clockwise)
                elif hasattr(prim, "x1"):
                    pts = [(float(prim.x1), float(prim.y1)), (float(prim.x2), float(prim.y2))]
                break
            if len(pts) < 2:
                continue
            ring = rings.setdefault((ref, otype), [])
            if ring and _close_key(ring[-1]) != _close_key(pts[0]):
                ring.clear()                 # not connected: start the outline again
            ring.extend(pts if not ring else pts[1:])
            if len(ring) >= 4 and _close_key(ring[0]) == _close_key(ring[-1]):
                comps[ref].outlines[otype] = tuple(ring[:-1])
                rings.pop((ref, otype), None)
    for ref, by_pin in pins.items():
        comp(ref).pins.update(by_pin)
    return [comps[r] for r in order]


# --- putting it on the board record ------------------------------------------

def _polygon_of(r: RawShapeBasedRegion):
    pts = [(v.pos.x, v.pos.y) for v in r.outline]
    holes = [[(p.x, p.y) for p in h] for h in r.holes if len(h) >= 3]
    return shapely.geometry.Polygon(pts, holes) if len(pts) >= 3 else None


def _vote(tree_polys, points: list[tuple[float, float, str]], n_polys: int
          ) -> list[Counter]:
    votes = [Counter() for _ in range(n_polys)]
    if not points or not n_polys:
        return votes
    pts = shapely.points(np.array([(p[0], p[1]) for p in points], dtype=float))
    hits = tree_polys.query(pts, predicate="intersects")
    for pi, gi in zip(hits[0].tolist(), hits[1].tolist(), strict=True):
        votes[gi][points[pi][2]] += 1
    return votes


def apply_attributes(project: ExtractedProject,
                     harvests: Mapping[int, CopperHarvest | None],
                     components: Iterable[X3Component] = (),
                     ) -> tuple[ExtractedProject, list[str]]:
    """``project`` (FYPA's copper-only Gerber extract) with the nets, pads,
    parts and part bodies the X2 / X3 attributes give. Returns the new
    record and notes for the user."""
    notes: list[str] = []
    harvests = {lid: h for lid, h in harvests.items() if h is not None}
    x3 = list(components)
    if not any(h.n_attributed for h in harvests.values()) and not x3:
        return project, notes

    # Nets: every name the pads and probes use, sorted.
    names: set[str] = set()
    for h in harvests.values():
        names.update(p.net for p in h.pads if p.net)
        names.update(n for _x, _y, n in h.probes)
    net_names = sorted(names)
    net_index = {n: i for i, n in enumerate(net_names)}

    # Copper islands take the net most of the probes on them name.
    sbr = list(project.shape_based_regions)
    by_layer: dict[int, list[int]] = {}
    for i, r in enumerate(sbr):
        by_layer.setdefault(r.layer_id, []).append(i)
    trees: dict[int, tuple[shapely.STRtree, list[int], list]] = {}
    island_net: dict[int, int] = {}
    n_named = 0
    for lid, idx in by_layer.items():
        polys = [_polygon_of(sbr[i]) for i in idx]
        keep = [(i, g) for i, g in zip(idx, polys, strict=True)
                if g is not None and not g.is_empty]
        if not keep:
            continue
        tree = shapely.STRtree([g for _i, g in keep])
        trees[lid] = (tree, [i for i, _g in keep], [g for _i, g in keep])
        h = harvests.get(lid)
        probes = list(h.probes) if h is not None else []
        if h is not None:
            probes += [(p.x, p.y, p.net) for p in h.pads if p.net]
        for k, c in enumerate(_vote(tree, probes, len(keep))):
            if c:
                net, _n = c.most_common(1)[0]
                island_net[keep[k][0]] = net_index[net]
                n_named += 1
    # Vias take the net of the named copper they connect; then copper no
    # probe named (a plane with no pads on it) takes its vias' net.
    order = project.enabled_copper_layer_ids()
    pos = {lid: i for i, lid in enumerate(order)}

    def via_layers(v: RawVia) -> list[int]:
        a, b = pos.get(v.layer_start), pos.get(v.layer_end)
        if a is None or b is None:
            return [v.layer_start, v.layer_end]
        lo, hi = min(a, b), max(a, b)
        return via_connected_layers(v, order[lo:hi + 1])

    def islands_at(v: RawVia) -> list[int]:
        pt = shapely.Point(v.center.x, v.center.y)
        out = []
        for lid in via_layers(v):
            t = trees.get(lid)
            if t is not None:
                out += [t[1][k] for k in t[0].query(pt, predicate="intersects").tolist()]
        return out

    vias: list[RawVia] = []
    for v in project.vias:
        if v.net_index == NO_NET:
            c = Counter(island_net[i] for i in islands_at(v) if i in island_net)
            if c:
                v = replace(v, net_index=c.most_common(1)[0][0])
        vias.append(v)
    via_votes: dict[int, Counter] = {}
    for v in vias:
        if v.net_index != NO_NET:
            for i in islands_at(v):
                if i not in island_net:
                    via_votes.setdefault(i, Counter())[v.net_index] += 1
    for i, c in via_votes.items():
        island_net[i] = c.most_common(1)[0][0]
        n_named += 1
    sbr = [replace(r, net_index=island_net[i]) if i in island_net else r
           for i, r in enumerate(sbr)]

    # Parts: the X3 ones first (file order), then any other referenced.
    pads_by_ref: dict[str, list[tuple[int, HarvestPad]]] = {}
    refs_pts: dict[str, list[tuple[float, float, int]]] = {}
    for lid, h in sorted(harvests.items()):
        for p in h.pads:
            pads_by_ref.setdefault(p.refdes, []).append((lid, p))
        for ref, pts in h.refs.items():
            refs_pts.setdefault(ref, []).extend((x, y, lid) for x, y in pts)
    x3_by_ref = {c.refdes: c for c in x3}
    order = [c.refdes for c in x3]
    order += sorted((set(pads_by_ref) | set(refs_pts)) - set(x3_by_ref))
    comps: list[RawPcbComponent] = []
    pads: list[RawPad] = []
    bodies: list[RawComponentBody] = []
    for ci, ref in enumerate(order):
        c3 = x3_by_ref.get(ref)
        mine = pads_by_ref.get(ref, [])
        if c3 is not None:
            side = c3.side
        else:
            n_top = sum(1 for lid, _p in mine if lid == 1)
            n_bot = sum(1 for lid, _p in mine if lid == 32)
            if not mine:
                lids = [lid for _x, _y, lid in refs_pts.get(ref, [])]
                n_top, n_bot = lids.count(1), lids.count(32)
            side = "BOTTOM" if n_bot > n_top else "TOP"
        if c3 is not None:
            cx, cy = c3.x, c3.y
        else:
            side_lid = 32 if side == "BOTTOM" else 1
            on_side = [p for lid, p in mine if lid == side_lid] or [p for _lid, p in mine]
            pts = [(p.x, p.y) for p in on_side] or [(x, y) for x, y, _l in refs_pts[ref]]
            cx = sum(x for x, _y in pts) / len(pts)
            cy = sum(y for _x, y in pts) / len(pts)
        comps.append(RawPcbComponent(
            designator=ref, center=Pt2D(cx, cy),
            rotation_deg=c3.rotation_deg if c3 is not None else 0.0,
            layer_name=side, footprint=c3.footprint if c3 is not None else "",
            parameters=dict(c3.parameters) if c3 is not None else {}))
        x3_pins = c3.pins if c3 is not None else {}
        for lid, p in mine:
            func = p.aper_function.lower()
            pads.append(RawPad(
                center=Pt2D(p.x, p.y), width_mm=p.width_mm, height_mm=p.height_mm,
                hole_mm=0.0, shape=p.shape, rotation_deg=p.rotation_deg, layer_id=lid,
                net_index=net_index.get(p.net, NO_NET) if p.net else NO_NET,
                designator=p.pin, component_index=ci, is_through_hole=False,
                is_smt=not func.startswith("componentpad"),
                corner_radius_pct=p.corner_radius_pct,
                pin_name=p.function or x3_pins.get(p.pin, "")))
        if c3 is not None and c3.height_mm:
            outline = next((c3.outlines[t] for t in BODY_OUTLINE_ORDER if t in c3.outlines), None)
            if outline is None and mine:
                g = shapely.MultiPoint([(p.x, p.y) for _l, p in mine]).buffer(0.25)
                ring = list(g.minimum_rotated_rectangle.exterior.coords)[:-1]
                outline = tuple((float(x), float(y)) for x, y in ring)
            if outline:
                bodies.append(RawComponentBody(
                    component_index=ci, outline=tuple(Pt2D(x, y) for x, y in outline),
                    z_bottom_mm=0.0, z_top_mm=float(c3.height_mm), source=BODY_SOURCE))

    no_pads = [r for r in order if r not in pads_by_ref]
    if no_pads and pads:
        notes.append(f"{len(no_pads)} part(s) have no pads with a .P attribute on the "
                     f"copper layers: {', '.join(no_pads[:8])}"
                     + (" ..." if len(no_pads) > 8 else ""))
    log.info("Gerber attributes: %d net(s), %d of %d copper island(s) named, %d part(s), "
             "%d pad(s), %d bod(y/ies).", len(net_names), n_named, len(sbr), len(comps),
             len(pads), len(bodies))
    return replace(
        project,
        nets=tuple(RawNet(name=n) for n in net_names),
        shape_based_regions=tuple(sbr),
        vias=tuple(vias),
        pads=tuple(pads),
        pcb_components=tuple(comps),
        component_bodies=tuple(bodies),
    ), notes
