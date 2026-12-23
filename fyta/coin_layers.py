"""Copper coins read from a drawing layer of the design.

No ECAD tool has a coin object: a coin is drawn as an outline on a layer
of its own, which the fab notes name. This module finds the layers that
carry closed shapes and turns each shape into a :class:`fyta.coins.Coin`:

* **Altium**: a mechanical layer (regions, fills, and tracks and arcs that
  close into a loop), from the design as FYTA read it;
* **KiCad**: a user drawing layer (``User.1`` .. ``User.9``, ``Dwgs.User``,
  ``Cmts.User``, ``Eco1.User``, ``Eco2.User``), read from the ``.kicad_pcb``
  (board graphics and footprint graphics alike);
* **Gerber**: a drawing file the user picks (any design).

A shape is a coin's outline: a drawn line round it is taken along its
middle, a filled shape as it is. A shape covering most of the board (its
outline drawn on the same layer) is left out.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path

import shapely
from shapely.geometry.base import BaseGeometry

from fyta.coins import Coin
from fyta.geometry.deep_stack import simplify

log = logging.getLogger(__name__)

ALTIUM = "altium"
KICAD = "kicad"
GERBER = "gerber"

#: Altium's legacy layer numbers: the 16 mechanical layers.
_ALTIUM_MECH = range(57, 73)
#: Altium layer numbers that are never a coin's drawing: copper, overlays,
#: paste, solder mask, planes, drill guide and drawing, keep-out, multi-layer.
_ALTIUM_NOT = set(range(1, 57)) | {73, 74}
#: KiCad layers a coin can be drawn on.
_KICAD_LAYERS = tuple(f"User.{k}" for k in range(1, 10)) + (
    "Dwgs.User", "Cmts.User", "Eco1.User", "Eco2.User")
#: A shape covering more than this share of the board is its outline.
_BOARD_SHARE = 0.5
#: Shapes smaller than this (mm^2) are text strokes or marks, not coins.
_MIN_AREA_MM2 = 0.25


@dataclass(frozen=True)
class CoinLayer:
    """A layer with closed shapes: ``key`` for :func:`layer_shapes`, its
    name, and how many shapes it has."""
    key: str
    name: str
    n_shapes: int


# --- shapes ---------------------------------------------------------------------------

def _closed_loops(lines: list[list[tuple[float, float]]]) -> list[BaseGeometry]:
    """The polygons drawn lines close round (along their middles)."""
    if not lines:
        return []
    segs = [shapely.LineString(p) for p in lines if len(p) >= 2]
    if not segs:
        return []
    noded = shapely.union_all(segs, grid_size=1e-4)
    polys = shapely.get_parts(shapely.polygonize(shapely.get_parts(noded)))
    return [p for p in polys if p.area > 0]


def _outer(polys: list[BaseGeometry], board_area: float) -> list[BaseGeometry]:
    """Each polygon by its outer edge alone, leaving out the board's own
    outline (a shape covering most of the board) and any shape another one
    holds (a hole's circle drawn inside a coin)."""
    shells = [shapely.Polygon(p.exterior) for p in polys if p.area > _MIN_AREA_MM2]
    if board_area > 0:
        shells = [p for p in shells if p.area < _BOARD_SHARE * board_area]
    shells.sort(key=lambda p: -p.area)
    out: list[BaseGeometry] = []
    for p in shells:
        if not any(q.buffer(1e-3).contains(p) for q in out):
            out.append(p)
    return out


def _board_area(board) -> float:
    try:
        from fyta.thermal.build import board_outline
        return float(board_outline(board).area)
    except Exception:  # noqa: BLE001 - no outline: keep every shape
        return 0.0


# --- Altium ---------------------------------------------------------------------------

def _altium_name(layer_id: int) -> str:
    if layer_id in _ALTIUM_MECH:
        return f"Mechanical {layer_id - 56}"
    return f"Layer {layer_id}"


def _altium_by_layer(board) -> dict[int, list[BaseGeometry]]:
    from fyta.geometry.altium_geometry import (
        _arc_polyline_points,
        _fill_polygon,
        _region_polygon,
        _shape_based_region_polygon,
    )
    ex = board.extract
    filled: dict[int, list[BaseGeometry]] = {}
    lines: dict[int, list[list[tuple[float, float]]]] = {}

    def wanted(lid: int, keepout: bool = False, cutout: bool = False) -> bool:
        return lid not in _ALTIUM_NOT and not keepout and not cutout

    for r in ex.regions:
        if wanted(r.layer_id, r.is_keepout, r.is_board_cutout):
            filled.setdefault(r.layer_id, []).extend(shapely.get_parts(_region_polygon(r)))
    for r in ex.shape_based_regions:
        if wanted(r.layer_id, r.is_keepout, r.is_board_cutout):
            g = _shape_based_region_polygon(r)
            filled.setdefault(r.layer_id, []).extend(shapely.get_parts(g))
    for f in ex.fills:
        if wanted(f.layer_id, getattr(f, "is_keepout", False)):
            g = _fill_polygon(f)
            if g is not None:
                filled.setdefault(f.layer_id, []).append(g)
    for t in ex.tracks:
        if wanted(t.layer_id, t.is_keepout):
            lines.setdefault(t.layer_id, []).append([(t.a.x, t.a.y), (t.b.x, t.b.y)])
    for a in ex.arcs:
        if wanted(a.layer_id, a.is_keepout):
            lines.setdefault(a.layer_id, []).append(_arc_polyline_points(a))
    out: dict[int, list[BaseGeometry]] = {}
    for lid in set(filled) | set(lines):
        polys = [p for p in filled.get(lid, []) if not p.is_empty]
        polys += _closed_loops(lines.get(lid, []))
        if polys:
            out[lid] = polys
    return out


# --- KiCad ----------------------------------------------------------------------------

def _kicad_by_layer(path: Path) -> dict[str, list[BaseGeometry]]:
    from fyta.importers.kicad import sexpr
    from fyta.importers.kicad.extract import (
        _circle_local_points,
        _discretize_arc,
        _rotate_local,
        _xy,
        resolve_kicad_board,
    )
    pcb = sexpr.parse_file(resolve_kicad_board(path))
    filled: dict[str, list[BaseGeometry]] = {}
    lines: dict[str, list[list[tuple[float, float]]]] = {}

    def take(container, tags, xf) -> None:
        ln, ar, rc, ci, po = tags
        for tag in tags:
            for g in container.nodes(tag):
                layer = g.s("layer") or ""
                if layer not in _KICAD_LAYERS:
                    continue
                if tag == ln:
                    pts = [_xy(g.node("start")), _xy(g.node("end"))]
                    lines.setdefault(layer, []).append([xf(p) for p in pts])
                elif tag == ar:
                    pts = _discretize_arc(_xy(g.node("start")), _xy(g.node("mid")),
                                          _xy(g.node("end")))
                    lines.setdefault(layer, []).append([xf(p) for p in pts])
                else:
                    if tag == rc:
                        s, e = _xy(g.node("start")), _xy(g.node("end"))
                        local = [(s.x, s.y), (e.x, s.y), (e.x, e.y), (s.x, e.y)]
                    elif tag == ci:
                        local = [(p.x, p.y) for p in _circle_local_points(
                            _xy(g.node("center")), _xy(g.node("end")))]
                    else:
                        pts_node = g.node("pts")
                        if pts_node is None:
                            continue
                        local = [(xy.f_at(0), xy.f_at(1)) for xy in pts_node.nodes("xy")]
                    ring = [xf(_P(x, y)) for x, y in local]
                    if len(ring) >= 3:
                        poly = shapely.make_valid(shapely.Polygon(ring))
                        filled.setdefault(layer, []).extend(
                            p for p in shapely.get_parts(poly) if p.area > 0)

    # KiCad's file is y-down; FYTA's frame (the importer's) is y-up.
    take(pcb, ("gr_line", "gr_arc", "gr_rect", "gr_circle", "gr_poly"),
         lambda p: (p.x, -p.y))
    for fp in pcb.nodes("footprint"):
        at = fp.node("at")
        fx, fy = (at.f_at(0), at.f_at(1)) if at else (0.0, 0.0)
        frot = at.f_at(2) if at else 0.0

        def xf(p, _fx=fx, _fy=fy, _fr=frot):
            rx, ry = _rotate_local(p.x, p.y, _fr)
            return (_fx + rx, -(_fy + ry))

        take(fp, ("fp_line", "fp_arc", "fp_rect", "fp_circle", "fp_poly"), xf)
    out: dict[str, list[BaseGeometry]] = {}
    for layer in set(filled) | set(lines):
        polys = filled.get(layer, []) + _closed_loops(lines.get(layer, []))
        if polys:
            out[layer] = polys
    return out


@dataclass(frozen=True)
class _P:
    x: float
    y: float


# --- Gerber ---------------------------------------------------------------------------

def gerber_shapes(path: str | Path) -> list[BaseGeometry]:
    """The closed shapes of a Gerber drawing file: a stroked outline along
    its middle, a filled shape as it is."""
    from fyta.importers.gerber.extract import render_gerber_to_shapely
    geom = render_gerber_to_shapely(Path(path))
    out = []
    for p in shapely.get_parts(geom):
        if p.geom_type != "Polygon" or p.area <= 0:
            continue
        rings = list(p.interiors)
        big = max(rings, key=lambda r: shapely.Polygon(r).area, default=None)
        if big is not None and shapely.Polygon(big).area > 0.5 * shapely.Polygon(p.exterior).area:
            # A stroked outline: a band round the coin. Its middle is the
            # inner edge grown by half the stroke.
            inner = shapely.Polygon(big)
            width = p.area / max(0.5 * (p.exterior.length + big.length), 1e-9)
            out.append(inner.buffer(0.5 * width, join_style="mitre"))
        else:
            out.append(shapely.Polygon(p.exterior))
    return out


# --- the layers -----------------------------------------------------------------------

def _kind(board) -> str:
    kind = str(getattr(board, "kind", "") or "")
    return kind if kind in (ALTIUM, KICAD) else ""


def coin_layers(board) -> list[CoinLayer]:
    """The design's layers that carry closed shapes a coin could be drawn as
    (none for a Gerber or other design: pick a file, :func:`gerber_shapes`)."""
    kind = _kind(board)
    area = _board_area(board)
    out = []
    try:
        if kind == ALTIUM:
            for lid, polys in sorted(_altium_by_layer(board).items()):
                n = len(_outer(polys, area))
                if n:
                    out.append(CoinLayer(f"{ALTIUM}:{lid}", _altium_name(lid), n))
        elif kind == KICAD:
            for layer, polys in sorted(_kicad_by_layer(board.path).items()):
                n = len(_outer(polys, area))
                if n:
                    out.append(CoinLayer(f"{KICAD}:{layer}", layer, n))
    except Exception:  # noqa: BLE001 - no layers offered, not a failed open
        log.warning("Could not read the design's drawing layers for coins.", exc_info=True)
    return out


def layer_shapes(board, key: str) -> list[BaseGeometry]:
    """The coin outlines on layer *key* (:attr:`CoinLayer.key`), or in the
    Gerber file ``"gerber:<path>"``."""
    kind, _, name = key.partition(":")
    if kind == ALTIUM:
        polys = _altium_by_layer(board).get(int(name), [])
    elif kind == KICAD:
        polys = _kicad_by_layer(board.path).get(name, [])
    elif kind == GERBER:
        polys = gerber_shapes(name)
    else:
        return []
    return _outer(polys, _board_area(board))


def _as_rect(p: BaseGeometry) -> list[float] | None:
    """A polygon that is an axis-aligned rectangle, as ``[x0, y0, x1, y1]``."""
    x0, y0, x1, y1 = p.bounds
    box_area = (x1 - x0) * (y1 - y0)
    if box_area > 0 and abs(p.area - box_area) <= 1e-6 * box_area + 1e-9:
        return [round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4)]
    return None


def coins_from_shapes(shapes: list[BaseGeometry], origin: str, start: int = 1,
                      **fields) -> list[Coin]:
    """A coin per shape, named ``Coin <start>``, ``Coin <start + 1>``, ... in
    order across the board (left to right, then bottom to top); *fields*
    (material, bond, ...) for each."""
    order = sorted(shapes, key=lambda p: (round(p.centroid.y, 1), p.centroid.x))
    out = []
    for i, p in enumerate(order):
        c = Coin(name=f"Coin {start + i}", origin=origin, **fields)
        rect = _as_rect(p)
        if rect is not None:
            c.rect = rect
        else:
            simple = simplify(p, 1e-3)
            c.polygon = [[round(x, 4), round(y, 4)] for x, y in
                         list(simple.exterior.coords)[:-1]]
        out.append(c)
    return out


def describe_shapes(shapes: list[BaseGeometry]) -> str:
    """"3 shapes, 10 x 8 mm to 12 x 12 mm" for a pick list."""
    from fyta.coins import coin_size
    if not shapes:
        return "no closed shapes"
    sizes = sorted(coin_size(p) for p in shapes)
    lo, hi = sizes[0], sizes[-1]

    def dims(s: tuple[float, float]) -> str:
        return f"{s[0]:.3g} x {s[1]:.3g} mm"
    span = dims(lo) if math.isclose(lo[0], hi[0]) and math.isclose(lo[1], hi[1]) \
        else f"{dims(lo)} to {dims(hi)}"
    return f"{len(shapes)} shape(s), {span}"
