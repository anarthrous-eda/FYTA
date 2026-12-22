"""Build the board's :class:`~fyta.thermal.fem.ThermalModel` from a design.

Inputs: the imported :class:`~fyta.board.Board`, its per-(layer, net)
copper shapes (:class:`fyta.copper.BoardCopper` ``.shapes``, built by
FYPA's geometry code), the resolved parts (:mod:`fyta.parts`) and the
settings (:class:`fyta.settings.ThermalSettings`).

* **Outline:** the board outline less its board cut-outs.
* **Layers:** each copper layer's copper is the union of all its nets (all
  copper spreads heat). Each dielectric ply is split half-and-half between
  the copper layers either side; a soldermask (or anything outside the outer
  copper) goes wholly to its outer layer.
* **Materials:** each ply's material is the one chosen for it
  (``ply_materials``), else the settings' default dielectric (soldermask
  plies: :data:`~fyta.thermal.materials.DEFAULT_SOLDERMASK`).
* **Barrels** (:mod:`fyta.thermal.barrels`): every via and plated
  through-hole between the layers it spans, a copper tube of the settings'
  plating for its kind (through, blind, buried, microvia, component hole)
  with whatever fills its bore: the fill the design gives a via, solder in a
  fitted through-hole part's holes.
* **Parts:** a dissipating part's power goes to the board under its pads on
  its mounting side; with theta_JC and theta_JB it is a two-resistor model
  whose case top covers the board under its body (from the body size
  entered, else the package's, centred on the pads, else the pads' extent).
* **Exposed pads:** a package with a theta_JC(bottom) whose footprint has an
  exposed pad (one pad at least :data:`EP_AREA_RATIO` times the area of any
  other) can join its junction to that pad's copper through theta_JC(bottom)
  instead of to all its pads through theta_JB
  (:attr:`~fyta.settings.ThermalSettings.exposed_pad_path`).
* **Edits** (:class:`ModelEdits`, from a scenario): extra plated vias through
  the whole board (empty or filled), and copper layers made solid copper
  over the board.
* **Faces:** horizontal boards have a hot-face-up top and hot-face-down
  bottom with L = area / perimeter; vertical boards use Churchill-Chu with
  the outline's height (y extent) as L. Forced air uses the board's length
  along the flow direction, each face its own speed, and optionally a local
  coefficient and air that warms along the flow (:class:`AirStream`, the
  board cut into :data:`N_TUBES` strips along the flow, each carrying its
  share of a channel of the set height).
* **Heatsinks** (:mod:`fyta.heatsinks`): one node each, joined to the
  part's case or body node, else to the board under the part; a
  board-mounted sink replaces its part's body and is joined to the copper
  under its pads.
* **Chassis contacts** (:mod:`fyta.contacts`): the face under the region
  covered and held at a temperature or joined to the chassis.
* **Spread power** (:attr:`~fyta.settings.ThermalSettings.spread_power_w`,
  the "peanut butter"): the low-power parts' heat as one figure, put into the
  outer copper layer of each side, evenly over the board or over the bodies
  of the parts with no power (:func:`spread_heat`).
* **Copper heating** from a FYPA run (:mod:`fyta.thermal.copper_heat`): the
  I²R heat of the planes, traces and vias, placed on the copper layers it
  was solved on.
"""
from __future__ import annotations

import logging
import math
import os
import threading
import time
from typing import Any
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import shapely
from shapely.geometry.base import BaseGeometry

from fyta.bodies import BodyShape
from fyta.coins import PRESS_FIT, Coin, interface_band, interface_band_mm
from fyta.importers.altium.extract import STACK_PLY_COPPER, STACK_PLY_SOLDERMASK, RawPad
from fyta.importers.fyheat import CopperHeat
from fyta.parts import ResolvedPart
from fyta.placed import is_placed
from fyta.settings import (
    SPREAD_BOTTOM,
    SPREAD_BY_AREA,
    SPREAD_HALF,
    SPREAD_TOP,
    SPREAD_UNPOWERED,
    ThermalSettings,
)
from fyta.thermal import barrels as br
from fyta.thermal import materials as mt
from fyta.thermal.barrels import BarrelSpec
from fyta.thermal.convection import FACE_DOWN, FACE_UP, FACE_VERTICAL
from fyta.thermal.fem import (
    CoinBlock,
    BOARD_PATH_EP,
    MIN_GAP_MM,
    OPEN_GAP_MM,
    PAD_TIE_K_PER_W,
    AirStream,
    Barrel,
    ContactNodes,
    Face,
    FixedRegion,
    PartBody,
    PartThermal,
    SheetLayer,
    SinkNode,
    ThermalModel,
    start_structure,
)
from fyta.thermal.mesh import MODE_COVERAGE, ThermalMesh, build_mesh, each_layer, quality_area

log = logging.getLogger(__name__)

#: Altium's multi-layer pad layer id (through-hole pads).
MULTI_LAYER_ID = 74
#: A pad is a part's exposed pad when its area is at least this many times
#: every other pad's. (A heuristic: an exposed pad or tab is several times a lead's
#: pad, a QFN's thermal pad ten times or more.)
EP_AREA_RATIO = 2.5
#: Strips across the flow the warming air is followed in (each takes the
#: heat of the board under it; mixing between them only when asked).
N_TUBES = 48
#: Wakes behind tall parts (forced air): the recirculation behind a
#: wall-mounted block reaches about 2 block heights downstream, where the
#: flow reattaches and the local heat transfer peaks before decaying
#: (wall-mounted cube studies: "Experimental study of the local convection
#: heat transfer from a wall-mounted cube in turbulent channel flow", J. Heat
#: Transfer 1999; "Wall-mounted perforated cubes in a boundary layer: local
#: heat transfer enhancement and control", Int. J. Heat Mass Transfer,
#: https://www.sciencedirect.com/science/article/abs/pii/S0017931017344022,
#: reattachment about 2 cube sides behind the cube; read 4 Dec 2026).
#: FYTA lowers the coefficient by the settings' factor over those 2 heights
#: and raises it by the peak factor at reattachment, falling back to 1 over
#: :data:`WAKE_DECAY_H` more. The factors are assumptions; only parts taller
#: than :data:`WAKE_MIN_H_MM` cast a wake.
WAKE_RECIRC_H = 2.0
WAKE_DECAY_H = 4.0
WAKE_MIN_H_MM = 1.0


@dataclass
class ModelEdits:
    """Changes a scenario makes to the board before it is meshed.

    ``vias``: ``(x_mm, y_mm, drill_mm)`` of extra plated vias through every
    layer (their pads' copper is not added: on a pad or a pour it is there
    already), each optionally with a fourth item, what fills it (a
    :func:`fyta.thermal.materials.via_fills` name; "" or none: empty unless
    the settings fill every via). ``filled_layer_ids``: copper layers made
    solid copper over the whole board. ``coins``: copper coins the scenario
    adds (:class:`fyta.coins.Coin` dicts), after the settings' own."""
    vias: list[tuple] = field(default_factory=list)
    filled_layer_ids: set[int] = field(default_factory=set)
    coins: list[dict] = field(default_factory=list)


@dataclass
class BuildInfo:
    """What the build used, for the Checklist and the report."""
    materials: dict[str, str] = field(default_factory=dict)      # ply -> material
    assumed_plies: list[str] = field(default_factory=list)
    n_barrels: int = 0
    #: The barrels on the mesh, one per ``ThermalModel.barrels`` entry and in
    #: its order: where each is, its kind, wall and fill (for the board view
    #: and the report).
    barrels: list[BarrelSpec] = field(default_factory=list)
    parts_modelled: list[str] = field(default_factory=list)
    parts_two_resistor: list[str] = field(default_factory=list)
    parts_unplaced: list[str] = field(default_factory=list)
    #: Parts joined to the board through their exposed pad (theta_JC bottom).
    parts_exposed_pad: list[str] = field(default_factory=list)
    #: Parts whose heat is spread over their body less a margin (the user's
    #: heat area), and parts with no pads on the mesh, spread over their body.
    parts_heat_area: list[str] = field(default_factory=list)
    parts_no_pads: list[str] = field(default_factory=list)
    #: Parts with no package model whose pads are tied to a node of their own
    #: by the fallback :data:`~fyta.thermal.fem.PAD_TIE_K_PER_W`.
    parts_pad_tied: list[str] = field(default_factory=list)
    #: Parts given a margin but with a two-resistor model: θJB is measured
    #: through the leads, balls or exposed pad, so their heat stays there.
    parts_margin_ignored: list[str] = field(default_factory=list)
    n_scenario_vias: int = 0
    face_length_m: float = 0.0
    notes: list[str] = field(default_factory=list)
    #: Part bodies modelled: designator -> where the body came from.
    bodies: dict[str, str] = field(default_factory=dict)
    #: Bodies on an assumed gap (no standoff known), with no height (top
    #: only), and standing clear of the board (open underside).
    bodies_gap_assumed: list[str] = field(default_factory=list)
    bodies_no_height: list[str] = field(default_factory=list)
    bodies_open: list[str] = field(default_factory=list)
    #: Heatsinks modelled: designator -> description; where they sit; those
    #: on a part with no case node (joined to the board under it instead);
    #: those left out (with why).
    sinks: dict[str, str] = field(default_factory=dict)
    sink_places: dict[str, Any] = field(default_factory=dict)
    sinks_on_board: list[str] = field(default_factory=list)
    sinks_skipped: list[str] = field(default_factory=list)
    #: Chassis contacts with no region on the board, and the regions of
    #: those modelled: ``(name, stack layer, region)``.
    contacts_missing: list[str] = field(default_factory=list)
    contact_regions: list[tuple[str, int, BaseGeometry]] = field(default_factory=list)
    #: Copper coins with no region on the board, and the regions of those
    #: modelled: ``(name, region, bond)``; the barrels left out because
    #: they are inside a coin (its metal is there instead).
    coins_missing: list[str] = field(default_factory=list)
    #: ``(name, region, bond, top, bottom, kind)``: top .. bottom its span.
    coin_regions: list[tuple[str, BaseGeometry, str, int, int, str]] = field(
        default_factory=list)
    #: Pedestals left out because the board has no metal base.
    pedestals_no_base: list[str] = field(default_factory=list)
    n_coin_barrels: int = 0
    #: The flow's direction (deg), the board's length along it (mm).
    flow_angle_deg: float = 0.0
    flow_length_mm: float = 0.0
    #: How the board was meshed (:data:`fyta.thermal.mesh.MESH_MODES`).
    mesh_mode: str = ""
    #: The spread power put into each side ("top", "bottom"), W.
    spread_w: dict[str, float] = field(default_factory=dict)
    #: Copper heating from a FYPA run placed on the mesh (W, as scaled).
    copper_heat_w: float = 0.0


#: A piece of board smaller than this (mm^2: a square micrometre) is dropped
#: from the outline. A design's outline can cross itself by a few nanometres
#: where an arc meets a line; repairing it then leaves a second piece of that
#: size touching the board at a point, which no consumer wants and which ends
#: the process in Triangle (an access violation, not an exception).
OUTLINE_SLIVER_MM2 = 1e-6


def _board_pieces(geom: BaseGeometry) -> BaseGeometry:
    """*geom*'s polygons, less slivers (:data:`OUTLINE_SLIVER_MM2`), as a
    Polygon when one is left (a MultiPolygon for several, empty for none)."""
    def polygons(g):
        if g.geom_type == "Polygon":
            return [g]
        return [p for s in getattr(g, "geoms", ()) for p in polygons(s)]

    parts = [p for p in polygons(geom) if p.area > OUTLINE_SLIVER_MM2]
    if not parts:
        return shapely.Polygon()
    return parts[0] if len(parts) == 1 else shapely.MultiPolygon(parts)


def board_outline(board) -> BaseGeometry:
    """The board as a polygon: its outline less board cut-outs."""
    from fyta.geometry.altium_geometry import _region_polygon, _shape_based_region_polygon

    pts = [(p.x, p.y) for p in board.extract.board_outline]
    if len(pts) < 3:
        raise ValueError("the design has no board outline")
    poly = _board_pieces(shapely.make_valid(shapely.Polygon(pts)))
    cuts = []
    for r in board.extract.regions:
        if getattr(r, "is_board_cutout", False) and len(r.outline) >= 3:
            g = _region_polygon(r)
            if g is not None and not g.is_empty:
                cuts.append(g)
    for r in board.extract.shape_based_regions:
        if getattr(r, "is_board_cutout", False) and len(r.outline) >= 3:
            g = _shape_based_region_polygon(r)
            if g is not None and not g.is_empty:
                cuts.append(g)
    if cuts:
        poly = _board_pieces(poly.difference(shapely.union_all(cuts)))
    return poly


#: Keep the last run's copper union and mesh for the next run in the same
#: process when nothing they are made from has changed (:func:`layer_copper`,
#: :func:`_reused_mesh`): a run after editing a power or a condition then
#: skips the meshing.
REUSE_MESH = True
_REUSE: dict[str, Any] = {}
_REUSE_LOCK = threading.Lock()


def layer_copper(shapes: Mapping[tuple[int, str], BaseGeometry],
                 layer_ids: list[int]) -> list[BaseGeometry]:
    """All nets' copper on each layer, unioned (the layers on threads).

    The same shape objects give the same union (shapely geometries do not
    change), so the last call's is kept and handed back for the same
    objects; they are kept alive with it, so their ids stay theirs."""
    by, key = _copper_by_layer(shapes, layer_ids)
    return _merge_layers(by, key, layer_ids)


def _merge_layers(by: dict[int, list[BaseGeometry]], key: tuple,
                  layer_ids: list[int]) -> list[BaseGeometry]:
    if REUSE_MESH:
        with _REUSE_LOCK:
            last = _REUSE.get("copper")
        if last is not None and last[0] == key:
            return list(last[1])
    out = _prefetched_copper(key)
    if out is None:
        out = each_layer(lambda parts: shapely.union_all(parts, grid_size=COPPER_GRID_MM)
                         if parts else shapely.Polygon(), [by[lid] for lid in layer_ids])
    if REUSE_MESH:
        with _REUSE_LOCK:
            _REUSE["copper"] = (key, list(out), [by[lid] for lid in layer_ids])
    return out


#: Below this size the extra union rarely saves time.
TRIAL_LAYER_VERTICES = 4_096


def _trial_layers(by, key):
    """Only try to overlap meshing with a large, uncached layer union.
    Make independent copies in grid units before GEOS reads the originals."""
    if _PREFETCH or (os.cpu_count() or 1) < 4:
        return None
    with _REUSE_LOCK:
        last = _REUSE.get("copper")
    if REUSE_MESH and last is not None and last[0] == key:
        return None
    if not any(shapely.get_num_coordinates(g).sum() >= TRIAL_LAYER_VERTICES for g in by.values()):
        return None
    scale = 1.0 / COPPER_GRID_MM
    layers = []
    for group in by.values():
        p = np.array(group, dtype=object)
        if len(p):
            types = (shapely.GeometryType.POLYGON, shapely.GeometryType.MULTIPOLYGON)
            if (np.any(shapely.get_precision(p)) or np.any(shapely.get_coordinate_dimension(p) != 2)
                    or not np.all(np.isin(shapely.get_type_id(p), types))
                    or not np.all(shapely.is_valid(p))):
                return None
            xy = shapely.get_coordinates(p) * scale
            grid = np.rint(xy)
            # Skip off-grid inputs and coordinates too large for exact
            # products of their differences in double precision.
            if not np.all(np.abs(grid - xy) <= 1e-6) or np.any(np.abs(grid) > 2**25):
                return None
            p = shapely.set_coordinates(p, grid)
        layers.append(p)
    return layers


def _trial_union(parts):
    if not len(parts):
        return shapely.Polygon()
    g = shapely.union_all(parts)
    xy = shapely.get_coordinates(g)
    if not np.array_equal(xy, np.rint(xy)):
        return None
    g = shapely.set_coordinates(g, xy / (1.0 / COPPER_GRID_MM))
    return g if g.is_valid else None


def _mesh_with_copper(by, key, layer_ids, make_mesh, *, pads=()):
    """Overlap the fixed-precision union with meshing. A floating-point
    union in integer grid units can give the same vertices much sooner.
    Check the full ordered geometry before triangulating any edges."""
    try:
        layers = _trial_layers(by, key)
    except (ValueError, shapely.errors.GEOSException):
        layers = None
    if layers is None:
        return make_mesh(_merge_layers(by, key, layer_ids))
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=2) as pool:
        try:
            original = pool.submit(_merge_layers, by, key, layer_ids)
        except RuntimeError:
            return make_mesh(_merge_layers(by, key, layer_ids))
        # The mesher and the union can take longer than the pad unions
        # needed just afterwards. Warm their existing bounded cache from
        # independent copies. The ordinary lookup still handles any miss.
        if 4 <= len(pads) <= 64:
            try:
                budget = 512 * 1024
                for region in pads:
                    blob = _pad_region_key(region)
                    if blob is not None and len(blob) <= budget:
                        pool.submit(_union_areas_wkb, blob)
                        budget -= len(blob)
            except (ValueError, RuntimeError, shapely.errors.GEOSException):
                pass
        confirmed = False

        def confirm(wait):
            nonlocal confirmed
            if not wait and not original.done():
                return False
            for a, b in zip(trial, original.result(), strict=True):
                if (shapely.get_precision(a) != shapely.get_precision(b)
                        or shapely.to_wkb(a, include_srid=True)
                        != shapely.to_wkb(b, include_srid=True)):
                    raise ValueError("copper vertices or order changed")
            confirmed = True
            return True

        try:
            trial = each_layer(_trial_union, layers)
            if not original.done() and all(g is not None for g in trial):
                return make_mesh(trial, confirm)
        except Exception as e:
            if confirmed:
                raise
            log.debug("Meshing with the original copper (%s).", e)
        return make_mesh(original.result())


#: The grid the nets' copper is unioned on (mm).
COPPER_GRID_MM = 1e-4
#: Copper unioned and cleaned ahead in worker processes when the design's
#: copper has at least this many vertices (on the layers meshed).
PREFETCH_MIN_VERTICES = 100_000
_PREFETCH: dict[str, Any] = {}


def _copper_by_layer(shapes: Mapping[tuple[int, str], BaseGeometry], layer_ids: list[int]
                     ) -> tuple[dict[int, list[BaseGeometry]], tuple]:
    by: dict[int, list[BaseGeometry]] = {lid: [] for lid in layer_ids}
    for (l_, _n), g in shapes.items():
        if l_ in by and g is not None and not g.is_empty:
            by[l_].append(g)
    ids = tuple(tuple(map(id, by[lid])) for lid in layer_ids)
    return by, (COPPER_GRID_MM, tuple(layer_ids), ids)


def prefetch_copper(board, shapes: Mapping[tuple[int, str], BaseGeometry],
                    settings: ThermalSettings) -> None:
    """Start each copper layer's union, and its cleaning for the mesh, in
    worker processes, so it runs while the part bodies are read
    (:func:`fyta.analysis.run_analysis`). :func:`layer_copper` and the
    mesher take what it made, the same values they would have made; the
    pool then does the mesh's copper shares. Nothing for a small design,
    where processes are not used (:func:`fyta.thermal.mesh._share_workers`),
    or when the last run's union is kept already. Each worker has its own
    copy of the geometry, so nothing is shared between threads."""
    from fyta.thermal import mesh as tm
    drop_prefetch()
    if not shapes or not getattr(board, "stackup", None):
        return
    layer_ids = [c.layer_id for c in board.stackup.copper]
    by, key = _copper_by_layer(shapes, layer_ids)
    with _REUSE_LOCK:
        last = _REUSE.get("copper")
        previous = _REUSE.get("mesh")
    if REUSE_MESH and last is not None and last[0] == key:
        return
    lists = [by[lid] for lid in layer_ids]
    if sum(int(shapely.get_num_coordinates(np.array(p, dtype=object)).sum()) if p else 0
           for p in lists) < PREFETCH_MIN_VERTICES:
        return
    workers = tm._share_workers(len(layer_ids))
    if workers <= 1:
        return
    # The first edit after opening a saved result can often use that
    # mesh. Avoid starting workers on its copper. A changed outline or
    # setup can still make the build do the union when it checks the rest.
    if REUSE_MESH and previous is not None and previous[0][0] == _copper_token(by, key):
        return
    try:
        outline = tm.mesh_outline(board_outline(board))
    except Exception:  # noqa: BLE001 - the build reports it
        return
    pool = tm.start_pool(workers)
    if pool is None:
        return
    try:
        o_wkb = shapely.to_wkb(outline)
        simplify = float(settings.mesh_simplify_mm)
        order = sorted(range(len(lists)), key=lambda i: -len(lists[i]))
        futures = {i: pool.submit(tm._union_clean_task, [shapely.to_wkb(g) for g in lists[i]],
                                  COPPER_GRID_MM, o_wkb, simplify) for i in order}
    except Exception as e:  # noqa: BLE001 - the build does it itself
        log.info("Copper ahead in worker processes not started (%s).", e)
        pool.shutdown(wait=False, cancel_futures=True)
        return
    _PREFETCH["copper"] = (key, futures, pool, outline, simplify, lists)
    log.info("Copper: unioning and cleaning %d layers on %d worker processes.",
             len(lists), workers)


def _prefetched_copper(key) -> list[BaseGeometry] | None:
    """The unions :func:`prefetch_copper` made for *key* (their cleaned copper
    handed to the mesher, the pool to the copper shares), or None."""
    from fyta.thermal import mesh as tm
    got = _PREFETCH.pop("copper", None)
    if got is None:
        return None
    k, futures, pool, outline, simplify, _lists = got
    if k != key:
        pool.shutdown(wait=False, cancel_futures=True)
        return None
    try:
        out: list[BaseGeometry] = [shapely.Polygon()] * len(futures)
        for i, fut in futures.items():
            union_wkb, clean_wkb = fut.result()
            out[i] = shapely.from_wkb(union_wkb)
            tm.keep_cleaned(out[i], outline, simplify, shapely.from_wkb(clean_wkb))
    except Exception as e:  # noqa: BLE001 - done here instead
        log.warning("Copper from worker processes failed (%s: %s); unioning here.",
                    type(e).__name__, e)
        pool.shutdown(wait=False, cancel_futures=True)
        return None
    tm.hand_over_pool(pool)
    return out


def drop_prefetch() -> None:
    """Stop copper work started ahead and not taken (a run stopped early)."""
    from fyta.thermal import mesh as tm
    got = _PREFETCH.pop("copper", None)
    if got is not None:
        got[2].shutdown(wait=False, cancel_futures=True)
    tm.drop_handed_pool()
    tm._CLEANED.clear()


def _copper_token(by: dict[int, list[BaseGeometry]], identity: tuple) -> bytes:
    """Ordered inputs to the layer unions. Matching these means a saved
    mesh can be checked before repeating the unions themselves."""
    import hashlib

    if REUSE_MESH:
        with _REUSE_LOCK:
            last = _REUSE.get("input")
        if last is not None and last[0] == identity:
            return last[1]
    h = hashlib.blake2b(digest_size=20)
    for group in by.values():
        h.update(len(group).to_bytes(8, "little"))
        # Bound the temporary serialised data on boards with many nets.
        for i in range(0, len(group), 256):
            batch = np.asarray(group[i:i + 256], dtype=object)
            h.update(shapely.get_precision(batch).tobytes())
            for polygon in shapely.to_wkb(batch, include_srid=True):
                h.update(polygon)
    token = h.digest()
    if REUSE_MESH:
        with _REUSE_LOCK:
            _REUSE["input"] = (identity, token, by)    # keep the ids alive
    return token


def _mesh_key(outline, copper_token, filled, layer_ids, points, settings: ThermalSettings,
              keep, refine, refine_area, area_scale: float = 1.0) -> tuple[bytes, bytes]:
    """Everything :func:`fyta.thermal.mesh.build_mesh` makes the mesh from,
    as two digests: the outline, each layer's copper, the barrels' points,
    the edges and zone it follows, the settings and the mesher's limits."""
    import hashlib

    import scipy
    import triangle
    from fyta.thermal import mesh as tm
    h = hashlib.blake2b(digest_size=20)
    h.update(repr((triangle.__version__, np.__version__, shapely.__version__, shapely.geos_version,
                   scipy.__version__, COPPER_GRID_MM, sorted(filled),
                   list(layer_ids), settings.mesh_max_area_mm2, settings.mesh_simplify_mm,
                   settings.mesh_mode, settings.mesh_quality, refine_area,
                   1.0 if settings.mesh_max_area_mm2 else area_scale, tm.GRID_MM,
                   tm.MIN_ANGLE_DEG,
                   tm.DEFAULT_TARGET_TRIANGLES, tm.MAX_CONFORMING_VERTICES,
                   tm.MAX_CONFORMING_TRIANGLES, tm.DENSE_TARGET_TRIANGLES,
                   tm._PIECE_VERTICES)).encode())
    for g in [outline, refine, *keep]:
        h.update(tm.geometry_key(g))
    h.update(b"keep%d" % len(keep))
    h.update(np.ascontiguousarray(np.asarray(points, dtype=np.float64)).tobytes())
    return copper_token, h.digest()


def remember_mesh(mesh: ThermalMesh, *, restored: bool = False) -> None:
    """Offer a finished mesh for the next build. Its full key must match
    before the mesh can be used, even when the board itself is unchanged."""
    weights = None
    if restored:
        # Keep saved weights aside until the next build checks the mesh.
        weights, mesh._cache = mesh._cache, {}
    if REUSE_MESH and mesh._build_key is not None:
        with _REUSE_LOCK:
            _REUSE["mesh"] = (mesh._build_key, mesh, weights)


def _reused_mesh(key: tuple[bytes, bytes]) -> ThermalMesh | None:
    if not REUSE_MESH:
        return None
    with _REUSE_LOCK:
        last = _REUSE.get("mesh")
        if last is None or last[0] != key:
            return None
        _, mesh, weights = last
        if weights:
            mesh._cache.update(weights)
            _REUSE["mesh"] = (key, mesh, None)
        return mesh


def ply_material(ply, settings: ThermalSettings, ply_materials: Mapping[str, str]
                 ) -> tuple[mt.Dielectric, bool]:
    """``(material, assumed)`` of a dielectric or soldermask ply."""
    lib = mt.dielectrics()
    chosen = ply_materials.get(ply.name)
    if chosen in lib:
        return lib[chosen], False
    if ply.kind == STACK_PLY_SOLDERMASK:
        return lib[mt.DEFAULT_SOLDERMASK], True
    return lib.get(settings.dielectric, lib[mt.DEFAULT_DIELECTRIC]), True


#: Thick laminate between two copper layers is cut by hidden sheets into
#: slabs no thicker than this (mm): one sheet per copper layer alone misses
#: the spreading of a source smaller than the laminate is thick (5 % with one
#: cut, under 1 % from two to four; docs/validation.md, Spreading resistance).
LAMINATE_SLAB_MM = 0.4
#: ... with at most this many hidden sheets in one gap.
LAMINATE_MAX_SHEETS = 3


@dataclass
class _Stack:
    layers: list[SheetLayer]
    r_between: list[float]
    pitch: list[float]
    #: Hidden sheets in each gap and the in-plane kt each carries.
    inner_sheets: list[int]
    inner_kt: list[float]
    #: Each copper layer's share of the board's thickness at its edge (mm).
    edge_height_mm: list[float]
    thickness_mm: float
    #: The laminate's thickness between layers k and k + 1 (mm).
    gap_mm: list[float] = field(default_factory=list)
    #: The metal base's stack index (None: no metal base).
    base: int | None = None


def laminate_sheets(gap_mm: float) -> int:
    """Hidden sheets cutting *gap_mm* of laminate into slabs of at most
    :data:`LAMINATE_SLAB_MM` (at most :data:`LAMINATE_MAX_SHEETS`)."""
    return int(min(LAMINATE_MAX_SHEETS,
                   max(0, math.ceil(gap_mm / LAMINATE_SLAB_MM - 1e-9) - 1)))


def _stack(board, settings: ThermalSettings, ply_materials: Mapping[str, str],
           info: BuildInfo) -> _Stack:
    st = board.stackup
    cu = mt.conductors()[settings.conductor]
    plies = list(st.plies)
    cu_idx = [i for i, p in enumerate(plies) if p.kind == STACK_PLY_COPPER]
    n = len(cu_idx)
    # An insulated metal substrate's base: one copper layer of its own metal.
    names = [c.name for c in st.copper]
    base = names.index(settings.base_layer) if settings.base_layer in names else None
    base_k = mt.coin_materials()[settings.base_metal].k if base is not None else cu.k

    def k_of(k: int) -> float:
        return base_k if k == base else cu.k
    kt = [0.0] * n
    edge = [plies[ci].thickness_mm for ci in cu_idx]
    r_between = [0.0] * max(n - 1, 0)
    gap_kt = [0.0] * max(n - 1, 0)          # laminate between layers k, k + 1
    gap_t = [0.0] * max(n - 1, 0)
    for i, p in enumerate(plies):
        if p.kind == STACK_PLY_COPPER:
            continue
        mat, assumed = ply_material(p, settings, ply_materials)
        info.materials[p.name] = mat.name
        if assumed:
            info.assumed_plies.append(p.name)
        t = p.thickness_mm
        above = [k for k, ci in enumerate(cu_idx) if ci < i]
        below = [k for k, ci in enumerate(cu_idx) if ci > i]
        if above and below:
            a = above[-1]
            gap_kt[a] += mat.k_xy * t * 1e-3
            gap_t[a] += t
            r_between[a] += t * 1e-3 / mat.k_z
        elif below:
            kt[below[0]] += mat.k_xy * t * 1e-3
            edge[below[0]] += t
        elif above:
            kt[above[-1]] += mat.k_xy * t * 1e-3
            edge[above[-1]] += t
    # Each gap's laminate in slabs: the copper on either side carries half a
    # slab, each hidden sheet a whole one (one slab, half each, without).
    inner = [laminate_sheets(t) if settings.laminate_sheets else 0 for t in gap_t]
    inner_kt = []
    for k in range(n - 1):
        slab = gap_kt[k] / (inner[k] + 1)
        kt[k] += 0.5 * slab
        kt[k + 1] += 0.5 * slab
        inner_kt.append(slab)
        edge[k] += 0.5 * gap_t[k]
        edge[k + 1] += 0.5 * gap_t[k]
    layers = []
    # A layer whose copper stands for a partly covered one (a sandbox board's
    # partial layer) conducts at that share of the conductor's k.
    share = dict(getattr(board.extract, "copper_coverage", ()) or ())
    for k, ci in enumerate(cu_idx):
        p = plies[ci]
        layers.append(SheetLayer(name=st.copper[k].name, layer_id=p.layer_id,
                                 copper_t_mm=p.thickness_mm,
                                 k_copper=(base_k if k == base else
                                           cu.k * float(share.get(p.layer_id, 1.0))),
                                 laminate_kt=kt[k]))
    pitch = []
    for k in range(n - 1):
        a, b = plies[cu_idx[k]], plies[cu_idx[k + 1]]
        r_between[k] += 0.5e-3 * (a.thickness_mm / k_of(k) + b.thickness_mm / k_of(k + 1))
        pitch.append((b.z_top_mm + 0.5 * b.thickness_mm) - (a.z_top_mm + 0.5 * a.thickness_mm))
    if base is not None:
        info.notes.append(
            f"Metal base: {layers[base].name}, {settings.base_metal} "
            f"({base_k:g} W/(m K)), {layers[base].copper_t_mm:g} mm, solid over the whole "
            "board.")
    return _Stack(layers, r_between, pitch, inner, inner_kt, edge, float(sum(edge)),
                  gap_mm=gap_t, base=base)


def _mount_index(side: str, n_layers: int) -> int:
    return n_layers - 1 if str(side).upper().startswith("BOT") else 0


def _part_geometry(board, comp_index: int, mount_lid: int,
                   body_mm: tuple[float, float] | None
                   ) -> tuple[BaseGeometry, BaseGeometry]:
    """``(pads, body)`` polygons of a part on its mounting layer."""
    pads, body, _ep = part_shapes(board, comp_index, mount_lid, body_mm)
    return pads, body


def heat_region(body: BaseGeometry, margin_mm: float) -> BaseGeometry | None:
    """The heat area: the body inset by *margin_mm* on every side (a 10 x 10
    mm body with a 2 mm margin: the central 6 x 6 mm; square corners), or
    None when the margin leaves nothing."""
    if body.is_empty:
        return None
    if margin_mm <= 0:
        return body
    inner = body.buffer(-margin_mm, join_style="mitre")
    return None if inner.is_empty or inner.area <= 0 else inner


def area_weights(mesh, region: BaseGeometry) -> tuple[np.ndarray, np.ndarray] | None:
    """``(nodes, weights)`` spreading heat evenly over *region*: each
    triangle takes the share of the region it overlaps, a third to each
    corner. Exact whether or not the mesh follows the region's edges;
    None when the region misses the mesh."""
    return _node_weights(mesh, *mesh._sparse_shares(region, dissolve=_dissolved))


def _dissolved(region: BaseGeometry) -> BaseGeometry | None:
    """*region* made valid and dissolved, its areas only, so its pieces never
    overlap and nothing counts twice (a BGA's pads are hundreds of small
    polygons); None when it has no area."""
    if region.is_empty:
        return None
    blob = _pad_region_key(region)
    if blob is not None:
        return shapely.from_wkb(_union_areas_wkb(blob))
    return _union_areas(region)


def _pad_region_key(region: BaseGeometry) -> bytes | None:
    if (region.geom_type == "MultiPolygon"
            and 40 <= shapely.get_num_coordinates(region) <= 8192
            and shapely.get_precision(region) == 0.0 and region.is_valid):
        # Even disjoint pads can change order in a union. Reuse the
        # original union, including the order in which areas are summed.
        return shapely.to_wkb(region, include_srid=True)
    return None


@lru_cache(maxsize=64)
def _union_areas_wkb(wkb: bytes) -> bytes | None:
    return shapely.to_wkb(_union_areas(shapely.from_wkb(wkb)), include_srid=True)


def _union_areas(region: BaseGeometry) -> BaseGeometry | None:
    pieces = shapely.get_parts(shapely.union_all(shapely.make_valid(region)))
    pieces = pieces[shapely.area(pieces) > 0]
    return shapely.union_all(pieces) if len(pieces) else None


def share_weights(mesh, covered: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """``(nodes, weights)`` spreading heat evenly over a region from each
    triangle's share of it (*covered*, :meth:`ThermalMesh.tri_share`): a
    triangle's part of the region, a third to each corner. None for none."""
    tri = np.nonzero(covered > 0)[0]
    return _node_weights(mesh, tri, covered[tri])


def _node_weights(mesh, tri, covered) -> tuple[np.ndarray, np.ndarray] | None:
    if not len(tri):
        return None
    share = covered * mesh.tri_area[tri]
    nz, amounts = _covered_nodes(mesh, tri, share / 3.0)
    return nz, amounts / amounts.sum()


def _covered_nodes(mesh, tri, area, *, shade=False):
    """Sum each triangle's contribution to its three nodes in mesh order.
    Compact the node numbers of a small region to avoid clearing and
    scanning one whole board per part. Only the bin numbers change."""
    nodes = mesh.tris[tri].ravel()
    ids = None
    if len(nodes) * 8 < mesh.n_nodes:
        ids, nodes = np.unique(nodes, return_inverse=True)
    totals = np.bincount(nodes, weights=np.repeat(area, 3))
    include = np.flatnonzero(totals > 0 if shade else totals)
    return (include if ids is None else ids[include].astype(np.intp, copy=False)), totals[include]


def _placement_weights(mesh, discs, parts, bodies, geo, settings, check):
    """Calculate independent body and pad areas alongside the drilled holes.
    The main thread adds them to the usual cache in placement order."""
    budget = min(8, os.cpu_count() or 1)
    if budget < 4:
        return disc_weights(mesh, discs)
    regions = []
    if settings.part_bodies and bodies:
        for p in parts:
            b = bodies.get(p.designator)
            if b is not None and p.fitted and not p.excluded:
                regions.append(b.outline)
    for p in parts:
        if p.dissipates and p.designator in geo and p.heat_margin_mm is None:
            _, pads, _, ep = geo[p.designator]
            use_ep = settings.exposed_pad_path and p.two_resistor and p.theta_jc_bot is not None
            regions.append(ep if use_ep and ep is not None else pads)
    if len(regions) < 4:
        return disc_weights(mesh, discs)

    import copy
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor

    from fyta.thermal.mesh import geometry_key
    workers = min(budget, len(regions))
    bounds, areas = mesh.tri_bounds(), mesh.tri_area
    jobs = deque()

    def calculate(blob):
        # GEOS can update its own caches. Give each thread a separate
        # geometry and cache. Only mesh arrays are shared for reading.
        geom = shapely.from_wkb(blob)
        local = copy.copy(mesh)
        local._cache = {"bounds": bounds, "area": areas}
        key = ("share", geometry_key(geom), True)
        return key, local._sparse_shares(geom, dissolve=_dissolved, workers=budget // workers)

    def collect():
        check()
        job = jobs.popleft()
        try:
            key, result = job.result()
        except Exception as e:  # noqa: BLE001 - repeat in the ordinary placement below
            log.debug("Part area left for placement (%s).", e)
            return
        if key not in mesh._cache:
            mesh._keep_region(key, result)

    try:
        pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="fyta-parts")
    except RuntimeError:
        return disc_weights(mesh, discs)
    try:
        for region in regions:
            if len(jobs) == 2 * workers:
                collect()
            check()
            try:
                # WKB keeps coordinate order and SRID, but loses grid precision.
                if region is None or region.is_empty or shapely.get_precision(region):
                    continue
                jobs.append(pool.submit(calculate, shapely.to_wkb(region, include_srid=True)))
            except Exception as e:  # noqa: BLE001 - continue with the ordinary placement
                log.debug("No further part areas in advance (%s).", e)
                break
        out = disc_weights(mesh, discs)
        while jobs:
            collect()
        return out
    finally:
        pool.shutdown(cancel_futures=True)


def disc_weights(mesh, discs: list[tuple[float, float, float]]
                 ) -> list[tuple[np.ndarray | None, np.ndarray | None]]:
    """For each ``(x, y, radius)``, :func:`area_weights` over that disc,
    all at once; ``(None, None)`` for a disc that misses the mesh or has no
    radius (the caller keeps the centre node)."""
    out: list[tuple[np.ndarray | None, np.ndarray | None]] = [(None, None)] * len(discs)
    if not discs:
        return out
    d = np.asarray(discs, dtype=np.float64).reshape(-1, 3)
    # Kept on the mesh for the next run on it (the same barrels).
    import hashlib
    key = ("discs", hashlib.blake2b(np.ascontiguousarray(d).tobytes(), digest_size=20).digest())
    hit = mesh._cache.get(key)
    if hit is not None:
        return list(hit)
    out = _disc_weights(mesh, d, out)
    mesh._cache[key] = list(out)
    return out


def _disc_weights(mesh, d: np.ndarray, out: list) -> list:
    ok = np.nonzero(d[:, 2] > 0)[0]
    if not len(ok):
        return out
    circles = shapely.buffer(shapely.points(d[ok, :2]), d[ok, 2], quad_segs=8)
    # A diagonal has the same bounding box as the full triangle and is
    # cheaper to index. Keeping all boxes in their original order gives
    # the same STRtree traversal and the same order for the area sums.
    lo, hi = mesh.tri_bounds()
    diagonals = shapely.linestrings(np.stack((lo, hi), axis=1))
    di, ti = shapely.STRtree(diagonals).query(circles)
    if not len(di):
        return out
    polys = shapely.polygons(mesh.xy[mesh.tris[ti]])
    hit = shapely.intersects(circles[di], polys)
    di, ti = di[hit], ti[hit]
    share = shapely.area(shapely.intersection(circles[di], polys[hit]))
    keep = share > 0
    di, ti, share = di[keep], ti[keep], share[keep]
    import scipy.sparse as sp
    rows = np.repeat(di, 3)
    cols = mesh.tris[ti].ravel()
    w = sp.csr_matrix((np.repeat(share / 3.0, 3), (rows, cols)),
                      shape=(len(ok), mesh.n_nodes))
    w.sum_duplicates()
    for k in range(len(ok)):
        a, b = w.indptr[k], w.indptr[k + 1]
        if b > a:
            vals = w.data[a:b]
            out[int(ok[k])] = (w.indices[a:b].astype(np.int64), vals / vals.sum())
    return out


def pads_by_component(board) -> dict[int, list]:
    """The design's pads grouped by their part (component index), so the
    shapes of many parts are found without reading every pad for each."""
    out: dict[int, list] = {}
    for p in board.extract.pads:
        out.setdefault(p.component_index, []).append(p)
    return out


def _pads_outline(pads: tuple, mount_lid: int):
    from fyta.geometry.altium_geometry import _pad_polygon
    shapes = []
    for p in pads:
        g = _pad_polygon(p, mount_lid)
        if g is not None and not g.is_empty:
            shapes.append(g)
    return (shapely.union_all(shapes) if shapes else shapely.Polygon(),
            exposed_pad(shapes))


@lru_cache(maxsize=64)
def _part_wkb(pads: tuple, mount_lid: int, body_mm, cx, cy, angle):
    """The body lookup and the build need the same geometry. Key on
    the immutable pads, layer, body size, position and rotation. WKB
    gives each thread its own geometry, including GEOS's lazy caches."""
    region, ep = _pads_outline(pads, mount_lid)
    body = _body_outline(region, body_mm, cx, cy, angle)
    return shapely.to_wkb(region), shapely.to_wkb(body), shapely.to_wkb(ep)


def part_shapes(board, comp_index: int, mount_lid: int,
                body_mm: tuple[float, float] | None,
                pads_of: Mapping[int, list] | None = None
                ) -> tuple[BaseGeometry, BaseGeometry, BaseGeometry | None]:
    """``(pads, body, exposed pad or None)`` of a part on its mounting layer.

    The body is *body_mm* (the size entered, else the package's), turned with
    the part and centred on the middle of its pads' extent in the part's own
    frame: a footprint's origin
    is often pin 1 or a connector's corner, not the body's centre. Without a
    package size, the pads' minimum rotated rectangle. *pads_of*
    (:func:`pads_by_component`) saves reading every pad of the design."""
    raw = pads_of.get(comp_index, ()) if pads_of is not None else board.extract.pads
    pads = tuple(p for p in raw if p.component_index == comp_index
                 and (p.layer_id in (mount_lid, MULTI_LAYER_ID) or p.is_through_hole))
    comp = board.extract.pcb_components[comp_index]
    if not pads and is_placed(comp.parameters):
        return _placed_shapes(board, comp_index, mount_lid)
    cx, cy = comp.center.x, comp.center.y
    if 1 <= len(pads) <= 1024 and all(isinstance(p, RawPad) for p in pads):
        size = None if body_mm is None else tuple(body_mm)
        blob, cover, thermal = _part_wkb(pads, mount_lid, size, cx, cy, comp.rotation_deg)
        pad_geom, body = shapely.from_wkb(blob), shapely.from_wkb(cover)
        ep = shapely.from_wkb(thermal)
    else:
        pad_geom, ep = _pads_outline(pads, mount_lid)
        body = _body_outline(pad_geom, body_mm, cx, cy, comp.rotation_deg)
    if pad_geom.is_empty and is_placed(comp.parameters):
        return _placed_shapes(board, comp_index, mount_lid)
    return pad_geom, body, ep


def _body_outline(pad_geom, body_mm, cx, cy, angle):
    from shapely import affinity

    bx, by = cx, cy
    pad_box = None
    if not pad_geom.is_empty:
        local = affinity.rotate(pad_geom, -angle, origin=(cx, cy))
        x0, y0, x1, y1 = local.bounds
        # The pads' extent in the part's own frame, square to the part (a
        # minimum rotated rectangle of a round pad turns to any angle).
        pad_box = affinity.rotate(shapely.box(x0, y0, x1, y1), angle,
                                  origin=(cx, cy))
        mid = affinity.rotate(shapely.Point(0.5 * (x0 + x1), 0.5 * (y0 + y1)),
                              angle, origin=(cx, cy))
        bx, by = mid.x, mid.y
    if body_mm is not None:
        lx, ly = body_mm
        body = shapely.box(-lx / 2, -ly / 2, lx / 2, ly / 2)
        body = affinity.rotate(body, angle, origin=(0, 0))
        body = affinity.translate(body, bx, by)
    elif pad_box is not None:
        body = pad_box
    else:
        body = shapely.Point(cx, cy).buffer(0.5)
    return body


def _placed_shapes(board, comp_index: int, mount_lid: int
                   ) -> tuple[BaseGeometry, BaseGeometry, BaseGeometry | None]:
    """A hand-placed part's ``(pads, body, exposed pad)``: its rectangle is
    the body, and the copper under it on its mounting layer its pads (each
    net's piece a pad; the largest the exposed pad when it clearly is)."""
    body = None
    for b in board.extract.component_bodies:
        if b.component_index == comp_index and len(b.outline) >= 3:
            body = shapely.Polygon([(q.x, q.y) for q in b.outline]).buffer(0)
            break
    if body is None:
        c = board.extract.pcb_components[comp_index].center
        body = shapely.Point(c.x, c.y).buffer(0.5)
    pieces: list[BaseGeometry] = []
    for (lid, _net), geom in (board.copper_shapes or {}).items():
        if lid != mount_lid or geom is None or geom.is_empty:
            continue
        cut = geom.intersection(body)
        if cut.is_empty:
            continue
        parts = list(getattr(cut, "geoms", [cut]))
        pieces.extend(g for g in parts if g.geom_type == "Polygon" and g.area > 1e-6)
    pad_geom = shapely.union_all(pieces) if pieces else shapely.Polygon()
    return pad_geom, body, exposed_pad(pieces)


def exposed_pad(pads: list[BaseGeometry]) -> BaseGeometry | None:
    """The exposed (thermal) pad among a part's pad polygons: the largest,
    when it is at least :data:`EP_AREA_RATIO` times every other's area."""
    if len(pads) < 2:
        return None
    by_area = sorted(pads, key=lambda g: g.area, reverse=True)
    if by_area[0].area >= EP_AREA_RATIO * by_area[1].area:
        return by_area[0]
    return None


#: psi_JB's board reference (JESD51-8): the foot of a lead at the middle of
#: the package's longest side, or the board there within 1 mm of the body.
#: A pad counts as that lead when it reaches into the middle
#: :data:`BOARD_REF_MID_SHARE` of the side, from :data:`BOARD_REF_INSIDE_MM`
#: inside the body's edge to :data:`BOARD_REF_OUTSIDE_MM` outside it. With no
#: such pad the board itself is read, :data:`BOARD_REF_OFFSET_MM` outside the
#: body over a disc of :data:`BOARD_REF_RADIUS_MM` (a thermocouple bead).
BOARD_REF_MID_SHARE = 0.6
BOARD_REF_INSIDE_MM = 1.0
BOARD_REF_OUTSIDE_MM = 1.5
BOARD_REF_OFFSET_MM = 0.5
BOARD_REF_RADIUS_MM = 0.25
#: Where the reference was read (:attr:`PartThermal.ref_on`).
BOARD_REF_PAD = "pad"
BOARD_REF_BOARD = "board"


def _body_sides(body: BaseGeometry) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, bool]]:
    """Each side of *body*'s rectangle as ``(start, end, unit outward
    normal, is a longest side)``; a square's four sides are all longest."""
    if body is None or body.is_empty:
        return []
    rect = body.minimum_rotated_rectangle
    if rect.geom_type != "Polygon":
        return []
    c = np.asarray(rect.exterior.coords)[:4]
    centre = c.mean(axis=0)
    sides = [(c[i], c[(i + 1) % 4]) for i in range(4)]
    lengths = np.array([float(np.hypot(*(q - p))) for p, q in sides])
    out = []
    for (p, q), ln in zip(sides, lengths, strict=True):
        away = 0.5 * (p + q) - centre
        d = float(np.hypot(*away))
        if ln <= 0 or d <= 0:
            continue
        out.append((p, q, away / d, bool(ln >= 0.98 * lengths.max())))
    return out


def board_reference_points(body: BaseGeometry) -> list[tuple[float, float]]:
    """The middle of each longest side of *body*, :data:`BOARD_REF_OFFSET_MM`
    outside it: where the board is read when no lead is there."""
    return _side_points(_body_sides(body))


def _side_points(sides) -> list[tuple[float, float]]:
    return [(float(m[0]), float(m[1])) for p, q, n, long_ in sides if long_
            for m in [0.5 * (p + q) + n * BOARD_REF_OFFSET_MM]]


def board_reference(mesh, body: BaseGeometry, pads: BaseGeometry | None = None,
                    skip: BaseGeometry | None = None
                    ) -> tuple[np.ndarray, np.ndarray, str] | None:
    """``(nodes, weights, where)`` of a part's board reference temperature
    for psi_JB, *where* :data:`BOARD_REF_PAD` or :data:`BOARD_REF_BOARD`.

    The pad nearest the middle of each longest side (the lead's foot), the
    shorter sides' when the longest have no lead there; else the board
    itself at the longest sides' middles. *skip* is a pad that is not a
    lead: the exposed pad the junction is joined to. None when it all
    misses the board."""
    sides = _body_sides(body)
    # Keep pad order. The first of two leads at the same distance wins.
    polys = shapely.get_parts(pads)
    keep = (shapely.get_type_id(polys) == shapely.GeometryType.POLYGON)
    candidates = polys[keep & ~shapely.is_empty(polys)]
    if skip is not None and len(candidates):
        covered = shapely.area(shapely.intersection(candidates, skip))
        candidates = candidates[~(covered > 0.5 * shapely.area(candidates))]
    for want_long in (True, False):
        found = []
        for p, q, n, long_ in sides:
            if long_ != want_long or not len(candidates):
                continue
            mid = 0.5 * (p + q)
            half = 0.5 * BOARD_REF_MID_SHARE * (q - p)
            a, b = mid - half, mid + half
            strip = shapely.Polygon([a - n * BOARD_REF_INSIDE_MM, b - n * BOARD_REF_INSIDE_MM,
                                     b + n * BOARD_REF_OUTSIDE_MM,
                                     a + n * BOARD_REF_OUTSIDE_MM])
            near = candidates[shapely.intersects(candidates, strip)]
            if len(near):
                at = shapely.Point(*(mid + n * BOARD_REF_OFFSET_MM))
                found.append(near[np.argmin(shapely.distance(near, at))])
        if found:
            w = area_weights(mesh, shapely.union_all(found))
            if w is not None:
                return w[0], w[1], BOARD_REF_PAD
    pts = _side_points(sides)
    if not pts:
        return None
    discs = shapely.union_all([shapely.Point(x, y).buffer(BOARD_REF_RADIUS_MM, quad_segs=8)
                               for x, y in pts])
    w = area_weights(mesh, discs)
    return None if w is None else (w[0], w[1], BOARD_REF_BOARD)


def _cached_reference(mesh, body, pads, skip):
    """Keep the foot of the chosen leads with their mesh for repeat solves."""
    from fyta.thermal.mesh import geometry_key
    key = ("reference", geometry_key(body), geometry_key(pads), geometry_key(skip))
    hit = mesh._cache.get(key)
    if hit is not None:
        return hit[0].copy(), hit[1].copy(), hit[2]
    hit = board_reference(mesh, body, pads, skip)
    if hit is not None:
        mesh._keep_region(key, (hit[0].copy(), hit[1].copy(), hit[2]))
    return hit


def nearest_node(mesh, x: float, y: float) -> int:
    xs, ys = mesh.xy.T
    if len(xs) >= 1024:
        # Any sample gives an upper bound on the distance. Use a wider
        # strip to include ties even after rounding. Keep mesh order.
        reach = 2 * np.min(np.hypot(xs[::128] - x, ys[::128] - y))
        near = np.flatnonzero((xs >= x - reach) & (xs <= x + reach))
        if len(near):
            return int(near[np.argmin(np.hypot(xs[near] - x, ys[near] - y))])
    return int(np.argmin(np.hypot(xs - x, ys - y)))


def flow_coordinates(outline: BaseGeometry, xy: np.ndarray, angle_deg: float
                     ) -> tuple[np.ndarray, np.ndarray, float, float]:
    """``(s, n, length, width)``: each point's distance along the flow from
    the board's leading edge and across it from its edge (mm), and the
    board's extent along and across the flow."""
    a = math.radians(angle_deg)
    d = np.array([math.cos(a), math.sin(a)])
    nrm = np.array([-math.sin(a), math.cos(a)])
    ring = np.asarray(outline.exterior.coords if outline.geom_type == "Polygon"
                      else shapely.convex_hull(outline).exterior.coords)
    ps, pn = ring @ d, ring @ nrm
    return (xy @ d - ps.min(), xy @ nrm - pn.min(), float(ps.max() - ps.min()),
            float(pn.max() - pn.min()))


def wake_factors(s_mm: np.ndarray, n_mm: np.ndarray, obstacles, outline: BaseGeometry,
                 angle_deg: float, factor: float, peak: float) -> np.ndarray:
    """A factor on each node's coefficient from the wakes of *obstacles*
    (``(plan outline, height mm)``): see :data:`WAKE_RECIRC_H`."""
    out = np.ones(len(s_mm))
    a = math.radians(angle_deg)
    d = np.array([math.cos(a), math.sin(a)])
    nrm = np.array([-math.sin(a), math.cos(a)])
    ring = np.asarray(outline.exterior.coords if outline.geom_type == "Polygon"
                      else shapely.convex_hull(outline).exterior.coords)
    s_off, n_off = float((ring @ d).min()), float((ring @ nrm).min())
    for geom, height in obstacles:
        if height < WAKE_MIN_H_MM or geom is None or geom.is_empty:
            continue
        pts = np.asarray(shapely.convex_hull(geom).exterior.coords)
        ps, pn = pts @ d - s_off, pts @ nrm - n_off
        across = (n_mm >= pn.min()) & (n_mm <= pn.max())
        x = s_mm - ps.max()
        rec = across & (x > 0) & (x <= WAKE_RECIRC_H * height)
        out[rec] *= factor
        dec = across & (x > WAKE_RECIRC_H * height) & (
            x <= (WAKE_RECIRC_H + WAKE_DECAY_H) * height)
        frac = 1.0 - (x[dec] - WAKE_RECIRC_H * height) / (WAKE_DECAY_H * height)
        out[dec] *= 1.0 + (peak - 1.0) * frac
    return out


def _part_body(b: BodyShape, li: int, mesh, emissivity: float, open_share: np.ndarray,
               info: BuildInfo, two_resistor: bool) -> PartBody | None:
    """The model's body for *b* on stack layer *li*: shades the board under
    it (``open_share`` set to 0 there) unless it stands clear, and joins
    the board to it across the gap unless it is a two-resistor part's case."""
    if b.outline.is_empty or b.outline.area <= 0:
        return None
    pb = PartBody(b.designator, li, top_area_mm2=b.top_area_mm2,
                  side_area_mm2=b.side_area_mm2 if b.height_known else 0.0,
                  height_mm=b.height_mm, perimeter_mm=b.perimeter_mm,
                  emissivity=emissivity, source=b.source)
    info.bodies[b.designator] = b.source
    c = b.outline.centroid
    centre = (c.x, c.y)
    nodes = mesh._cache.setdefault("air_nodes", {})
    if centre in nodes:
        pb.air_node = nodes[centre]
    else:
        pb.air_node = nearest_node(mesh, *centre)
        if len(nodes) < 1024:
            nodes[centre] = pb.air_node
    # Each triangle's share of the body (exact on any mesh), once: for the
    # air it gives its heat to and for the board it shades.
    tri, covered = mesh._sparse_shares(b.outline, dissolve=_dissolved)
    spread = _node_weights(mesh, tri, covered)
    if spread is not None:
        pb.air_nodes, pb.air_weights = spread
    if not b.height_known:
        info.bodies_no_height.append(b.designator)
    if not b.gap_assumed and b.z_bottom_mm > OPEN_GAP_MM:
        pb.bottom_area_mm2 = b.bottom_area_mm2
        info.bodies_open.append(b.designator)
        return pb
    if not len(tri):
        return pb
    open_share[tri] = np.minimum(open_share[tri], 1.0 - covered)
    # The shaded area of each node: a third of each covered triangle's
    # covered area (as mesh.node_area(covered), over the covered ones only).
    pb.shade_nodes, pb.shade_area_mm2 = _covered_nodes(
        mesh, tri, mesh.tri_area[tri] / 3.0 * covered, shade=True)
    if two_resistor:
        # theta_JB (JESD51-8) is measured with all the junction's heat to the
        # board, including what crosses from the moulding into the board
        # under it: a gap path as well would count that twice.
        return pb
    pb.gap_mm = max(b.gap_mm, MIN_GAP_MM)
    if b.gap_assumed:
        info.bodies_gap_assumed.append(b.designator)
    return pb


#: The mesh is refined within this distance (mm) of a hot part's pads and
#: body, where the heat crowds into the copper and the gradients are steep.
NEAR_HEAT_MM = 3.0
#: ... to triangles of at most this area (mm^2) ...
NEAR_HEAT_AREA_MM2 = 0.005
#: ... or larger, so the refined zones hold about this many triangles at most.
NEAR_HEAT_TRIANGLES = 100_000


def _near_heat(keep: list[BaseGeometry]) -> BaseGeometry | None:
    if not keep:
        return None
    return shapely.union_all([shapely.envelope(g) for g in keep]).buffer(
        NEAR_HEAT_MM, quad_segs=4, join_style="mitre")


def unpowered_bodies(board, parts: list[ResolvedPart], layer_ids: list[int]
                     ) -> dict[int, list[BaseGeometry]]:
    """The bodies of the fitted parts with no power (not excluded), by the
    stack layer they are mounted on (0: top, last: bottom)."""
    n_l = len(layer_ids)
    out: dict[int, list[BaseGeometry]] = {0: [], n_l - 1: []}
    if not n_l:
        return out
    comp_index = {c.designator: i for i, c in enumerate(board.extract.pcb_components)}
    pads_of = pads_by_component(board)
    for rp in parts:
        if not rp.fitted or rp.excluded or rp.dissipates:
            continue
        ci = comp_index.get(rp.designator)
        if ci is None:
            continue
        li = _mount_index(rp.side, n_l)
        try:
            _pads, body, _ep = part_shapes(board, ci, layer_ids[li], rp.body_mm, pads_of)
        except Exception:  # noqa: BLE001 - one odd footprint must not stop the run
            log.exception("Body of %s for the spread power", rp.designator)
            continue
        if body is not None and not body.is_empty and body.area > 0:
            out[li].append(body)
    return out


def spread_shares(settings: ThermalSettings, bodies: Mapping[int, list[BaseGeometry]],
                  n_layers: int) -> tuple[dict[int, float], str]:
    """The share (0..1) of the spread power each outer layer takes, and how
    it was split, in words. By part area with no part without power on
    either side: half each."""
    top, bottom = 0, n_layers - 1
    how = settings.spread_sides
    if how == SPREAD_TOP:
        shares, why = {top: 1.0}, "the top side only"
    elif how == SPREAD_BOTTOM:
        shares, why = {bottom: 1.0}, "the bottom side only"
    elif how == SPREAD_HALF:
        shares, why = {top: 0.5, bottom: 0.5}, "half on each side"
    else:
        a_top = sum(b.area for b in bodies.get(top, ()))
        a_bot = sum(b.area for b in bodies.get(bottom, ())) if bottom != top else 0.0
        if a_top + a_bot > 0:
            shares = {top: a_top / (a_top + a_bot), bottom: a_bot / (a_top + a_bot)}
            why = "split by the area of the parts with no power on each side"
        else:
            shares = {top: 0.5, bottom: 0.5}
            why = "half on each side (no parts without power to split it by)"
    if top == bottom:                       # one copper layer: all of it there
        shares = {top: 1.0}
    return {li: s for li, s in shares.items() if s > 0}, why


def spread_heat(board, parts: list[ResolvedPart], mesh, layer_ids: list[int],
                settings: ThermalSettings, info: BuildInfo) -> np.ndarray | None:
    """The spread power as heat per (layer, node) (W, shape layers x
    nodes), or None when there is none. It goes into the outer copper layer
    of each side it is on: evenly over the board (each node its lumped
    area), or over the bodies of the parts with no power, each body by its
    area. A side with no such part takes its share evenly over the board."""
    total = float(settings.spread_power_w)
    n_l = len(layer_ids)
    if total <= 0 or not n_l or mesh.n_nodes == 0:
        return None
    need = settings.spread_region == SPREAD_UNPOWERED or settings.spread_sides == SPREAD_BY_AREA
    bodies = unpowered_bodies(board, parts, layer_ids) if need else {0: [], n_l - 1: []}
    shares, why = spread_shares(settings, bodies, n_l)
    q = np.zeros((n_l, mesh.n_nodes))
    even = mesh.node_area()
    even = even / max(even.sum(), 1e-30)
    fell_back = []
    for li, share in shares.items():
        watts = total * share
        side = "top" if li == 0 else "bottom"
        w = None
        if settings.spread_region == SPREAD_UNPOWERED and bodies.get(li):
            w = np.zeros(mesh.n_nodes)
            for body in bodies[li]:
                got = area_weights(mesh, body)
                if got is not None:
                    w[got[0]] += got[1] * body.area
            w = w / w.sum() if w.sum() > 0 else None
        if w is None:
            if settings.spread_region == SPREAD_UNPOWERED:
                fell_back.append(side)
            w = even
        q[li] += watts * w
        info.spread_w[side] = info.spread_w.get(side, 0.0) + watts
    where = ("evenly over the board" if settings.spread_region != SPREAD_UNPOWERED
             else "over the bodies of the parts with no power")
    split = ", ".join(f"{w:.3g} W {side}" for side, w in info.spread_w.items())
    note = f"Spread power: {total:.4g} W {where}, {why} ({split})."
    if fell_back:
        note += (f" No part without power on the {' and '.join(fell_back)} side: its share "
                 "is spread evenly over the board.")
    info.notes.append(note)
    return q


def _node_heat(board, parts: list[ResolvedPart], mesh, layers, settings: ThermalSettings,
               info: BuildInfo, copper_heat: CopperHeat | None,
               copper_scale: float,
               tell: Callable[[str], None] | None = None) -> np.ndarray | None:
    """Heat per (layer, node) besides the parts': the spread power and the
    copper heating from FYPA, None when there is neither."""
    layer_ids = [lay.layer_id for lay in layers]
    q = spread_heat(board, parts, mesh, layer_ids, settings, info)
    if copper_heat is None or copper_scale <= 0:
        return q
    from fyta.thermal import copper_heat as ch
    if tell is not None:
        n = sum(len(la.tri_w) for la in copper_heat.layers)
        tell(f"Placing the copper heating from FYPA ({n:,} triangles, "
             f"{len(copper_heat.via_w):,} vias)…")
    got, placed = ch.place(copper_heat, mesh, layer_ids, [lay.name for lay in layers])
    info.notes.extend(ch.describe(placed, copper_scale))
    if placed.placed_w <= 0:
        return q
    got *= copper_scale
    info.copper_heat_w = placed.placed_w * copper_scale
    return got if q is None else q + got


def build_model(board, shapes: Mapping[tuple[int, str], BaseGeometry],
                parts: list[ResolvedPart], settings: ThermalSettings,
                ply_materials: Mapping[str, str] | None = None,
                progress: Callable[[str], None] | None = None,
                edits: ModelEdits | None = None,
                bodies: Mapping[str, BodyShape] | None = None,
                detail: Callable[[str], None] | None = None,
                chassis_c: float | None = None,
                check: Callable[[], None] | None = None,
                solve_next: bool = False, copper_heat: CopperHeat | None = None,
                copper_scale: float = 1.0) -> tuple[ThermalModel, BuildInfo]:
    """*progress* hears each stage; *detail*, when given, the lines under
    a stage (the model's size), which otherwise go to *progress*.
    *copper_heat*: the copper's I²R heat from a FYPA run
    (:mod:`fyta.thermal.copper_heat`), times *copper_scale*.
    *chassis_c*: the temperature of a chassis contact that gives none
    (None: the ambient; a box's wall when the board is in one).
    *check* is called between the build's steps (and between parts); it
    raises to stop the build, so Stop needn't wait for the whole model.
    *solve_next*: the model is solved next as it comes back, so the solve's
    own preparation starts here (:meth:`ThermalModel.prepare`).

    A coverage mesh's copper shares are worked out while the parts are
    placed (neither needs the other): they are waited for at the end."""
    made: list = []
    try:
        return _build_model(board, shapes, parts, settings, ply_materials, progress, edits,
                            bodies, detail, chassis_c, check, solve_next, made,
                            copper_heat, copper_scale)
    except BaseException:
        for mesh in made:               # shares still being worked out: not wanted
            mesh.abandon()
        raise


def _build_model(board, shapes: Mapping[tuple[int, str], BaseGeometry],
                 parts: list[ResolvedPart], settings: ThermalSettings,
                 ply_materials: Mapping[str, str] | None,
                 progress: Callable[[str], None] | None,
                 edits: ModelEdits | None,
                 bodies: Mapping[str, BodyShape] | None,
                 detail: Callable[[str], None] | None,
                 chassis_c: float | None,
                 check: Callable[[], None] | None,
                 solve_next: bool, made: list, copper_heat: CopperHeat | None = None,
                 copper_scale: float = 1.0) -> tuple[ThermalModel, BuildInfo]:
    def stop_point() -> None:
        if check is not None:
            check()

    def say(msg: str) -> None:
        log.info(msg)
        if progress is not None:
            progress(msg)

    def say_detail(msg: str) -> None:
        if detail is None:
            say(msg)
        else:
            log.info(msg)
            detail(msg)

    def mesh_lap(msg: str) -> None:
        say_detail(f"mesh: {msg}")
        stop_point()

    info = BuildInfo()
    ply_materials = ply_materials or {}
    stack = _stack(board, settings, ply_materials, info)
    layers, r_between, pitch = stack.layers, stack.r_between, stack.pitch
    layer_ids = [lay.layer_id for lay in layers]
    n_l = len(layers)
    outline = board_outline(board)
    by, identity = _copper_by_layer(shapes, layer_ids)
    filled = set(edits.filled_layer_ids) if edits is not None else set()
    if stack.base is not None:
        filled.add(layer_ids[stack.base])
    barrels = br.board_barrels(board, layer_ids, settings)
    if edits is not None:
        for li, lid in enumerate(layer_ids):
            if lid in edits.filled_layer_ids:
                info.notes.append(f"{layers[li].name}: solid copper over the whole board "
                                  "(scenario).")
        for x, y, drill, *rest in edits.vias:
            barrels.append(br.scenario_barrel(x, y, drill, n_l, settings,
                                              fill=str(rest[0]) if rest else ""))
        info.n_scenario_vias = len(edits.vias)
    placed_coins = place_coins(board, settings, edits, outline, info)
    # Each layer's coins: their metal is solid copper on the layers they span.
    coin_layers = [[g for _c, g, (a, b) in placed_coins if a <= li <= b] for li in range(n_l)]
    coin_union = [shapely.union_all(gs) if gs else None for gs in coin_layers]
    if placed_coins and barrels:
        # A barrel inside a coin's span is the coin's metal already.
        drop = np.zeros(len(barrels), bool)
        bx, by_ = [b.x_mm for b in barrels], [b.y_mm for b in barrels]
        tops = np.array([b.top for b in barrels])
        bottoms = np.array([b.bottom for b in barrels])
        for _c, g, (a, b) in placed_coins:
            drop |= shapely.contains_xy(g, bx, by_) & (tops >= a) & (bottoms <= b)
        info.n_coin_barrels = int(drop.sum())
        barrels = [b for b, x in zip(barrels, drop, strict=True) if not x]
    info.n_barrels = len(barrels)

    # Part geometry first: pad edges and bodies are already in the copper,
    # so they only need their nodes found after meshing. A coverage mesh
    # (a dense board) follows the hot parts' pads, bodies and heat areas
    # only, so the heat still goes in where it does.
    comp_index = {c.designator: i for i, c in enumerate(board.extract.pcb_components)}
    active = [p for p in parts if p.dissipates]
    pads_of = pads_by_component(board) if len(active) > 1 else None
    geo: dict[str, tuple[int, BaseGeometry, BaseGeometry, BaseGeometry | None]] = {}
    keep: list[BaseGeometry] = []
    for rp in active:
        ci = comp_index.get(rp.designator)
        if ci is None:
            continue
        li = _mount_index(rp.side, n_l)
        pad_geom, body, ep = part_shapes(board, ci, layer_ids[li], rp.body_mm, pads_of)
        geo[rp.designator] = (li, pad_geom, body, ep)
        keep += [g for g in (pad_geom, body) if g is not None and not g.is_empty]
        if rp.heat_margin_mm is not None:
            region = heat_region(body, rp.heat_margin_mm)
            if region is not None:
                keep.append(region)
        b = (bodies or {}).get(rp.designator)
        if b is not None and not b.outline.is_empty:
            keep.append(b.outline)
    near = _near_heat(keep)
    near_area = None
    # The mesh quality: Draft's triangles larger, Fine's smaller, both over
    # the board (the automatic size) and near the heat.
    size_scale, near_scale = quality_area(settings.mesh_quality)
    if near is not None:
        near = shapely.intersection(near, outline)
        near_area = near_scale * max(NEAR_HEAT_AREA_MM2, near.area / NEAR_HEAT_TRIANGLES)
    # The coins' outlines (and a press-fit coin's side-wall band) are
    # followed by every mesh; added after the zone near the heat is worked
    # out, which they would otherwise widen.
    coin_edges = []
    for coin, region, _span in placed_coins:
        keep.append(region)
        if coin.bond == PRESS_FIT:
            coin_edges.append(interface_band(region))
    keep.extend(coin_edges)
    say(f"Meshing the board ({n_l} layers, {len(barrels)} barrels)…")
    t_mesh = time.perf_counter()
    points = [(b.x_mm, b.y_mm) for b in barrels]
    key = _mesh_key(outline, _copper_token(by, identity), filled, layer_ids, points,
                    settings, keep, near, near_area, size_scale)
    mesh = _reused_mesh(key)
    if mesh is not None:
        say_detail("mesh: the last run's, reused (nothing it is made from has changed)")
        start_structure(mesh, n_l, stack.inner_sheets)
    else:
        def make_mesh(layers, confirm=None):
            copper = [outline if lid in filled else g
                      for lid, g in zip(layer_ids, layers, strict=True)]
            # A coin is solid metal through the layers it spans.
            copper = [c if lid in filled or u is None else shapely.union(c, u)
                      for lid, c, u in zip(layer_ids, copper, coin_union, strict=True)]
            pending = []

            def release(wait=True):
                # Keep trial progress away from the window. A cancellation
                # from a real callback must propagate without retrying.
                nonlocal confirm
                if confirm is not None and confirm(wait):
                    confirm = None
                    for msg in pending:
                        mesh_lap(msg)

            def timing(msg):
                if confirm is None:
                    mesh_lap(msg)
                else:
                    pending.append(msg)
                    release(False)

            def waiting():
                release(False)
                return confirm is not None

            return build_mesh(outline, copper, layer_ids, points,
                              max_area_mm2=settings.mesh_max_area_mm2 or None,
                              simplify_mm=settings.mesh_simplify_mm, keep=keep,
                              edges=coin_edges or None, refine=near, refine_area_mm2=near_area,
                              mode=settings.mesh_mode, area_scale=size_scale,
                              timing=timing, defer_shares=True,
                              verify_copper=release if confirm is not None else None,
                              waiting=waiting if confirm is not None else None,
                              on_triangles=lambda m: start_structure(m, n_l, stack.inner_sheets))

        mesh = _mesh_with_copper(by, identity, layer_ids, make_mesh,
                                 pads=[entry[1] for entry in geo.values()])
        made.append(mesh)
    mi = mesh.info
    say_detail(f"Mesh ({mi['mode']}): {mi['nodes']} nodes, {mi['triangles']} triangles, "
               f"{n_l * mi['nodes']} board unknowns, in {time.perf_counter() - t_mesh:.1f} s")
    info.mesh_mode = mi["mode"]
    if mi["mode"] == MODE_COVERAGE:
        info.notes.append(
            "Dense board: the mesh follows the outline, the vias and the hot parts' pads and "
            "bodies, and each triangle mixes copper and laminate by the share of its area "
            "that is copper on each layer (exact); copper narrower than a triangle "
            f"(~{math.sqrt(2 * mi['max_area_mm2']):.2g} mm) is spread over it"
            + (f" ({mi['why']})." if mi["why"] else "."))
    stop_point()
    say("Placing the parts, heatsinks and air on the mesh…")
    discs = [(b.x_mm, b.y_mm, 0.5 * b.hole_mm) for b in barrels]
    hole_spread = (_placement_weights(mesh, discs, parts, bodies, geo, settings, stop_point)
                   if made else disc_weights(mesh, discs))
    info.barrels = [b for i, b in enumerate(barrels) if mesh.points[i] >= 0]
    on_mesh = [i for i in range(len(barrels)) if mesh.points[i] >= 0]
    model_barrels = [Barrel(node=int(mesh.points[i]), top=barrels[i].top,
                            bottom=barrels[i].bottom, area_mm2=barrels[i].area_mm2,
                            label=barrels[i].label, nodes=hole_spread[i][0],
                            weights=hole_spread[i][1])
                     for i in on_mesh]
    info.notes.extend(br.summary(info.barrels))

    top_open = np.ones(mesh.n_tris)
    bottom_open = np.ones(mesh.n_tris)
    model_parts: list[PartThermal] = []
    em_case = mt.emissivities()[mt.DEFAULT_PACKAGE_EMISSIVITY].value
    model_bodies: dict[str, PartBody] = {}
    if settings.part_bodies and bodies:
        for rp in parts:
            stop_point()
            b = bodies.get(rp.designator)
            ci = comp_index.get(rp.designator)
            if b is None or ci is None or not rp.fitted or rp.excluded:
                continue
            li = _mount_index(rp.side, n_l)
            pb = _part_body(b, li, mesh, em_case, top_open if li == 0 else bottom_open, info,
                            rp.two_resistor and rp.dissipates)
            if pb is not None:
                model_bodies[rp.designator] = pb
    for rp in active:
        stop_point()
        ci = comp_index.get(rp.designator)
        if ci is None:
            info.parts_unplaced.append(rp.designator)
            continue
        li, pad_geom, body, ep = geo[rp.designator]
        margin = rp.heat_margin_mm
        if margin is not None and rp.two_resistor:
            # θJB is junction to board through the leads, balls or exposed
            # pad (JESD51-8): a packaged part's heat stays on its pads.
            info.parts_margin_ignored.append(rp.designator)
            margin = None
        use_ep = (settings.exposed_pad_path and rp.two_resistor and ep is not None
                  and rp.theta_jc_bot is not None and margin is None)
        spread: tuple[np.ndarray, np.ndarray] | None = None
        tie = False
        if margin is not None:
            # The user's heat area: the body inset by the margin, evenly.
            region = heat_region(body, margin)
            if region is None:
                from fyta import display_units as du
                info.notes.append(f"{rp.designator}: a {du.fmt_g(margin, du.LENGTH)} heat "
                                  "margin leaves no "
                                  "area inside its body; its heat goes in at its centre.")
                region = body.centroid.buffer(1e-3)
            spread = area_weights(mesh, region)
            info.parts_heat_area.append(rp.designator)
        else:
            # Through its pads (or exposed pad), each triangle taking the
            # share of the pads it covers: every pad gets its conductance to
            # the junction (a two-resistor part) or to the part's tie node
            # (any other: fem.PAD_TIE_K_PER_W) in proportion to its own area,
            # however the mesh happens to fall on it. The copper then decides
            # which pad takes how much of the heat.
            attach = ep if use_ep and ep is not None else pad_geom
            spread = None if attach.is_empty else area_weights(mesh, attach)
            tie = spread is not None and not rp.two_resistor
            if spread is None and not body.is_empty:
                # No pads on the mesh (a part placed over bare laminate, or
                # its pads too small for it): spread over its whole body.
                spread = area_weights(mesh, body)
                info.parts_no_pads.append(rp.designator)
        if spread is None:
            # Nothing on the mesh at all: the node nearest the part's centre.
            c = board.extract.pcb_components[ci].center
            node = nearest_node(mesh, c.x, c.y)
            spread = (np.array([node]), np.array([1.0]))
            info.notes.append(f"{rp.designator}: neither pads nor body on the mesh; its heat "
                              "goes in at its centre.")
        nodes, weights = spread
        pt = PartThermal(designator=rp.designator, power_w=float(rp.power_w or 0.0),
                         layer=li, nodes=nodes, weights=weights,
                         case_emissivity=em_case)
        if rp.two_resistor:
            pt.theta_jc, pt.theta_jb = rp.theta_jc, rp.theta_jb
            if use_ep:
                pt.theta_jb = rp.theta_jc_bot
                pt.board_path = BOARD_PATH_EP
                info.parts_exposed_pad.append(rp.designator)
            pt.case_area_mm2 = float(body.area)
            if rp.designator not in model_bodies:
                covered = mesh.tri_share(body)
                face_open = top_open if li == 0 else bottom_open
                np.minimum(face_open, 1.0 - covered, out=face_open)
            info.parts_two_resistor.append(rp.designator)
        elif tie:
            pt.pad_tie_k_per_w = PAD_TIE_K_PER_W
            info.parts_pad_tied.append(rp.designator)
        model_parts.append(pt)
        info.parts_modelled.append(rp.designator)

    stop_point()
    sinks = _sinks(board, parts, mesh, layer_ids, settings, model_bodies,
                   {p.designator for p in model_parts if p.theta_jc is not None
                    and p.theta_jb is not None}, top_open, bottom_open, bodies, info)
    contacts, fixed = _contacts(board, mesh, n_l, settings, top_open, bottom_open, info,
                                chassis_c)
    stop_point()

    minx, miny, maxx, maxy = outline.bounds
    if settings.orientation == "vertical":
        length = (maxy - miny) * 1e-3
        top_kind = bottom_kind = FACE_VERTICAL
    else:
        length = outline.area / max(outline.exterior.length if outline.geom_type == "Polygon"
                                    else outline.length, 1e-9) * 1e-3
        top_kind, bottom_kind = FACE_UP, FACE_DOWN
    info.face_length_m = length
    s_mm, n_mm, flow_len, flow_wid = flow_coordinates(outline, mesh.xy, settings.flow_angle_deg)
    # Each body's run along the flow (its convection in forced air,
    # PartBody.flow_s_mm).
    for des, pb in model_bodies.items():
        b = bodies.get(des) if bodies else None
        if b is None or b.outline.is_empty:
            continue
        ring = np.asarray(shapely.convex_hull(b.outline).exterior.coords)
        bs = flow_coordinates(outline, ring[:, :2], settings.flow_angle_deg)[0]
        pb.flow_s_mm = (float(bs.min()), float(bs.max()))
    info.flow_angle_deg = settings.flow_angle_deg
    info.flow_length_mm = flow_len
    forced = settings.h_mode == "forced"
    from fyta.thermal.convection import KELVIN, air_at, pressure_ratio
    p_ratio = pressure_ratio(settings.altitude_m)
    faces = []
    for kind, h_fixed, speed, channel in (
            (top_kind, settings.h_top, settings.top_speed_m_s, settings.channel_top_mm),
            (bottom_kind, settings.h_bottom, settings.bottom_speed_m_s,
             settings.channel_bottom_mm)):
        side = "bottom" if faces else "top"
        f = Face(kind=kind, h_mode=settings.h_mode, h_fixed=h_fixed, air_speed=speed,
                 length_m=flow_len * 1e-3 if forced else length,
                 emissivity=settings.emissivity, radiation=settings.radiation,
                 p_ratio=p_ratio, t_surround_c=settings.face_surround_c(side))
        g_sun = settings.sun_w_m2(side)
        if g_sun > 0:
            f.sun_w_m2 = settings.solar_absorptivity * g_sun
            f.body_sun_w_m2 = (mt.solar_absorptivities()[mt.DEFAULT_SOLAR_PACKAGE].value
                               * g_sun)
        if forced and settings.local_h:
            f.local_x_mm = s_mm
        if forced and settings.air_heating and speed > 0 and channel > 0:
            w = max(flow_wid, 1e-6) / N_TUBES
            tube = np.clip((n_mm / w).astype(np.int64), 0, N_TUBES - 1)
            a = air_at(settings.ambient_c + KELVIN, p_ratio)
            cap = a.rho * a.cp * speed * channel * 1e-3 * w * 1e-3
            f.stream = AirStream(s_mm=s_mm, tube=tube, cap_w_k=np.full(N_TUBES, cap),
                                 mix_mm=settings.air_mixing_mm, tube_w_mm=w)
        if forced and settings.wakes:
            li_face = 0 if not faces else n_l - 1
            obstacles = [(b.outline, b.z_top_mm) for des, b in (bodies or {}).items()
                         if des in model_bodies and model_bodies[des].layer == li_face]
            obstacles += [(sp.outline, sp.z0_mm + _sink_height(parts, des))
                          for des, sp in info.sink_places.items()
                          if (n_l - 1 if sp.bottom else 0) == li_face]
            if obstacles:
                f.h_factor = wake_factors(s_mm, n_mm, obstacles, outline,
                                          settings.flow_angle_deg, settings.wake_factor,
                                          settings.wake_peak)
        faces.append(f)
    coin_blocks = coin_blocks_on(mesh, placed_coins, stack, settings)
    model = ThermalModel(mesh=mesh, layers=layers, r_between=r_between, top=faces[0],
                         bottom=faces[1], barrels=model_barrels, parts=model_parts,
                         bodies=list(model_bodies.values()),
                         top_open=top_open, bottom_open=bottom_open,
                         k_copper_barrel=mt.conductors()[settings.conductor].k,
                         pitch_mm=pitch, sinks=sinks, contacts=contacts, fixed=fixed,
                         coins=coin_blocks,
                         node_heat_w=_node_heat(board, parts, mesh, layers, settings, info,
                                                copper_heat, copper_scale, say_detail),
                         inner_sheets=stack.inner_sheets, inner_kt=stack.inner_kt,
                         edge_height_mm=stack.edge_height_mm if settings.board_edges else [],
                         # A strip as tall as the board is thick lying flat;
                         # standing, the sides (most of the edge) as tall as it.
                         edge_length_m=(length if settings.orientation == "vertical"
                                        else stack.thickness_mm * 1e-3))
    if any(stack.inner_sheets):
        info.notes.append(
            "Thick laminate cut by hidden sheets (at most "
            f"{LAMINATE_SLAB_MM:g} mm slabs): "
            + ", ".join(f"{layers[k].name}–{layers[k + 1].name} {n}"
                        for k, n in enumerate(stack.inner_sheets) if n) + ".")
    if info.bodies:
        by: dict[str, int] = {}
        for src in info.bodies.values():
            by[src] = by.get(src, 0) + 1
        line = "Part bodies: " + ", ".join(f"{n} {src}" for src, n in sorted(by.items()))
        if info.bodies_gap_assumed:
            line += f"; gap under {len(info.bodies_gap_assumed)} assumed 0.1 mm"
        if info.bodies_open:
            line += f"; {len(info.bodies_open)} standing clear (open underside)"
        info.notes.append(line + ".")
    if info.parts_heat_area:
        info.notes.append("Heat spread over the body inset by a margin (the heat area): "
                          + ", ".join(info.parts_heat_area) + ".")
    if info.parts_margin_ignored:
        info.notes.append("Heat margin not used for parts with a package model (θJC and "
                          "θJB): their heat goes in through their pads, as θJB is "
                          "measured: " + ", ".join(info.parts_margin_ignored) + ".")
    if info.parts_no_pads:
        info.notes.append("No pads on the mesh, heat spread over the whole body: "
                          + ", ".join(info.parts_no_pads) + ".")
    if info.parts_pad_tied:
        tied = info.parts_pad_tied
        info.notes.append(f"No package model, pads tied by the default {PAD_TIE_K_PER_W:g} K/W "
                          "(a fallback, not a measured value): " + ", ".join(tied[:10])
                          + (f" and {len(tied) - 10} more" if len(tied) > 10 else "") + ".")
    if info.sinks:
        info.notes.append("Heatsinks: " + "; ".join(f"{d} {t}" for d, t in info.sinks.items())
                          + ".")
    if info.sinks_on_board:
        info.notes.append("Heatsinks on parts with no case model (no θJC and no body): "
                          "joined to the board under the part instead of its case: "
                          + ", ".join(info.sinks_on_board) + ".")
    if info.sinks_skipped:
        info.notes.append("Heatsinks left out: " + "; ".join(info.sinks_skipped) + ".")
    if info.contacts_missing:
        info.notes.append("Chassis contacts with no region on the board, left out: "
                          + ", ".join(info.contacts_missing) + ".")
    if solve_next and settings.air_model == "solved" and settings.air_device != "cpu":
        from fyta.cfd.coupling import preparing_board_card
        solve_next = not preparing_board_card(model, settings)
    elif (solve_next and settings.air_model == "correlations" and settings.board_device == "gpu"
          and not settings.chassis and not settings.enclosure):
        from fyta.cfd.warmup import preparing_correlation_card
        solve_next = not preparing_correlation_card(model)
    if solve_next:
        model.prepare()
    try:
        # The footprint and the board reference are read only for the
        # heat routes and the reported temperatures. Find them while
        # the solver reorders the matrix, which uses neither.
        for pt in model_parts:
            stop_point()
            _, pads, body, ep = geo[pt.designator]
            pt.footprint_nodes = mesh.footprint_nodes(body, pads)
            if pt.two_resistor:
                skip = ep if pt.board_path == BOARD_PATH_EP else None
                ref = _cached_reference(mesh, body, pads, skip)
                if ref is not None:
                    pt.ref_nodes, pt.ref_weights, pt.ref_on = ref
        say_detail(f"Model ready with {mesh.n_nodes} nodes x {n_l} layers, {len(model_parts)} heat "
            f"load(s), {len(model_barrels)} barrels"
            + (f", {settings.spread_power_w:.3g} W spread" if info.spread_w else "")
            + (f", {info.copper_heat_w:.3g} W copper heating" if info.copper_heat_w else "")
            + (f", {len(sinks)} heatsink(s)" if sinks else "")
            + (f", {len(contacts) + len(fixed)} chassis contact(s)" if contacts or fixed else "")
            + ".")
        if made:
            mesh.finish()                   # the copper shares, worked out meanwhile
            made.clear()
            mesh._build_key = key
            remember_mesh(mesh)
    except BaseException:
        ahead = mesh._cache.get("ahead")
        if ahead is not None and ahead.model is model:
            mesh._cache.pop("ahead", None)
            ahead.drop()
        raise
    return model, info


def _sink_height(parts: list[ResolvedPart], des: str) -> float:
    rp = next((p for p in parts if p.designator == des), None)
    return float(rp.heatsink.height_mm) if rp is not None and rp.heatsink is not None else 0.0


@dataclass
class SinkSpot:
    """Where a part's heatsink goes: the part, its mounting layer (stack
    index), its pads and body there, the other parts a shared sink sits on
    (with their bodies) and the sink placed (:class:`fyta.heatsinks.SinkPlacement`)."""
    rp: ResolvedPart
    li: int
    pad_geom: BaseGeometry
    body: BaseGeometry
    others: list[tuple[ResolvedPart, BaseGeometry]]
    place: Any


def sink_spots(board, parts: list[ResolvedPart], layer_ids: list[int],
               bodies: Mapping[str, BodyShape] | None, skipped: list[str],
               cache: dict | None = None) -> list[SinkSpot]:
    """Each fitted part's heatsink placed on the board: centred on the
    part's body (or on the bodies of all the parts a shared sink covers),
    its base on the tallest of them (case mount) or on the board. Sinks
    that cannot be placed are left out, with the reason added to *skipped*.
    The model build and the picture before a run both place sinks here, so
    they agree. *cache* (kept by the caller) holds placements by what they
    are made from, so an unchanged sink is not made again."""
    from fyta import heatsinks as hsm

    comps = board.extract.pcb_components
    comp_index = {c.designator: i for i, c in enumerate(comps)}
    by_des = {p.designator: p for p in parts}
    n_l = len(layer_ids)
    out: list[SinkSpot] = []
    used = set()
    for rp in parts:
        hs = rp.heatsink
        if hs is None or not rp.fitted or rp.excluded:
            continue
        probs = hs.problems()
        if probs:
            skipped.append(f"{rp.designator} ({'; '.join(probs)})")
            continue
        ci = comp_index.get(rp.designator)
        if ci is None or not n_l:
            skipped.append(f"{rp.designator} (not on the board)")
            continue
        comp = comps[ci]
        li = _mount_index(rp.side, n_l)
        bottom = li != 0
        pad_geom, body, _ep = part_shapes(board, ci, layer_ids[li], rp.body_mm)
        shape = (bodies or {}).get(rp.designator)
        # The other parts a shared sink sits on, on the same side.
        others = []
        for des in hs.mount == hsm.MOUNT_CASE and hs.also_on or []:
            orp, oci = by_des.get(des), comp_index.get(des)
            if orp is None or oci is None or not orp.fitted or orp.excluded:
                skipped.append(f"{rp.designator}'s sink on {des} (not on the board)")
                continue
            if _mount_index(orp.side, n_l) != li:
                skipped.append(f"{rp.designator}'s sink on {des} (other side)")
                continue
            _p, obody, _e = part_shapes(board, oci, layer_ids[li], orp.body_mm)
            others.append((orp, obody))
        if hs.mount == hsm.MOUNT_CASE:
            tops = [shape.z_top_mm if shape is not None and shape.height_known
                    else (rp.body_height_mm or 1.0)]
            for orp, _ob in others:
                osh = (bodies or {}).get(orp.designator)
                tops.append(osh.z_top_mm if osh is not None and osh.height_known
                            else (orp.body_height_mm or 1.0))
            z0 = max(tops)
        else:
            z0 = 0.0
        c = (shapely.union_all([body] + [ob for _r, ob in others]).centroid if others
             else body.centroid)
        key = (rp.designator, repr(hs), round(c.x, 6), round(c.y, 6),
               round(comp.rotation_deg, 6), bottom, round(z0, 6))
        place = cache.get(key) if cache is not None else None
        if place is None:
            place = hsm.place_sink(hs, rp.designator, c.x, c.y, comp.rotation_deg, bottom, z0)
        if cache is not None:
            cache[key] = place
            used.add(key)
        out.append(SinkSpot(rp, li, pad_geom, body, others, place))
    if cache is not None:
        # Only what the sinks are now: a dragged part leaves no trail.
        for k in [k for k in cache if k not in used]:
            del cache[k]
    return out


def place_sinks(board, parts: list[ResolvedPart],
                bodies: Mapping[str, BodyShape] | None = None,
                cache: dict | None = None) -> tuple[dict[str, Any], list[str]]:
    """The parts' heatsinks placed for drawing before a run, as a run would
    place them (:func:`sink_spots`): ``(designator -> SinkPlacement, the
    sinks left out and why)``."""
    layer_ids = [lay.layer_id for lay in board.stackup.copper]
    skipped: list[str] = []
    spots = sink_spots(board, parts, layer_ids, bodies, skipped, cache)
    return {s.rp.designator: s.place for s in spots}, skipped


@dataclass(frozen=True)
class _SinkAir:
    """A sink's ``SinkNode.air``: ``(g_conv, g_rad, r_base, how)`` at the
    sink, air and surround temperatures. A class, not a closure, so the
    model pickles (:mod:`fyta.solve_cache`)."""
    hs: Any
    air: Any

    def __call__(self, t_s: float, t_a: float, t_sur: float
                 ) -> tuple[float, float, float, str]:
        from fyta import heatsinks as hsm
        r = hsm.sink_conductance(self.hs, t_s, t_a, t_sur, self.air)
        return r.g_conv, r.g_rad, r.r_base, r.how


@dataclass(frozen=True)
class _SinkLinkR:
    """A sink's ``SinkLink.link``: interface and spreading resistance (C/W)
    at air conductance *g_air*. A class for pickling, as :class:`_SinkAir`."""
    hs: Any
    contact: float
    base_a: float
    k_base: float

    def __call__(self, g_air: float) -> float:
        from fyta import heatsinks as hsm
        return (hsm.interface_resistance(self.hs, self.contact)
                + hsm.spreading_resistance(self.contact, self.base_a, self.hs.base_mm,
                                           self.k_base, g_air))


def _sinks(board, parts: list[ResolvedPart], mesh, layer_ids: list[int],
           settings: ThermalSettings, model_bodies: dict[str, PartBody], two_r: set[str],
           top_open: np.ndarray, bottom_open: np.ndarray,
           bodies: Mapping[str, BodyShape] | None, info: BuildInfo) -> list[SinkNode]:
    """The parts' heatsinks as model nodes (see the module doc)."""
    from fyta import heatsinks as hsm
    from fyta.thermal.convection import pressure_ratio
    from fyta.thermal.fem import SinkLink

    out: list[SinkNode] = []
    forced = settings.h_mode == "forced"

    def case_link(rp: ResolvedPart, li: int, body, base_a: float, hs
                  ) -> tuple[str, np.ndarray, np.ndarray, float] | None:
        """``(attach, board nodes, weights, contact area)`` of a case-mounted
        sink on *rp*: its case or body node, else the board under it."""
        shape = (bodies or {}).get(rp.designator)
        case_a = shape.top_area_mm2 if shape is not None and shape.top_area_mm2 > 0             else float(body.area)
        contact = min(case_a, base_a)
        if rp.designator in model_bodies or rp.designator in two_r:
            return "case", np.zeros(0, dtype=np.int64), np.zeros(0), contact
        info.sinks_on_board.append(rp.designator)
        spread = area_weights(mesh, body)
        if spread is None:
            return None
        return "board", spread[0], spread[1], contact

    def link_fn_for(hs, contact: float, base_a: float) -> _SinkLinkR:
        return _SinkLinkR(hs, contact, base_a, hs.k_base())

    for spot in sink_spots(board, parts, layer_ids, bodies, info.sinks_skipped):
        rp, li, pad_geom, body, others, place = (spot.rp, spot.li, spot.pad_geom, spot.body,
                                                 spot.others, spot.place)
        hs = rp.heatsink
        assert hs is not None
        info.sink_places[rp.designator] = place
        speed = settings.top_speed_m_s if li == 0 else settings.bottom_speed_m_s
        air = hsm.AirState(speed_m_s=speed, forced=forced,
                           flow_to_fins_deg=settings.flow_angle_deg - place.angle_deg,
                           base_vertical=settings.orientation == "vertical",
                           p_ratio=pressure_ratio(settings.altitude_m),
                           radiation=settings.radiation)
        base_a = hs.base_area_mm2
        if hs.mount == hsm.MOUNT_BOARD:
            attach = "board"
            region = pad_geom if not pad_geom.is_empty else place.outline
            contact = float(region.area)
            spread = area_weights(mesh, region)
            nodes, weights = spread if spread is not None else (np.zeros(0, np.int64),
                                                                 np.zeros(0))
            # The sink is this part's body now; it covers the board under it.
            model_bodies.pop(rp.designator, None)
            face_open = top_open if li == 0 else bottom_open
            np.minimum(face_open, 1.0 - mesh.tri_share(place.outline), out=face_open)
        else:
            got = case_link(rp, li, body, base_a, hs)
            if got is None:
                info.sinks_skipped.append(f"{rp.designator} (nothing under it on the mesh)")
                continue
            attach, nodes, weights, contact = got
        if attach == "board" and not len(nodes):
            info.sinks_skipped.append(f"{rp.designator} (nothing under it on the mesh)")
            continue

        sn = SinkNode(rp.designator, li, _SinkAir(hs, air), link_fn_for(hs, contact, base_a),
                      attach=attach, board_nodes=nodes, board_weights=weights,
                      air_node=nearest_node(mesh, place.cx, place.cy), label=hs.label,
                      interface_r=hsm.interface_resistance(hs, contact))
        for orp, obody in others:
            got = case_link(orp, li, obody, base_a, hs)
            if got is None:
                continue
            o_attach, o_nodes, o_w, o_contact = got
            sn.extra_links.append(SinkLink(orp.designator, link_fn_for(hs, o_contact, base_a),
                                           o_attach, o_nodes, o_w,
                                           hsm.interface_resistance(hs, o_contact)))
        under = area_weights(mesh, place.outline)
        if under is not None:
            sn.air_nodes, sn.air_weights = under
        out.append(sn)
        info.sinks[rp.designator] = hs.describe()
    return out


def place_coins(board, settings: ThermalSettings, edits: ModelEdits | None,
                outline: BaseGeometry, info: BuildInfo
                ) -> list[tuple[Coin, BaseGeometry, tuple[int, int]]]:
    """The copper coins and pedestals (the settings' and the scenario's) with
    their regions on the board and their spans (stack indices): clipped to
    the outline, and none overlapping another whose span it shares (a coin
    loses what an earlier one covers; coins on different layers may stack,
    as a stepped coin). Those with no region or span are named in *info*."""
    from fyta.coins import KIND_PEDESTAL, Coin, coin_region, coin_span, load_coins
    coins = load_coins(settings)
    if edits is not None:
        coins += [Coin.from_dict(d) for d in edits.coins]
    out: list[tuple[Coin, BaseGeometry, tuple[int, int]]] = []
    for c in coins:
        try:
            region = coin_region(board, c)
        except Exception:  # noqa: BLE001 - a bad region is reported, not raised
            log.warning("Coin %s: its region could not be made.", c.name, exc_info=True)
            region = None
        span = coin_span(board, c, settings)
        if region is not None and span is not None:
            region = shapely.intersection(region, outline)
            for _o, g, (a, b) in out:
                if a <= span[1] and span[0] <= b:
                    region = shapely.difference(region, g)
        if region is None or span is None or region.is_empty or region.area <= 1e-6:
            info.coins_missing.append(c.name)
            if c.kind == KIND_PEDESTAL and span is None:
                info.pedestals_no_base.append(c.name)
            continue
        out.append((c, region, span))
        info.coin_regions.append((c.name, region, c.bond, span[0], span[1], c.kind))
    if out:
        info.notes.append(
            "Copper coins and pedestals: " + "; ".join(c.describe() for c, _g, _s in out)
            + (f" ({info.n_coin_barrels} via(s) and plated hole(s) inside them left out: "
               "the metal is there instead)." if info.n_coin_barrels else "."))
    return out


def _span_heights(stack: _Stack, a: int, b: int) -> np.ndarray:
    """(L,) the thickness (mm) of each layer's share of the board that lies
    inside the span a .. b: all of it for the layers inside, the copper and
    the half of the laminate towards the span for its ends (all of it for an
    end on a face), none outside."""
    edge = np.asarray(stack.edge_height_mm, dtype=np.float64)
    n = len(edge)
    out = np.zeros(n)
    out[a:b + 1] = edge[a:b + 1]
    if a > 0:
        out[a] = stack.layers[a].copper_t_mm + 0.5 * stack.gap_mm[a]
    if b < n - 1:
        out[b] = stack.layers[b].copper_t_mm + 0.5 * stack.gap_mm[b - 1]
    return np.minimum(out, edge)


def coin_blocks_on(mesh, placed: list[tuple[Coin, BaseGeometry, tuple[int, int]]],
                   stack: _Stack, settings: ThermalSettings | None = None) -> list[CoinBlock]:
    """Each placed coin on *mesh* (:class:`fyta.thermal.fem.CoinBlock`): its
    metal over each spanned layer's share of the board's thickness, in plane
    and through it, and a press-fit coin's side wall."""
    out = []
    edge = np.asarray(stack.edge_height_mm, dtype=np.float64)       # mm, each layer
    n = len(edge)
    for coin, region, (a, b) in placed:
        share = mesh.tri_share(region)
        tris = np.nonzero(share > 0)[0]
        if not len(tris):
            continue
        k = coin.metal(settings).k
        rows = np.arange(a, b + 1)
        h = _span_heights(stack, a, b)[rows]
        # The metal over the span's share, the laminate over the rest (a
        # span's end layer keeps the laminate on its far side).
        lam = np.array([stack.layers[li].laminate_kt for li in rows])
        sheet = k * h * 1e-3 + lam * np.clip(1.0 - h / np.maximum(edge[rows], 1e-12), 0, 1)
        band = band_sheet = None
        if coin.bond == PRESS_FIT:
            band = np.minimum(mesh.tri_share(interface_band(region))[tris], share[tris])
            # Across the band: the interface over the layer's share of the
            # side wall's height (w h / R''), in series with the band's metal.
            w_m = interface_band_mm(region) * 1e-3
            s_if = w_m * h * 1e-3 / max(coin.r_k_cm2_w * 1e-4, 1e-12)
            band_sheet = 1.0 / (1.0 / np.maximum(s_if, 1e-30) + 1.0 / np.maximum(sheet, 1e-30))
        area = mesh.node_area(share)
        nodes = np.nonzero(area > 0)[0]
        # The metal between neighbouring layers in the span, less the
        # laminate already joining them there.
        g_gap = np.zeros(max(n - 1, 0))
        for li in range(a, b):
            g_gap[li] = max(k / max(stack.pitch[li] * 1e-3, 1e-9)
                            - 1.0 / max(stack.r_between[li], 1e-12), 0.0)
        out.append(CoinBlock(coin.name, tris, share[tris], sheet, nodes, area[nodes], g_gap,
                             band=band, band_sheet=band_sheet, k=k, layers=rows))
    return out


def _contacts(board, mesh, n_l: int, settings: ThermalSettings, top_open: np.ndarray,
              bottom_open: np.ndarray, info: BuildInfo, chassis_c: float | None = None
              ) -> tuple[list[ContactNodes], list[FixedRegion]]:
    from fyta.contacts import MODE_FIXED, contact_region, load_contacts
    contacts: list[ContactNodes] = []
    fixed: list[FixedRegion] = []
    for c in load_contacts(settings):
        region = contact_region(board, c)
        # Each triangle by the share of it the contact covers (exact on any
        # mesh), so a contact's area is its own, not its triangles'.
        covered = mesh.tri_share(region) if region is not None else None
        if region is None or covered is None or not covered.any():
            info.contacts_missing.append(c.name)
            continue
        li = 0 if c.side == "top" else n_l - 1
        face_open = top_open if li == 0 else bottom_open
        np.minimum(face_open, 1.0 - covered, out=face_open)
        area = mesh.node_area(covered)
        nodes = np.nonzero(area > 0)[0]
        t_c = c.t_c if c.t_c is not None else chassis_c
        info.contact_regions.append((c.name, li, region))
        if c.mode == MODE_FIXED:
            # Held: the nodes inside the region or on its edge (a node of a
            # triangle that only grazes it is not clamped to its temperature);
            # failing any, the nodes it touches.
            on = shapely.contains_xy(region.buffer(1e-6), mesh.xy[nodes, 0], mesh.xy[nodes, 1])
            held = nodes[on] if on.any() else nodes
            fixed.append(FixedRegion(c.name, li, held,
                                     t_c if t_c is not None else settings.ambient_c))
        else:
            contacts.append(ContactNodes(c.name, li, nodes, area[nodes], c.h_w_m2k, t_c))
    return contacts, fixed
