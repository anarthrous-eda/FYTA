"""One triangle mesh for the whole board, shared by every layer.

The mesh covers the board outline (cut-outs left out) and conforms to the
edges of every copper layer's copper, so each triangle is either all copper
or all bare laminate on each layer; a 0.2 mm trace is a band of triangles of
its own width, which keeps its own temperature (the limit of FYPA's raster
grid, where a narrow trace reads its cell's average). Using the same nodes on
every layer makes the vertical coupling between layers node-to-node.

Built with Shewchuk's Triangle (the ``triangle`` package, as FYPA's mesher):
the outline and copper edges are noded into a planar straight-line graph
with shapely, snapped to :data:`GRID_MM`, and meshed with a minimum angle
and a maximum triangle area. Points that must be nodes (via centres, so a
barrel lands on a node of every layer it joins) are added as vertices.

What it leaves out: copper edges are simplified by ``simplify_mm`` (default
:data:`DEFAULT_SIMPLIFY_MM`) before meshing, so arcs become chords that close.

**Near the heat** (*refine*, the zone round the hot parts) the triangles are
kept small by seeding vertices on a fine lattice (:func:`_seeds`): the
gradients are steepest where the heat crowds into the copper, and a mesh
sized for the whole board left theta_JA of the JEDEC test board's packages
up to 8 % low there.

**Dense boards (coverage mesh).** Following every edge stops paying on a
board with many layers of fine copper: with thousands of vias, every
plane's antipads, every trace and the near misses between layers' edges
make a mesh of millions of triangles (tens of millions of unknowns over
the layers) that takes minutes to mesh and cannot be solved in any
useful time. When the copper
has more than :data:`MAX_CONFORMING_VERTICES` edge vertices (or a
conforming mesh comes out over :data:`MAX_CONFORMING_TRIANGLES`), the mesh
instead follows only the outline, the via centres and the edges in *keep*
(the hot parts' pads and bodies, where the heat goes in), at the size of
:data:`DENSE_TARGET_TRIANGLES` triangles, and each triangle carries the
exact share of its area that is copper on each layer (``copper[l, e]``
between 0 and 1): an area-weighted mix of copper and laminate, as FYPA's
raster cells. A trace narrower than a triangle is then spread over it,
which keeps its conductance along it but lets heat across it too.
``mode`` forces one or the other (:data:`MODE_CONFORMING`,
:data:`MODE_COVERAGE`).
"""
from __future__ import annotations

import logging
import math
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import shapely
from shapely.geometry.base import BaseGeometry

from fyta.geometry.deep_stack import simplify

log = logging.getLogger(__name__)

#: Coordinates are snapped to this grid (mm) before noding: 1 um, the grid
#: FYPA's copper union already snaps to (no finer detail exists).
GRID_MM = 1e-3
#: Copper edges are simplified by this much (mm) before meshing.
DEFAULT_SIMPLIFY_MM = 0.01
#: Triangle's minimum-angle quality bound, degrees.
MIN_ANGLE_DEG = 25.0
#: Triangles aimed for when no maximum size is given.
DEFAULT_TARGET_TRIANGLES = 30_000

MODE_AUTO = "auto"
MODE_CONFORMING = "conforming"
MODE_COVERAGE = "coverage"
MESH_MODES = (MODE_AUTO, MODE_CONFORMING, MODE_COVERAGE)
#: Above this many copper-edge vertices (all layers, after simplifying) the
#: automatic mode meshes by coverage. The example boards have a few thousand.
MAX_CONFORMING_VERTICES = 40_000
#: A conforming mesh with more triangles than this is meshed again by coverage.
MAX_CONFORMING_TRIANGLES = 600_000
#: Triangles aimed for by a coverage mesh when no maximum size is given.
DENSE_TARGET_TRIANGLES = 40_000

QUALITY_DRAFT = "draft"
QUALITY_STANDARD = "standard"
QUALITY_FINE = "fine"
MESH_QUALITIES = (QUALITY_DRAFT, QUALITY_STANDARD, QUALITY_FINE)
#: Mesh quality: how many times Standard's area a triangle may be, for
#: (the automatic largest triangle, the triangles near the heat). Draft is
#: for quick runs while a design is being set up, Fine for checking that an
#: answer no longer moves with the mesh. The size near the heat is what an
#: answer depends on (the size over the rest of the board hardly at all),
#: so Draft gives up little there and much elsewhere; docs/validation.md
#: (Mesh quality) has what each costs and gives.
QUALITY_AREA = {QUALITY_DRAFT: (8.0, 2.0), QUALITY_STANDARD: (1.0, 1.0),
                QUALITY_FINE: (0.5, 0.5)}


def quality_area(quality: str) -> tuple[float, float]:
    """*quality*'s area factors (:data:`QUALITY_AREA`); Standard's for a
    name not known."""
    return QUALITY_AREA.get(quality, QUALITY_AREA[QUALITY_STANDARD])


@dataclass
class ThermalMesh:
    """``xy`` (N, 2) node positions in mm; ``tris`` (M, 3) node indices,
    counter-clockwise; ``copper[l, e]`` is the share (0..1) of triangle
    ``e`` that layer ``l`` has copper over, 0 or 1 on a conforming mesh
    (layers in :attr:`layer_ids` order); ``points`` the
    node index of each requested point (``-1`` if it fell off the board)."""
    xy: np.ndarray
    tris: np.ndarray
    copper: np.ndarray
    layer_ids: list[int]
    points: np.ndarray
    info: dict = field(default_factory=dict)
    #: Hashes of the raw copper and of the remaining mesher inputs.
    _build_key: tuple[bytes, bytes] | None = field(
        default=None, init=False, repr=False, compare=False)

    @property
    def n_nodes(self) -> int:
        return len(self.xy)

    @property
    def n_tris(self) -> int:
        return len(self.tris)

    #: Per-triangle arrays worked out once (the mesh does not change).
    _cache: dict = field(default_factory=dict, repr=False, compare=False)
    #: ``(finish, abandon)`` while the copper shares are still being worked
    #: out (``build_mesh(defer_shares=True)``); None once they are in.
    _pending: Any = field(default=None, repr=False, compare=False)

    def sparse_weights(self, budget: int = 2 * 1024**2) -> dict:
        """Small entries worth keeping with a saved mesh. Each is keyed
        by the full region or hole geometry. Budget the arrays and some
        allowance for their records, and leave out all matrix caches."""
        kept = {}
        for key, value in self._cache.copy().items():
            if not isinstance(key, tuple) or not key:
                continue
            if key[0] in ("share", "footprint"):
                size = 256 + sum(a.nbytes for a in value)
            elif key[0] == "discs":
                size = 256 * (1 + len(value))
                if size <= budget:
                    size += sum(i.nbytes + w.nbytes for i, w in value if i is not None)
            else:
                continue
            if size <= budget:
                kept[key] = value
                budget -= size
                if key[0] in ("share", "footprint"):
                    kept["share_kept"] = kept.get("share_kept", 0) + len(value[0])
        return kept

    def finish(self) -> None:
        """Wait for the copper shares still being worked out and put them
        in (:attr:`copper`, the copper fractions in :attr:`info`); nothing
        to do on a mesh that has them. What the work raised is raised here."""
        job, self._pending = self._pending, None
        if job is not None:
            job[0]()

    def abandon(self) -> None:
        """Stop waiting for shares still being worked out (a build stopped):
        the mesh is then of no use."""
        job, self._pending = self._pending, None
        if job is not None:
            job[1]()

    @property
    def tri_area(self) -> np.ndarray:
        a = self._cache.get("area")
        if a is None:
            p, q, r = _corners(self.xy, self.tris)
            a = 0.5 * _determinant(q - p, r - p)
            a.flags.writeable = False
            self._cache["area"] = a
        return a

    @property
    def centroids(self) -> np.ndarray:
        c = self._cache.get("centroids")
        if c is None:
            p, q, r = _corners(self.xy, self.tris)
            c = ((p + q + r) / 3.0 if p.dtype == np.float64
                 else np.stack((p, q, r), axis=1).mean(axis=1))
            c.flags.writeable = False
            self._cache["centroids"] = c
        return c

    def tri_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """``(lo, hi)``: each triangle's bounding box corners, (M, 2) each."""
        b = self._cache.get("bounds")
        if b is None:
            b = _triangle_bounds(self.xy, self.tris)
            for a in b:
                a.flags.writeable = False
            self._cache["bounds"] = b
        return b

    def tri_polygons(self) -> np.ndarray:
        """The triangles as shapely polygons."""
        p = self._cache.get("polys")
        if p is None:
            p = shapely.polygons(self.xy[self.tris])
            self._cache["polys"] = p
        return p

    def tris_near(self, bounds: tuple[float, float, float, float]) -> np.ndarray:
        """Indices of the triangles whose box meets *bounds* (x0, y0, x1, y1)."""
        x0, y0, x1, y1 = bounds
        lo, hi = self.tri_bounds()
        return np.nonzero((hi[:, 0] >= x0) & (lo[:, 0] <= x1)
                          & (hi[:, 1] >= y0) & (lo[:, 1] <= y1))[0]

    def node_area(self, tri_weight: np.ndarray | None = None) -> np.ndarray:
        """Lumped area of each node (mm^2): a third of each touching
        triangle's area, optionally weighted per triangle (0..1)."""
        if tri_weight is None and "node_area" in self._cache:
            return self._cache["node_area"].copy()
        a = self.tri_area / 3.0
        tris = self.tris
        if tri_weight is not None:
            # A part body's weights are nothing on all but a few triangles:
            # only those are summed (the same sums, in the same order; it
            # runs once per body).
            on = np.nonzero(tri_weight)[0]
            if 4 * len(on) < len(a):
                a, tris = a[on] * tri_weight[on], tris[on]
            else:
                a = a * tri_weight
        # bincount, not np.add.at: the same sums, several times faster.
        areas = np.bincount(tris.ravel(), weights=np.repeat(a, 3),
                            minlength=self.n_nodes).astype(np.float64, copy=False)
        if tri_weight is None:
            # The unweighted areas are fixed by the mesh. Callers may still
            # modify their own array as they attach a surface or add heat.
            self._cache["node_area"] = areas.copy()
        return areas

    def tri_share(self, geom: BaseGeometry | None) -> np.ndarray:
        """The share (0..1) of each triangle that lies in *geom*, exactly
        (:func:`coverage`): whether or not the mesh follows its edges."""
        out = np.zeros(self.n_tris)
        indices, shares = self._sparse_shares(geom)
        out[indices] = shares
        return out

    def _sparse_shares(self, geom, *, dissolve=None, workers=8):
        """Triangle numbers in mesh order and their non-zero area shares.
        A pad region may need its overlap removed. Key the ordered raw
        geometry first so reopening a mesh can skip this union too."""
        if geom is None or geom.is_empty:
            return np.empty(0, dtype=np.intp), np.empty(0)
        key = ("share", geometry_key(geom), dissolve is not None)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        if dissolve is not None:
            geom = dissolve(geom)
            if geom is None:
                return np.empty(0, dtype=np.intp), np.empty(0)
        cand = self.tris_near(geom.bounds)
        if len(cand):
            lo, hi = self.tri_bounds()
            values = _mesh_coverage(self.xy, self.tris[cand], self.tri_area[cand],
                                    lo[cand], hi[cand], geom, workers)
            nz = values != 0
            hit = cand[nz], values[nz]
        else:
            hit = cand, np.empty(0)
        self._keep_region(key, hit)
        return hit

    def _keep_region(self, key, arrays) -> None:
        kept = self._cache.get("share_kept", 0) + len(arrays[0])
        if kept <= _SHARE_KEPT_MAX:
            self._cache[key] = arrays
            self._cache["share_kept"] = kept

    def footprint_nodes(self, body: BaseGeometry, pads: BaseGeometry) -> np.ndarray:
        """Nodes under a part or its pads, with the 1 µm edge allowance
        used to report heat routes. Keep them by both outlines so editing
        power does not rebuild a many-leaded part's buffered footprint."""
        key = ("footprint", geometry_key(body), geometry_key(pads))
        hit = self._cache.get(key)
        if hit is not None:
            return hit[0].copy()
        foot = body.union(pads) if not pads.is_empty else body
        foot = foot.buffer(1e-3)
        x0, y0, x1, y1 = foot.bounds
        x, y = self.xy.T
        nearby = np.nonzero((x >= x0) & (x <= x1) & (y >= y0) & (y <= y1))[0]
        inside = shapely.contains_xy(foot, x[nearby], y[nearby])
        nodes = nearby[inside]
        self._keep_region(key, (nodes.copy(),))
        return nodes

    def tris_in(self, geom: BaseGeometry | None) -> np.ndarray:
        """Boolean mask of the triangles whose centroid lies in *geom*."""
        out = np.zeros(self.n_tris, dtype=bool)
        if geom is None or geom.is_empty:
            return out
        cand = self.tris_near(geom.bounds)
        c = self.centroids[cand]
        out[cand] = shapely.contains_xy(geom, c[:, 0], c[:, 1])
        return out


def _corners(xy: np.ndarray, tris: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    p, q, r = (np.take(xy, i, axis=0) for i in tris.T)
    return p, q, r


def _determinant(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return u[:, 0] * v[:, 1] - v[:, 0] * u[:, 1]


def _triangle_bounds(xy: np.ndarray, tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Elementwise operations over the mesh avoid two short reductions
    # per triangle (hundreds of thousands on a refined board).
    p, q, r = _corners(xy, tris)
    return np.minimum(np.minimum(p, q), r), np.maximum(np.maximum(p, q), r)


def _segments(lines: BaseGeometry) -> np.ndarray:
    """(K, 2, 2) segment endpoints of a (multi)linestring."""
    c, part = shapely.get_coordinates(shapely.get_parts(lines), return_index=True)
    start = np.nonzero(part[1:] == part[:-1])[0]
    return np.stack((c[start], c[start + 1]), axis=1)


def _clean(geom: BaseGeometry, outline: BaseGeometry, simplify_mm: float) -> BaseGeometry:
    if geom is None or geom.is_empty:
        return shapely.Polygon()
    g = geom if geom.is_valid else shapely.make_valid(geom)
    g = shapely.intersection(g, outline)
    if simplify_mm > 0:
        g = simplify(g, simplify_mm)
    g = shapely.set_precision(g, GRID_MM)
    if g.geom_type in ("Polygon", "MultiPolygon") and g.is_valid:
        # Already one valid area (set_precision's output): its parts neither
        # overlap nor share an edge, so a union only re-nodes them (the same
        # vertices and area; it was two thirds of this step).
        return g
    polys = [p for p in shapely.get_parts(g) if p.geom_type in ("Polygon", "MultiPolygon")]
    if not polys:
        return shapely.Polygon()
    return shapely.union_all(polys)


def default_max_area(outline: BaseGeometry, target: int = DEFAULT_TARGET_TRIANGLES) -> float:
    """Largest triangle area (mm^2) so a plain outline gets about *target*
    triangles; fine copper adds more."""
    return max(outline.area / max(target, 1), 1e-4)


def build_mesh(outline: BaseGeometry, layer_copper: list[BaseGeometry],
               layer_ids: list[int], points: list[tuple[float, float]] | None = None,
               *, max_area_mm2: float | None = None,
               simplify_mm: float = DEFAULT_SIMPLIFY_MM,
               min_angle_deg: float = MIN_ANGLE_DEG,
               keep: list[BaseGeometry] | None = None,
               edges: list[BaseGeometry] | None = None,
               refine: BaseGeometry | None = None,
               refine_area_mm2: float | None = None,
               mode: str = MODE_AUTO, area_scale: float = 1.0,
               timing: Callable[[str], None] | None = None,
               defer_shares: bool = False,
               on_triangles: Callable[[ThermalMesh], None] | None = None,
               verify_copper: Callable[[], None] | None = None,
               waiting: Callable[[], bool] | None = None) -> ThermalMesh:
    """Mesh *outline* conforming to each layer's copper, or by coverage on a
    dense board (see module doc). *keep*: edges a coverage mesh follows too.
    *edges*: outlines every mesh follows, conforming or by coverage (a
    press-fit coin's side-wall band, whose inner edge is no copper edge).
    *refine*: where the triangles are no larger than *refine_area_mm2*
    (seeded on a lattice; :func:`_seeds`), for the steep gradients near the
    heat. *area_scale*: the automatic largest triangle is this many times
    its usual area (the mesh quality; a *max_area_mm2* given is used as it
    is). *timing* hears how long each step took. *defer_shares*: a coverage
    mesh comes back as soon as it is triangulated, its copper shares still
    being worked out (on the worker processes, or on threads): the caller
    goes on with what needs only the triangles and calls
    :meth:`ThermalMesh.finish` before anything reads the shares.
    *on_triangles* can start work on the nodes and triangles before the
    per-layer copper is known, for both kinds of mesh. *verify_copper*
    checks provisional input before passing the edges to Triangle.
    *waiting* says whether the original union is still outstanding."""
    clock = _Clock(timing)
    if outline is None or outline.is_empty or outline.area <= 0:
        raise ValueError("the board outline is empty")
    outline = mesh_outline(outline)
    # Copper cleaned ahead in worker processes, where there is some.
    o_key = outline_key(outline)
    ahead = [_CLEANED.get((id(g), o_key, float(simplify_mm))) for g in layer_copper]
    ahead = [a[1] if a is not None and a[0] is g else None
             for a, g in zip(ahead, layer_copper, strict=True)]
    # Each thread its own geometry objects: GEOS caches on a geometry as it
    # works, so one shared between threads is not safe.
    jobs = [(g, shapely.set_precision(outline, GRID_MM)) for g, a in zip(layer_copper, ahead,
                                                                          strict=True)
            if a is None]
    done = iter(each_layer(lambda j: _clean(j[0], j[1], simplify_mm), jobs))
    copper = [a if a is not None else next(done) for a in ahead]
    clock.lap("copper cleaned")
    n_vertices = int(sum(shapely.get_num_coordinates(c) for c in copper))
    pts = np.asarray(points if points else np.zeros((0, 2)), dtype=np.float64).reshape(-1, 2)
    if mode not in MESH_MODES:
        mode = MODE_AUTO
    why = ""
    conform = mode == MODE_CONFORMING or (
        mode == MODE_AUTO and n_vertices <= MAX_CONFORMING_VERTICES)
    if mode == MODE_AUTO and not conform:
        why = (f"{n_vertices} copper edge vertices, over {MAX_CONFORMING_VERTICES}")
    xy = tris = extra_idx = spare = None
    coverage_area = (max_area_mm2 if max_area_mm2 is not None
                     else default_max_area(outline, DENSE_TARGET_TRIANGLES) * area_scale)

    always = []
    for part in edges or []:
        g = _clean(part, outline, simplify_mm)
        if not g.is_empty:
            always.append(shapely.boundary(g))

    def coverage_graph():
        boundaries = [shapely.boundary(outline), *always]
        for part in keep or []:
            g = _clean(part, outline, simplify_mm)
            if not g.is_empty:
                boundaries.append(shapely.boundary(g))
        return _graph(outline, boundaries, pts, coverage_area, min_angle_deg,
                      refine, refine_area_mm2)

    if conform:
        area = (max_area_mm2 if max_area_mm2 is not None
                else default_max_area(outline) * area_scale)
        lines = [shapely.boundary(outline), *always] + [shapely.boundary(c) for c in copper
                                                        if not c.is_empty]
        graph = _graph(outline, lines, pts, area, min_angle_deg, refine, refine_area_mm2)
        # The coverage graph depends only on the original board and the
        # part outlines. Prepare its edges during the wait for a large
        # copper union. The actual triangle count still decides the mesh.
        if (mode == MODE_AUTO and n_vertices >= MAX_CONFORMING_VERTICES // 2
                and verify_copper is not None and waiting is not None and waiting()):
            try:
                spare = coverage_graph()
            except Exception as e:  # noqa: BLE001 - retry only if needed
                log.debug("No spare coverage graph (%s).", e)
        xy, tris, extra_idx = _triangulate(graph, clock, verify_copper)
        del graph
        verify_copper = None
        if mode == MODE_AUTO and len(tris) > MAX_CONFORMING_TRIANGLES:
            why = (f"a conforming mesh came out at {len(tris)} triangles, over "
                   f"{MAX_CONFORMING_TRIANGLES}")
            log.info("Thermal mesh: %s; meshing by copper coverage instead.", why)
            xy = tris = extra_idx = None  # Release these before meshing again.
            conform = False
    pool = None
    try:
        if not conform:
            area = coverage_area
            # A large job's copper shares go to worker processes, started
            # now so they are ready by the time the mesh is.
            n_est = outline.area / max(area, 1e-12)
            pool = _share_pool(sum(1 for g in copper if not g.is_empty), n_est)
            xy, tris, extra_idx = _triangulate(spare or coverage_graph(), clock, verify_copper)
        assert xy is not None and tris is not None and extra_idx is not None
        mesh = ThermalMesh(xy=xy, tris=tris, copper=np.zeros((len(copper), len(tris))),
                           layer_ids=list(layer_ids), points=extra_idx)
        min_edge = _finish_triangles(mesh, pts, conform)
        xy, tris = mesh.xy, mesh.tris
        mesh.info = {"nodes": len(xy), "triangles": len(tris), "max_area_mm2": area,
                     "simplify_mm": simplify_mm, "min_edge_mm": min_edge,
                     "mode": MODE_CONFORMING if conform else MODE_COVERAGE,
                     "copper_vertices": n_vertices, "why": why}
        log.info("Thermal mesh (%s): %d nodes, %d triangles (max area %.3g mm^2, "
                 "smallest edge %.3g mm)", mesh.info["mode"], len(xy), len(tris), area, min_edge)
        drop_handed_pool()                # a conforming mesh had no use for it
        _CLEANED.clear()
        if on_triangles is not None:
            on_triangles(mesh)
    except BaseException:
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)
        raise

    def fractions() -> None:
        total = max(mesh.tri_area.sum(), 1e-30)
        mesh.info["copper_fraction"] = [float((mesh.copper[i] * mesh.tri_area).sum() / total)
                                        for i in range(len(copper))]

    if conform:
        c = mesh.centroids
        _conforming_shares(mesh.copper, c, copper)
        clock.lap("copper share of each triangle")
        fractions()
        return mesh
    a = mesh.tri_area
    state = {"abandoned": False}

    def work() -> tuple[list | None, float]:
        t0 = time.perf_counter()
        shares = (_shares_in_processes(pool, xy, tris, a, copper, lambda: state["abandoned"])
                  if pool is not None else None)
        if shares is None and not state["abandoned"]:
            lo, hi = mesh.tri_bounds()
            workers = max(1, (os.cpu_count() or 1) // max(1, len(copper)))
            shares = each_layer(lambda g: None if g.is_empty else
                                _mesh_coverage(xy, tris, a, lo, hi, g, workers), copper)
        return shares, time.perf_counter() - t0

    def put(shares: list) -> None:
        for li, share in enumerate(shares):
            if share is not None:
                mesh.copper[li] = share
        fractions()

    if not defer_shares:
        put(work()[0] or [])
        clock.lap("copper share of each triangle")
        return mesh
    from concurrent.futures import ThreadPoolExecutor
    runner = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fyta-shares")
    job = runner.submit(work)
    runner.shutdown(wait=False)

    def finish() -> None:
        shares, took = job.result()
        if shares is None:
            raise RuntimeError("the copper shares were abandoned")
        put(shares)
        msg = f"copper share of each triangle: {took:.1f} s (alongside the placing)"
        log.debug("Thermal mesh: %s", msg)
        if timing is not None:
            timing(msg)

    def abandon() -> None:
        state["abandoned"] = True
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)

    mesh._pending = (finish, abandon)
    return mesh


def each_layer(fn: Callable, items: list) -> list:
    """``[fn(x) for x in items]`` on threads: shapely's array functions
    release the GIL, so the layers' geometry work runs side by side."""
    if len(items) < 2:
        return [fn(x) for x in items]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=min(len(items), os.cpu_count() or 1)) as ex:
        return list(ex.map(fn, items))


def _conforming_shares(out: np.ndarray, centres: np.ndarray, copper: list) -> None:
    """Test the centroid of each triangle on each layer. On a large board
    with few layers split a layer too, one independent geometry per job."""
    rows = [i for i, g in enumerate(copper) if not g.is_empty]
    chunks = max(1, min(len(centres) // 60_000, (os.cpu_count() or 1) // max(len(rows), 1)))
    cuts = np.linspace(0, len(centres), chunks + 1, dtype=np.int64)
    jobs = []
    for li in rows:
        blob = shapely.to_wkb(copper[li])
        jobs.extend((li, blob, s, e) for s, e in zip(cuts[:-1], cuts[1:], strict=True))

    def fill(job):
        li, blob, start, end = job
        x, y = centres[start:end].T
        out[li, start:end] = shapely.contains_xy(shapely.from_wkb(blob), x, y)

    each_layer(fill, jobs)


#: A coverage mesh's copper shares go to worker processes when there are
#: at least this many (triangle, layer) pairs, counting the triangles the
#: size alone asks for (refinement near the heat adds more): about 1.3 s a
#: layer on a 160 000 triangle mesh, and GEOS's intersections scale poorly
#: over threads (about 4.5x on 12), over processes nearly fully (12 layers:
#: 5.1 s on threads, 2.7 s on processes, the same values).
#: ``$FYTA_MESH_WORKERS`` 0 or 1 keeps them on threads.
PROCESS_SHARES_MIN = 300_000


def _share_workers(n_layers: int) -> int:
    """How many worker processes: ``$FYTA_MESH_WORKERS`` when set; else, in
    FYTA itself (``FYTA.py``, the CLI and the viewer, or the frozen build),
    one a layer up to the cores less one. A script using FYTA as a library
    gets threads unless it asks: spawned workers import its main module
    again, which runs whatever it does outside ``if __name__ == "__main__"``."""
    import sys
    env = os.environ.get("FYTA_MESH_WORKERS")
    if env is not None:
        try:
            return max(0, min(int(env), n_layers))
        except ValueError:
            return 0
    main = getattr(sys.modules.get("__main__"), "__file__", "") or ""
    if not (getattr(sys, "frozen", False) or os.path.basename(main).lower() == "fyta.py"):
        return 0
    return min(n_layers, max((os.cpu_count() or 1) - 1, 1), 16)


def _warm() -> bool:
    return True


def start_pool(workers: int):
    """A spawn process pool of *workers*, each starting at once; None when it
    cannot be made."""
    try:
        import concurrent.futures
        import multiprocessing
        pool = concurrent.futures.ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("spawn"))
        for _ in range(workers):
            pool.submit(_warm)
        return pool
    except Exception as e:  # noqa: BLE001 - threads do it instead
        log.info("Thermal mesh: no worker processes (%s).", e)
        return None


#: A pool already started for this run (:func:`hand_over_pool`), which the
#: copper shares take instead of starting their own.
_HANDED_POOL: list = []


def hand_over_pool(pool) -> None:
    """Give the copper shares a pool already running (and warm)."""
    drop_handed_pool()
    _HANDED_POOL.append(pool)


def drop_handed_pool() -> None:
    while _HANDED_POOL:
        _HANDED_POOL.pop().shutdown(wait=False, cancel_futures=True)


def geometry_key(geom: BaseGeometry | None) -> bytes:
    """Ordered coordinates, structure and precision. A saved mesh must
    still be recognisable in another process."""
    import hashlib
    if geom is None:
        return b"none"
    h = hashlib.blake2b(shapely.to_wkb(geom, include_srid=True), digest_size=20)
    h.update(np.float64(shapely.get_precision(geom)).tobytes())
    return h.digest()


def outline_key(outline: BaseGeometry) -> bytes:
    """Outline used to check copper cleaned by a worker."""
    return geometry_key(outline)


#: Copper cleaned ahead (in worker processes, :func:`fyta.thermal.build.
#: prefetch_copper`): ``(id of the layer's copper, outline key, simplify)``
#: -> ``(that copper, kept alive so its id stays its own, the cleaned)``.
_CLEANED: dict = {}


def keep_cleaned(raw: BaseGeometry, outline: BaseGeometry, simplify_mm: float,
                 cleaned: BaseGeometry) -> None:
    _CLEANED[(id(raw), outline_key(outline), float(simplify_mm))] = (raw, cleaned)


def mesh_outline(outline: BaseGeometry) -> BaseGeometry:
    """The outline as :func:`build_mesh` uses it: valid, on the grid, its
    areas only."""
    outline = shapely.set_precision(
        outline if outline.is_valid else shapely.make_valid(outline), GRID_MM)
    return shapely.union_all([p for p in shapely.get_parts(outline)
                              if p.geom_type in ("Polygon", "MultiPolygon")])


def _union_clean_task(wkbs: list[bytes], grid: float, outline_wkb: bytes,
                      simplify_mm: float) -> tuple[bytes, bytes]:
    """One layer's nets unioned, then cleaned for the mesh, in a worker
    process: the same calls as :func:`fyta.thermal.build.layer_copper` and
    :func:`build_mesh` make (WKB both ways)."""
    parts = [shapely.from_wkb(w) for w in wkbs]
    union = shapely.union_all(parts, grid_size=grid) if parts else shapely.Polygon()
    outline = shapely.set_precision(shapely.from_wkb(outline_wkb), GRID_MM)
    # The union through WKB first, as the parent will have it.
    union = shapely.from_wkb(shapely.to_wkb(union))
    return shapely.to_wkb(union), shapely.to_wkb(_clean(union, outline, simplify_mm))


def _share_pool(n_layers: int, n_tris_est: float):
    """A spawn process pool for :func:`_shares_in_processes`, its workers
    starting at once, or None (a small job, or one worker)."""
    handed = _HANDED_POOL.pop() if _HANDED_POOL else None
    workers = _share_workers(n_layers)
    if workers <= 1 or n_layers * n_tris_est < PROCESS_SHARES_MIN:
        if handed is not None:
            handed.shutdown(wait=False, cancel_futures=True)
        return None
    pool = handed if handed is not None else start_pool(workers)
    if pool is not None:
        log.info("Thermal mesh: copper shares on worker processes (%s).",
                 "the run's, already started" if handed is not None else f"{workers}")
    return pool


def _share_task(xy: np.ndarray, tris: np.ndarray, tri_area: np.ndarray,
                wkb: bytes) -> np.ndarray:
    """One layer's copper share of each triangle, in a worker process: the
    same :func:`coverage` on the same values as the threads' (bit for bit)."""
    lo, hi = _triangle_bounds(xy, tris)
    return _mesh_coverage(xy, tris, tri_area, lo, hi, shapely.from_wkb(wkb), workers=1)


def _shares_in_processes(pool, xy: np.ndarray, tris: np.ndarray, tri_area: np.ndarray,
                         copper: list[BaseGeometry],
                         abandoned: Callable[[], bool] | None = None) -> list | None:
    """Each layer's copper shares from *pool* (largest layers first), or None
    when the pool fails (the caller then uses threads) or was shut down
    because the shares are no longer wanted (*abandoned* says so)."""
    try:
        order = sorted(range(len(copper)),
                       key=lambda i: -int(shapely.get_num_coordinates(copper[i])))
        futures = {i: pool.submit(_share_task, xy, tris, tri_area, shapely.to_wkb(copper[i]))
                   for i in order if not copper[i].is_empty}
        out: list = [None] * len(copper)
        for i, fut in futures.items():
            out[i] = fut.result()
        return out
    except Exception as e:  # noqa: BLE001 - any pool failure: threads
        if abandoned is not None and abandoned():
            return None
        log.warning("Thermal mesh: worker processes failed (%s: %s); using threads.",
                    type(e).__name__, e)
        return None
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


class _Clock:
    """Reports the time each step took to *say* (and the log at debug)."""

    def __init__(self, say: Callable[[str], None] | None) -> None:
        self.say = say
        self.t = time.perf_counter()

    def lap(self, what: str) -> None:
        now = time.perf_counter()
        msg = f"{what}: {now - self.t:.1f} s"
        log.debug("Thermal mesh: %s", msg)
        if self.say is not None:
            self.say(msg)
        self.t = now


def _seeds(zone: BaseGeometry, outline: BaseGeometry, noded: BaseGeometry,
           area_mm2: float) -> np.ndarray:
    """Vertices on a triangular lattice over *zone* (inside the outline) whose
    triangles have *area_mm2*: Triangle meshes through them, so the zone's
    triangles are that small and grow smoothly away from it. Seeds closer
    than half a spacing to an edge are left out (they would make slivers
    against it); the edge's own refinement fills in there."""
    zone = shapely.intersection(zone, outline)
    if zone.is_empty or area_mm2 <= 0:
        return np.zeros((0, 2))
    h = math.sqrt(4.0 * area_mm2 / math.sqrt(3.0))
    x0, y0, x1, y1 = zone.bounds
    ys = np.arange(y0 + 0.5 * h, y1, h * math.sqrt(3.0) / 2.0)
    xs = np.arange(x0 + 0.5 * h, x1, h)
    if not len(xs) or not len(ys):
        return np.zeros((0, 2))
    gx, gy = np.meshgrid(xs, ys)
    gx = gx + (np.arange(len(ys))[:, None] % 2) * 0.5 * h
    p = np.column_stack([gx.ravel(), gy.ravel()])
    shapely.prepare(zone)
    p = p[shapely.contains_xy(zone, p[:, 0], p[:, 1])]
    if len(p):
        # Prepared: tens of thousands of seeds against every copper edge of
        # the board took 1.5 s unprepared, 0.05 s prepared (the same answer).
        shapely.prepare(noded)
        near = shapely.dwithin(noded, shapely.points(p), 0.5 * h)
        p = p[~near]
    return np.round(p / GRID_MM) * GRID_MM


def _nearby(points: np.ndarray, queries: np.ndarray, radius: float,
            *, indices: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Distances to the nearest points within *radius* (infinity outside),
    and the point numbers when *indices* is set.

    For a few vias, searching narrow x strips is cheaper than importing
    scipy.spatial and building a KDTree. Leave large searches and exact
    ties between candidate nodes to the tree, as before.
    """
    order = np.argsort(points[:, 0])
    x = points[order, 0]
    # A wider strip keeps the cut-off unambiguous even after rounding.
    left = np.searchsorted(x, queries[:, 0] - 2 * radius)
    right = np.searchsorted(x, queries[:, 0] + 2 * radius, side="right")
    count = right - left
    n_pairs = int(count.sum())
    if n_pairs <= 500_000:
        row = np.repeat(np.arange(len(queries)), count)
        slot = np.arange(n_pairs) + np.repeat(right - np.cumsum(count), count)
        col = order[slot]
        dx, dy = (points[col] - queries[row]).T
        d = np.sqrt(dx * dx + dy * dy)
        best = np.full(len(queries), np.inf)
        nearest = np.full(len(queries), -1, np.int64)
        np.minimum.at(best, row, d)
        best[best > radius] = np.inf
        if not indices:
            return best, nearest
        hit = d == best[row]
        rows = row[hit]
        if not np.any(rows[1:] == rows[:-1]):
            nearest[rows] = col[hit]
            return best, nearest
    from scipy.spatial import KDTree
    best, nearest = KDTree(points).query(queries)
    outside = best > radius
    best[outside], nearest[outside] = np.inf, -1
    return best, nearest


def _unique_pairs(keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distinct integer pairs in x then y order, and their inverse map.
    Sorting two integer columns directly keeps the vertex order used
    by Triangle without converting each pair to a structured record."""
    order = np.lexsort((keys[:, 1], keys[:, 0]))
    pairs = keys[order]
    first = np.ones(len(pairs), dtype=bool)
    first[1:] = ((pairs[1:, 0] != pairs[:-1, 0]) | (pairs[1:, 1] != pairs[:-1, 1]))
    inverse = np.empty_like(order)
    inverse[order] = np.cumsum(first) - 1
    return pairs[first], inverse


def _graph(outline: BaseGeometry, edges: list[BaseGeometry], pts: np.ndarray,
           max_area_mm2: float, min_angle_deg: float,
           refine: BaseGeometry | None, refine_area_mm2: float | None):
    """Node *edges* into a planar straight-line graph with *pts* as extra
    vertices and seeds over *refine*."""
    noded = shapely.union_all(edges, grid_size=GRID_MM)
    if len(pts):
        # A point on an edge must split it (else Triangle splits the edge with
        # a second vertex of its own there): snapping inserts it as a vertex.
        on_grid = np.round(pts / GRID_MM) * GRID_MM
        noded = shapely.snap(noded, shapely.MultiPoint(on_grid), 2 * GRID_MM)
    seg = _segments(noded)
    seg = seg[np.hypot(*(seg[:, 1] - seg[:, 0]).T) > 0.5 * GRID_MM]
    key = np.round(seg.reshape(-1, 2) / GRID_MM).astype(np.int64)
    uniq, inv = _unique_pairs(key)
    verts = uniq.astype(np.float64) * GRID_MM
    segs = inv.reshape(-1, 2)
    segs = segs[segs[:, 0] != segs[:, 1]]
    segs, _ = _unique_pairs(np.sort(segs, axis=1))

    extra_idx = np.full(len(pts), -1, dtype=np.int64)
    if len(pts):
        inside = shapely.intersects_xy(outline, pts[:, 0], pts[:, 1])
        pk = np.round(pts / GRID_MM).astype(np.int64)
        # Points that coincide with an edge vertex reuse it.
        lookup = {tuple(k): i for i, k in enumerate(uniq)}
        new_pts: list[np.ndarray] = []
        new_keys: dict[tuple[int, int], int] = {}
        for i in np.nonzero(inside)[0]:
            k = (int(pk[i, 0]), int(pk[i, 1]))
            if k in lookup:
                extra_idx[i] = lookup[k]
            elif k in new_keys:
                extra_idx[i] = new_keys[k]
            else:
                new_keys[k] = len(verts) + len(new_pts)
                extra_idx[i] = new_keys[k]
                new_pts.append(np.array(k, dtype=np.float64) * GRID_MM)
        if new_pts:
            verts = np.vstack([verts, np.array(new_pts)])
    n_seeds = 0
    if (refine is not None and not refine.is_empty and refine_area_mm2
            and refine_area_mm2 < max_area_mm2):
        seeds = _seeds(refine, outline, noded, refine_area_mm2)
        if len(pts) and len(seeds):
            # Not on top of a requested point.
            h = math.sqrt(4.0 * refine_area_mm2 / math.sqrt(3.0))
            d, _ = _nearby(pts, seeds, 0.5 * h)
            seeds = seeds[d > 0.5 * h]
        if len(seeds):
            verts = np.vstack([verts, seeds])
            n_seeds = len(seeds)
    holes = []
    for poly in shapely.get_parts(outline):
        for ring in poly.interiors:
            rp = shapely.Polygon(ring).representative_point()
            holes.append((rp.x, rp.y))
    tri_in: dict = {"vertices": verts, "segments": segs.astype(np.int32)}
    if holes:
        tri_in["holes"] = np.asarray(holes)
    opts = f"pq{min_angle_deg:g}a{max_area_mm2:.6g}"
    return tri_in, opts, extra_idx, n_seeds


def _triangulate(graph, clock: _Clock, verify_copper: Callable[[], None] | None
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import triangle

    if verify_copper is not None:
        verify_copper()
    tri_in, opts, extra_idx, n_seeds = graph
    clock.lap(f"edges noded ({len(tri_in['segments'])} segments, {n_seeds} refinement seeds)")
    out = triangle.triangulate(tri_in, opts)
    xy = np.asarray(out["vertices"], dtype=np.float64)
    tris = out["triangles"]
    clock.lap(f"triangulated ({len(tris)} triangles)")
    return xy, tris, extra_idx


def _finish_triangles(mesh: ThermalMesh, pts: np.ndarray, conform: bool) -> float:
    """Number and orient the chosen triangles and return the shortest edge.
    Use the same three corners for orientation, area, length and (on
    conforming meshes) the centroid used to classify the copper."""
    xy, tris = mesh.xy, mesh.tris
    # Drop vertices no triangle uses (eaten with a hole).
    used = np.zeros(len(xy), dtype=bool)
    used[tris.ravel()] = True
    if used.all():
        mesh.tris = np.asarray(tris, dtype=np.int64)
    else:
        mesh.xy = xy[used]
        mesh.tris = (np.cumsum(used, dtype=np.int64) - 1)[tris]
    # Each requested point's node: the nearest one, which is the point itself
    # (it was a vertex), also when Triangle split an edge at it.
    if len(pts):
        d, j = _nearby(mesh.xy, pts, 10 * GRID_MM, indices=True)
        mesh.points = np.where((mesh.points >= 0) & (d < 10 * GRID_MM), j, -1).astype(np.int64)
    # Counter-clockwise.
    p, q, r = _corners(mesh.xy, mesh.tris)
    u, v = q - p, r - p
    det = _determinant(u, v)
    flip = det < 0
    if flip.any():
        mesh.tris[flip] = mesh.tris[flip][:, [0, 2, 1]]
        q[flip], r[flip] = r[flip], q[flip]
        det[flip] *= -1
    det *= 0.5
    det.flags.writeable = False
    mesh._cache["area"] = det
    if conform:
        c = (p + q + r) / 3.0
        c.flags.writeable = False
        mesh._cache["centroids"] = c
    if not len(tris):
        return math.nan
    return float(np.minimum.reduce([np.hypot(*edge.T).min() for edge in (u, v, r - q)]))


#: The most triangle shares and footprint nodes kept on a mesh.
_SHARE_KEPT_MAX = 5_000_000

#: A coverage piece is split until it has at most this many vertices.
_PIECE_VERTICES = 64


def _pieces(geom: BaseGeometry, box: tuple[float, float, float, float],
            out: list[tuple[BaseGeometry, BaseGeometry]], depth: int = 0) -> None:
    """Cut *geom* (already inside *box*) into small pieces on a quadtree:
    appends ``(box polygon, piece)``; the boxes tile the plane."""
    if geom.is_empty:
        return
    x0, y0, x1, y1 = box
    if shapely.get_num_coordinates(geom) <= _PIECE_VERTICES or depth >= 16:
        out.append((shapely.box(x0, y0, x1, y1), geom))
        return
    xm, ym = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    for q in ((x0, y0, xm, ym), (xm, y0, x1, ym), (x0, ym, xm, y1), (xm, ym, x1, y1)):
        part = shapely.intersection(geom, shapely.box(*q))
        _pieces(part, q, out, depth + 1)


def _overlap_candidates(lo: np.ndarray, hi: np.ndarray, start: np.ndarray,
                        end: np.ndarray) -> np.ndarray:
    """Indices of boxes ``(lo, hi)`` that might meet any box ``(start, end)``.

    Include contacts on an edge. For many boxes use a coarse grid to reject
    only definite misses. Two overlapping boxes must cover at least one
    common grid cell, regardless of the resolution. GEOS then tests the
    actual polygons, so grid size has no effect on the answer.
    """
    if not len(start):
        return np.empty(0, dtype=np.int64)
    if len(lo) < 200:
        return np.arange(len(lo))
    if len(start) <= 8:
        # A rectangular body, or a simple footprint.
        near = np.zeros(len(lo), dtype=bool)
        for (x0, y0), (x1, y1) in zip(start, end, strict=True):
            near |= ((hi[:, 0] >= x0) & (lo[:, 0] <= x1)
                     & (hi[:, 1] >= y0) & (lo[:, 1] <= y1))
        return np.nonzero(near)[0]

    n = min(1024, math.isqrt(len(lo)))
    origin = lo.min(axis=0)
    scale = (n - 1) / np.maximum(hi.max(axis=0) - origin, 1e-15)

    def cell(xy):
        return np.clip((xy - origin) * scale, 0, n - 1).astype(np.int32).T + 1

    # Two-dimensional difference array. Four corner updates mark each
    # box, including arbitrarily long segments.
    grid = np.zeros((n + 2, n + 2), dtype=np.int32)
    x0, y0 = cell(start)
    x1, y1 = cell(end) + 1
    np.add.at(grid, (x0, y0), 1)
    np.add.at(grid, (x0, y1), -1)
    np.add.at(grid, (x1, y0), -1)
    np.add.at(grid, (x1, y1), 1)
    np.cumsum(grid, axis=1, out=grid)
    np.cumsum(grid, axis=0, out=grid)
    # Summed-area table of occupied cells, bounded by n*n. Each triangle
    # then takes just four reads, even when it spans many cells.
    np.minimum(grid, 1, out=grid)
    np.cumsum(grid, axis=1, out=grid)
    np.cumsum(grid, axis=0, out=grid)
    x0, y0 = cell(lo) - 1
    x1, y1 = cell(hi)
    count = grid[x1, y1] + grid[x0, y0] - grid[x0, y1] - grid[x1, y0]
    return np.nonzero(count)[0]


def _mesh_coverage(xy: np.ndarray, tris: np.ndarray, area: np.ndarray, lo: np.ndarray,
                   hi: np.ndarray, geom: BaseGeometry, workers: int = 8) -> np.ndarray:
    """As :func:`coverage`, creating polygons for boundary candidates only."""
    geom = shapely.set_precision(geom, 0.0)
    boundary = shapely.boundary(geom)
    seg = _segments(boundary)
    if not len(seg):
        return coverage(shapely.polygons(xy[tris]), area, geom)
    pick = _overlap_candidates(lo, hi, np.minimum(seg[:, 0], seg[:, 1]),
                               np.maximum(seg[:, 0], seg[:, 1]))
    out = np.empty(len(tris))
    whole = np.ones(len(tris), dtype=bool)
    if len(pick):
        polys = shapely.polygons(xy[tris[pick]])
        # With many short edges the same triangle can meet several.
        # Ask the whole boundary once per triangle. A few long edges
        # against many triangles still favour the triangle index.
        if len(pick) <= 8 * len(seg):
            shapely.prepare(boundary)
            cut = np.flatnonzero(shapely.intersects(boundary, polys))
        else:
            cut = _cut(polys, seg)
        if len(cut):
            rows = pick[cut]
            whole[rows] = False
            out[rows] = _clipped(polys[cut], area[rows], geom, workers)
    # The rest lie wholly inside or outside. Any vertex says which, so
    # test only the distinct vertices still needed by those triangles.
    first = tris[whole, 0]
    if len(first) * 32 < len(xy):
        # Small pad on a large board. Only sort the local vertices.
        vertices, at = np.unique(first, return_inverse=True)
        x, y = xy[vertices].T
        out[whole] = shapely.contains_xy(geom, x, y)[at]
    else:
        # A mark per node gives the same sorted vertices without sorting.
        marks = np.zeros(len(xy), bool)
        marks[first] = True
        vertices = np.flatnonzero(marks)
        x, y = xy[vertices].T
        marks[vertices] = shapely.contains_xy(geom, x, y)
        out[whole] = marks[first]
    return out


def _cut(polys: np.ndarray, seg: np.ndarray) -> np.ndarray:
    """Triangle indices meeting at least one boundary segment."""
    tree = shapely.STRtree(polys)
    hit = tree.query(shapely.linestrings(seg), predicate="intersects")[1]
    return np.unique(hit)


def coverage(polys: np.ndarray, tri_area: np.ndarray, geom: BaseGeometry) -> np.ndarray:
    """The share (0..1) of each triangle in *polys* that lies in *geom*,
    exactly: a triangle the boundary does not cross is wholly in or out (its
    centroid says which); one it crosses is intersected with the pieces of
    *geom* it overlaps (:func:`_pieces`)."""
    # Floating precision: a geometry keeps the grid it was snapped to, and
    # overlays with it would snap the triangles' corners to that grid too.
    geom = shapely.set_precision(geom, 0.0)
    c = shapely.centroid(polys)
    out = shapely.contains_xy(geom, shapely.get_x(c), shapely.get_y(c)).astype(np.float64)
    seg = _segments(shapely.boundary(geom))
    if not len(seg):
        return out
    cut = _cut(polys, seg)
    if len(cut):
        out[cut] = _clipped(polys[cut], tri_area[cut], geom, workers=1)
    return out


#: Enough intersections per thread to cover its setup and geometry copies.
_CLIP_BATCH = 250


def _clipped(polys: np.ndarray, tri_area: np.ndarray, geom: BaseGeometry,
             workers: int) -> np.ndarray:
    """Shares of the triangles the boundary touches or crosses."""
    x0, y0, x1, y1 = shapely.total_bounds(polys)
    pad = 1e-3
    pieces: list[tuple[BaseGeometry, BaseGeometry]] = []
    box = (x0 - pad, y0 - pad, x1 + pad, y1 + pad)
    gx0, gy0, gx1, gy1 = geom.bounds
    near = (geom if gx0 >= box[0] and gy0 >= box[1] and gx1 <= box[2] and gy1 <= box[3]
            else shapely.intersection(geom, shapely.box(*box)))
    # Each polygon of it on its own: one small enough is a piece already,
    # in its own bounding box (a layer's or a part's hundreds of pads and
    # islands); only a large one is cut up. The pieces of a dissolved
    # geometry never overlap, and each lies in its box: the areas are as
    # exact as before, without clipping the whole geometry box by box.
    parts = shapely.get_parts(near)
    parts = parts[shapely.area(parts) > 0]
    n_coord = shapely.get_num_coordinates(parts)
    small = parts[n_coord <= _PIECE_VERTICES]
    pieces.extend(zip(shapely.envelope(small), small, strict=True))
    for part in parts[n_coord > _PIECE_VERTICES]:
        _pieces(part, part.bounds, pieces)
    if not pieces:
        return np.zeros(len(polys))
    boxes = np.array([b for b, _ in pieces])
    geoms = np.array([g for _, g in pieces])
    ti, pi = shapely.STRtree(boxes).query(polys, predicate="intersects")
    if len(ti) >= 2 * _CLIP_BATCH:
        # A mesh edge often lies on a pad edge. A mere touch along
        # a bounding box has zero area. Preserve the remaining pair order.
        x0, y0, x1, y1 = shapely.bounds(polys).T
        a0, b0, a1, b1 = shapely.bounds(geoms).T
        use = ((x0[ti] < a1[pi]) & (x1[ti] > a0[pi])
               & (y0[ti] < b1[pi]) & (y1[ti] > b0[pi]))
        ti, pi = ti[use], pi[use]
    inter = _intersection_areas(polys, geoms, ti, pi, workers)
    got = np.zeros(len(polys))
    np.add.at(got, ti, inter)
    return np.clip(got / np.maximum(tri_area, 1e-30), 0.0, 1.0)


def _intersection_areas(polys: np.ndarray, geoms: np.ndarray, ti: np.ndarray,
                        pi: np.ndarray, workers: int) -> np.ndarray:
    """Clip large batches in parallel. Keep each triangle on one thread
    and give each thread its own copies of the pieces (GEOS caches on
    them). Results are returned in query order for the area sum."""
    workers = min(workers, os.cpu_count() or 1, 8, len(ti) // _CLIP_BATCH)
    if workers < 2 or np.any(ti[1:] < ti[:-1]):
        return shapely.area(shapely.intersection(polys[ti], geoms[pi]))
    from concurrent.futures import ThreadPoolExecutor
    wkbs = shapely.to_wkb(geoms)
    cuts = np.searchsorted(ti, np.linspace(0, len(polys), workers + 1, dtype=np.int64))

    def work(start, end):
        ids, indices = np.unique(pi[start:end], return_inverse=True)
        pieces = shapely.from_wkb(wkbs[ids])
        return shapely.area(shapely.intersection(polys[ti[start:end]], pieces[indices]))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return np.concatenate(list(pool.map(work, cuts[:-1], cuts[1:])))
