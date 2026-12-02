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
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import numpy as np
import shapely
from shapely.geometry.base import BaseGeometry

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


@dataclass
class ThermalMesh:
    """``xy`` (N, 2) node positions in mm; ``tris`` (M, 3) node indices,
    counter-clockwise; ``copper[l, e]`` is 1.0 where layer ``l`` has copper
    over triangle ``e`` (layers in :attr:`layer_ids` order); ``points`` the
    node index of each requested point (``-1`` if it fell off the board)."""
    xy: np.ndarray
    tris: np.ndarray
    copper: np.ndarray
    layer_ids: list[int]
    points: np.ndarray
    info: dict = field(default_factory=dict)

    @property
    def n_nodes(self) -> int:
        return len(self.xy)

    @property
    def n_tris(self) -> int:
        return len(self.tris)

    @property
    def tri_area(self) -> np.ndarray:
        p = self.xy[self.tris]
        return 0.5 * ((p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1])
                      - (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1]))

    @property
    def centroids(self) -> np.ndarray:
        return self.xy[self.tris].mean(axis=1)

    def node_area(self, tri_weight: np.ndarray | None = None) -> np.ndarray:
        """Lumped area of each node (mm^2): a third of each touching
        triangle's area, optionally weighted per triangle (0..1)."""
        a = self.tri_area / 3.0
        if tri_weight is not None:
            a = a * tri_weight
        out = np.zeros(self.n_nodes)
        for k in range(3):
            np.add.at(out, self.tris[:, k], a)
        return out

    def tris_in(self, geom: BaseGeometry | None) -> np.ndarray:
        """Boolean mask of the triangles whose centroid lies in *geom*."""
        if geom is None or geom.is_empty:
            return np.zeros(self.n_tris, dtype=bool)
        c = self.centroids
        return shapely.contains_xy(geom, c[:, 0], c[:, 1])


def _segments(lines: BaseGeometry) -> np.ndarray:
    """(K, 2, 2) segment endpoints of a (multi)linestring."""
    out = []
    for part in shapely.get_parts(lines):
        c = shapely.get_coordinates(part)
        if len(c) >= 2:
            out.append(np.stack([c[:-1], c[1:]], axis=1))
    return np.concatenate(out) if out else np.zeros((0, 2, 2))


def _clean(geom: BaseGeometry, outline: BaseGeometry, simplify_mm: float) -> BaseGeometry:
    if geom is None or geom.is_empty:
        return shapely.Polygon()
    g = geom if geom.is_valid else shapely.make_valid(geom)
    g = shapely.intersection(g, outline)
    if simplify_mm > 0:
        g = shapely.simplify(g, simplify_mm, preserve_topology=True)
    g = shapely.set_precision(g, GRID_MM)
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
               min_angle_deg: float = MIN_ANGLE_DEG) -> ThermalMesh:
    """Mesh *outline* conforming to each layer's copper (see module doc)."""
    import triangle

    if outline is None or outline.is_empty or outline.area <= 0:
        raise ValueError("the board outline is empty")
    outline = shapely.set_precision(
        outline if outline.is_valid else shapely.make_valid(outline), GRID_MM)
    outline = shapely.union_all([p for p in shapely.get_parts(outline)
                                 if p.geom_type in ("Polygon", "MultiPolygon")])
    copper = [_clean(g, outline, simplify_mm) for g in layer_copper]
    edges = [shapely.boundary(outline)] + [shapely.boundary(c) for c in copper if not c.is_empty]
    noded = shapely.union_all(edges, grid_size=GRID_MM)
    pts = np.asarray(points if points else np.zeros((0, 2)), dtype=np.float64).reshape(-1, 2)
    if len(pts):
        # A point on an edge must split it (else Triangle splits the edge with
        # a second vertex of its own there): snapping inserts it as a vertex.
        on_grid = np.round(pts / GRID_MM) * GRID_MM
        noded = shapely.snap(noded, shapely.MultiPoint(on_grid), 2 * GRID_MM)
    seg = _segments(noded)
    seg = seg[np.hypot(*(seg[:, 1] - seg[:, 0]).T) > 0.5 * GRID_MM]
    key = np.round(seg.reshape(-1, 2) / GRID_MM).astype(np.int64)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    verts = uniq.astype(np.float64) * GRID_MM
    segs = inv.reshape(-1, 2)
    segs = segs[segs[:, 0] != segs[:, 1]]
    segs = np.unique(np.sort(segs, axis=1), axis=0)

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

    holes = []
    for poly in shapely.get_parts(outline):
        for ring in poly.interiors:
            rp = shapely.Polygon(ring).representative_point()
            holes.append((rp.x, rp.y))
    if max_area_mm2 is None:
        max_area_mm2 = default_max_area(outline)
    tri_in: dict = {"vertices": verts, "segments": segs.astype(np.int32)}
    if holes:
        tri_in["holes"] = np.asarray(holes)
    opts = f"pq{min_angle_deg:g}a{max_area_mm2:.6g}"
    out = triangle.triangulate(tri_in, opts)
    xy = np.asarray(out["vertices"], dtype=np.float64)
    tris = np.asarray(out["triangles"], dtype=np.int64)
    # Drop vertices no triangle uses (eaten with a hole).
    used = np.zeros(len(xy), dtype=bool)
    used[tris.ravel()] = True
    remap = np.cumsum(used) - 1
    xy = xy[used]
    tris = remap[tris]
    # Each requested point's node: the nearest one, which is the point itself
    # (it was a vertex), also when Triangle split an edge at it.
    if len(pts):
        from scipy.spatial import KDTree
        d, j = KDTree(xy).query(pts)
        extra_idx = np.where((extra_idx >= 0) & (d < 10 * GRID_MM), j, -1).astype(np.int64)
    # Counter-clockwise.
    p = xy[tris]
    det = ((p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1])
           - (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1]))
    flip = det < 0
    tris[flip] = tris[flip][:, [0, 2, 1]]
    mesh = ThermalMesh(xy=xy, tris=tris, copper=np.zeros((len(copper), len(tris))),
                       layer_ids=list(layer_ids), points=extra_idx)
    c = mesh.centroids
    for li, g in enumerate(copper):
        if not g.is_empty:
            mesh.copper[li] = shapely.contains_xy(g, c[:, 0], c[:, 1]).astype(np.float64)
    min_edge = _min_edge(xy, tris)
    mesh.info = {"nodes": len(xy), "triangles": len(tris), "max_area_mm2": max_area_mm2,
                 "simplify_mm": simplify_mm, "min_edge_mm": min_edge,
                 "copper_fraction": [float((mesh.copper[i] * mesh.tri_area).sum()
                                           / max(mesh.tri_area.sum(), 1e-30))
                                     for i in range(len(copper))]}
    log.info("Thermal mesh: %d nodes, %d triangles (max area %.3g mm^2, "
             "smallest edge %.3g mm)", len(xy), len(tris), max_area_mm2, min_edge)
    return mesh


def _min_edge(xy: np.ndarray, tris: np.ndarray) -> float:
    if not len(tris):
        return math.nan
    p = xy[tris]
    e = np.concatenate([p[:, 1] - p[:, 0], p[:, 2] - p[:, 1], p[:, 0] - p[:, 2]])
    return float(np.hypot(e[:, 0], e[:, 1]).min())
