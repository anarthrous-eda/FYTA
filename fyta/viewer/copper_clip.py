"""A thermal field cut to a layer's exact copper, for the Copper only view.

No Qt here. On a coverage mesh the thermal triangles do not follow the
copper, so keeping or dropping whole triangles gives saw-tooth edges. Here
each thermal triangle the copper only partly covers is intersected with the
copper (on the mesher's quadtree pieces, :func:`fyta.thermal.mesh._pieces`)
and the result triangulated; each piece's corners carry their place in the
thermal triangle, so any node field is drawn on the pieces exactly as the
thermal mesh draws it.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

#: A triangle at least this share copper is kept whole.
FULL_SHARE = 1.0 - 1e-6
#: Pieces smaller than this (mm^2) are dropped.
MIN_AREA = 1e-10
#: A quadtree piece is split until it has at most this many vertices.
_PIECE_VERTICES = 200


@dataclass
class ClippedField:
    """Triangle soup: corner ``i`` is at ``xy[i]`` and reads a node field
    ``v`` as ``(v[nodes[i]] * weights[i]).sum()``."""
    xy: np.ndarray          # (3k, 2) float64
    nodes: np.ndarray       # (3k, 3) int64
    weights: np.ndarray     # (3k, 3) float64

    @property
    def tris(self) -> np.ndarray:
        return np.arange(len(self.xy), dtype=np.int64).reshape(-1, 3)

    def values(self, node_values: np.ndarray) -> np.ndarray:
        v = np.asarray(node_values, float)
        return (v[self.nodes] * self.weights).sum(axis=1)


def _cross(ax, ay, bx, by):
    return ax * by - ay * bx


def _bary(pts: np.ndarray, tri: np.ndarray) -> np.ndarray:
    """Barycentric weights ``(n, 3)`` of *pts* ``(n, 2)`` in *tri* ``(n, 3, 2)``."""
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    v0, v1, v2 = b - a, c - a, pts - a
    den = _cross(v0[:, 0], v0[:, 1], v1[:, 0], v1[:, 1])
    den = np.where(np.abs(den) > 1e-300, den, 1.0)
    w1 = _cross(v2[:, 0], v2[:, 1], v1[:, 0], v1[:, 1]) / den
    w2 = _cross(v0[:, 0], v0[:, 1], v2[:, 0], v2[:, 1]) / den
    w = np.clip(np.stack([1.0 - w1 - w2, w1, w2], axis=-1), 0.0, 1.0)
    return w / np.maximum(w.sum(axis=-1, keepdims=True), 1e-300)


def _rect_pieces(geom, box: tuple[float, float, float, float], out: list,
                 depth: int = 0) -> None:
    """Cut *geom* (already inside *box*) into small pieces on a quadtree,
    appending ``(box polygon, piece)``: as :func:`fyta.thermal.mesh._pieces`,
    by rectangle clipping (much quicker than a full overlay, and the
    pieces are only drawn)."""
    import shapely

    if geom.is_empty:
        return
    x0, y0, x1, y1 = box
    if shapely.get_num_coordinates(geom) <= _PIECE_VERTICES or depth >= 16:
        out.append((shapely.box(x0, y0, x1, y1), geom))
        return
    xm, ym = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    for q in ((x0, y0, xm, ym), (xm, y0, x1, ym), (x0, ym, xm, y1), (xm, ym, x1, y1)):
        _rect_pieces(shapely.clip_by_rect(geom, *q), q, out, depth + 1)


def _cut(xy: np.ndarray, tris: np.ndarray, tri_ids: np.ndarray, pieces: np.ndarray
         ) -> tuple[np.ndarray, np.ndarray]:
    """Thermal triangles *tri_ids* each intersected with its copper piece
    and triangulated: ``(m, 3, 2)`` triangles and each one's thermal triangle."""
    import shapely

    polys = shapely.polygons(xy[tris[tri_ids]])
    inter = shapely.intersection(polys, pieces)
    # Polygons only (a touch leaves lines and points).
    parts, src = shapely.get_parts(inter, return_index=True)
    ok = shapely.get_type_id(parts) == 3
    parts, src = shapely.set_precision(parts[ok], 0.0), src[ok]
    tri_g, tri_src = shapely.get_parts(shapely.constrained_delaunay_triangles(parts),
                                       return_index=True)
    if not len(tri_g):
        return np.zeros((0, 3, 2)), np.zeros(0, np.int64)
    t3 = shapely.get_coordinates(shapely.get_exterior_ring(tri_g)).reshape(-1, 4, 2)[:, :3]
    a2 = np.abs(_cross(t3[:, 1, 0] - t3[:, 0, 0], t3[:, 1, 1] - t3[:, 0, 1],
                       t3[:, 2, 0] - t3[:, 0, 0], t3[:, 2, 1] - t3[:, 0, 1]))
    big = a2 > 2.0 * MIN_AREA
    return t3[big], tri_ids[src[tri_src[big]]]


def clip_field(xy: np.ndarray, tris: np.ndarray, share: np.ndarray,
               copper) -> ClippedField:
    """The thermal mesh (*xy*, *tris*, each triangle's copper *share*) cut
    to *copper*, one layer's exact copper (a shapely geometry, or None)."""
    import shapely

    xy = np.asarray(xy, float)
    tris = np.asarray(tris, np.int64)
    share = np.asarray(share, float)
    full = share >= FULL_SHARE
    soup_xy = [xy[tris[full]].reshape(-1, 2)]
    soup_nodes = [np.repeat(tris[full], 3, axis=0)]
    soup_w = [np.tile(np.eye(3), (int(full.sum()), 1))]

    part = np.flatnonzero((share > 0.0) & ~full)
    if len(part) and copper is not None and not copper.is_empty:
        geom = shapely.set_precision(
            copper if copper.is_valid else shapely.make_valid(copper), 0.0)
        polys = shapely.polygons(xy[tris[part]])
        x0, y0, x1, y1 = shapely.total_bounds(polys)
        box = (x0 - 1e-3, y0 - 1e-3, x1 + 1e-3, y1 + 1e-3)
        pieces: list = []
        _rect_pieces(shapely.clip_by_rect(geom, *box), box, pieces)
        if pieces:
            boxes = np.array([b for b, _ in pieces])
            geoms = np.array([g for _, g in pieces])
            ti, pi = shapely.STRtree(boxes).query(polys, predicate="intersects")
            # Threads (shapely releases the GIL), split where the piece
            # changes so no geometry is shared between threads.
            order = np.argsort(pi, kind="stable")
            ti, pi = ti[order], pi[order]
            n_work = min(8, os.cpu_count() or 2)
            cuts = np.searchsorted(pi, np.linspace(0, len(pieces), 4 * n_work + 1)[1:-1])
            jobs = [(part[a], geoms[b]) for a, b in zip(np.split(ti, cuts), np.split(pi, cuts),
                                                         strict=True) if len(a)]
            with ThreadPoolExecutor(max_workers=n_work) as ex:
                done = list(ex.map(lambda j: _cut(xy, tris, *j), jobs))
            t3 = np.concatenate([d[0] for d in done])
            own = tris[np.concatenate([d[1] for d in done])]          # (m, 3)
            pts = t3.reshape(-1, 2)
            soup_xy.append(pts)
            soup_nodes.append(np.repeat(own, 3, axis=0))
            soup_w.append(_bary(pts, np.repeat(xy[own], 3, axis=0)))
    return ClippedField(xy=np.concatenate(soup_xy), nodes=np.concatenate(soup_nodes),
                        weights=np.concatenate(soup_w))
