# Copied from FYPA (github.com/anarthrous-eda/FYPA) fypa/viewer/mesh_geometry.py at commit
# c2d19ea: the _FastTriSampler class only, unchanged, so it can be diffed against FYPA.
# FYTA's use of it is fyta/viewer/mesh_locator.py. AGPL-3.0-or-later; see NOTICE.
"""FYPA's point sampler for a triangulated linear field (see the class)."""
from __future__ import annotations

import numpy as np


class _FastTriSampler:
    """Point-samples a triangulated linear scalar field - a drop-in
    replacement for :class:`matplotlib.tri.LinearTriInterpolator` that
    skips its ``TrapezoidMapTriFinder``.

    Matplotlib builds that trapezoid map eagerly inside the interpolator
    constructor. On a large copper plane (a GND pour reaches 300k+
    triangles) that takes 3-10 s and froze the GUI for several seconds
    the first time the hover probe touched the plane - the per-layer
    interpolator cache is why only the *first* hover stalled.

    This sampler instead builds a ``cKDTree`` over triangle centroids
    (pure C, ~50-80x faster to construct) and, at query time,
    barycentric-interpolates the nearest triangle that contains the
    point. The interpolation is mathematically identical - linear over
    each triangle - so results match ``LinearTriInterpolator`` to
    floating-point precision (verified <1e-16 V across every GND plane
    in the example projects). Same pure-C-spatial-index swap the Vias /
    Nodes report tables already use (see :meth:`PdnViewer._compute_via_report`).
    """

    # Candidate triangles examined per query. For any quality mesh the
    # containing triangle's centroid is among the nearest few; 32 is a
    # wide safety margin - verified to give zero strict-inside misses
    # across every GND plane in the bundled example designs.
    _K: int = 32

    def __init__(self, triangulation, values) -> None:
        x = np.ascontiguousarray(triangulation.x, dtype=np.float64)
        y = np.ascontiguousarray(triangulation.y, dtype=np.float64)
        tris = np.ascontiguousarray(triangulation.triangles, dtype=np.intp)
        z = np.ascontiguousarray(values, dtype=np.float64)
        i0, i1, i2 = tris[:, 0], tris[:, 1], tris[:, 2]
        # Per-triangle anchor vertex + the two edge vectors, so a query
        # is just a point offset and a 2x2 solve for the barycentrics.
        self._ax, self._ay = x[i0], y[i0]
        self._v0x, self._v0y = x[i1] - self._ax, y[i1] - self._ay
        self._v1x, self._v1y = x[i2] - self._ax, y[i2] - self._ay
        det = self._v0x * self._v1y - self._v1x * self._v0y
        # 1/det, zeroed on degenerate (zero-area) triangles so they can
        # never win the argmax below.
        self._inv_det = np.where(np.abs(det) > 1e-30, 1.0 / det, 0.0)
        self._va, self._vb, self._vc = z[i0], z[i1], z[i2]
        centroids = np.column_stack([
            (x[i0] + x[i1] + x[i2]) / 3.0,
            (y[i0] + y[i1] + y[i2]) / 3.0,
        ])
        from scipy.spatial import cKDTree
        # balanced_tree / compact_nodes off → ~3x faster build; queries
        # stay in the microsecond range, and we build once per layer.
        self._tree = cKDTree(centroids, balanced_tree=False,
                             compact_nodes=False)
        self._k = int(min(self._K, max(1, tris.shape[0])))

    def _best_candidate(self, x: float, y: float):
        """``(triangle index, (t, u, w), min weight)`` of the candidate
        triangle (x, y) is most inside; ``min weight >= 0`` means inside."""
        _d, idx = self._tree.query((x, y), k=self._k)
        idx = np.atleast_1d(idx)
        px = x - self._ax[idx]
        py = y - self._ay[idx]
        v0x, v0y = self._v0x[idx], self._v0y[idx]
        v1x, v1y = self._v1x[idx], self._v1y[idx]
        inv = self._inv_det[idx]
        u = (px * v1y - v1x * py) * inv
        w = (v0x * py - px * v0y) * inv
        t = 1.0 - u - w
        min_w = np.minimum(np.minimum(t, u), w)
        min_w[inv == 0.0] = -np.inf
        j = int(np.argmax(min_w))
        return int(idx[j]), (t[j], u[j], w[j]), float(min_w[j])

    # Barycentric slack for :meth:`locate` - a point on a shared edge or a
    # vertex still counts as inside despite float round-off.
    _LOCATE_EPS: float = 1e-9

    def locate(self, x: float, y: float) -> int:
        """Index of the triangle containing (x, y), or ``-1`` off the mesh -
        what ``Triangulation.get_trifinder()(x, y)`` returns, without
        building matplotlib's trapezoid map (seconds on a large plane)."""
        ti, _w, min_w = self._best_candidate(x, y)
        if min_w >= -self._LOCATE_EPS:
            return ti
        # None of the nearest centroids' triangles holds the point - off the
        # mesh, or a long sliver whose centroid is far away. Settle it
        # exactly with one vectorised pass over every triangle (a few ms
        # even on a 300k-triangle plane, and only near the mesh edge).
        px = x - self._ax
        py = y - self._ay
        u = (px * self._v1y - self._v1x * py) * self._inv_det
        w = (self._v0x * py - px * self._v0y) * self._inv_det
        inside = ((u >= -self._LOCATE_EPS) & (w >= -self._LOCATE_EPS)
                  & (1.0 - u - w >= -self._LOCATE_EPS)
                  & (self._inv_det != 0.0))
        hits = np.flatnonzero(inside)
        return int(hits[0]) if hits.size else -1

    def __call__(self, x: float, y: float):
        """Sample the field at world coords (x, y). Returns a 0-d
        ``numpy`` masked array - the same type ``LinearTriInterpolator``
        returns - masked when the point is off the mesh."""
        ti, (t, u, w), min_w = self._best_candidate(x, y)
        if min_w < -0.5:
            # Well outside every candidate triangle - a genuine off-mesh
            # point (e.g. a meshing gap inside the copper outline). Match
            # LinearTriInterpolator's masked off-mesh result.
            return np.ma.masked_array(0.0, mask=True)
        val = t * self._va[ti] + u * self._vb[ti] + w * self._vc[ti]
        return np.ma.masked_array(float(val), mask=False)
