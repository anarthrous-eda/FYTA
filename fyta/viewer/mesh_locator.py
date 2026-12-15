"""The mesh triangle under a point, for the board view's readout, relief and
Change view: FYPA's sampler (:mod:`fyta.viewer.fypa_copies.tri_sampler`),
built once per mesh, with a lookup of many points at once.

It replaces matplotlib's TriFinder, whose trapezoid map took seconds to build
on a large mesh, on the UI thread at the first hover over a result."""
from __future__ import annotations

from itertools import chain
from types import SimpleNamespace

import numpy as np

from fyta.viewer.fypa_copies.tri_sampler import _FastTriSampler


class MeshLocator(_FastTriSampler):
    """Finds which triangle of a mesh (*xy* (N, 2) nodes, *tris* (M, 3)) holds
    each point, and interpolates node values linearly there.

    FYPA's sampler holds one field; this one is built for the geometry alone
    (zero values), so one build serves every layer and quantity shown.
    :meth:`locate_many` is exact. The nearest ``_K_MANY`` centroids settle
    almost every point. Apart from a few far-reaching ones (``_wide``), no
    triangle reaches further than ``_reach`` from its centroid, so the rest
    are checked against every triangle whose centroid is that near, and then
    against the far-reaching ones. FYTA's meshes have a minimum angle
    (:mod:`fyta.thermal.mesh`), so ``_wide`` is normally empty and a point
    with no centroid within ``_reach`` is off the mesh at once; the split
    keeps one odd sliver from widening every search."""

    #: Points per tree query: bounds the (chunk, k) working arrays.
    _CHUNK = 16384
    #: Nearest centroids :meth:`locate_many` tries first. Fewer than FYPA's
    #: ``_K``: a miss is settled exactly after, so this only trades the
    #: first pass's cost against how many points go on to that.
    _K_MANY = 8
    #: Points per :meth:`_settle_near` pass: bounds its candidate arrays.
    _CHUNK_NEAR = 512
    #: A triangle reaching further than this many times the median from its
    #: centroid is checked on its own (``_wide``), not counted in ``_reach``.
    _WIDE = 8.0
    #: Point-triangle pairs per :meth:`_settle_wide` pass.
    _PAIRS_WIDE = 1 << 20

    def __init__(self, xy, tris) -> None:
        xy = np.asarray(xy, dtype=np.float64)
        tris = np.asarray(tris, dtype=np.intp).reshape(-1, 3)
        super().__init__(SimpleNamespace(x=xy[:, 0], y=xy[:, 1], triangles=tris),
                         np.zeros(len(xy)))
        # The inherited scalar sampler always sees zero here. Share a
        # single zero instead of retaining three values per triangle.
        self._va = self._vb = self._vc = np.broadcast_to(0.0, (len(tris),))
        self._tris = tris
        ok = self._inv_det != 0.0
        self._wide = np.zeros(0, dtype=np.intp)
        self._reach = -1.0              # nothing to find
        if ok.any():
            # The tree already holds the centroid in triangle order.
            # Only the furthest corner needs a square root.
            cx, cy = self._tree.data.T
            reach = np.zeros(len(tris))
            for indices in tris.T:
                dx = xy[indices, 0] - cx
                dy = xy[indices, 1] - cy
                np.maximum(reach, dx * dx + dy * dy, out=reach)
            np.sqrt(reach, out=reach)
            reach[~ok] = -1.0
            cap = self._WIDE * float(np.median(reach[ok]))
            self._wide = np.flatnonzero(reach > cap)
            self._reach = float(reach[ok & (reach <= cap)].max())

    def _weights(self, px, py, idx):
        """Barycentric weights (t, u, w) of points (px, py) on triangles
        *idx* (broadcast), and the least of the three: -inf on a degenerate
        triangle, so it never wins."""
        dx = px - self._ax[idx]
        dy = py - self._ay[idx]
        inv = self._inv_det[idx]
        u = (dx * self._v1y[idx] - self._v1x[idx] * dy) * inv
        w = (self._v0x[idx] * dy - dx * self._v0y[idx]) * inv
        t = 1.0 - u - w
        least = np.where(inv == 0.0, -np.inf, np.minimum(np.minimum(t, u), w))
        return t, u, w, least

    def locate_many(self, xs, ys) -> tuple[np.ndarray, np.ndarray]:
        """``(tri, bary)`` for each point: the triangle holding it (-1 off
        the mesh) and its barycentric weights (n, 3) on that triangle's
        corners, in the mesh's order."""
        xs = np.asarray(xs, dtype=np.float64).ravel()
        ys = np.asarray(ys, dtype=np.float64).ravel()
        n = xs.size
        tri = np.full(n, -1, dtype=np.intp)
        bary = np.zeros((n, 3))
        if n == 0 or self._reach < 0.0:
            return tri, bary
        eps = self._LOCATE_EPS
        k = int(min(self._K_MANY, self._k))
        unsettled = []
        for s in range(0, n, self._CHUNK):
            px, py = xs[s:s + self._CHUNK], ys[s:s + self._CHUNK]
            m = px.size
            d, idx = self._tree.query(np.column_stack([px, py]), k=k, workers=_workers(m))
            d, idx = d.reshape(m, -1), idx.reshape(m, -1)
            t, u, w, least = self._weights(px[:, None], py[:, None], idx)
            j = np.argmax(least, axis=1)
            r = np.arange(m)
            hit = least[r, j] >= -eps
            tri[s:s + m] = np.where(hit, idx[r, j], -1)
            bary[s:s + m] = np.column_stack([t[r, j], u[r, j], w[r, j]])
            unsettled.append(s + np.flatnonzero(~hit & (d[:, 0] <= self._reach)))
        rest = np.concatenate(unsettled)
        for s in range(0, rest.size, self._CHUNK_NEAR):
            self._settle_near(xs, ys, rest[s:s + self._CHUNK_NEAR], tri, bary)
        if self._wide.size:
            rest = np.flatnonzero(tri < 0)
            step = max(1, self._PAIRS_WIDE // self._wide.size)
            for s in range(0, rest.size, step):
                self._settle_wide(xs, ys, rest[s:s + step], tri, bary)
        return tri, bary

    def _settle_wide(self, xs, ys, pts: np.ndarray, tri: np.ndarray,
                     bary: np.ndarray) -> None:
        """Settle points *pts* still off the mesh against the far-reaching
        triangles (``_wide``); writes into *tri* and *bary*."""
        cand = self._wide[None, :]
        t, u, w, least = self._weights(xs[pts][:, None], ys[pts][:, None], cand)
        j = np.argmax(least, axis=1)
        r = np.arange(pts.size)
        hit = least[r, j] >= -self._LOCATE_EPS
        pts, j, r = pts[hit], j[hit], r[hit]
        tri[pts] = self._wide[j]
        bary[pts] = np.column_stack([t[r, j], u[r, j], w[r, j]])

    def _settle_near(self, xs, ys, pts: np.ndarray, tri: np.ndarray,
                     bary: np.ndarray) -> None:
        """Settle points *pts* (indices into xs, ys) against every triangle
        whose centroid is within ``_reach``, all at once; writes into *tri*
        and *bary* (a point inside none stays -1)."""
        near = self._tree.query_ball_point(np.column_stack([xs[pts], ys[pts]]),
                                           self._reach, workers=_workers(len(pts)))
        counts = np.fromiter((len(c) for c in near), dtype=np.intp, count=len(near))
        if not counts.any():
            return
        owner = np.repeat(pts, counts)
        cand = np.fromiter(chain.from_iterable(near), dtype=np.intp, count=int(counts.sum()))
        t, u, w, least = self._weights(xs[owner], ys[owner], cand)
        # Each point's most-inside candidate: sort by point, best first.
        order = np.lexsort((-least, owner))
        o = owner[order]
        first = order[np.concatenate([[True], o[1:] != o[:-1]])]
        first = first[least[first] >= -self._LOCATE_EPS]
        tri[owner[first]] = cand[first]
        bary[owner[first]] = np.column_stack([t[first], u[first], w[first]])

    def interpolate(self, values, tri: np.ndarray, bary: np.ndarray) -> np.ndarray:
        """Node *values* (N,) at points :meth:`locate_many` placed, linear in
        each triangle; NaN off the mesh."""
        v = np.asarray(values, dtype=np.float64)
        out = np.full(tri.shape, np.nan)
        on = tri >= 0
        out[on] = (bary[on] * v[self._tris[tri[on]]]).sum(axis=1)
        return out

    def sample(self, values, xs, ys) -> np.ndarray:
        """Node *values* at the points (xs, ys), shaped like *xs*; NaN off
        the mesh."""
        return self.interpolate(values, *self.locate_many(xs, ys)).reshape(np.shape(xs))


def _workers(n_points: int) -> int:
    """Threads for a tree query of *n_points*: all for a big batch, one for
    a few (scipy starts a thread per worker on every query)."""
    return -1 if n_points >= 4096 else 1


def mesh_locator(mesh) -> MeshLocator:
    """*mesh*'s :class:`MeshLocator`, made once and kept in the mesh's own
    cache (``ThermalMesh._cache``; the solve cache leaves that out when it
    saves). A mesh without that cache gets a new one each call."""
    cache = getattr(mesh, "_cache", None)
    loc = cache.get("locator") if cache is not None else None
    if loc is None:
        loc = MeshLocator(mesh.xy, mesh.tris)
        if cache is not None:
            cache["locator"] = loc
    return loc


__all__ = ["MeshLocator", "mesh_locator"]
