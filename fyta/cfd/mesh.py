"""The solved air's grid: a Cartesian grid over the air region, its lines on
every face of every solid in it, graded so cells are small at the solids
and grow away from them.

This is how the electronics cooling tools grid a board (a structured
Cartesian grid, solids as blocked cells): it needs no meshing skill from
the user and never fails on awkward geometry. Its weakness is that a fine
line needed at one solid runs the whole way across the region; the cell
count reports what that costs.

Along each axis (:func:`axis_faces`):

1. **Key lines**: the region's two ends and both faces of every solid,
   merged when closer than ``snap_mm`` (so a part sitting on the board
   shares its face line).
2. **Each interval between key lines** is filled from both ends: cells of
   ``fine_mm`` at a key line growing by at most ``growth`` per cell up to
   ``max_mm``, with at least ``min_cells`` in an interval of air between
   two solids (the gap under a part, between fins) and one in any other;
   then scaled to fit the interval exactly.

Cells are then marked (:func:`build`): air (-1), or the index of the solid
whose box holds the cell's centre (the last listed wins where solids overlap).
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

#: Defaults (mm and ratios). Assumed for a first grid, to be settled by the
#: grid-sensitivity checks of phase 2.
FINE_MM = 0.5
MAX_MM = 5.0
GROWTH = 1.2
MIN_CELLS_GAP = 3
SNAP_MM = 0.01


@dataclass(frozen=True)
class Solid:
    """A solid in the region (mm, board frame): the box *lo* - *hi*, or with
    a *footprint* (a shapely polygon in plan) that plan shape standing from
    ``lo[2]`` to ``hi[2]`` (*lo* and *hi* then its bounds). The board, a
    part's body, a heatsink as its envelope."""
    name: str
    lo: tuple[float, float, float]
    hi: tuple[float, float, float]
    kind: str = "solid"
    footprint: object = None
    #: A closed triangle mesh (k, 3, 3) instead (a heatsink's fins): cells
    #: are inside where a vertical line through their centre crosses it an
    #: odd number of times below them; its vertices' x, y, z are grid lines
    #: (merged as any).
    tris: np.ndarray | None = None

    def plan_lines(self) -> tuple[list[float], list[float]]:
        """The x and y of its plan's straight edges along the axes (a box:
        its four sides); a slanted or curved edge adds none and is
        staircased. A triangle mesh: its vertices'."""
        if self.tris is not None:
            v = np.asarray(self.tris, float).reshape(-1, 3)
            return list(np.unique(np.round(v[:, 0], 4))), list(np.unique(np.round(v[:, 1], 4)))
        if self.footprint is None:
            return [self.lo[0], self.hi[0]], [self.lo[1], self.hi[1]]
        import shapely
        xs, ys = [self.lo[0], self.hi[0]], [self.lo[1], self.hi[1]]
        rings = shapely.get_rings(self.footprint)
        for ring in rings:
            c = shapely.get_coordinates(ring)
            if len(c) < 2:
                continue
            d = np.diff(c, axis=0)
            along_y = np.abs(d[:, 0]) < 1e-9          # a vertical edge: its x
            along_x = np.abs(d[:, 1]) < 1e-9          # a horizontal edge: its y
            xs += list(c[:-1][along_y, 0])
            ys += list(c[:-1][along_x, 1])
        return xs, ys


@dataclass
class Grid3D:
    xf: np.ndarray
    yf: np.ndarray
    zf: np.ndarray
    #: (nx, ny, nz) int: -1 air, else the index into :attr:`solids`.
    owner: np.ndarray
    solids: list[Solid]

    @property
    def shape(self) -> tuple[int, int, int]:
        return (len(self.xf) - 1, len(self.yf) - 1, len(self.zf) - 1)

    @property
    def n_cells(self) -> int:
        nx, ny, nz = self.shape
        return nx * ny * nz

    @property
    def n_air(self) -> int:
        return int((self.owner < 0).sum())

    def quality(self) -> dict[str, float]:
        """The largest neighbour-to-neighbour size ratio along any axis,
        the largest cell aspect ratio, and the smallest and largest cell."""
        sizes = [np.diff(f) for f in (self.xf, self.yf, self.zf)]
        growth = max(float(np.max(np.maximum(s[1:] / s[:-1], s[:-1] / s[1:])))
                     if len(s) > 1 else 1.0 for s in sizes)
        # The worst aspect ratio of a cell is set by the axes' extremes.
        aspect = 1.0
        for a in range(3):
            for b in range(3):
                if a != b:
                    aspect = max(aspect, float(sizes[a].max() / sizes[b].min()))
        return {"growth": growth, "aspect": aspect,
                "min_mm": float(min(s.min() for s in sizes)),
                "max_mm": float(max(s.max() for s in sizes))}


def _merge(coords: Sequence[float], snap: float) -> list[float]:
    out: list[float] = []
    for c in sorted(coords):
        if not out or c - out[-1] > snap:
            out.append(c)
    return out


def _fill(length: float, h_lo: float, h_hi: float, h_max: float, growth: float,
          min_cells: int) -> np.ndarray:
    """Cell sizes filling *length*: about *h_lo* at the low end and *h_hi*
    at the high end, growing by about *growth* per cell to *h_max* towards
    the middle; at least *min_cells*.

    Cells growing geometrically by r have a size that grows linearly with
    the distance d from where they start, h = h0 + (r - 1) d. So the wanted
    size is ``h(x) = min(h_max, h_lo + (r-1) x, h_hi + (r-1) (L - x))`` and
    the faces are put at equal steps of the integral of ``1 / h``, which
    keeps the grading smooth through the middle too."""
    if length <= 0:
        return np.zeros(0)
    h_lo, h_hi = min(h_lo, h_max), min(h_hi, h_max)
    g = max(growth - 1.0, 1e-6)
    x = np.linspace(0.0, length, 4097)
    h = np.minimum(np.minimum(h_lo + g * x, h_hi + g * (length - x)), h_max)
    inv = 1.0 / h
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (inv[1:] + inv[:-1]) * np.diff(x))])
    n = max(math.ceil(cum[-1] - 1e-6), min_cells, 1)
    faces = np.interp(np.linspace(0.0, cum[-1], n + 1), cum, x)
    faces[0], faces[-1] = 0.0, length
    return np.diff(faces)


def axis_faces(lo: float, hi: float, intervals: Sequence[tuple[float, float]], *,
               fine_mm: float = FINE_MM, max_mm: float = MAX_MM, growth: float = GROWTH,
               min_cells_gap: int = MIN_CELLS_GAP, snap_mm: float | None = None,
               fine_at_ends: bool = False, extra: Sequence[float] = (),
               fine_lines: Sequence[tuple[float, float]] = ()) -> np.ndarray:
    """The grid's faces along one axis from *lo* to *hi*, with lines at both
    ends of every ``(a, b)`` in *intervals* (the solids' extents on this
    axis) that lies in the region, and at each of *extra* (a footprint's
    straight edges). The region's own ends are fine only with
    *fine_at_ends* (an enclosure's walls); open faces start coarse.

    Key lines closer than *snap_mm* (default half of *fine_mm*) are merged:
    two parts' edges 0.01 mm apart would otherwise make a sliver of a cell
    with huge neighbours. A solid's face moves by at most that much (the
    grid's least cell size in effect, as the commercial Cartesian tools'
    minimum cell size). *fine_lines*: further lines ``(x, fine)`` with a
    fineness of their own (a heatsink's fin faces): merged only within half
    their own fineness, and graded from it."""
    snap = SNAP_MM if snap_mm is None and fine_mm <= 0 else (
        0.5 * fine_mm if snap_mm is None else snap_mm)
    cand = [(lo, fine_mm), (hi, fine_mm)]
    for a, b in intervals:
        cand += [(min(max(a, lo), hi), fine_mm), (min(max(b, lo), hi), fine_mm)]
    cand += [(min(max(e, lo), hi), fine_mm) for e in extra]
    cand += [(min(max(x, lo), hi), min(f, fine_mm)) for x, f in fine_lines]
    cand.sort()
    merged: list[list[float]] = []
    for x, f in cand:
        if merged and x - merged[-1][0] <= (0.5 * min(f, merged[-1][1]) if snap_mm is None
                                             else snap):
            merged[-1][1] = min(merged[-1][1], f)      # keep the finer
        else:
            merged.append([x, f])
    keys = [m[0] for m in merged]
    key_fine = [m[1] for m in merged]
    keys[0], keys[-1] = lo, hi
    solid_at = [False] * (len(keys) - 1)
    for k in range(len(keys) - 1):
        m = 0.5 * (keys[k] + keys[k + 1])
        solid_at[k] = any(a <= m <= b for a, b in intervals)
    faces = [keys[0]]
    for k in range(len(keys) - 1):
        a, b = keys[k], keys[k + 1]
        end_lo = k > 0 or fine_at_ends
        end_hi = k < len(keys) - 2 or fine_at_ends
        h_lo = key_fine[k] if end_lo else max_mm
        h_hi = key_fine[k + 1] if end_hi else max_mm
        # Air between two solids (or a solid and a wall) needs cells across
        # it; a solid itself needs only to block (one cell will do).
        n_min = min_cells_gap if (not solid_at[k] and end_lo and end_hi) else 1
        # ... but no cell smaller than the merging distance.
        n_min = max(1, min(n_min, int((b - a) / max(0.5 * min(key_fine[k], key_fine[k + 1]),
                                                    1e-12))))
        sizes = _fill(b - a, h_lo, h_hi, max_mm, growth, n_min)
        faces += list(a + np.cumsum(sizes))
    out = np.asarray(faces, float)
    out[-1] = hi
    return out


def build(lo: Sequence[float], hi: Sequence[float], solids: Sequence[Solid], *,
          fine_mm: float = FINE_MM, max_mm: float = MAX_MM, growth: float = GROWTH,
          min_cells_gap: int = MIN_CELLS_GAP, walls: Sequence[bool] = (False,) * 6,
          resolve_board: bool = False) -> Grid3D:
    """The grid over the region *lo* - *hi* (mm) round *solids*. *walls*:
    which of the region's faces (left, right, front, back, above, below) are
    walls, graded fine like a solid's face. With *resolve_board*, refine
    the thickness direction where the board faces would merge."""
    sol = [s for s in solids
           if all(s.hi[a] > lo[a] and s.lo[a] < hi[a] for a in range(3))]
    fine_lo = (walls[0], walls[2], walls[5])
    fine_hi = (walls[1], walls[3], walls[4])
    plans = [s.plan_lines() if s.tris is None else ([], []) for s in sol]
    # A triangle-mesh solid's (a heatsink's) vertices are lines of their own
    # fineness: half its smallest feature along the axis (a fin's thickness,
    # the gap between two), so the fins and the air between them resolve
    # whatever the grid's own smallest cell.
    tri_lines: list[list[tuple[float, float]]] = [[], [], []]
    for s in sol:
        if resolve_board and s.name == "board":
            # Fine check on thin boards. Otherwise the snap distance can
            # collapse both faces and leave no solid cell in the air grid.
            thick = s.hi[2] - s.lo[2]
            if 0 < thick <= 0.5 * fine_mm:
                tri_lines[2].extend((z, 0.5 * thick) for z in (s.lo[2], s.hi[2]))
        if s.tris is None:
            continue
        v = np.asarray(s.tris, float).reshape(-1, 3)
        for a in range(3):
            u = np.unique(np.round(v[:, a], 4))
            d = np.diff(u)
            d = d[d > 1e-3]
            feat = float(d.min()) if len(d) else fine_mm
            f_s = min(fine_mm, max(0.5 * feat, 0.05))
            tri_lines[a] += [(float(x), f_s) for x in u]
    axes = []
    for a in range(3):
        extra = [v for p in plans for v in p[a]] if a < 2 else []
        f = axis_faces(lo[a], hi[a], [(s.lo[a], s.hi[a]) for s in sol], fine_mm=fine_mm,
                       max_mm=max_mm, growth=growth, min_cells_gap=min_cells_gap,
                       fine_at_ends=fine_lo[a] or fine_hi[a], extra=extra,
                       fine_lines=tri_lines[a])
        axes.append(f)
    xf, yf, zf = axes
    xc, yc, zc = (0.5 * (f[1:] + f[:-1]) for f in axes)
    owner = np.full((len(xc), len(yc), len(zc)), -1, np.int32)
    for k, s in enumerate(sol):
        # Centres are ordered. The strict interior of each axis is one
        # slice, so even a large fin array can be marked in place.
        spans = tuple(slice(c.searchsorted(a, side="right"), c.searchsorted(b))
                      for c, a, b in zip((xc, yc, zc), s.lo, s.hi, strict=True))
        if any(r.start >= r.stop for r in spans):
            continue
        ix, iy, iz = spans
        sub = owner[spans]
        if s.tris is not None:
            inside = _inside_mesh(np.asarray(s.tris, float), xc[ix], yc[iy], zc[iz])
            sub[inside] = k
            continue
        if s.footprint is None:
            sub[...] = k
            continue
        import shapely
        inside = shapely.contains_xy(s.footprint, xc[ix, None], yc[iy])
        sub[inside] = k
    return Grid3D(xf, yf, zf, owner, list(sol))


_CROSSING_BATCH = 16384


def _crossings(tris, x, y, zs, flips):
    """Record each crossing at the first cell centre strictly above it."""
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    e1x, e1y = b[:, 0] - a[:, 0], b[:, 1] - a[:, 1]
    e2x, e2y = c[:, 0] - a[:, 0], c[:, 1] - a[:, 1]
    det = e1x * e2y - e2x * e1y

    def columns(axis, coords):
        lo = tris[:, :, axis].min(axis=1)
        hi = tris[:, :, axis].max(axis=1)
        # Widen the search by one floating-point step. Test the original
        # inclusive limits again below, even for a point on a shared edge.
        with np.errstate(under="ignore", over="ignore"):
            first = coords.searchsorted(np.nextafter(lo, -np.inf))
            stop = coords.searchsorted(np.nextafter(hi, np.inf), side="right")
        return first, stop - first, lo, hi

    i0, nx, x0, x1 = columns(0, x)
    j0, ny, y0, y1 = columns(1, y)
    counts = nx * ny
    counts[np.abs(det) < 1e-14] = 0  # edge-on from above
    ends = np.cumsum(counts)
    # Walk the projected rectangles in batches. A single large base
    # triangle can cover the entire grid, the pin tips just a few cells.
    for start in range(0, ends[-1], _CROSSING_BATCH):
        pos = np.arange(start, min(start + _CROSSING_BATCH, ends[-1]))
        t = ends.searchsorted(pos, side="right")
        offset = pos - (ends[t] - counts[t])
        i = i0[t] + offset // ny[t]
        j = j0[t] + offset % ny[t]
        px, py = x[i], y[j]
        near = (px >= x0[t]) & (px <= x1[t]) & (py >= y0[t]) & (py <= y1[t])
        dx, dy = px - a[t, 0], py - a[t, 1]
        u = (dx * e2y[t] - e2x[t] * dy) / det[t]
        v = (e1x[t] * dy - dx * e1y[t]) / det[t]
        hit = near & (u >= 0) & (v >= 0) & (u + v <= 1)
        t = t[hit]
        z = a[t, 2] + u[hit] * (b[t, 2] - a[t, 2]) + v[hit] * (c[t, 2] - a[t, 2])
        k = zs.searchsorted(z, side="right")
        inside = k < len(zs)
        # Different triangles can flip the very same cell, even within
        # one batch. Preserve every crossing including coincident ones.
        np.bitwise_xor.at(flips, (i[hit][inside], j[hit][inside], k[inside]), 1)


def _inside_mesh(tris: np.ndarray, xs: np.ndarray, ys: np.ndarray,
                 zs: np.ndarray) -> np.ndarray:
    """For the sorted grid centres, count crossings of *tris* (k, 3, 3)
    below each z. The vertical lines are nudged a hair off the grid so
    none runs along a shared edge. Odd means inside the closed mesh."""
    x, y = xs + 1.37e-6, ys + 2.91e-6
    flips = np.zeros((len(xs), len(ys), len(zs)), np.uint8)
    for start in range(0, len(tris), _CROSSING_BATCH):
        _crossings(tris[start:start + _CROSSING_BATCH], x, y, zs, flips)
    np.bitwise_xor.accumulate(flips, axis=2, out=flips)
    return flips.view(bool)


# --- nested grids ----------------------------------------------------------------------

#: How far the fine box reaches past the solids (mm), per side of the region
#: in :func:`build`'s order (left, right, front, back, above, below): more
#: above, where the plumes leave.
NEST_MARGIN_MM = (20.0, 20.0, 20.0, 20.0, 30.0, 20.0)
#: The coarse grid's cells round the fine box are about this many of the
#: grid's largest cell; it overlaps the fine box by this many of its cells.
NEST_OVERLAP = 1
#: Nest only when the fine box is less than this share of the region's
#: volume (else one grid is as cheap).
NEST_MAX_SHARE = 0.6


@dataclass
class Nested:
    """A fine grid round the solids (:attr:`inner`) nested in a coarse one
    over the whole region (:attr:`outer`). Inside the fine box the coarse
    grid's lines are a subset of the fine one's, so each coarse cell there
    is a block of fine cells (:attr:`maps`). The coarse cells of
    :attr:`hole` (the box less an overlap on its nested sides) take the
    fine grid's answer; the fine grid's nested sides (:attr:`nested`, in
    the solver's order W E S N B T) take the coarse one's."""
    inner: Grid3D
    outer: Grid3D
    #: Per axis: the coarse face indices of the fine box's two ends, and for
    #: each coarse face between them, the fine face it lies on.
    box: tuple[tuple[int, int], tuple[int, int], tuple[int, int]]
    maps: tuple[np.ndarray, np.ndarray, np.ndarray]
    #: Per axis: the coarse cells of the hole, [start, stop).
    hole: tuple[tuple[int, int], tuple[int, int], tuple[int, int]]
    nested: tuple[bool, bool, bool, bool, bool, bool]

    @property
    def n_cells(self) -> int:
        """The cells solved: the fine grid's and the coarse grid's outside
        the hole."""
        h = int(np.prod([b - a for a, b in self.hole]))
        return self.inner.n_cells + self.outer.n_cells - h

    def hole_mask(self) -> np.ndarray:
        m = np.zeros(self.outer.shape, bool)
        (a0, a1), (b0, b1), (c0, c1) = self.hole
        m[a0:a1, b0:b1, c0:c1] = True
        return m


def _subset(faces: np.ndarray, step: float) -> np.ndarray:
    """Faces of *faces* (its two ends kept) about *step* apart: from each one
    kept, the farthest within 1.3 steps (or the next, if none is)."""
    f = np.asarray(faces, float)
    out = [0]
    n = len(f) - 1
    while out[-1] < n:
        last = out[-1]
        if f[n] - f[last] <= 1.3 * step:
            break
        reach = np.flatnonzero((f[last + 1:n] - f[last]) <= 1.3 * step)
        nxt = last + 1 + int(reach[-1]) if len(reach) else last + 1
        # don't leave a sliver before the end
        if f[n] - f[nxt] < 0.5 * step:
            break
        out.append(nxt)
    out.append(n)
    return f[np.asarray(out)]


def build_nested(lo: Sequence[float], hi: Sequence[float], solids: Sequence[Solid], *,
                 fine_mm: float = FINE_MM, max_mm: float = MAX_MM, growth: float = GROWTH,
                 min_cells_gap: int = MIN_CELLS_GAP, walls: Sequence[bool] = (False,) * 6,
                 margins: Sequence[float] = NEST_MARGIN_MM,
                 overlap: int = NEST_OVERLAP, resolve_board: bool = False) -> Nested | None:
    """A fine grid round *solids* nested in a coarse grid over the region
    (:class:`Nested`), or None where one grid would do as well (no solids, or
    the fine box filling most of the region). The fine box reaches *margins*
    past the solids (left, right, front, back, above, below, as *walls*); a
    side that would come within two coarse cells of the region's is taken to
    it (then it is the region's own side, not nested)."""
    sol = [s for s in solids
           if all(s.hi[a] > lo[a] and s.lo[a] < hi[a] for a in range(3))]
    if not sol:
        return None
    lo_a, hi_a = np.asarray(lo, float), np.asarray(hi, float)
    blo = np.max([np.min([s.lo for s in sol], axis=0), lo_a], axis=0)
    bhi = np.min([np.max([s.hi for s in sol], axis=0), hi_a], axis=0)
    # margins by axis: (low end, high end); walls' order: left right front
    # back above below
    m_lo = (margins[0], margins[2], margins[5])
    m_hi = (margins[1], margins[3], margins[4])
    w_lo = (walls[0], walls[2], walls[5])
    w_hi = (walls[1], walls[3], walls[4])
    ilo, ihi = blo.copy(), bhi.copy()
    nest_lo, nest_hi = [True] * 3, [True] * 3
    for a in range(3):
        ilo[a] = blo[a] - m_lo[a]
        ihi[a] = bhi[a] + m_hi[a]
        if ilo[a] - lo_a[a] < 2.0 * max_mm:
            ilo[a], nest_lo[a] = lo_a[a], False
        if hi_a[a] - ihi[a] < 2.0 * max_mm:
            ihi[a], nest_hi[a] = hi_a[a], False
    vol_box = float(np.prod(ihi - ilo))
    if vol_box > NEST_MAX_SHARE * float(np.prod(hi_a - lo_a)):
        return None
    inner_walls = (w_lo[0] and not nest_lo[0], w_hi[0] and not nest_hi[0],
                   w_lo[1] and not nest_lo[1], w_hi[1] and not nest_hi[1],
                   w_hi[2] and not nest_hi[2], w_lo[2] and not nest_lo[2])
    inner = build(ilo, ihi, sol, fine_mm=fine_mm, max_mm=max_mm, growth=growth,
                  min_cells_gap=min_cells_gap, walls=inner_walls, resolve_board=resolve_board)
    fin = (inner.xf, inner.yf, inner.zf)
    axes, box, maps, hole = [], [], [], []
    for a in range(3):
        mid = _subset(fin[a], max_mm)
        parts = []
        if nest_lo[a]:
            h_in = float(mid[1] - mid[0]) if len(mid) > 1 else max_mm
            sizes = _fill(ilo[a] - lo_a[a], fine_mm if w_lo[a] else max_mm, h_in, max_mm,
                          growth, 1)
            parts.append(lo_a[a] + np.concatenate([[0.0], np.cumsum(sizes)[:-1]]))
        parts.append(mid)
        if nest_hi[a]:
            h_in = float(mid[-1] - mid[-2]) if len(mid) > 1 else max_mm
            sizes = _fill(hi_a[a] - ihi[a], h_in, fine_mm if w_hi[a] else max_mm, max_mm,
                          growth, 1)
            parts.append(ihi[a] + np.cumsum(sizes))
        f = np.concatenate(parts)
        f[0], f[-1] = lo_a[a], hi_a[a]
        axes.append(f)
        i0 = int(np.searchsorted(f, ilo[a] - 1e-9))
        i1 = i0 + len(mid) - 1
        box.append((i0, i1))
        maps.append(np.searchsorted(fin[a], mid - 1e-9).astype(np.int64))
        h0 = i0 + (overlap if nest_lo[a] else 0)
        h1 = i1 - (overlap if nest_hi[a] else 0)
        hole.append((h0, max(h0, h1)))
    outer = Grid3D(axes[0], axes[1], axes[2],
                   np.full((len(axes[0]) - 1, len(axes[1]) - 1, len(axes[2]) - 1), -1, np.int32),
                   [])
    nested = (nest_lo[0], nest_hi[0], nest_lo[1], nest_hi[1], nest_lo[2], nest_hi[2])
    return Nested(inner, outer, (box[0], box[1], box[2]), (maps[0], maps[1], maps[2]),
                  (hole[0], hole[1], hole[2]), nested)
