"""Radiation by view factor for the solved air: what each node of the
board's faces sees.

The correlations' radiation has each face of the board see one temperature
(the room's surroundings, or a box's walls). With the air solved there is a
grid that knows where every solid is, so each patch of a face can see what
is really round it: the bodies and heatsinks beside it (warm), the box's
walls, or out through an open side to the room.

**Method.** From each patch (a column of the board's top or bottom cells)
rays go out over the hemisphere, cosine-weighted (Malley's method: points
spread evenly over the unit disc, lifted onto the hemisphere), so each ray
carries an equal share of the patch's view factor. Each ray walks the grid
cell by cell (Amanatides and Woo, "A fast voxel traversal algorithm", 1987)
until it enters a solid, which it then sees at that cell's held temperature,
or leaves the region, seeing a wall at its temperature or, through an open
side, the room's surroundings. The patch's surroundings are the
fourth-power mean of what its rays see:

    T_sur = (sum_i T_i^4 / n)^(1/4).

**What it leaves out.** Everything seen is taken as black (its own
emissivity and reflections ignored); the board's own emissivity stays in the
board model. Bodies and heatsinks keep the face's surroundings. A coarse
grid sees solids by their cells (staircased).
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np

from fyta._jit import cpu_kernels
from fyta.thermal._native import board_setup, worker_count
from fyta.thermal.convection import KELVIN

njit, prange = cpu_kernels()

#: Rays per patch (a fixed, stratified set, the same for every patch).
N_RAYS = 96


def hemisphere_directions(n: int = N_RAYS, up: float = 1.0) -> np.ndarray:
    """(n, 3) cosine-weighted directions over the hemisphere round +z
    (*up* = -1: round -z), stratified: a Fibonacci spiral on the disc."""
    i = np.arange(n) + 0.5
    r = np.sqrt(i / n)
    phi = i * math.pi * (3.0 - math.sqrt(5.0))
    x, y = r * np.cos(phi), r * np.sin(phi)
    z = np.sqrt(np.maximum(1.0 - x * x - y * y, 0.0)) * up
    return np.stack([x, y, z], axis=1)


@njit(cache=True)
def _cell_of(f, x):
    """The cell index of *x* among the faces *f* (clamped)."""
    lo, hi = 0, f.size - 2
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if f[mid] <= x:
            lo = mid
        else:
            hi = mid - 1
    return lo


@njit(cache=True)
def _region_side(x, y, z, dx, dy, dz, rlo, rhi):
    """The side of the region box *rlo* - *rhi* a ray from (x, y, z) along
    (dx, dy, dz) leaves it by (W E S N B T as 0 - 5): with no solid outside
    the grid it is walked on (a fine grid nested in the region), it goes
    straight there."""
    best = 1e300
    side = 5
    if dx != 0.0:
        t = ((rhi[0] if dx > 0 else rlo[0]) - x) / dx
        if t < best:
            best, side = t, (1 if dx > 0 else 0)
    if dy != 0.0:
        t = ((rhi[1] if dy > 0 else rlo[1]) - y) / dy
        if t < best:
            best, side = t, (3 if dy > 0 else 2)
    if dz != 0.0:
        t = ((rhi[2] if dz > 0 else rlo[2]) - z) / dz
        if t < best:
            best, side = t, (5 if dz > 0 else 4)
    return side


@njit(parallel=True, cache=True)
def _cast(xf, yf, zf, owner, starts, dirs, rlo, rhi, hits):
    """Trace each ray once. A hit is a flat solid cell index or -(side + 1)."""
    nx, ny, nz = owner.shape
    for p in prange(starts.shape[0]):
        i0 = _cell_of(xf, starts[p, 0])
        j0 = _cell_of(yf, starts[p, 1])
        k0 = _cell_of(zf, starts[p, 2])
        for r in range(dirs.shape[0]):
            x, y, z = starts[p, 0], starts[p, 1], starts[p, 2]
            dx, dy, dz = dirs[r, 0], dirs[r, 1], dirs[r, 2]
            i, j, k = i0, j0, k0
            sx = 1 if dx > 0 else -1
            sy = 1 if dy > 0 else -1
            sz = 1 if dz > 0 else -1
            hit = -6
            for _step in range(nx + ny + nz + 3):
                # the distance to the next face along each axis
                bx = xf[i + 1] if sx > 0 else xf[i]
                by = yf[j + 1] if sy > 0 else yf[j]
                bz = zf[k + 1] if sz > 0 else zf[k]
                tx = (bx - x) / dx if dx != 0.0 else 1e300
                ty = (by - y) / dy if dy != 0.0 else 1e300
                tz = (bz - z) / dz if dz != 0.0 else 1e300
                if tx <= ty and tx <= tz:
                    x, y, z = bx, y + dy * tx, z + dz * tx
                    i += sx
                    if i < 0 or i >= nx:
                        hit = -1 - _region_side(x, y, z, dx, dy, dz, rlo, rhi)
                        break
                elif ty <= tz:
                    x, y, z = x + dx * ty, by, z + dz * ty
                    j += sy
                    if j < 0 or j >= ny:
                        hit = -1 - _region_side(x, y, z, dx, dy, dz, rlo, rhi)
                        break
                else:
                    x, y, z = x + dx * tz, y + dy * tz, bz
                    k += sz
                    if k < 0 or k >= nz:
                        hit = -1 - _region_side(x, y, z, dx, dy, dz, rlo, rhi)
                        break
                if owner[i, j, k] >= 0:
                    hit = (i * ny + j) * nz + k
                    break
            hits[p, r] = hit


@njit(parallel=True, cache=True)
def _mean_fourth(hits, t_cell_c, side_t, out):
    for p in prange(hits.shape[0]):
        acc = 0.0
        for r in range(hits.shape[1]):
            hit = hits[p, r]
            if hit < 0:
                seen = side_t[-1 - hit]
            else:
                t = t_cell_c[hit]
                seen = t + KELVIN if math.isfinite(t) else 0.0
            if seen < 0.0:
                seen = side_t[5]
            acc += seen ** 4
        out[p] = acc / hits.shape[1]


@dataclass
class View:
    """Ray destinations on one fixed grid. Only temperatures change on
    each exchange. Keep the original ray order for the fourth-power sum."""

    hits: np.ndarray
    shape: tuple[int, ...]

    def surroundings(self, t_cell_c: np.ndarray, side_c: list[float]) -> np.ndarray:
        if t_cell_c.shape != self.shape or len(side_c) != 6:
            raise ValueError("Expected one temperature per cell and one per region side")
        field, sides = t_cell_c.ravel(), np.asarray(side_c, float) + KELVIN
        out = None
        native = getattr(board_setup(), "mean_fourth", None)
        if native is not None and self.hits.dtype == np.int32 and field.dtype == np.float64:
            try:
                out = native(self.hits, field, sides, KELVIN, min(8, worker_count()))
            except ValueError:
                pass  # Unsupported layout or size. Keep the usual Numba path.
        if out is None:
            out = np.empty(len(self.hits))
            _mean_fourth(self.hits, field, sides, out)
        return out ** 0.25 - KELVIN


def clear_face(owner: np.ndarray, cells: np.ndarray, up: bool,
               side_c: list[float]) -> np.ndarray | None:
    """An unobstructed board face looking only at fixed, equal sides.
    Check the entire half-space, including solids off to one side.
    The caller excludes stacks and sides whose temperatures can change."""
    if (not len(cells) or len(side_c) != 6 or not math.isfinite(side_c[0])
            or any(t != side_c[0] for t in side_c)):
        return None
    z = cells[:, 2]
    visible = owner[:, :, z.min() + 1:] if up else owner[:, :, :z.max()]
    if not visible.size or visible.max() >= 0:
        return None
    # Preserve the repeated addition and the vector fourth root. Even
    # returning the common temperature directly can change the last bits.
    t = float(side_c[0]) + KELVIN
    square = t * t
    fourth = square * square
    total = 0.0
    for _ in range(N_RAYS):
        total += fourth
    return np.full(len(cells), total / N_RAYS) ** 0.25 - KELVIN


def trace(grid, starts_mm: np.ndarray, up: bool, n_rays: int = N_RAYS,
          region: tuple | None = None, *, on_card: bool = False) -> View:
    """The cells and walls seen from *starts_mm*. A ray leaving a nested
    grid goes on to the side of the containing *region*."""
    if region is None:
        rlo = np.array([grid.xf[0], grid.yf[0], grid.zf[0]], float)
        rhi = np.array([grid.xf[-1], grid.yf[-1], grid.zf[-1]], float)
    else:
        rlo, rhi = (np.asarray(v, float) for v in region)
    dirs = hemisphere_directions(n_rays, 1.0 if up else -1.0)
    dtype = np.int32 if grid.owner.size <= np.iinfo(np.int32).max else np.int64
    hits = np.empty((len(starts_mm), n_rays), dtype=dtype)
    if on_card and hits.size and dtype == np.int32:
        try:
            from fyta.cfd import gpu_radiation
            gpu_radiation.cast(grid, np.asarray(starts_mm, float), dirs, rlo, rhi, hits)
            return View(hits, grid.owner.shape)
        except Exception:
            logging.getLogger(__name__).debug("Tracing the radiation view on the CPU", exc_info=True)
    _cast(np.asarray(grid.xf, float), np.asarray(grid.yf, float), np.asarray(grid.zf, float),
          grid.owner, np.asarray(starts_mm, float), dirs, rlo, rhi, hits)
    return View(hits, grid.owner.shape)


def surroundings(grid, t_cell_c: np.ndarray, starts_mm: np.ndarray, up: bool,
                 side_c: list[float], n_rays: int = N_RAYS,
                 region: tuple | None = None) -> np.ndarray:
    """Each start point's surroundings (deg C), looking up (+z) or down.
    *t_cell_c*: each solid cell's temperature (C); *side_c*: the six sides'
    (west east south north bottom top, an open side's the room's).
    *region*: ``(lo, hi)`` (mm) of the region round a nested *grid*, whose
    sides the rays leaving the grid go on to; None: the grid's own."""
    return trace(grid, starts_mm, up, n_rays, region).surroundings(t_cell_c, side_c)
