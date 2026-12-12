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

import math

import numpy as np
from numba import njit, prange

from fyta.thermal.convection import KELVIN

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
def _cast(xf, yf, zf, owner, t_cell, starts, dirs, side_t, rlo, rhi, out):
    """For each start point, the mean T^4 (K^4) its rays see. *t_cell*: the
    held temperature (K) of each solid cell; *side_t*: the six sides' (K),
    an open side the room's surroundings'; *rlo*, *rhi*: the region's box,
    the sides a ray leaving the grid goes on to."""
    nx, ny, nz = owner.shape
    for p in prange(starts.shape[0]):
        acc = 0.0
        for r in range(dirs.shape[0]):
            x, y, z = starts[p, 0], starts[p, 1], starts[p, 2]
            dx, dy, dz = dirs[r, 0], dirs[r, 1], dirs[r, 2]
            i = _cell_of(xf, x)
            j = _cell_of(yf, y)
            k = _cell_of(zf, z)
            sx = 1 if dx > 0 else -1
            sy = 1 if dy > 0 else -1
            sz = 1 if dz > 0 else -1
            seen = -1.0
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
                        seen = side_t[_region_side(x, y, z, dx, dy, dz, rlo, rhi)]
                        break
                elif ty <= tz:
                    x, y, z = x + dx * ty, by, z + dz * ty
                    j += sy
                    if j < 0 or j >= ny:
                        seen = side_t[_region_side(x, y, z, dx, dy, dz, rlo, rhi)]
                        break
                else:
                    x, y, z = x + dx * tz, y + dy * tz, bz
                    k += sz
                    if k < 0 or k >= nz:
                        seen = side_t[_region_side(x, y, z, dx, dy, dz, rlo, rhi)]
                        break
                if owner[i, j, k] >= 0:
                    seen = t_cell[i, j, k]
                    break
            if seen < 0.0:
                seen = side_t[5]
            acc += seen ** 4
        out[p] = acc / dirs.shape[0]


def surroundings(grid, t_cell_c: np.ndarray, starts_mm: np.ndarray, up: bool,
                 side_c: list[float], n_rays: int = N_RAYS,
                 region: tuple | None = None) -> np.ndarray:
    """Each start point's surroundings (deg C), looking up (+z) or down.
    *t_cell_c*: each solid cell's temperature (C); *side_c*: the six sides'
    (west east south north bottom top, an open side's the room's).
    *region*: ``(lo, hi)`` (mm) of the region round a nested *grid*, whose
    sides the rays leaving the grid go on to; None: the grid's own."""
    if region is None:
        rlo = np.array([grid.xf[0], grid.yf[0], grid.zf[0]], float)
        rhi = np.array([grid.xf[-1], grid.yf[-1], grid.zf[-1]], float)
    else:
        rlo, rhi = (np.asarray(v, float) for v in region)
    dirs = hemisphere_directions(n_rays, 1.0 if up else -1.0)
    out = np.empty(len(starts_mm))
    t_k = np.where(np.isfinite(t_cell_c), t_cell_c + KELVIN, 0.0)
    _cast(np.asarray(grid.xf, float), np.asarray(grid.yf, float), np.asarray(grid.zf, float),
          grid.owner, t_k, np.asarray(starts_mm, float), dirs,
          np.asarray(side_c, float) + KELVIN, rlo, rhi, out)
    return out ** 0.25 - KELVIN
