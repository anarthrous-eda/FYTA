"""Trace a radiation view once, alongside the solved-air work on CUDA.

One thread per ray. Keep the hits on the host for subsequent temperature
updates. See :mod:`fyta.cfd.radiation` for the method and the CPU version.
"""
from __future__ import annotations

from functools import cache

import numpy as np

from fyta.cfd import gpu

_SOURCE = r"""
// A fine grid may cover just part of a room. Past its edge the ray
// continues to the room boundary. Ties go to x, then y, then z.
__device__ int leaving(double x, double y, double z, double dx, double dy, double dz,
                       const double* lo, const double* hi) {
    double best = 1.e300;
    int side = 5;
    if (dx != 0.) {
        double t = ((dx > 0 ? hi[0] : lo[0]) - x) / dx;
        if (t < best) { best = t; side = dx > 0 ? 1 : 0; }
    }
    if (dy != 0.) {
        double t = ((dy > 0 ? hi[1] : lo[1]) - y) / dy;
        if (t < best) { best = t; side = dy > 0 ? 3 : 2; }
    }
    if (dz != 0.) {
        double t = ((dz > 0 ? hi[2] : lo[2]) - z) / dz;
        if (t < best) side = dz > 0 ? 5 : 4;
    }
    return -1 - side;
}

extern "C" __global__ void cast(
    int n, int rays, int nx, int ny, int nz,
    const double* fx, const double* fy, const double* fz, const unsigned char* solid,
    const double* starts, const int* first, const double* directions,
    const double* lo, const double* hi, int* hits) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    int p = (t / rays) * 3, r = (t % rays) * 3;
    double x = starts[p], y = starts[p+1], z = starts[p+2];
    double dx = directions[r], dy = directions[r+1], dz = directions[r+2];
    int i = first[p], j = first[p+1], k = first[p+2];
    int sx = dx > 0 ? 1 : -1, sy = dy > 0 ? 1 : -1, sz = dz > 0 ? 1 : -1;
    int hit = -6;
    for (int step = 0; step < nx + ny + nz + 3; ++step) {
        double bx = fx[i + (sx > 0)], by = fy[j + (sy > 0)], bz = fz[k + (sz > 0)];
        double tx = dx == 0. ? 1.e300 : (bx - x) / dx;
        double ty = dy == 0. ? 1.e300 : (by - y) / dy;
        double tz = dz == 0. ? 1.e300 : (bz - z) / dz;
        if (tx <= ty && tx <= tz) {
            x = bx; y += dy * tx; z += dz * tx; i += sx;
        } else if (ty <= tz) {
            x += dx * ty; y = by; z += dz * ty; j += sy;
        } else {
            x += dx * tz; y += dy * tz; z = bz; k += sz;
        }
        if ((unsigned)i >= (unsigned)nx || (unsigned)j >= (unsigned)ny ||
                (unsigned)k >= (unsigned)nz) {
            hit = leaving(x, y, z, dx, dy, dz, lo, hi);
            break;
        }
        int cell = (i * ny + j) * nz + k;
        if (solid[cell]) { hit = cell; break; }
    }
    hits[t] = hit;
}
"""


@cache
def _kernel():
    # Combining the multiply and add in a step can send a ray on the
    # edge of a voxel into a different cell.
    return gpu._cp.RawKernel(_SOURCE, "cast", options=("--std=c++14", "--fmad=false"))


def cast(grid, starts, directions, lo, hi, hits):
    """Fill a 32-bit hit array. Take starting cells from the same face intervals as the CPU."""
    cp = gpu._cp
    faces = (grid.xf, grid.yf, grid.zf)
    n, rays = hits.shape
    if (hits.dtype != np.int32 or starts.shape != (n, 3) or directions.shape != (rays, 3)
            or lo.shape != (3,) or hi.shape != (3,)
            or max(hits.size, starts.size, directions.size, sum(grid.owner.shape)) >= 2**31 - 128
            or any(f.shape != (s + 1,) for f, s in zip(faces, grid.owner.shape, strict=True))):
        raise ValueError("Unsupported radiation grid")
    first = np.column_stack([np.clip(np.searchsorted(f, x, side="right") - 1, 0, len(f) - 2)
                             for f, x in zip(faces, starts.T, strict=True)]).astype(np.int32)

    def doubles(a):
        return cp.asarray(np.ascontiguousarray(a, np.float64))

    out = cp.empty(hits.shape, cp.int32)
    solid = cp.asarray(np.ascontiguousarray(grid.owner >= 0, np.uint8))
    sizes = (hits.size, rays, *grid.owner.shape)
    args = (*(np.int32(v) for v in sizes), *(doubles(f) for f in faces), solid,
            doubles(starts), cp.asarray(first), doubles(directions), doubles(lo), doubles(hi), out)
    _kernel()(((hits.size + 127) // 128,), (128,), args)
    out.get(out=hits)
