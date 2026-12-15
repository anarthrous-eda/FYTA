"""Trilinear interpolation between two rectilinear air grids."""
from __future__ import annotations

from itertools import product

import numpy as np


def axis_terms(src: np.ndarray, dst: np.ndarray, *, extrapolate: bool):
    """The bracketing indices and weights on one axis, in double precision."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    # A nested boundary sees the gradient beyond the outer centres.
    # A warm start on a larger domain takes the nearest inside value.
    x = dst if extrapolate else np.clip(dst, src[0], src[-1])
    reverse = src[-1] < src[0]
    if reverse:
        src = src[::-1]
    if not np.all(np.diff(src) > 0):
        raise ValueError("Grid coordinates must be strictly monotone")
    if len(src) == 1:
        lo = hi = np.zeros(len(dst), dtype=np.intp)
        t = np.zeros(len(dst))
    else:
        lo = np.clip(np.searchsorted(src, x, side="right") - 1, 0, len(src) - 2)
        hi = lo + 1
        t = (x - src[lo]) / (src[hi] - src[lo])
        if reverse:
            lo, hi = len(src) - 1 - lo, len(src) - 1 - hi
    if not extrapolate and np.all((t == 0) | (t == 1)):
        # A warm start has already checked that all values are finite.
        # For an aligned axis the other corner contributes only zeros.
        return ((np.where(t == 0, lo, hi), np.ones_like(t)),)
    return (lo, 1.0 - t), (hi, t)


def resample(values: np.ndarray, axes: list) -> np.ndarray:
    """Transfer a finite field, preserving the corner and product order of
    RegularGridInterpolator. Small slabs avoid a dense volume of xyz queries.
    """
    nx, ny, nz = (len(axis[0][0]) for axis in axes)
    out = np.zeros((nx, ny, nz))
    flat = values.ravel()
    step = max(1, 65536 // max(1, ny * nz))
    for start in range(0, nx, step):
        sl = slice(start, start + step)
        for (i, wx), (j, wy), (k, wz) in product(*axes):
            offset = (i[sl, None] * values.shape[1] + j) * values.shape[2]
            weight = wx[sl, None, None] * wy[None, :, None] * wz[None, None, :]
            out[sl] += flat[offset[:, :, None] + k] * weight
    return out
