"""Compiled inner loops for repeated solves of the board during solved air.

The portable path uses Numba. The correlations can use the NumPy and
SciPy paths in :mod:`fyta.thermal.fem` without compiling these kernels.
Each thread owns a row or an unknown. Dot products, norms, stopping tests
and the sparse factorisation are shared with the ordinary board solve.
"""
from __future__ import annotations

import math
from functools import cache

import numpy as np
from numba import njit, prange

from fyta.thermal._compiled_exchange import laminate_plan as laminate_plan
from fyta.thermal.convection import KELVIN, SIGMA_SB


@njit(cache=True, parallel=True)
def gather(data, index, out):
    for i in prange(len(index)):
        out[i] = data[index[i]]


@njit(parallel=True, cache=True)
def diagonal(data, positions, base, values):
    """Write every diagonal from the conductivity and this step's losses."""
    for i in prange(len(values)):
        data[positions[i]] = base[i] + values[i]


@njit(parallel=True, cache=True)
def matvec(indptr, indices, data, x, out, rhs):
    """A CSR product or the residual. Sum each row in SciPy's order."""
    for i in prange(len(out)):
        s = 0.0
        for j in range(indptr[i], indptr[i + 1]):
            s += data[j] * x[indices[j]]
        out[i] = rhs[i] - s if len(rhs) else s


@njit(parallel=True, cache=True)
def maximum(values, before):
    """Absolute peak or change. Like numpy.max, propagate a NaN."""
    high = 0.0
    bad = 0
    for i in prange(len(values)):
        v = values[i] - before[i] if len(before) else values[i]
        high = max(high, abs(v))
        if math.isnan(v):
            bad += 1
    return math.nan if bad else high


@njit(parallel=True, cache=True)
def update(dest, x, p, r, ap, alpha):
    """Update a PCG iterate and its residual without temporary vectors."""
    for i in prange(len(x)):
        dest[i] = x[i] + alpha * p[i]
        r[i] -= alpha * ap[i]


@njit(parallel=True, cache=True)
def direction(p, z, beta):
    """The next search direction in place of the old one."""
    for i in prange(len(p)):
        p[i] = p[i] * beta + z[i]


@njit(parallel=True, cache=True)
def _power(values, exponent, out):
    # A literal cube can become two multiplies and round differently.
    for i in prange(len(out)):
        out[i] = math.pow(values[i], exponent)


@cache
def _same_cubes() -> bool:
    """Math libraries can differ across devices and NumPy builds."""
    probes = np.linspace(1.1, 1_800.7, 8191)
    actual = np.empty_like(probes)
    try:
        _power(probes, 3.0, actual)
    except Exception:  # noqa: BLE001 - the NumPy path is always available
        return False
    return np.array_equal(actual, probes ** 3)


def cube(kelvin, out):
    if _same_cubes():
        _power(kelvin, 3.0, out)
    else:
        np.power(kelvin, 3, out=out)


@njit(parallel=True, cache=True, error_model="numpy")
def surface(kelvin, ambient, surround, area, emissivity, air, gc, cube,
            gr, tangent, weighted, diag, extra, newton):
    """The solved face's radiation, convection and tangent, in one pass.
    Cube is the same array power as in fem._rad_tangent_ratio."""
    for i in prange(len(area)):
        t = kelvin[i]
        s = surround[i] + KELVIN
        squares = t * t + s * s
        w = emissivity * SIGMA_SB * (t + s) * squares * area[i]
        g = w * 1e-6
        c = g * (4.0 * cube[i] / ((t + s) * squares) - 1.0)
        weighted[i] = w
        gr[i] = g
        tangent[i] = c
        newton[i] += c
        diag[i] += g
        diag[i] += gc[i]
        extra[i] += g * (surround[i] - ambient)
        extra[i] += gc[i] * air[i]


@njit(parallel=True, cache=True)
def complete(rise, sources, diag, extra, newton):
    """Add the tangent correction to the linear system and its forcing."""
    for i in prange(len(extra)):
        diag[i] += newton[i]
        extra[i] = sources[i] + (extra[i] + newton[i] * rise[i])

