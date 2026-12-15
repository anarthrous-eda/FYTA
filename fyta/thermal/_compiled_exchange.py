"""Optional C++ kernels for repeated board exchanges.

Select once per workspace. The portable kernels also handle the less common
storage formats. A rejected native call must propagate, as repeating a
partially written update could corrupt the board.
"""
from __future__ import annotations

import numpy as np

from fyta.thermal import _native
from fyta.thermal.convection import KELVIN, SIGMA_SB

_OPERATIONS = ("face_terms", "finish_terms", "matrix_vector", "peak_change", "change_entries")
_LIMIT = 50_000_000


def _portable():
    from fyta.thermal import _exchange
    return _exchange


def kernels():
    native = _native.board_setup()
    if all(callable(getattr(native, name, None)) for name in _OPERATIONS):
        return _Compiled(native)
    return _portable()


def _matrix(indptr, indices, data):
    return _native.indices(indptr), _native.indices(indices), data


def _vectors(*arrays):
    return all(a.dtype == np.float64 and a.ndim == 1 and a.flags.c_contiguous
               and a.flags.aligned and 0 < a.size <= _LIMIT for a in arrays)


def laminate_plan(model, merged, a):
    """Share the fixed in-plane terms of two or three identical hidden
    sheets. The extension checks their complete patterns and values.
    The host and the card can still change every film and coupling."""
    if model.extras or not model.inner_sheets or not np.shares_memory(a.data, merged._data):
        return None
    layers = [(i, n) for i, n in enumerate(model.inner_sheets) if n]
    if len(layers) != 1 or layers[0][1] not in (2, 3):
        return None
    native = _native.board_setup()
    prepare = getattr(native, "prepare_laminate", None)
    multiply = getattr(native, "laminate_product", None)
    if not callable(prepare) or not callable(multiply):
        return None
    layer, sheets = layers[0]
    base, width = model._inner_base(), model.mesh.n_nodes
    active = int(a.indptr[base])
    if (merged.film_rows != base or len(merged._diag) != base
            or np.any(merged._diag >= active) or np.any(merged._at >= active)):
        return None
    try:
        plan = prepare(_matrix(a.indptr, a.indices, a.data), base, width, layer * width, sheets)
    except (ValueError, MemoryError):
        return None
    if plan is None:
        return None
    workers = _native.worker_count()

    def product(data, x, out, rhs):
        multiply(plan, workers, data[:active], x, out, rhs if len(rhs) else None)

    return product


class _Compiled:
    laminate_plan = staticmethod(laminate_plan)

    def __init__(self, native):
        self.native = native
        self.workers = _native.worker_count()

    def diagonal(self, data, positions, base, values):
        if not _vectors(data, base, values):
            return _portable().diagonal(data, positions, base, values)
        self.native.change_entries(self.workers, data, _native.indices(positions), base, values)

    def gather(self, data, index, out):
        if not _vectors(data, out):
            return _portable().gather(data, index, out)
        self.native.change_entries(self.workers, data, _native.indices(index), out, None)

    def matvec(self, indptr, indices, data, x, out, rhs):
        if (len(x) != len(out) or indptr.dtype != np.int32 or indices.dtype != np.int32
                or not _vectors(data, x, out) or (len(rhs) and not _vectors(rhs))):
            return _portable().matvec(indptr, indices, data, x, out, rhs)
        self.native.matrix_vector(self.workers, _matrix(indptr, indices, data), x, out,
                                  rhs if len(rhs) else None)

    def maximum(self, values, before):
        if not _vectors(values) or (len(before) and not _vectors(before)):
            return _portable().maximum(values, before)
        return self.native.peak_change(self.workers, values, before if len(before) else None)

    @staticmethod
    def cube(kelvin, out):
        np.power(kelvin, 3, out=out)

    def surface(self, kelvin, ambient, surround, area, emissivity, air, gc, cube,
                gr, tangent, weighted, diag, extra, newton):
        arrays = (kelvin, surround, area, air, gc, weighted, gr, tangent, diag, extra, newton)
        if cube is not weighted or not _vectors(*arrays):
            return _portable().surface(kelvin, ambient, surround, area, emissivity, air, gc,
                                       cube, gr, tangent, weighted, diag, extra, newton)
        self.native.face_terms(self.workers, len(area), arrays, ambient,
                               emissivity * SIGMA_SB, KELVIN)

    def complete(self, rise, sources, diag, extra, newton):
        arrays = (rise, sources, newton, diag, extra)
        if not _vectors(*arrays):
            return _portable().complete(rise, sources, diag, extra, newton)
        self.native.finish_terms(self.workers, len(extra), arrays)

    # Only the CPU's preconditioned solve needs these recurrences.
    def update(self, dest, x, p, r, ap, alpha):
        update = getattr(self.native, "cg_update", None)
        if not callable(update) or not _vectors(dest, x, p, r, ap):
            return _portable().update(dest, x, p, r, ap, alpha)
        update(self.workers, (p, ap, dest, r), x, alpha)

    def direction(self, p, z, beta):
        direction = getattr(self.native, "cg_direction", None)
        if not callable(direction) or not _vectors(p, z):
            return _portable().direction(p, z, beta)
        direction(self.workers, len(p), (z, p), beta)
