"""Direct and fallback packing of the PARDISO pattern."""
from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from fyta.thermal import _native
from fyta.thermal import fem as F


def _extension():
    pack = getattr(_native.board_setup(), "upper_triangle", None)
    if pack is None:
        pytest.skip("Optional compiled CSR packing not built")
    return pack


def _expected(ptr, col):
    rows = np.repeat(np.arange(len(ptr) - 1), np.diff(ptr))
    upper = np.flatnonzero(col >= rows)
    counts = np.bincount(rows[upper], minlength=len(ptr) - 1)
    return upper, 1 + np.r_[0, np.cumsum(counts)], col[upper] + 1


@pytest.mark.parametrize("width", [np.int32, np.int64])
@pytest.mark.parametrize("workers", [1, 3, 8, 32])
def test_branches_and_asymmetric_rows_match_the_generic_map(width, workers):
    pack = _extension()
    a = sp.random(217, 217, 0.04, random_state=9, format="csr") + sp.eye(217, format="csr")
    a.sort_indices()
    ptr, col = a.indptr.astype(width), a.indices
    ptr.flags.writeable = col.flags.writeable = False
    result = pack(ptr, col, workers)
    for got, expected in zip(result, _expected(ptr, col), strict=True):
        assert got.dtype == np.int32 and got.flags.c_contiguous
        np.testing.assert_array_equal(got, expected)


def test_compiled_map_rejects_invalid_patterns():
    pack = _extension()
    p, c = np.array([0, 2, 4], np.int64), np.array([0, 1, 0, 1], np.int32)
    for ptr, col in [(p[::2], c), (p, c.astype(np.uint32)), (p, c.astype(">i4")),
                     (p.astype(float), c), (p, c[:, None]), (p, c[::-1]),
                     (p, np.array([0, 1, 0, 0], np.int32)), (p, c - 1), (p, c + 1),
                     (p, c[:-1]), (p - 1, c), (p + 1, c),
                     (np.array([0, 2**40, 4], np.int64), c),
                     (np.array([0, 0, 4], np.int32), c),
                     (np.array([0, 1, 3], np.int64), np.array([1, 0, 1], np.int32))]:
        with pytest.raises(ValueError):
            pack(ptr, col, 2)
    for workers in (0, 33):
        with pytest.raises(ValueError):
            pack(p, c, workers)
    np.testing.assert_array_equal(pack(p, c, 1)[0], [0, 1, 3])


@pytest.mark.parametrize("availability", ["none", "older", "failed", "compiled"])
def test_analysis_keeps_the_same_inputs_and_data(monkeypatch, availability):
    pack = _extension() if availability == "compiled" else None
    called = []

    class Native:
        @staticmethod
        def upper_triangle(ptr, col, workers):
            called.append(workers)
            if pack is None:
                raise ValueError
            return pack(ptr, col, workers)

    module = {"none": None, "older": object()}.get(availability, Native)
    monkeypatch.setattr(_native, "board_setup", lambda: module)
    monkeypatch.setattr(F, "_new_pardiso", lambda _: None)
    monkeypatch.setattr(F, "_mkl_workers", lambda _: 12)
    monkeypatch.setattr(F._Pardiso, "_call", lambda self, phase: None)
    a = sp.diags([-1., 4., -1.], [-1, 0, 1], shape=(41000, 41000), format="csr")
    a.sort_indices()
    solver = F._Pardiso(F._diagonal_positions(a))
    try:
        solver.analyse(a.indptr, a.indices, a.data)
        assert called == ([8] if availability in ("compiled", "failed") else [])
        expected = _expected(a.indptr, a.indices)
        got = solver._upper, solver._ia, solver._ja
        for actual, wanted in zip(got, expected, strict=True):
            assert actual is not None
            np.testing.assert_array_equal(actual, wanted)
        assert solver._data is not None
        np.testing.assert_array_equal(solver._data, a.data[expected[0]])
        assert solver.matches(a)
    finally:
        solver.release()
