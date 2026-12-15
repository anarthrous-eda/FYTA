"""Repeated sparse gap couplings must preserve the order of duplicate sums."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import shapely

from fyta.thermal import fem as F
from tests.test_fem_closed_form import _sheet_model


def test_unsorted_duplicate_gap_entries_keep_the_csr_sum_order():
    rng = np.random.default_rng(735)
    n = 211
    rows, cols = rng.integers(0, n, size=(2, 3500))
    rows[::3] = 91
    cols[::3] = 91
    cols[1::4] = rows[1::4]
    pattern = F._GapPattern(rows, cols, n)
    for _ in range(5):
        values = rng.normal(size=len(rows)) * np.exp(rng.uniform(-10, 10, size=len(rows)))
        reference = sp.coo_matrix((values, (rows, cols)), shape=(n, n)).tocsr()
        got = pattern.matrix(values)
        for key in ("indptr", "indices", "data"):
            np.testing.assert_array_equal(getattr(got, key), getattr(reference, key))


def test_repeated_gaps_follow_the_current_temperature_and_emissivity():
    model = _sheet_model(shapely.box(0, 0, 10, 10), max_area=0.1, radiation=True)
    rng = np.random.default_rng(13)
    areas = model.mesh.node_area()
    for i in range(3):
        ids = rng.choice(model.mesh.n_nodes, 100, replace=False)
        model.bodies.append(F.PartBody(f"U{i}", 0, 10.0, 5.0, height_mm=1.5, gap_mm=0.1,
                                         shade_nodes=ids, shade_area_mm2=areas[ids]))
    work = F._ExchangeWorkspace(model)
    for emissivity in (0.95, 0.65, 0.2):
        model.bodies[0].emissivity = emissivity
        rise = rng.normal(size=model.n_unknowns, scale=20.0)
        ref = model._gap_matrix(rise, 25.0, work.bodies)
        got = model._gap_matrix(rise, 25.0, work.bodies, work)
        assert got is not None and ref is not None
        np.testing.assert_array_equal(got.data, ref.data)
        np.testing.assert_array_equal(got.indptr, ref.indptr)
        np.testing.assert_array_equal(got.indices, ref.indices)


def test_merging_rows_with_and_without_new_columns():
    k = sp.eye(8, format="csr")
    merged = F._Merged(k, np.arange(8))
    diag = np.arange(1, 9, dtype=float)
    rows = np.array([1, 2, 2, 2, 5, 7])
    cols = np.array([7, 1, 2, 3, 5, 1])
    new = sp.coo_matrix((np.arange(1., 7.), (rows, cols)), shape=k.shape).tocsr()
    for extra in (k, new, k):
        reference = (k + sp.diags(diag) + extra).tocsr()
        reference.sort_indices()
        got = merged.matrix(diag, extra)
        np.testing.assert_array_equal(got.indptr, reference.indptr)
        np.testing.assert_array_equal(got.indices, reference.indices)
        np.testing.assert_array_equal(got.data, reference.data)
