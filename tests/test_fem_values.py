"""Boundary and sheet contributions before the board factorisation."""
from __future__ import annotations

import numpy as np
import pytest
import shapely

from fyta.thermal import fem as F
from fyta.thermal.mesh import build_mesh


@pytest.mark.parametrize("hole", [False, True])
def test_pattern_gives_the_same_sorted_boundary_edges(hole):
    shape = shapely.box(-3, -4, 5, 8)
    if hole:
        shape = shape.difference(shapely.Point(1, 1).buffer(1.2))
    mesh = build_mesh(shape, [shape], [1], max_area_mm2=0.3)
    model = F.ThermalModel(mesh=mesh, layers=[], r_between=[], top=F.Face(), bottom=F.Face())
    expected = model.edge_lengths_mm()
    mesh._cache.clear()
    pattern = F._sheet_pattern(mesh)
    edges = pattern.boundary_edges()
    assert np.all(edges[:, 0] < edges[:, 1])
    assert np.all(np.diff(edges[:, 0] * mesh.n_nodes + edges[:, 1]) > 0)
    np.testing.assert_array_equal(model.edge_lengths_mm(), expected)


@pytest.mark.parametrize("layers", [1, 3])
def test_stacked_values_match_a_single_ordered_scatter(layers):
    rng = np.random.default_rng(741)
    r, c = rng.integers(0, 20, size=(2, 180))
    sheet = F._SheetPattern(r, c, 20)
    inner = () if layers == 1 else (3, 1)
    base = F._Base(sheet, layers, inner)
    r, c = rng.integers(0, base.n, size=(2, 0 if layers == 1 else 205))
    st = F._Structure(base, 0, 0, r, c)
    values = [rng.normal(size=len(sheet.indices)) for _ in range(layers + sum(inner))]
    loose = rng.normal(size=len(st.loose_at))
    diag = rng.normal(size=base.n)
    expected = np.bincount(st.loose_at, weights=loose, minlength=st.nnz).astype(float)
    expected[st.sheet_at] += np.concatenate(values)
    expected[st.diag_at] += diag
    matrix = st.matrix(values, loose, diag)
    np.testing.assert_array_equal(matrix.data, expected)
    assert matrix.data.dtype == np.float64
