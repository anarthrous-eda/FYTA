"""Stored region weights must preserve the original order of summation."""
from __future__ import annotations

import copy

import numpy as np
import pytest
import shapely

from fyta.thermal import build as B
from fyta.thermal import mesh as M


def _board():
    shape = shapely.box(0, 0, 20, 20)
    return M.build_mesh(shape, [shape], [1], max_area_mm2=0.3)


def test_saved_area_weights_skip_the_pad_union(monkeypatch):
    mesh = _board()
    pads = shapely.MultiPolygon([shapely.Point(x, 7).buffer(0.15)
                                for x in np.linspace(16, 4, 20)])
    reference = B.share_weights(mesh, mesh.tri_share(B._dissolved(pads)))
    first = B.area_weights(mesh, pads)
    assert first is not None and reference is not None
    stored = copy.copy(mesh)
    stored._cache = mesh.sparse_weights()
    monkeypatch.setattr(B, "_dissolved", lambda p: pytest.fail("repeated union"))
    again = B.area_weights(stored, shapely.from_wkb(pads.wkb))
    assert again is not None
    for old, new, saved in zip(reference, first, again, strict=True):
        np.testing.assert_array_equal(old, new)
        np.testing.assert_array_equal(old, saved)


def test_direct_shares_do_not_stand_in_for_a_union(monkeypatch):
    mesh = _board()
    g = shapely.box(1, 1, 6, 6)
    mesh.tri_share(g)[:] = 0
    assert mesh.tri_share(g).any()
    calls = []
    dissolve = B._dissolved

    def record(shape):
        calls.append(shape)
        return dissolve(shape)

    monkeypatch.setattr(B, "_dissolved", record)
    for shape in (g, g, shapely.reverse(g), shapely.set_precision(g, 0.001, mode="pointwise")):
        result = B.area_weights(mesh, shape)
        assert result is not None
        result[0][:] = -1
        result[1][:] = 0.0
    assert len(calls) == 3
    result = B.area_weights(mesh, g)
    assert result is not None and result[0].min() >= 0 and result[1].sum() > 0.99


def test_sparse_weights_are_the_dense_sum_even_on_overlapping_pads():
    mesh = _board()
    rng = np.random.default_rng(718)
    for _ in range(40):
        xy = rng.uniform(-3, 22, size=(12, 2))
        pads = shapely.MultiPolygon(list(shapely.buffer(shapely.points(xy), 2.5, quad_segs=3)))
        dense = mesh.tri_share(B._dissolved(pads))
        expected = B.share_weights(mesh, dense)
        got = B.area_weights(mesh, pads)
        assert expected is not None and got is not None
        for a, b in zip(expected, got, strict=True):
            np.testing.assert_array_equal(a, b)
    assert B.area_weights(mesh, shapely.box(21, 21, 23, 23)) is None
    assert B.area_weights(mesh, shapely.Polygon()) is None
