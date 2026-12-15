"""A spatial index on either side of an intersection gives the same hits."""
from __future__ import annotations

import numpy as np
import pytest
import shapely

from fyta.thermal import mesh as M


def test_many_short_edges_match_the_triangle_index(monkeypatch):
    plate = shapely.box(0, 0, 20, 20)
    mesh = M.build_mesh(plate, [plate], [1], max_area_mm2=0.25)
    x, y = np.meshgrid(np.arange(0, 22, 2), np.arange(0, 22, 2))
    holes = shapely.MultiPolygon(list(shapely.buffer(
        shapely.points(x.ravel(), y.ravel()), 0.55, quad_segs=5)))
    for shape in (holes, plate.difference(holes)):
        ref = M.coverage(mesh.tri_polygons(), mesh.tri_area, shape)
        prepared = shapely.is_prepared(shape)
        with monkeypatch.context() as patch:
            patch.setattr(M, "_cut", lambda *a: pytest.fail("built the triangle index"))
            got = mesh.tri_share(shape)
        np.testing.assert_array_equal(got, ref)
        assert shapely.is_prepared(shape) == prepared


def test_few_long_edges_still_use_the_triangle_index(monkeypatch):
    plate = shapely.box(0, 0, 30, 30)
    mesh = M.build_mesh(plate, [plate], [1], max_area_mm2=0.2)
    strip = shapely.box(10, 0, 25, 30)
    ref = M.coverage(mesh.tri_polygons(), mesh.tri_area, strip)
    calls = []
    old = M._cut

    def count(polys, seg):
        calls.append(len(polys))
        return old(polys, seg)

    monkeypatch.setattr(M, "_cut", count)
    np.testing.assert_array_equal(mesh.tri_share(strip), ref)
    assert len(calls) == 1
