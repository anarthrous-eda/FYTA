"""Matching the full overlay when pad and triangle edges just touch."""
from __future__ import annotations

import numpy as np
import shapely

from fyta.thermal import build as B
from fyta.thermal import mesh as M


def test_skip_zero_width_pairs_and_classify_only_uncut_vertices(monkeypatch):
    i, j = np.meshgrid(np.arange(33), np.arange(33))
    xy = np.column_stack((i.ravel(), j.ravel())).astype(float)
    t = (33 * j + i)[:-1, :-1].ravel()
    triangles = np.vstack((np.column_stack((t, t + 1, t + 34)),
                           np.column_stack((t, t + 34, t + 33))))
    mesh = M.ThermalMesh(xy, triangles, np.zeros((1, len(triangles))), [1], np.zeros(0, int))
    lo, hi = mesh.tri_bounds()
    monkeypatch.setattr(M.os, "cpu_count", lambda: 4)
    areas = M._intersection_areas
    counts = []

    def count(p, g, ti, pi, workers):
        counts.append(len(ti))
        return areas(p, g, ti, pi, workers)

    monkeypatch.setattr(M, "_intersection_areas", count)
    for width in (1.0, 1.0 + 1e-12, 1.0 - 1e-12):
        g = shapely.MultiPolygon([shapely.box(x, -1, x + width, 33) for x in range(0, 32, 2)])
        got = M._mesh_coverage(xy, triangles, mesh.tri_area, lo, hi, g)
        with monkeypatch.context() as patch:
            patch.setattr(M, "_CLIP_BATCH", 100000)
            ref = M.coverage(mesh.tri_polygons(), mesh.tri_area, g)
        np.testing.assert_array_equal(got, ref)
        if width == 1.0:
            assert counts[-2] < counts[-1]
    for offset in (-1, 33):
        g = shapely.box(offset, 0, offset + 1, 32)
        assert not M._mesh_coverage(xy, triangles, mesh.tri_area, lo, hi, g).any()


def test_overlapping_pad_preparation_leaves_the_same_order(monkeypatch):
    pads = [shapely.MultiPolygon([shapely.box(i * 2, j, i * 2 + 1, j + 0.5)
                                 for i in range(10)]) for j in range(5)]
    ref = [B._dissolved(g) for g in pads]
    B._union_areas_wkb.cache_clear()
    shape = shapely.box(0, 0, 5, 5)
    monkeypatch.setattr(B, "_trial_layers", lambda *args: [[]])
    monkeypatch.setattr(B, "_trial_union", lambda p: None)
    monkeypatch.setattr(B, "_merge_layers", lambda *a: [shape])
    B._mesh_with_copper({}, (), [1], lambda a: a[0], pads=pads)
    assert B._union_areas_wkb.cache_info().currsize == len(pads)
    for want, p in zip(ref, pads, strict=True):
        got = B._dissolved(p)
        assert want is not None and got is not None and got.wkb == want.wkb
