"""Fast mesh queries against the unrestricted geometry calculations."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import shapely
from scipy.spatial import KDTree

from fyta.importers.altium.extract import Pt2D, RawPad
from fyta.thermal import mesh as M
from fyta.thermal.build import _dissolved, disc_weights, part_shapes


def _plate(n=64):
    x, y = np.meshgrid(np.arange(n + 1), np.arange(n + 1))
    xy = np.column_stack((x.ravel(), y.ravel())).astype(float)
    p = (x + y * (n + 1))[:-1, :-1].ravel()
    tris = np.vstack((np.column_stack((p, p + 1, p + n + 2)),
                      np.column_stack((p, p + n + 2, p + n + 1))))
    return M.ThermalMesh(xy, tris, np.ones((1, len(tris))), [1], np.array([], int))


@pytest.mark.parametrize("n", [1, 8, 9, 150])
def test_box_filter_keeps_every_possible_intersection(n):
    """Thin segments, edge contacts, and probes outside the mesh."""
    rng = np.random.default_rng(28)
    lo = rng.uniform(-10, 10, (1200, 2))
    hi = lo + rng.uniform(0, 0.3, lo.shape)
    start = rng.uniform(-12, 12, (n, 2))
    end = start + rng.uniform(0, 0.5, start.shape)
    start[0] = end[0] = hi[0]
    if n > 1:
        start[1] = (-11, -0.5)
        end[1] = (11, -0.5)
    need = np.any(np.all((hi[:, None] >= start) & (lo[:, None] <= end), axis=-1), axis=1)
    got = M._overlap_candidates(lo, hi, start, end)
    assert np.all(np.isin(np.nonzero(need)[0], got))
    assert len(got) < len(lo)


def test_prefiltered_shares_match_all_triangles(monkeypatch):
    """Include both grid-aligned and oblique edges, holes, and a feature
    entirely inside one triangle. The striped case also splits the clips
    between workers."""
    monkeypatch.setattr(M.os, "cpu_count", lambda: 4)
    plate = _plate()
    poly = shapely.polygons(plate.xy[plate.tris])
    stripes = [shapely.box(i, -1, i + 0.7, 65) for i in range(0, 64, 3)]
    shape = shapely.box(4, 5, 45, 60).difference(shapely.Point(30, 27).buffer(3.5))
    for g in (shapely.box(25, 20, 32, 40), shapely.box(9.7, 10.02, 9.8, 10.12),
              shape, shapely.MultiPolygon(stripes)):
        got = plate.tri_share(g)
        exact = M.coverage(poly, plate.tri_area, g)
        assert np.array_equal(got, exact)
    assert "polys" not in plate._cache


def test_drill_weights_match_full_intersections():
    plate = _plate()
    holes = [(i + 0.2, 1.0 + 0.7 * i, 1.5) for i in range(0, 64, 6)]
    holes += [(13.0, 44.0, 0.0), (-10.0, 40.0, 0.3)]
    result = disc_weights(plate, holes)
    assert "polys" not in plate._cache
    polys = shapely.polygons(plate.xy[plate.tris])
    for (x, y, r), (nodes, weights) in zip(holes, result, strict=True):
        disc = shapely.Point(x, y).buffer(r, quad_segs=8)
        areas = shapely.area(shapely.intersection(polys, disc))
        ref = np.bincount(plate.tris.ravel(), weights=np.repeat(areas / 3, 3))
        nz = np.nonzero(ref)[0]
        if len(nz):
            assert nodes is not None and weights is not None
            assert np.array_equal(nodes, nz)
            assert np.allclose(weights, ref[nz] / ref[nz].sum(), atol=1e-15, rtol=1e-15)
        else:
            assert nodes is None and weights is None


def test_unweighted_areas_are_not_shared_with_callers():
    plate = _plate(10)
    expected = plate.node_area(np.ones(plate.n_tris))
    for _ in range(2):
        areas = plate.node_area()
        assert np.array_equal(areas, expected)
        areas[:] = -1
    assert np.array_equal(plate.node_area(), expected)
    assert np.array_equal(plate.node_area(np.zeros(plate.n_tris)), np.zeros(plate.n_nodes))


def test_cached_pads_follow_layer_geometry_and_body_changes():
    p = RawPad(center=Pt2D(0, 0), width_mm=0.5, height_mm=0.5, hole_mm=0.1,
               shape=2, rotation_deg=0, layer_id=74, net_index=0, designator="1",
               component_index=0, is_through_hole=True, is_smt=False,
               layer_variations=((32, 2, 0.75, 0.5, 0),))
    comp = SimpleNamespace(center=p.center, rotation_deg=0, parameters={})
    pads = [replace(p, center=Pt2D(i, 0)) for i in range(8)]
    board = SimpleNamespace(extract=SimpleNamespace(pads=pads, pcb_components=[comp]))
    top, body1, _ = part_shapes(board, 0, 1, (10, 1))
    same, body2, _ = part_shapes(board, 0, 1, (11, 1))
    assert same.wkb == top.wkb and same is not top
    assert body1.area == 10 and body2.area == 11
    bottom, _, _ = part_shapes(board, 0, 32, None)
    assert bottom.area > top.area
    pads[0] = replace(p, width_mm=0.25)
    changed, _, _ = part_shapes(board, 0, 1, None)
    assert changed.area < top.area


def test_dissolve_repairs_overlapping_regions():
    a = shapely.box(0, 0, 2, 1)
    b = shapely.box(1, 0, 3, 1)
    raw = shapely.MultiPolygon([a, b])
    expected = shapely.union_all(shapely.make_valid(raw))
    area = _dissolved(raw)
    assert area is not None and area.is_valid and area.area == expected.area


def test_disjoint_pads_keep_the_union_order_within_one_triangle():
    pads = [shapely.Point(x, 0.1).buffer(0.011, quad_segs=3)
            for x in np.linspace(0.75, 0.05, 16)]
    region = shapely.MultiPolygon(pads)
    pieces = shapely.get_parts(shapely.union_all(shapely.make_valid(region)))
    reference = shapely.union_all(pieces)
    for _ in range(2):
        actual = _dissolved(region)
        assert actual is not None and actual.wkb == reference.wkb


def test_nearby_matches_tree_including_ties_and_limits():
    rng = np.random.default_rng(4)
    for n in (100, 1500):
        points = rng.uniform(-1, 1, (n, 2))
        queries = rng.uniform(-1, 1, (n, 2))
        radius = 0.25
        for ties in (False, True):
            if ties:
                points[:2] = [[10, 10], [10.5, 10]]
                queries[:2] = [[10.25, 10], [10, 10.25]]
            d, j = M._nearby(points, queries, radius, indices=True)
            ref, where = KDTree(points).query(queries)
            inside = ref <= radius
            assert np.array_equal(np.isfinite(d), inside)
            assert np.array_equal(d[inside], ref[inside])
            assert np.array_equal(j[inside], where[inside])
            assert np.all(j[~inside] == -1)
