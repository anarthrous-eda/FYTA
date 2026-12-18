# Copied from FYPA (github.com/anarthrous-eda/FYPA) tests/test_fast_geometry.py at commit
# 2a038cd. Changes: import paths; FYTA's copy of _available_memory
# patched in place of pdnsolver's; the tests of FYPA's solve metadata, stub
# records and geometry layers (loader, _metadata_geometry) left out, with
# the imports only they used; strict zips for FYTA's lint rules.
# AGPL-3.0-or-later; see NOTICE.
"""Bit-level checks for batched assembly and viewer geometry."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import shapely
from shapely import geometry as geom

from fyta.geometry import _clipper_fuse as fuse
from fyta.geometry import altium_geometry as geometry
from fyta.importers.altium.extract import Pt2D, RawPad, RawRegionVertex, RawShapeBasedRegion


def _pad(**values):
    pad = RawPad(
        center=Pt2D(15.27, -11.2), width_mm=0.75, height_mm=0.35,
        hole_mm=0.0, shape=1, rotation_deg=90.0, layer_id=1,
        net_index=0, designator="1", component_index=-1,
        is_through_hole=False, is_smt=True,
    )
    return replace(pad, **values)


def test_pad_shapes_match_scalar_wkb():
    pads = [
        _pad(shape=shape, rotation_deg=angle, height_mm=h, corner_radius_pct=pct)
        for shape in (1, 2, 3, 4)
        for angle in (0.0, 90.0, 180.0, 270.0, -35.74, 360.0)
        for h in (0, 0.35, 0.75, 1.5)
        for pct in (0, 25, 100, 110)
    ]
    custom = (Pt2D(0.0, 0.0), Pt2D(1.0, 0.0), Pt2D(1.0, 1.0))
    pads.append(_pad(shape=10, custom_outlines=((1, custom, ()),)))
    batch = geometry._batch_pad_outer_shapes(pads)
    expected = [geometry._pad_outer_shape(p) for p in pads]
    assert np.array_equal(shapely.to_wkb(batch), shapely.to_wkb(expected))
    assert geometry._batch_pad_outer_shapes([]) == []


@pytest.mark.skipif(not fuse.clipper_available(), reason="pyclipr not installed")
@pytest.mark.parametrize("grid", (None, 0.001))
def test_batched_clipper_matches_scalar_wkb(monkeypatch, grid):
    monkeypatch.setenv("FYPA_FUSE_BACKEND", "clipper")
    outer = geom.box(0, 0, 10, 10).difference(geom.box(1, 1, 9, 9))
    island = geom.box(2, 2, 8, 8).difference(geom.box(3, 3, 7, 7))
    nested = geom.MultiPolygon([outer, island, geom.box(4, 4, 6, 6)])
    shapes = [
        [geom.box(0, 0, 3, 3), geom.box(2, 0, 4, 5)],
        [nested],
        [None, geom.Polygon()],
        [],
        [geom.GeometryCollection([outer, geom.Point(0, 0)])],
        [geom.box(0, 0, 0.0002, 0.0002)],
        [geom.box(0, 0, 1, 1), geom.box(3, 2, 5, 5)],
    ]
    items = list(enumerate(shapes * 40))
    expected = [fuse.clipper_union_all(raw, grid) for _, raw in items]
    actual = fuse._clipper_batch(items, grid)
    assert np.array_equal(shapely.to_wkb(actual), shapely.to_wkb(expected))
    # Through-hole pieces can be shared across layers. Repeated inputs
    # still get independent output geometries.
    assert actual[0] is not actual[len(shapes)]
    pairs = fuse.fuse_buckets(items, grid)
    assert [k for k, _ in pairs] == list(range(len(items)))
    assert np.array_equal(shapely.to_wkb([s for _, s in pairs]), shapely.to_wkb(expected))


@pytest.mark.skipif(not fuse.clipper_available(), reason="pyclipr not installed")
def test_failed_clipper_batch_replays_individual_buckets(monkeypatch):
    monkeypatch.setenv("FYPA_FUSE_BACKEND", "clipper")
    calls = []

    def broken(items, grid):
        calls.append(len(items))
        raise RuntimeError("conversion failed")

    monkeypatch.setattr(fuse, "_clipper_batch", broken)
    items = [(i, [geom.box(i, 0, i + 1, 2)]) for i in range(130)]
    actual = fuse.fuse_buckets(items, None)
    assert calls == [130]
    assert [s.wkb for _, s in actual] == [
        fuse.clipper_union_all(pieces).wkb for _, pieces in items
    ]


def test_large_pours_preserve_ring_coordinates_and_source_order():
    shell = [(0, 0), (200, 0), (200, 100), (0, 100)]
    holes = [[(x, y), (x, y + 1), (x + 1, y + 1), (x + 1, y)]
             for x in range(1, 65, 2) for y in range(1, 35, 2)]
    region = RawShapeBasedRegion(
        outline=tuple(RawRegionVertex(Pt2D(x, y)) for x, y in shell),
        holes=tuple(tuple(Pt2D(x, y) for x, y in h) for h in holes),
        layer_id=1, net_index=0, kind=0, is_polygon_outline=False,
        is_keepout=False, is_board_cutout=False,
    )
    cases = [replace(region, holes=region.holes[:n]) for n in (512, 3, 544, 0)]
    actual = geometry._shape_based_polygons(cases)
    for got, src in zip(actual, cases, strict=True):
        assert got.wkb == geom.Polygon(shell, holes[:len(src.holes)]).wkb


def test_batched_winding_keeps_scalar_path_for_slivers(monkeypatch):
    polygons = []
    for i in range(130):
        x = (i % 13) * 2.0
        y = (i // 13) * 2.0
        p = shapely.box(x, y, x + 1, y + 1)
        if i % 2:
            hole = shapely.box(x + 0.1, y + 0.1, x + 0.4, y + 0.4)
            p = p.difference(hole)
        polygons.append(shapely.reverse(p) if i % 3 else p)
    polygons.extend([shapely.box(30, 30, 30 + 1e-9, 30 + 1e-9),
                     shapely.Polygon([(35, 35), (35, 36), (35, 37)])])
    expected = [ring for poly in polygons for ring in fuse._rings_of(poly)]
    original = fuse._signed_area
    calls = []

    def scalar(ring):
        calls.append(ring)
        return original(ring)

    monkeypatch.setattr(fuse, "_signed_area", scalar)
    actual, ends = fuse._batch_paths([(0, polygons)])
    assert len(calls) == 2
    assert ends == [len(expected)]
    assert [r.tobytes() for r in actual] == [r.tobytes() for r in expected]


@pytest.mark.parametrize("extent", [1e-120, 1.0, 1000.0, 1e120])
def test_winding_reductions_agree_for_varied_scales(extent):
    rng = np.random.default_rng(15422)
    rings = []
    for n in range(4, 160):
        origin = rng.normal(size=2) * extent
        xy = origin + extent * 10 ** rng.uniform(-14, 0) * rng.normal(size=(n, 2))
        xy[-1] = xy[0]
        rings.append(xy)
    lengths = np.array(list(map(len, rings)))
    estimates = fuse._batch_winding(np.concatenate(rings), lengths, lengths.cumsum())
    for ring, estimate in zip(rings, estimates, strict=True):
        if estimate:
            assert np.sign(estimate) == np.sign(fuse._signed_area(ring))
    assert any(estimates) == (extent in (1.0, 1000.0))


def test_winding_requires_double_precision_coordinates():
    lengths = np.full(64, 4)
    xy = np.tile(np.array([[0, 0], [1, 0], [0, 1], [0, 0]], dtype=np.float32), (64, 1))
    assert not any(fuse._batch_winding(xy, lengths, lengths.cumsum()))


@pytest.mark.skipif(not fuse.clipper_available(), reason="pyclipr not installed")
def test_native_fallback_keeps_pyclipr_result_and_chunk_order(monkeypatch):
    monkeypatch.setenv("FYPA_FUSE_BACKEND", "clipper")
    calls = []

    def unsupported(xy, turns, ends, owners, scale):
        calls.append((len(turns), len(ends), len(owners), scale))
        return NotImplemented

    monkeypatch.setattr(fuse, "_native_fuse", unsupported)
    monkeypatch.setattr(fuse.os, "cpu_count", lambda: 8)
    monkeypatch.setattr(fuse, "_available_memory", lambda: 8 << 30)
    small = geom.box(-0.0035, -1, 1, 8)
    large = geom.box(-0.5, -1, 2, 8)
    items = [(i, [small if i % 2 else large] * 16) for i in range(520)]
    actual = fuse.fuse_buckets(items, 0.001)
    expected = [fuse.clipper_union_all([x], 0.001).wkb for x in (large, small)]
    assert [key for key, _ in actual] == list(range(len(items)))
    assert [g.wkb for _, g in actual] == expected * 260
    assert sorted(calls) == [(32, 2, 8, 1000), (32, 2, 256, 1000), (32, 2, 256, 1000)]

    # Thread creation can fail under memory pressure. Rerun serially.
    def unavailable(*args, **kwargs):
        raise RuntimeError("worker unavailable")

    monkeypatch.setattr(fuse, "ThreadPoolExecutor", unavailable)
    assert [g.wkb for _, g in fuse.fuse_buckets(items, 0.001)] == expected * 260

    def forbidden(*args, **kwargs):
        pytest.fail("no pool while memory is low")

    monkeypatch.setattr(fuse, "ThreadPoolExecutor", forbidden)
    monkeypatch.setattr(fuse, "_available_memory", lambda: 0)
    assert [g.wkb for _, g in fuse.fuse_buckets(items, 0.001)] == expected * 260


@pytest.mark.skipif(fuse._native_fuse is None, reason="optional Clipper2 extension unavailable")
def test_native_fuse_checks_arrays_before_indexing():
    native = fuse._native_fuse
    points = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.], [0., 0.]])
    ends = np.array([1], dtype=np.intp)
    turns = np.array([5], dtype=np.intp)
    owners = np.array([0], dtype=np.intp)
    raw = native(points, -turns, ends, owners, 1000)
    assert raw is not None and raw is not NotImplemented
    assert fuse._polygons(1, raw)[0].area == 1.0
    assert native(points, turns, ends, owners[:0], 1000) is None
    assert native(points[:0], turns[:0], ends - 1, owners, 1000) is None
    for xy in (points[:, 0], points[:, :1], points[::-1], points.astype("f"),
               points.astype(points.dtype.newbyteorder()), points * np.nan, points * 1e15):
        assert native(xy, turns, ends, owners, 1000) is NotImplemented
    for incorrect in (turns - 1, turns + 1, turns * 0, turns.astype("f"),
                      turns.astype(turns.dtype.newbyteorder()), turns.reshape(1, 1),
                      np.array([np.iinfo(np.intp).min], dtype=np.intp)):
        assert native(points, incorrect, ends, owners, 1000) is NotImplemented
    for illegal_stop in (-ends, ends * 2, np.array([1, 0], dtype=np.intp)):
        assert native(points, turns, illegal_stop, owners, 1000) is NotImplemented
    for incorrect in (owners - 1, owners + 1, owners.astype(bool)):
        assert native(points, turns, ends, incorrect, 1000) is NotImplemented
    for scale in (0., np.nan, np.inf, 1e12):
        assert native(points, turns, ends, owners, scale) is NotImplemented


@pytest.mark.skipif(fuse._native_fuse is None, reason="optional Clipper2 extension unavailable")
@pytest.mark.parametrize("grid", (0.001, None, 0.003))
def test_native_fuse_wkb_on_intersections_islands_and_ties(monkeypatch, grid):
    def checked(*args):
        result = native(*args)
        assert result is not NotImplemented
        return result

    native = fuse._native_fuse
    monkeypatch.setattr(fuse, "_native_fuse", checked)
    outer = geom.box(-5, -5, 5, 5).difference(geom.box(-4, -4, 4, 4))
    middle = geom.box(-3, -3, 3, 3).difference(geom.box(-2, -2, 2, 2))
    center = geom.Polygon([(0, 0), (0.5, 0.25), (0.5, 0.25), (0.5, 0.75)])
    islands = geom.MultiPolygon([outer, middle, center])
    boxes = [geom.box(i * 0.0155, -0.0015, i * 0.0155 + 0.0035, 0.25) for i in range(96)]
    shapes = [[], [islands], [islands, geom.box(-0.5, -0.5, 6, 0.5)],
              boxes, [None, geom.Polygon()], [shapely.reverse(islands)]]
    items = list(enumerate(shapes * 2))
    native_result = fuse._clipper_batch(items, grid)
    monkeypatch.setattr(fuse, "_native_fuse", None)
    reference = fuse._clipper_batch(items, grid)
    assert np.array_equal(shapely.to_wkb(native_result), shapely.to_wkb(reference))
