"""Private copies for the workers, ordinary placement on any cache miss."""
from __future__ import annotations

import threading
from types import SimpleNamespace

import numpy as np
import pytest
import shapely

from fyta.settings import ThermalSettings
from fyta.thermal import build as B
from fyta.thermal import mesh as M


def _plate():
    x, y = np.meshgrid(np.arange(61), np.arange(51))
    xy = np.column_stack((x.ravel(), y.ravel())).astype(float)
    n = np.arange(len(xy)).reshape(x.shape)[:-1, :-1].ravel()
    tri = np.vstack((np.column_stack((n, n + 1, n + 62)),
                     np.column_stack((n, n + 62, n + 61))))
    return M.ThermalMesh(xy, tri, np.ones((1, len(tri))), [1], np.empty(0, int))


def _case():
    parts, bodies, geo, regions = [], {}, {}, []
    for i in range(9):
        des = f"U{i + 1}"
        x, y = 10 + 17 * (i % 3), 8 + 15 * (i // 3)
        body = shapely.box(x - 6.5, y - 6.6, x + 6.3, y + 6.1)
        pads = shapely.MultiPolygon([shapely.box(x - 2.2, y - 1.3, x + 1.5, y + 0.3),
                                     shapely.box(x + 1.1, y - 0.2, x + 2.5, y + 2.1)])
        ep = shapely.Point(x, y).buffer(0.5)
        if i == 1:
            body = shapely.set_precision(body, 0.01)
        if i == 2:
            pads = shapely.set_srid(pads, 4326)
        parts.append(SimpleNamespace(designator=des, fitted=True, excluded=False, dissipates=True,
                                     heat_margin_mm=None, two_resistor=i == 3, theta_jc_bot=1.2))
        bodies[des] = SimpleNamespace(outline=body)
        geo[des] = (0, pads, body, ep)
        regions.extend((body, ep if i == 3 else pads))
    settings = ThermalSettings(part_bodies=True, exposed_pad_path=True)
    return parts, bodies, geo, settings, regions


def test_parallel_areas_and_holes_match_the_ordinary_placement(monkeypatch):
    monkeypatch.setattr(B.os, "cpu_count", lambda: 8)
    a, b = _plate(), _plate()
    parts, bodies, geo, settings, regions = _case()
    discs = [(3.4, 7.8, 0.9), (18.0, 11.2, 0.3)]
    hits = B._placement_weights(a, discs, parts, bodies, geo, settings, lambda: None)
    for got, expected in zip(hits, B.disc_weights(b, discs), strict=True):
        for left, right in zip(got, expected, strict=True):
            assert left is not None and right is not None
            np.testing.assert_array_equal(left, right)
    for geom in regions:
        key = ("share", M.geometry_key(geom), True)
        assert (key in a._cache) == (shapely.get_precision(geom) == 0)
        hit = a._sparse_shares(geom, dissolve=B._dissolved)
        wanted = b._sparse_shares(geom, dissolve=B._dissolved)
        for got, expected in zip(hit, wanted, strict=True):
            np.testing.assert_array_equal(got, expected)


def test_a_worker_failure_leaves_the_normal_calculation_available(monkeypatch):
    monkeypatch.setattr(B.os, "cpu_count", lambda: 8)
    parts, bodies, geo, settings, regions = _case()
    mesh = _plate()
    thread = threading.current_thread()
    original = M.ThermalMesh._sparse_shares

    def fail(self, *args, **kw):
        if threading.current_thread() is not thread:
            raise ValueError("No area")
        return original(self, *args, **kw)

    monkeypatch.setattr(M.ThermalMesh, "_sparse_shares", fail)
    B._placement_weights(mesh, [], parts, bodies, geo, settings, lambda: None)
    assert not mesh.sparse_weights()
    assert B.area_weights(mesh, regions[0]) is not None


def test_stop_does_not_retry_or_leave_part_workers(monkeypatch):
    monkeypatch.setattr(B.os, "cpu_count", lambda: 8)
    parts, bodies, geo, settings, _ = _case()
    calls = 0

    def stop():
        nonlocal calls
        calls += 1
        if calls == 6:
            raise RuntimeError("Stop")

    with pytest.raises(RuntimeError, match="Stop"):
        B._placement_weights(_plate(), [], parts, bodies, geo, settings, stop)
    assert calls == 6
    assert all(not t.name.startswith("fyta-parts") for t in threading.enumerate())


@pytest.mark.parametrize(("cores", "n"), [(1, 9), (3, 9), (8, 1)])
def test_one_part_or_few_cores_keeps_the_normal_placement(monkeypatch, cores, n):
    monkeypatch.setattr(B.os, "cpu_count", lambda: cores)
    parts, bodies, geo, settings, _ = _case()
    mesh = _plate()
    hits = B._placement_weights(mesh, [(3., 4., 1.)], parts[:n], bodies, geo, settings,
                               lambda: None)
    assert hits[0][0] is not None
    assert all(k[0] != "share" for k in mesh._cache if isinstance(k, tuple))


def test_marking_vertices_matches_sorting_a_local_selection():
    mesh = _plate()
    dense = shapely.box(4.5, 3.1, 45.8, 48.3).difference(shapely.box(12, 10, 23, 22))
    lo, hi = mesh.tri_bounds()
    direct = M._mesh_coverage(mesh.xy, mesh.tris, mesh.tri_area, lo, hi, dense)
    # Keep the same triangles but make the other nodes of the mesh numerous
    # enough that a mark for every node would be wasteful.
    more = np.vstack((mesh.xy, np.zeros((33 * len(mesh.tris), 2))))
    local = M._mesh_coverage(more, mesh.tris, mesh.tri_area, lo, hi, dense)
    np.testing.assert_array_equal(direct, local)
