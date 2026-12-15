"""Repeated placements stay tied to the exact part and the same mesh."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import shapely

from fyta.bodies import BodyShape
from fyta.importers.altium.extract import Pt2D, RawPad
from fyta.thermal import build as B
from fyta.thermal.mesh import ThermalMesh


def _plate():
    x, y = np.meshgrid(np.arange(-5, 6), np.arange(-5, 6))
    xy = np.column_stack((x.ravel(), y.ravel())).astype(float)
    n = np.arange(len(xy)).reshape(x.shape)[:-1, :-1].ravel()
    tri = np.vstack((np.column_stack((n, n + 1, n + 12)),
                     np.column_stack((n, n + 12, n + 11))))
    return ThermalMesh(xy, tri, np.ones((1, len(tri))), [1], np.empty(0, int))


@pytest.mark.parametrize("count", [1, 2, 8])
def test_small_packages_follow_rotation_size_and_pad_records(count):
    p = RawPad(center=Pt2D(0, 0), width_mm=0.4, height_mm=0.8, hole_mm=0.0,
               shape=2, rotation_deg=0, layer_id=1, net_index=0, designator="1",
               component_index=0, is_through_hole=False, is_smt=True)
    comp = SimpleNamespace(center=p.center, rotation_deg=0, parameters={})
    pads = [replace(p, center=Pt2D(i, i % 2)) for i in range(count)]
    b = SimpleNamespace(extract=SimpleNamespace(pads=pads, pcb_components=[comp]))
    first = B.part_shapes(b, 0, 1, (4.0, 1.0))
    other = B.part_shapes(b, 0, 1, (4.0, 1.0))
    assert first[1] is not other[1] and first[1].wkb == other[1].wkb
    comp.rotation_deg = 37.5
    rotated = B.part_shapes(b, 0, 1, (4.0, 1.0))
    assert rotated[0].wkb == first[0].wkb and rotated[1].wkb != first[1].wkb
    comp.rotation_deg = 0
    pads[-1] = replace(pads[-1], width_mm=0.3)
    changed = B.part_shapes(b, 0, 1, (2.0, 1.0))
    assert changed[0].area < first[0].area and changed[1].area == pytest.approx(2.0)


def test_equidistant_leads_keep_order_and_skip_the_exposed_pad():
    mesh = _plate()
    body = shapely.box(-4, -1, 4, 1)
    left = shapely.box(-1.5, 1, -0.5, 2)
    right = shapely.box(0.5, 1, 1.5, 2)
    for pads, skip, choice in (
        ([left, right], None, left), ([right, left], None, right),
        ([left, right], left, right), ([left, right], None, left),
    ):
        group = shapely.MultiPolygon(pads)
        got = B._cached_reference(mesh, body, group, skip)
        expect = B.area_weights(mesh, choice)
        assert got is not None and expect is not None and got[2] == B.BOARD_REF_PAD
        np.testing.assert_array_equal(got[0], expect[0])
        np.testing.assert_array_equal(got[1], expect[1])
        got[0][:] = -1
        got[1][:] = 0
    assert all(key[0] != "reference" for key in mesh.sparse_weights() if isinstance(key, tuple))


def test_a_moved_body_gets_a_new_air_node():
    mesh = _plate()
    for offset in (0, 0, -2, 3, 0):
        outline = shapely.box(offset - 1, -1, offset + 1, 1)
        shape = BodyShape("U1", outline, 0.1, 1.1, 4.0, 8.0, 4.0, "box")
        body = B._part_body(shape, 0, mesh, 0.9, np.ones(mesh.n_tris), B.BuildInfo(), True)
        assert body is not None and body.air_node == B.nearest_node(mesh, offset, 0)
