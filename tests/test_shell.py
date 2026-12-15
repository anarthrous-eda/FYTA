"""Capping a triangulated heatsink must preserve edge order and rounding."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import shapely

from fyta.cfd import geometry


def _pin():
    v = np.array([[-2., -3., -1.], [0., 2., -1.], [5., -2., -1.], [-.5, 0., 2.]])
    walls = v[[[0, 1, 3], [1, 2, 3], [2, 0, 3]]]
    centre = v[:3].mean(axis=0)
    caps = np.array([[centre, v[1], v[0]], [centre, v[2], v[1]], [centre, v[0], v[2]]])
    return walls, caps


def test_open_pins_close_in_edge_order_even_across_negative_coordinates():
    walls, caps = _pin()
    shift = np.array([10., 2., 1.])
    walls = np.vstack((walls + shift, walls))
    expected = np.vstack((walls, caps + shift, caps))
    assert not geometry.closed(walls)
    np.testing.assert_array_equal(geometry.capped(walls), expected)
    np.testing.assert_array_equal(geometry._shell(walls), expected)
    assert geometry.closed(expected)
    assert geometry._shell(expected) is expected
    assert geometry.closed(np.vstack((walls, walls)))


@pytest.mark.parametrize(("step", "closed"), [(0.49e-6, True), (0.51e-6, False)])
def test_closure_rounds_the_endpoints_to_the_nearest_millionth(step, closed):
    walls, caps = _pin()
    shell = np.vstack((walls, caps))
    shell[0, 0, 0] += step
    assert geometry.closed(shell) is closed


def test_incomplete_ring_keeps_the_block_fallback_after_repairing_another_pin():
    walls, _ = _pin()
    broken = walls.copy()
    broken[1] = broken[1, [1, 0, 2]]
    tris = np.vstack((broken, walls + (10., 2., 1.)))
    repaired = geometry.capped(tris)
    assert len(repaired) > len(tris) and not geometry.closed(repaired)
    sink = SimpleNamespace(triangles=tris, outline=shapely.box(-2., -3., 15., 4.),
                           z0_mm=-1., bottom=True)
    solid, = geometry.board_solids(None, 0.25, sinks={"U1": sink})
    assert solid.tris is None
    assert solid.lo == (-2., -3., -3.25)
    assert solid.hi == (15., 4., 0.75)
