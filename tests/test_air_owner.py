"""Marking one solid's box must not overwrite a neighbour in another slice."""
from __future__ import annotations

import numpy as np
import shapely

from fyta.cfd import mesh


def test_order_overlap_and_strict_bounds_when_marking_a_clipped_solid(monkeypatch):
    # Include centres exactly on a boundary and a solid with no centre.
    def grid(lo, hi, *args, **kwargs):
        return np.arange(lo, hi + 1., dtype=float)

    monkeypatch.setattr(mesh, "axis_faces", grid)
    board = shapely.box(-3., 1., 8., 7.) - shapely.box(1., 2., 3., 4.)
    solids = [
        mesh.Solid("board", (-3., 1., 1.), (8., 7., 3.), footprint=board),
        mesh.Solid("block", (2.5, 2.5, 1.5), (5.5, 6., 6.)),
        mesh.Solid("sliver", (0.5, 0., 0.), (1.5, 8., 6.)),
        mesh.Solid("single", (4., 4., 2.), (5., 5., 3.), footprint=shapely.box(4., 4., 5., 5.)),
    ]
    actual = mesh.build((0., 0., 0.), (7., 8., 5.), solids).owner
    expected = np.full((7, 8, 5), -1, np.int32)
    for cell in np.ndindex(expected.shape):
        pos = np.asarray(cell) + 0.5
        for k, solid in enumerate(solids):
            if np.all(pos > solid.lo) and np.all(pos < solid.hi):
                if solid.footprint is None or shapely.contains_xy(solid.footprint, *pos[:2]):
                    expected[cell] = k
    assert set(np.unique(expected)) == {-1, 0, 1, 3}
    np.testing.assert_array_equal(actual, expected)
