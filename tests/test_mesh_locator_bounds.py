"""The hover and change views need valid bounds even on long thin triangles."""
from __future__ import annotations

import numpy as np
import pytest

from fyta.viewer.mesh_locator import MeshLocator


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_reach_from_the_tree_matches_triangle_corners(dtype):
    rng = np.random.default_rng(12)
    xy = rng.uniform(-1.0, 1.0, size=(202, 2)).astype(dtype)
    xy[-1] = [100, 0]
    tris = rng.integers(0, len(xy) - 1, size=(500, 3))
    tris[0] = [0, 7, len(xy) - 1]
    tris[1] = [0, 0, 0]
    with np.errstate(divide="ignore"):
        loc = MeshLocator(xy, tris)
    ok = loc._inv_det != 0
    corners = xy.astype(float)[tris[ok]]
    reach = np.full(len(tris), -1.0)
    centre = corners.mean(axis=1)
    reach[ok] = np.linalg.norm(corners - centre[:, None, :], axis=2).max(axis=1)
    cap = loc._WIDE * float(np.median(reach[ok]))
    np.testing.assert_array_equal(loc._wide, np.flatnonzero(reach > cap))
    assert loc._reach == reach[ok & (reach <= cap)].max()
    assert 0 in loc._wide
    x, y = centre[0]
    assert loc.locate(x, y) == 0
    assert float(loc(x, y)) == 0
    field = 2 * xy[:, 0].astype(float) - xy[:, 1]
    got = loc.sample(field, [x], [y])
    np.testing.assert_allclose(got, [2 * x - y])
