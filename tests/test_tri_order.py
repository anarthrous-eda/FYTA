"""Changing vertex order could change the mesher's choice of diagonals."""
from __future__ import annotations

from unittest.mock import Mock

import numpy as np
import pytest
import shapely

from fyta.thermal import mesh as M


def test_integer_pair_sort_preserves_vertex_numbers():
    rng = np.random.default_rng(3)
    for n in (0, 1, 2000):
        keys = rng.integers(-2**60, 2**60, (n, 2))
        if n:
            keys[::4] = keys[0]
            keys[::3, 0] = -3
        pairs, inverse = M._unique_pairs(keys)
        expected, index = np.unique(keys, axis=0, return_inverse=True)
        np.testing.assert_array_equal(pairs, expected)
        np.testing.assert_array_equal(inverse, index)


def test_orienting_triangles_preserves_areas_lengths_and_centroids():
    rng = np.random.default_rng(572)
    xy = rng.normal(size=(800, 2))
    tris = np.stack([rng.choice(len(xy) - 1, 3, replace=False) + 1 for _ in range(1000)])
    points = tris[0].copy()
    mesh = M.ThermalMesh(xy, tris.astype(np.int32), np.zeros((1, len(tris))), [1], points)
    minimum = M._finish_triangles(mesh, xy[points], conform=True)
    assert len(mesh.xy) < len(xy)
    assert mesh.tris.dtype == np.int64
    np.testing.assert_array_equal(mesh.xy[mesh.points], xy[points])
    # Include clockwise input and a vertex eaten by a hole.
    coords = xy[tris]
    u, v = coords[:, 1] - coords[:, 0], coords[:, 2] - coords[:, 0]
    det = u[:, 0] * v[:, 1] - v[:, 0] * u[:, 1]
    coords[det < 0] = coords[det < 0][:, [0, 2, 1]]
    np.testing.assert_array_equal(mesh.xy[mesh.tris], coords)
    edges = coords[:, [1, 2, 0]] - coords
    assert minimum == np.hypot(edges[:, :, 0], edges[:, :, 1]).min()
    for _ in range(2):
        np.testing.assert_array_equal(mesh.tri_area, 0.5 * np.abs(det))
        np.testing.assert_array_equal(mesh.centroids, coords.mean(axis=1))
        assert not mesh.tri_area.flags.writeable
        assert not mesh.centroids.flags.writeable
        mesh._cache.clear()  # Exercise the lazy paths used after restoring.
    lo, hi = mesh.tri_bounds()
    np.testing.assert_array_equal(lo, coords.min(axis=1))
    np.testing.assert_array_equal(hi, coords.max(axis=1))


def test_discarded_mesh_skips_finishing_and_coverage_cancels_workers(monkeypatch):
    board = shapely.box(0, 0, 4, 4)
    pool = Mock()
    finish = Mock(side_effect=RuntimeError("stop"))
    monkeypatch.setattr(M, "MAX_CONFORMING_TRIANGLES", 1)
    monkeypatch.setattr(M, "_share_pool", lambda *_: pool)
    monkeypatch.setattr(M, "_finish_triangles", finish)
    with pytest.raises(RuntimeError, match="stop"):
        M.build_mesh(board, [board], [1], max_area_mm2=1.0)
    finish.assert_called_once()
    call = finish.call_args
    assert call is not None and call.args[2] is False  # The coverage mesh only.
    pool.shutdown.assert_called_once_with(wait=False, cancel_futures=True)
