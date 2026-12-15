"""Solid cells of a triangulated heatsink on a tensor grid."""
from __future__ import annotations

from itertools import product

import numpy as np
import pytest

from fyta.cfd import mesh


def _all_columns(tris, xs, ys, zs):
    """Brute force each column and each height, with the original edge rules."""
    x, y = np.meshgrid(xs + 1.37e-6, ys + 2.91e-6, indexing="ij")
    inside = np.zeros((*x.shape, len(zs)), bool)
    for a, b, c in tris:
        e, f = b - a, c - a
        det = e[0] * f[1] - f[0] * e[1]
        if abs(det) < 1e-14:
            continue
        dx, dy = x - a[0], y - a[1]
        u = (dx * f[1] - f[0] * dy) / det
        v = (e[0] * dy - dx * e[1]) / det
        hit = ((x >= min(a[0], b[0], c[0])) & (x <= max(a[0], b[0], c[0]))
               & (y >= min(a[1], b[1], c[1])) & (y <= max(a[1], b[1], c[1]))
               & (u >= 0) & (v >= 0) & (u + v <= 1))
        z = a[2] + u * e[2] + v * f[2]
        inside[hit] ^= z[hit, None] < zs
    return inside


def _box(lo, hi):
    vertices = np.array(list(product(*zip(lo, hi, strict=True))), float)
    quads = np.array([[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4],
                      [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]])
    return vertices[quads[:, [[0, 1, 2], [2, 3, 0]]]].reshape(-1, 3, 3)


def test_several_shells_a_void_and_crossings_in_the_same_cell(monkeypatch):
    outer = _box((-4, -4, -4), (4, 4, 4))
    hole = _box((-1, -1, -1), (1, 1, 1))
    next_part = _box((5, -3, -2), (9, 3, 3))
    thin = _box((-9, -3, -0.7), (-6, 3, -0.6))
    tris = np.vstack((outer, hole, next_part, thin))
    x, y, z = np.arange(-10., 11.), np.arange(-5., 6.), np.arange(-6., 7.)
    expected = _all_columns(tris, x, y, z)
    assert expected[12, 5, 6] and expected[17, 5, 6]
    assert not expected[10, 5, 6] and not expected[2].any()
    np.testing.assert_array_equal(mesh._inside_mesh(tris, x, y, z), expected)
    monkeypatch.setattr(mesh, "_CROSSING_BATCH", 5)
    np.testing.assert_array_equal(mesh._inside_mesh(tris[::-1], x, y, z), expected)
    assert not mesh._inside_mesh(np.vstack((hole, hole)), x, y, z).any()


def test_points_on_or_one_step_from_an_edge_and_strict_height():
    edge = np.array([0.5, 1.0, 2.0])
    cols = np.sort(np.r_[edge, np.nextafter(edge, 0.), np.nextafter(edge, 3.)])
    x, y = cols - 1.37e-6, cols - 2.91e-6
    tris = np.array([[[1., 1., 1.], [2., 1., 1.], [1., 2., 1.]],
                     [[1., 1., 0.], [1., 1., 2.], [1., 2., 2.]]])
    actual = mesh._inside_mesh(tris, x, y, cols)
    np.testing.assert_array_equal(actual, _all_columns(tris, x, y, cols))
    assert not actual[4, 4, 4] and actual[4, 4, 5]


def test_origin_and_thin_shell_with_all_float_warnings_enabled():
    tris = _box((0, 0, 0), (2, 3, 0.02))
    x, y = np.arange(-1., 4.), np.arange(-1., 5.)
    z = np.array([-1., 0., 0.01, 0.02, 0.03])
    with np.errstate(all="raise"):
        actual = mesh._inside_mesh(tris, x, y, z)
    np.testing.assert_array_equal(actual, _all_columns(tris, x, y, z))


@pytest.mark.parametrize("n", [0, 1, 25, 70])
def test_sloped_faces_and_irregular_columns(n):
    rng = np.random.default_rng(426 + n)
    tris = rng.normal(size=(n, 3, 3))
    grid = [np.sort(rng.normal(size=k)) for k in (19, 14, 21)]
    np.testing.assert_array_equal(mesh._inside_mesh(tris, *grid), _all_columns(tris, *grid))
