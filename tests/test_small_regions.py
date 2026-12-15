"""Compact nodal sums preserve mesh order and nearest-node ties."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from fyta.thermal import build as B


@pytest.mark.parametrize("count", [1, 13, 409, 512, 4000])
def test_small_and_large_regions_have_the_same_sum_order(count):
    rng = np.random.default_rng(1948)
    n = 10_000
    tris = rng.choice(np.arange(n - 100, n), size=(5000, 3)).astype(np.int32)
    mesh = SimpleNamespace(n_nodes=n, tris=tris, tri_area=rng.uniform(1e-9, 50, len(tris)))
    tri = np.sort(rng.choice(len(tris), size=count, replace=False))
    covered = rng.random(count)
    covered[1::6] = 0.0
    for shade in (False, True):
        area = (mesh.tri_area[tri] / 3.0 * covered if shade
                else covered * mesh.tri_area[tri] / 3.0)
        reference = np.bincount(tris[tri].ravel(), weights=np.repeat(area, 3), minlength=n)
        wanted = np.nonzero(reference > 0 if shade else reference)[0]
        ids, totals = B._covered_nodes(mesh, tri, area, shade=shade)
        np.testing.assert_array_equal(ids, wanted, strict=True)
        np.testing.assert_array_equal(totals, reference[wanted])


@pytest.mark.parametrize("size", [10, 1023, 1024, 8300])
def test_nearest_search_keeps_node_order_even_at_the_sample_limit(size):
    rng = np.random.default_rng(1948)
    xy = rng.uniform(10, 80, size=(size, 2))
    xy[1] = (1, 0)
    xy[3] = (-1, 0)
    mesh = SimpleNamespace(xy=xy)
    assert B.nearest_node(mesh, 0.0, 0.0) == 1
    for x, y in [*xy[::128], *rng.uniform(-50, 150, size=(80, 2))]:
        correct = np.argmin(np.hypot(xy[:, 0] - x, xy[:, 1] - y))
        assert B.nearest_node(mesh, x, y) == correct
