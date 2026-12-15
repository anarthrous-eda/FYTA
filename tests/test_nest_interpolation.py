"""Coarse-to-fine boundary interpolation, including extrapolation."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.interpolate import RegularGridInterpolator

from fyta.cfd.nest import _Plane


@pytest.mark.parametrize("normal", [0, 1, 2])
@pytest.mark.parametrize("shape", [(5, 8, 4), (1, 4, 6)])
@pytest.mark.parametrize("coordinate_type", [np.float64, np.float32])
def test_boundary_matches_regular_grid_interpolator(normal, shape, coordinate_type):
    rng = np.random.default_rng(4432)
    axes = [np.cumsum(rng.uniform(0.01, 0.1, n)) for n in shape]
    # Exact coarse points, interior samples and points beyond both ends.
    targets = [np.sort(np.r_[a, np.linspace(a[0] - 0.02, a[-1] + 0.02, 11)])
               for a in axes]
    axes = [a.astype(coordinate_type) for a in axes]
    targets = [t.astype(coordinate_type) for t in targets]
    targets[normal] = axes[normal][0:1]
    sample = _Plane(axes, targets, normal)
    xyz = np.stack(np.meshgrid(*targets, indexing="ij"), axis=-1)
    for dtype in (np.float64, np.float32):
        values = rng.normal(size=shape).astype(dtype)
        expected = RegularGridInterpolator(axes, values, bounds_error=False, fill_value=None)
        got = sample(values)
        assert got.dtype == np.float64
        np.testing.assert_array_equal(got, expected(xyz).squeeze(normal))
