"""A clear view sees the same ordered fourth-power mean as tracing the rays."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from fyta.cfd import radiation


@pytest.mark.parametrize("up", [True, False])
def test_open_face_has_the_exact_temperature_of_the_traced_view(up):
    owner = np.full((6, 5, 7), -1, np.int32)
    owner[1:5, 1:4, 3] = 0
    owner[0, 0, 1 if up else 5] = 1  # a solid behind the face
    grid = SimpleNamespace(owner=owner, xf=np.arange(7.), yf=np.arange(6.), zf=np.arange(8.))
    cells = np.argwhere(owner == 0)
    z = np.full(len(cells), 4.0 + 1e-6 if up else 3.0 - 1e-6)
    starts = np.column_stack((cells[:, 0] + 0.5, cells[:, 1] + 0.5, z))
    traced = radiation.trace(grid, starts, up, region=((-7, -5, -9), (11, 12, 9)))
    assert (traced.hits < 0).all()
    for t in [25., -200., -300., 88.931237, 50.1]:
        side_c = [t] * 6
        full = traced.surroundings(np.full(owner.shape, np.nan), side_c)
        clear = radiation.clear_face(owner, cells, up, side_c)
        assert clear is not None
        np.testing.assert_array_equal(clear, full)
    owner[0, 0, 5 if up else 1] = 2  # off to the side but in front
    assert radiation.clear_face(owner, cells, up, [25.] * 6) is None


@pytest.mark.parametrize("t", [np.inf, np.nan, np.nextafter(25., 26.)])
def test_a_different_or_invalid_side_cannot_use_the_fixed_mean(t):
    owner = np.full((3, 4, 5), -1, np.int32)
    cells = np.array([[0, 0, 2]])
    assert radiation.clear_face(owner, cells, True, [t, 25., 25., 25., 25., 25.]) is None
