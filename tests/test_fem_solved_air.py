"""The board model's solved-air hooks (Face.solved_h / solved_air_rise,
PartBody.solved_g / solved_air_rise): the air solve's coefficients and local
air replace the correlations and the ambient, exactly."""
from __future__ import annotations

import numpy as np
import shapely

from fyta.thermal import closed_form as cf
from tests.test_fem_closed_form import _sheet_model, _uniform_heat


def test_solved_coefficient_and_local_air_on_a_slab():
    """Uniform heat, each face's solved h and its air 3 K and 1 K over the
    ambient: the slab sits at the series answer plus its air, shared by the
    two faces' conductances."""
    plate = shapely.box(0, 0, 40, 40)
    m = _sheet_model(plate, h_top=99.0, h_bot=99.0, max_area=4.0)
    nn = m.mesh.n_nodes
    m.top.solved_h = np.full(nn, 7.0)
    m.top.solved_air_rise = np.full(nn, 3.0)
    m.bottom.solved_h = np.full(nn, 4.0)
    m.bottom.solved_air_rise = np.full(nn, 1.0)
    _uniform_heat(m, 0, 0.5)
    r = m.solve(25.0)
    # P = h1 A (T - a1) + h2 A (T - a2)  ->  T = (P/A + h1 a1 + h2 a2) / (h1 + h2)
    area = 1.6e-3
    expect = cf.slab_rise(0.5, area, 7.0, 4.0) + (7.0 * 3.0 + 4.0 * 1.0) / 11.0
    assert np.allclose(r.t_nodes - 25.0, expect, rtol=1e-9)
    # The heat still balances (it leaves to air that is warmer than the room).
    assert abs(r.balance_error_w) < 1e-9


def test_without_solved_air_nothing_changes():
    plate = shapely.box(0, 0, 40, 40)
    m = _sheet_model(plate, h_top=7.0, h_bot=4.0, max_area=4.0)
    _uniform_heat(m, 0, 0.5)
    r = m.solve(25.0)
    assert np.allclose(r.t_nodes - 25.0, cf.slab_rise(0.5, 1.6e-3, 7.0, 4.0), rtol=1e-9)
