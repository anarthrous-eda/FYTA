"""Radiation by view factor for the solved air (fyta.cfd.radiation)."""
from __future__ import annotations

import math

import numpy as np
import pytest
import shapely

from fyta.cfd import mesh, radiation
from fyta.cfd.mesh import Solid
from fyta.thermal.convection import KELVIN

pytestmark = pytest.mark.threads


def _corner_f(x: float, y: float) -> float:
    """A differential area to a parallel rectangle with a corner straight
    above it, sides X h and Y h away (Incropera Table 13.1 / Howell C-11)."""
    a = x / math.sqrt(1 + x * x) * math.atan(y / math.sqrt(1 + x * x))
    b = y / math.sqrt(1 + y * y) * math.atan(x / math.sqrt(1 + y * y))
    return (a + b) / (2 * math.pi)


def test_view_factor_to_a_parallel_square():
    """A point under the middle of a 40 x 40 mm plate 20 mm up: F = 4 x the
    corner formula with X = Y = 1, 0.5541. The plate hot, everything else
    cold: the mean T^4 the rays see gives F back."""
    board = Solid("board", (-100, -100, -1.6), (100, 100, 0), "board")
    plate = Solid("plate", (-20, -20, 20), (20, 20, 21), "x")
    g = mesh.build((-100, -100, -40), (100, 100, 60), [board, plate], fine_mm=1.0, max_mm=5)
    t_hot, t_cold = 500.0, 0.0
    t = np.where(g.owner == 1, t_hot, np.where(g.owner == 0, t_cold, np.nan))
    seen = radiation.surroundings(g, t, np.array([[0.0, 0.0, 1e-6]]), True, [t_cold] * 6,
                                  n_rays=4096)[0]
    h4, c4 = (t_hot + KELVIN) ** 4, (t_cold + KELVIN) ** 4
    f = ((seen + KELVIN) ** 4 - c4) / (h4 - c4)
    assert f == pytest.approx(4 * _corner_f(1.0, 1.0), rel=0.02)


def test_open_and_walled_sides():
    board = Solid("board", (0, 0, -1.6), (100, 100, 0), "board")
    g = mesh.build((-50, -50, -50), (150, 150, 50), [board], fine_mm=2, max_mm=10)
    t = np.where(g.owner >= 0, 80.0, np.nan)
    up = radiation.surroundings(g, t, np.array([[50.0, 50.0, 1e-6]]), True,
                                [25.0, 25.0, 25.0, 25.0, 25.0, 25.0])
    assert up[0] == pytest.approx(25.0)
    # the top side a wall at 60 C: looking up mostly sees it
    seen = radiation.surroundings(g, t, np.array([[50.0, 50.0, 1e-6]]), True,
                                  [25.0, 25.0, 25.0, 25.0, 25.0, 60.0])[0]
    assert 50.0 < seen < 60.0


def test_failed_card_view_preserves_cpu_hits(monkeypatch):
    from fyta.cfd import gpu_radiation

    board = Solid("board", (0., 0., -1.6), (100., 100., 0.), "board")
    g = mesh.build((-20, -20, -20), (120, 120, 20), [board], fine_mm=2, max_mm=10)
    starts = np.array([[50., 50., 1e-6], [98., 66., 3.]])
    ref = radiation.trace(g, starts, False)
    failures = []

    def unavailable(*args):
        failures.append(True)
        args[-1].fill(-1)
        raise MemoryError

    monkeypatch.setattr(gpu_radiation, "cast", unavailable)
    actual = radiation.trace(g, starts, False, on_card=True)
    assert failures == [True]
    np.testing.assert_array_equal(actual.hits, ref.hits)
    assert not radiation.trace(g, starts[:0], False, on_card=True).hits.size
    assert failures == [True]


@pytest.mark.parametrize("up", [True, False])
def test_gpu_ray_hits_match_each_side_tie_and_solid(up):
    from fyta.cfd import gpu, gpu_radiation

    if not gpu.available():
        pytest.skip("no CUDA card / CuPy")
    solids = [Solid("board", (2, 2, -1), (17, 23, 0), "board"),
              Solid("A", (3, 5, 0), (7, 8, 4), "body"),
              Solid("B", (8, 9, -4), (12, 17, -1), "body")]
    g = mesh.build((-3, -1, -8), (19, 28, 9), solids, fine_mm=0.9, max_mm=2.6)
    lo, hi = np.array([-9., -6., -16.]), np.array([20., 30., 18.])
    starts = np.random.default_rng(70).uniform([0., 0., -4.], [17., 25., 6.], (401, 3))
    starts[0] = g.xf[5], g.yf[4], g.zf[5]
    starts[1] = g.xf[0], g.yf[-1], g.zf[-1]
    directions = np.vstack((radiation.hemisphere_directions(95, 1.0 if up else -1.0),
                            np.eye(3), -np.eye(3), [1., 1., 1.], [-1., -1., -1.]))
    expected = np.empty((len(starts), len(directions)), np.int32)
    radiation._cast(g.xf, g.yf, g.zf, g.owner, starts, directions, lo, hi, expected)
    actual = np.empty_like(expected)
    gpu_radiation.cast(g, starts, directions, lo, hi, actual)
    np.testing.assert_array_equal(actual, expected)
    assert np.any(actual >= 0) and set(range(-6, 0)) <= set(actual[actual < 0])


def test_the_board_model_takes_each_nodes_surroundings():
    from tests.test_fem_closed_form import _sheet_model, _uniform_heat
    plate = shapely.box(0, 0, 40, 40)
    ref = _sheet_model(plate, h_top=5.0, h_bot=5.0, max_area=4.0, radiation=True)
    _uniform_heat(ref, 0, 0.5)
    r_ref = ref.solve(25.0, t_surround_c=40.0)
    m = _sheet_model(plate, h_top=5.0, h_bot=5.0, max_area=4.0, radiation=True)
    _uniform_heat(m, 0, 0.5)
    nn = m.mesh.n_nodes
    m.top.solved_t_sur = np.full(nn, 40.0)
    m.bottom.solved_t_sur = np.full(nn, 40.0)
    r = m.solve(25.0)                       # the faces' own say 40 C
    assert np.allclose(r.t_nodes, r_ref.t_nodes, atol=1e-6)
    assert abs(r.balance_error_w) < 1e-9
