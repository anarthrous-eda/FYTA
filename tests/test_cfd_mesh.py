"""The solved air's Cartesian grid (fyta.cfd.mesh)."""
from __future__ import annotations

import numpy as np
import pytest

from fyta.cfd import mesh
from fyta.cfd.mesh import Solid


def test_lines_on_every_solid_face_and_the_region_ends():
    f = mesh.axis_faces(0.0, 100.0, [(20.0, 21.6), (45.0, 55.0)])
    for x in (0.0, 20.0, 21.6, 45.0, 55.0, 100.0):
        assert np.min(np.abs(f - x)) < 1e-9
    assert np.all(np.diff(f) > 0)


def test_grading_stays_within_the_growth_ratio_and_the_largest_cell():
    f = mesh.axis_faces(0.0, 200.0, [(90.0, 110.0)], fine_mm=0.25, max_mm=6.0, growth=1.2)
    s = np.diff(f)
    ratio = np.maximum(s[1:] / s[:-1], s[:-1] / s[1:])
    # The scaling to fit each interval may stretch a little past the ratio.
    assert ratio.max() < 1.2 * 1.15
    assert s.max() <= 6.0 * 1.15
    # fine at the solid's faces
    k = int(np.argmin(np.abs(f - 90.0)))
    assert s[k - 1] < 0.4 and s[k] < 0.4


def test_an_air_gap_between_solids_gets_cells_across():
    # A part 0.1 mm off the board, on a grid fine enough to see the gap:
    # three cells in it at least.
    f = mesh.axis_faces(-10.0, 10.0, [(-1.6, 0.0), (0.1, 2.0)], fine_mm=0.05, min_cells_gap=3)
    inside = f[(f > 0.0 + 1e-9) & (f < 0.1 - 1e-9)]
    assert len(inside) >= 2


def test_a_gap_under_the_merging_distance_closes():
    # The same gap on the default grid (0.5 mm cells): the part sits on the board.
    f = mesh.axis_faces(-10.0, 10.0, [(-1.6, 0.0), (0.1, 2.0)])
    assert not np.any((f > 1e-9) & (f < 0.1 - 1e-9))
    assert np.diff(f).min() >= 0.25 - 1e-9


def test_close_faces_snap_together():
    f = mesh.axis_faces(0.0, 10.0, [(2.0, 4.0), (4.004, 6.0)], snap_mm=0.01)
    assert np.sum(np.abs(f - 4.0) < 0.01) == 1


def test_cells_are_marked_by_the_solid_holding_their_centre():
    board = Solid("board", (0.0, 0.0, -1.6), (100.0, 60.0, 0.0), "board")
    part = Solid("U1", (40.0, 20.0, 0.0), (50.0, 30.0, 2.0), "body")
    g = mesh.build((-20.0, -20.0, -15.0), (120.0, 80.0, 30.0), [board, part])
    xc = 0.5 * (g.xf[1:] + g.xf[:-1])
    yc = 0.5 * (g.yf[1:] + g.yf[:-1])
    zc = 0.5 * (g.zf[1:] + g.zf[:-1])
    i, j, k = (int(np.argmin(np.abs(c - v))) for c, v in ((xc, 45), (yc, 25), (zc, 1.0)))
    assert g.owner[i, j, k] == 1
    k2 = int(np.argmin(np.abs(zc + 0.8)))
    assert g.owner[i, j, k2] == 0
    assert g.owner[0, 0, 0] == -1
    # the volumes add up
    vol = np.einsum("i,j,k->ijk", np.diff(g.xf), np.diff(g.yf), np.diff(g.zf))
    assert vol[g.owner == 1].sum() == pytest.approx(10 * 10 * 2)
    assert vol[g.owner == 0].sum() == pytest.approx(100 * 60 * 1.6 - 0.0)
    q = g.quality()
    assert q["min_mm"] > 0 and q["growth"] < 1.5


def test_solids_outside_the_region_are_left_out():
    far = Solid("far", (500.0, 0.0, 0.0), (510.0, 10.0, 10.0))
    g = mesh.build((0.0, 0.0, 0.0), (100.0, 100.0, 100.0), [far])
    assert g.solids == [] and g.n_air == g.n_cells
