"""Nested grids (fyta.cfd.mesh.build_nested, fyta.cfd.nest): a fine grid
round the solids inside a coarse one over the region."""
from __future__ import annotations

import numpy as np
import pytest

from fyta.cfd import fv3d, mesh
from fyta.cfd.fv2d import Fluid
from fyta.cfd.nest import Nest

LO, HI = (-60.0, -60.0, -51.6), (160.0, 120.0, 120.0)
BOARD = mesh.Solid("board", (0.0, 0.0, -1.6), (100.0, 60.0, 0.0))
PART = mesh.Solid("part", (30.0, 20.0, 0.0), (50.0, 40.0, 4.0))


def test_the_coarse_lines_in_the_box_are_fine_ones():
    n = mesh.build_nested(LO, HI, [BOARD, PART], fine_mm=2.0, max_mm=8.0)
    assert n is not None and all(n.nested)
    fine = (n.inner.xf, n.inner.yf, n.inner.zf)
    coarse = (n.outer.xf, n.outer.yf, n.outer.zf)
    for a in range(3):
        i0, i1 = n.box[a]
        assert np.allclose(coarse[a][i0:i1 + 1], fine[a][n.maps[a]])
        assert coarse[a][0] == LO[a] and coarse[a][-1] == HI[a]
        # the hole is the box less one coarse cell on each nested side
        assert n.hole[a] == (i0 + 1, i1 - 1)
        # the fine box reaches past the solids by the margins
        assert fine[a][0] < min(BOARD.lo[a], PART.lo[a]) - 10.0
    # the cells solved: the fine ones and the coarse ones outside the hole
    assert n.n_cells == n.inner.n_cells + n.outer.n_cells - int(n.hole_mask().sum())
    assert n.n_cells < mesh.build(LO, HI, [BOARD, PART], fine_mm=2.0, max_mm=8.0).n_cells
    # the fine grid holds the solids, the coarse one none
    assert (n.inner.owner >= 0).any() and (n.outer.owner < 0).all()


def test_no_nesting_when_the_box_fills_the_region():
    tight = mesh.build_nested((-5.0, -5.0, -10.0), (105.0, 65.0, 10.0), [BOARD],
                              fine_mm=2.0, max_mm=8.0)
    assert tight is None
    assert mesh.build_nested(LO, HI, [], fine_mm=2.0) is None


def test_a_side_near_the_region_is_the_regions():
    """The fine box taken to the region's floor (within two coarse cells):
    that side is the region's own, not nested, and the hole reaches it."""
    n = mesh.build_nested((-60.0, -60.0, -20.0), HI, [BOARD, PART], fine_mm=2.0, max_mm=8.0)
    assert n is not None
    assert n.nested == (True, True, True, True, False, True)
    assert n.inner.zf[0] == -20.0
    assert n.hole[2][0] == n.box[2][0]


def _cases(n: mesh.Nested, u: tuple[float, float, float]):
    fl = Fluid.air(25.0, g=(0.0, 0.0, 0.0))

    def case_of(g):
        xf, yf, zf = (np.asarray(f) * 1e-3 for f in (g.xf, g.yf, g.zf))
        sides = []
        for f in range(6):
            ax = f // 2
            sh = tuple(g.shape[b] for b in range(3) if b != ax)
            vin = u[ax] if f % 2 == 0 else -u[ax]
            sides.append(fv3d.Side3D.uniform(sh, fv3d.INLET if vin > 0 else fv3d.OPENING,
                                             vn=vin, t=25.0))
        return fv3d.Case3D(xf, yf, zf, fl, sides)
    return case_of(n.inner), case_of(n.outer)


def _uniform(case, u, t):
    s = case.shape
    return fv3d.Result3D(case, np.full((s[0] + 1, s[1], s[2]), u[0]),
                         np.full((s[0], s[1] + 1, s[2]), u[1]),
                         np.full((s[0], s[1], s[2] + 1), u[2]), np.zeros(s), np.full(s, t),
                         0, False, 0.0, [])


def test_a_uniform_flow_passes_both_ways_unchanged():
    """Coarse to fine: each nested side gets the flow through it (given
    where it comes in, open where it goes out), along it and its
    temperature. Fine to coarse: the hole's cells and faces get it."""
    u = (0.2, 0.1, 0.05)
    n = mesh.build_nested(LO, HI, [BOARD], fine_mm=4.0, max_mm=10.0)
    assert n is not None
    ci, co = _cases(n, u)
    nest = Nest(n, ci, co, relax=1.0)
    nest.boundary(_uniform(co, u, 31.0))
    for f in range(6):
        sd = ci.sides[f]
        assert (sd.kind == fv3d.NESTED).all()
        want = u[f // 2] * (1.0 if f % 2 == 0 else -1.0)
        assert np.allclose(sd.vn, want) and np.allclose(sd.t, 31.0)
    for (f, a), vt in ci.side_vt.items():
        assert a != f // 2 and np.allclose(vt, u[a])
    # given where the air comes in (the low sides here), open where it leaves
    assert ci.ufix is not None
    assert np.isfinite(ci.ufix[0][0]).all() and np.isnan(ci.ufix[0][-1]).all()
    res = fv3d.solve(ci, max_iter=100, tol=1e-9)
    for arr, want in zip((res.u, res.v, res.w), u, strict=True):
        assert np.allclose(arr, want, rtol=5e-3)
    nest.restrict(_uniform(ci, u, 40.0))
    hole = n.hole_mask()
    assert np.allclose(co.tfix[hole], 40.0) and np.isnan(co.tfix[~hole]).all()
    assert co.ufix is not None
    for a in range(3):
        given = np.isfinite(co.ufix[a])
        assert given.any() and np.allclose(co.ufix[a][given], u[a])


def test_nested_grids_give_the_one_grids_heat():
    """A held plate and part in still air: the heat each loses to the air
    on nested grids is the one grid's to a few per cent, with fewer cells."""
    from fyta.cfd.coupling import _patches
    fl = Fluid.air(25.0, g=(0.0, 0.0, -9.80665))
    temps = {0: 45.0, 1: 70.0}

    def case_of(g):
        xf, yf, zf = (np.asarray(f) * 1e-3 for f in (g.xf, g.yf, g.zf))
        sides = [fv3d.Side3D.uniform(tuple(g.shape[b] for b in range(3) if b != f // 2),
                                     fv3d.OPENING, t=25.0) for f in range(6)]
        cs = fv3d.Case3D(xf, yf, zf, fl, sides)
        held = g.owner >= 0
        cs.solid = held.copy()
        cs.k = np.where(held, 1e4, fl.k)
        tf = np.full(g.shape, np.nan)
        for k, t in temps.items():
            tf[g.owner == k] = t
        cs.tfix = tf
        cs.zone = np.where(held, g.owner, -1).astype(np.int64)
        return cs

    def heat(cs, g, res):
        p = _patches(cs)
        q = p.k * (res.T[tuple(p.solid.T)] - res.T[tuple(p.air.T)])
        return float(q.sum())

    g1 = mesh.build(LO, HI, [BOARD, PART], fine_mm=4.0, max_mm=10.0)
    c1 = case_of(g1)
    one = heat(c1, g1, fv3d.solve(c1, max_iter=800, tol=1e-6))
    n = mesh.build_nested(LO, HI, [BOARD, PART], fine_mm=4.0, max_mm=10.0)
    assert n is not None and n.n_cells < g1.n_cells
    nest = Nest(n, case_of(n.inner), case_of(n.outer))
    ri, ro = nest.solve(800, None, None, tol=1e-6)
    assert np.isfinite(ri.T).all() and np.isfinite(ro.T).all()
    assert heat(nest.inner, n.inner, ri) == pytest.approx(one, rel=0.05)


def test_a_ray_leaving_a_nested_grid_goes_on_to_the_regions_side():
    from fyta.cfd.radiation import _region_side
    rlo = np.array([-100.0, -100.0, -100.0])
    rhi = np.array([100.0, 100.0, 300.0])
    # leaving a small grid's east side heading up steeply: the region's top
    assert _region_side(10.0, 0.0, 0.0, 0.2, 0.0, 0.98, rlo, rhi) == 5
    # heading out flat: the region's east side
    assert _region_side(10.0, 0.0, 0.0, 1.0, 0.0, 0.01, rlo, rhi) == 1
    assert _region_side(0.0, 0.0, 0.0, 0.0, -1.0, 0.0, rlo, rhi) == 2
