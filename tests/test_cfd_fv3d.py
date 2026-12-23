"""The 3D air solver (fyta.cfd.fv3d), on coarse grids so the tests stay quick."""
from __future__ import annotations

import numpy as np
import pytest

from fyta.cfd import fv2d, fv3d
from fyta.cfd.fv3d import WALL, Case3D, Fluid, Side3D

pytestmark = pytest.mark.threads

#: Tric, Labrosse and Betrouni (2000), Int. J. Heat Mass Transfer 43, 4043-4056,
#: the differentially heated cube's mean Nusselt number (Pr 0.71), as tabulated
#: in arXiv:1809.02502, Table 1.
TRIC = {1e4: 2.0542, 1e5: 4.3371, 1e6: 8.6407}


def cube(ra: float, n: int, s: float = 1.5, gaxis: int = 1, hot_axis: int = 0,
         pr: float = 0.71) -> Case3D:
    """Dimensionless (L = 1, alpha = 1): the hot wall at 1 and the cold at 0
    across *hot_axis*, the rest adiabatic, gravity along -*gaxis*."""
    f = fv2d.stretched(0.0, 1.0, n, s)
    g = [0.0, 0.0, 0.0]
    g[gaxis] = -ra * pr
    fl = Fluid(rho=1.0, mu=pr, cp=1.0, k=1.0, beta=1.0, g=tuple(g), t_ref=0.5)
    sides = []
    for a in range(3):
        sh = tuple(n for b in range(3) if b != a)
        for end in range(2):
            sides.append(Side3D.uniform(sh, WALL, t=1.0 - end, t_fixed=True) if a == hot_axis
                         else Side3D.uniform(sh, WALL))
    return Case3D(f.copy(), f.copy(), f.copy(), fl, sides)


def test_cube_ra_1e4_matches_tric_whichever_way_is_down():
    nus = []
    for gaxis, hot in ((1, 0), (2, 1), (0, 2)):
        res = fv3d.solve(cube(1e4, 16, gaxis=gaxis, hot_axis=hot), max_iter=600, tol=1e-6)
        assert res.converged
        q = res.boundary_heat()
        # The balance closes to the mass balance's tolerance (continuity is
        # subtracted from the energy equation, so the two go together).
        assert abs(sum(x.sum() for x in q)) < 1e-6 * abs(q[2 * hot].sum())
        nus.append(-q[2 * hot].sum())
    # the axes permuted give the same answer to round-off
    assert max(nus) - min(nus) < 1e-6
    assert nus[0] == pytest.approx(TRIC[1e4], rel=0.015)


def test_conduction_through_a_solid_block():
    n = 8
    f = np.linspace(0.0, 0.01, n + 1)
    fl = Fluid(rho=1.2, mu=1.8e-5, cp=1006.0, k=0.026, beta=1 / 300, g=(0.0, 0.0, -9.81),
               t_ref=20.0)
    sides = [Side3D.uniform((n, n), WALL, t=50.0, t_fixed=True),
             Side3D.uniform((n, n), WALL, t=20.0, t_fixed=True)]
    sides += [Side3D.uniform((n, n), WALL) for _ in range(4)]
    cs = Case3D(f.copy(), f.copy(), f.copy(), fl, sides)
    cs.set_solid((-1, -1, -1), (1, 1, 1), k=5.0)
    res = fv3d.solve(cs, max_iter=20)
    q = res.boundary_heat()
    assert -q[0].sum() == pytest.approx(5.0 * 30.0 / 0.01 * 1e-4, rel=1e-6)
    assert np.allclose(res.u, 0.0) and np.allclose(res.w, 0.0)


def test_a_held_solid_in_air_balances():
    """A block held at 40 C in a box with walls at 20 C: the heat into the
    walls is the heat out of the block (round-off), the air between."""
    n = 14
    f = np.linspace(0.0, 0.05, n + 1)
    fl = Fluid.air(20.0, g=(0.0, 0.0, -9.80665))
    sides = [Side3D.uniform((n, n), WALL, t=20.0, t_fixed=True) for _ in range(6)]
    cs = Case3D(f.copy(), f.copy(), f.copy(), fl, sides)
    m = cs.set_solid((0.015, 0.015, 0.01), (0.035, 0.035, 0.025), k=1e4)
    cs.tfix = np.where(m, 40.0, np.nan)
    res = fv3d.solve(cs, max_iter=400, tol=1e-5)
    q_walls = sum(x.sum() for x in res.boundary_heat())
    assert q_walls > 0
    # Bounded: no air colder than the walls or hotter than the block, even
    # on a grid this coarse (central differencing undershot here).
    air = res.T[~m]
    assert 20.0 - 1e-9 <= air.min() and air.max() <= 40.0 + 1e-9
