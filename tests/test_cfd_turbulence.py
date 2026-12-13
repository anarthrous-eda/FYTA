"""LVEL's pieces (fyta.cfd.turbulence) and forced flow in the 3D solver."""
from __future__ import annotations

import numpy as np
import pytest

from fyta.cfd import fv2d, fv3d, turbulence as turb
from fyta.cfd.fv3d import INLET, OPENING, SYMMETRY, WALL, Case3D, Fluid, Side3D


def test_spalding_inverts():
    u = np.array([0.5, 3.0, 8.0, 15.0, 22.0])
    ku = turb.KAPPA * u
    yp = u + (np.exp(ku) - 1 - ku - ku ** 2 / 2 - ku ** 3 / 6) / turb.E_WALL
    assert turb.spalding_u_plus(u * yp) == pytest.approx(u, rel=1e-8)


def test_lvel_is_laminar_where_the_air_is_slow():
    assert turb.lvel_ratio(np.array([1.0]))[0] < 1e-3          # viscous sublayer
    r = turb.lvel_ratio(np.array([1e2, 1e3, 1e4]))
    assert np.all(np.diff(r) > 0) and r[-1] > 10


def _channel(U: float, nx: int, nz: int, turbulence: str = "laminar", H: float = 0.01):
    fl = Fluid.air(20.0, g=(0.0, 0.0, 0.0))
    xf = np.linspace(0, 60 * 2 * H, nx + 1)
    zf = fv2d.stretched(0.0, H, nz, 2.0)
    sides = [Side3D.uniform((1, nz), INLET, vn=U, t=20.0),
             Side3D.uniform((1, nz), OPENING, t=20.0),
             Side3D.uniform((nx, nz), SYMMETRY), Side3D.uniform((nx, nz), SYMMETRY),
             Side3D.uniform((nx, 1), WALL, t=40.0, t_fixed=True),
             Side3D.uniform((nx, 1), WALL, t=40.0, t_fixed=True)]
    cs = Case3D(xf, np.array([0.0, H]), zf, fl, sides)
    return cs, fv3d.solve(cs, max_iter=3000, tol=1e-6, turbulence=turbulence)


def test_wall_distance_between_two_plates():
    cs, _ = _channel(0.1, 10, 20)
    L = turb.wall_distance(cs)
    zc = cs.centres()[2]
    exact = np.minimum(zc, 0.01 - zc)
    # the Poisson estimate is exact between parallel plates (but for the
    # first cell's discretisation)
    assert L[5, 0, :] == pytest.approx(exact, rel=0.03, abs=2e-5)


def test_the_cap_holds_away_from_the_walls_only():
    """Dhinsa's AUTO_CAP between two plates: the viscosity is held to
    0.01 rho (max L / 3) V in the core, and the law of the wall is kept
    within an eighth of the half gap of each plate."""
    cs, res = _channel(3.0, 40, 40, turbulence="lvel")
    L, D = turb.wall_scales(cs)
    bare = turb.eddy_viscosity(cs, L, res.u, res.v, res.w)
    capped = turb.eddy_viscosity(cs, L, res.u, res.v, res.w, D=D)
    vol = turb.cell_volumes(cs)
    speed = turb.cell_speed(res.u, res.v, res.w)
    cap = turb.cap_value(cs.fluid, L, cs.solid, vol, speed, turb.Lvel())
    assert cap == pytest.approx(0.01 * cs.fluid.rho * L.max() / 3
                                * float((vol * speed).sum() / vol.sum()))
    far = L > 0.125 * D
    assert capped[far].max() <= cap * (1 + 1e-12)
    assert bare[far].max() > 2 * cap                  # the core is capped
    assert np.array_equal(capped[~far], bare[~far])   # the wall layers not
    # the plates' half gap is D (5 mm), to the grid
    assert D[5, 0, 20] == pytest.approx(0.005, rel=0.02)


def test_laminar_channel_reaches_its_developed_nusselt_number():
    """Air between two plates at a fixed temperature: far downstream Nu on
    the hydraulic diameter is 7.541 (Incropera, Table 8.4 for parallel
    plates, Shah and London)."""
    cs, res = _channel(0.4, 160, 20)
    assert res.converged
    fl = cs.fluid
    i = 128
    q = res.boundary_heat()
    dx, dz = np.diff(cs.xf), np.diff(cs.zf)
    qw = -(q[4][i, 0] + q[5][i, 0]) / (2 * dx[i] * 0.01)
    uc = 0.5 * (res.u[i, 0, :] + res.u[i + 1, 0, :])
    tb = float((uc * res.T[i, 0, :] * dz).sum() / (uc * dz).sum())
    nu = qw / (40.0 - tb) * 0.02 / fl.k
    assert nu == pytest.approx(7.541, rel=0.02)
