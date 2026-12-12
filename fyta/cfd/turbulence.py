"""Turbulence for the solved air: the LVEL model.

LVEL (Agonafer, Gan-Li and Spalding, "The LVEL turbulence model for
conjugate heat transfer at low Reynolds numbers", ASME EEP vol. 18, 1996) is
the algebraic model the electronics cooling tools use: it needs no extra
equations, works on coarse grids, and falls back to laminar where the flow
is slow, so one model does natural and forced air. Each air cell's eddy
viscosity follows from two things:

* **L**, the distance to the nearest wall, from the Poisson estimate
  (Spalding): solve ``div grad phi = -1`` with ``phi = 0`` on every wall and
  solid, then ``L = sqrt(|grad phi|^2 + 2 phi) - |grad phi|`` (exact between
  two parallel plates, and near any wall);
* the local speed |U|, through Spalding's law of the wall, which holds from
  the viscous sublayer to the log layer in one formula:

      y+ = u+ + (1/E) (e^{k u+} - 1 - k u+ - (k u+)^2/2 - (k u+)^3/6),

  with ``u+ y+ = |U| L / nu`` (both from the local friction velocity). Its
  derivative gives the effective viscosity:

      nu_eff / nu = dy+/du+ = 1 + (k/E) (e^{k u+} - 1 - k u+ - (k u+)^2/2).

The heat's eddy diffusivity is ``nu_t / Pr_t`` with ``Pr_t`` = 0.85 (assumed,
the usual value for air near walls). Constants: kappa = 0.417, E = 8.6, as
given for LVEL (an assumption to check against the paper when it is to
hand; the classic log law's are 0.41 and 9.0 - the difference moves nu_t a
few per cent).
"""
from __future__ import annotations

import numpy as np

from fyta.cfd import linsolve as ls

KAPPA = 0.417
E_WALL = 8.6
PR_T = 0.85
#: The eddy viscosity is held to at most this many times the air's.
MAX_RATIO = 1.0e4


def wall_distance(case) -> np.ndarray:
    """Each cell's distance to the nearest wall or solid (m), by the
    Poisson estimate. Openings and inlets are not walls (no gradient
    there); symmetry faces are not either."""
    from fyta.cfd import fv3d
    nx, ny, nz = case.shape
    sides = []
    for s in case.sides:
        wall = s.kind == fv3d.WALL
        sides.append(fv3d.Side3D(np.where(wall, fv3d.WALL, fv3d.SYMMETRY).astype(np.int64),
                                 np.zeros_like(s.vn), np.zeros_like(s.t), wall.copy()))
    bk, bt, bf = fv3d._pack_sides(sides)
    zu = np.zeros((nx + 1, ny, nz))
    zv = np.zeros((nx, ny + 1, nz))
    zw = np.zeros((nx, ny, nz + 1))
    tfix = np.where(case.solid, 0.0, np.nan)
    A = np.empty((7, nx, ny, nz))
    b = np.empty((nx, ny, nz))
    fv3d._energy(case.xf, case.yf, case.zf, np.ones((nx, ny, nz)), np.ones((nx, ny, nz)), tfix,
                 np.full((nx, ny, nz), -1, np.int64), zu, zv, zw, np.zeros((nx, ny, nz)), 0.0,
                 bk, bt, bf, 0.0, A, b)
    phi = np.zeros((nx, ny, nz))
    ls.pcg(A, b, phi, ls.Multigrid.build(A), rtol=1e-8, maxiter=300)
    phi = np.maximum(phi, 0.0)
    xc, yc, zc = case.centres()
    gx, gy, gz = (np.gradient(phi, c, axis=a) if len(c) > 1 else np.zeros_like(phi)
                  for a, c in enumerate((xc, yc, zc)))
    g = np.sqrt(gx * gx + gy * gy + gz * gz)
    L = np.sqrt(g * g + 2.0 * phi) - g
    L[case.solid] = 0.0
    return np.maximum(L, 0.0)


def spalding_u_plus(re: np.ndarray, kappa: float = KAPPA, e: float = E_WALL) -> np.ndarray:
    """u+ with ``u+ y+(u+) = Re`` on Spalding's law (Newton)."""
    re = np.maximum(np.asarray(re, float), 0.0)
    u = np.minimum(np.sqrt(re), np.log(np.maximum(e * re, 1.0) + 1.0) / kappa + 1.0)
    for _ in range(40):
        ku = kappa * u
        ex = np.exp(np.minimum(ku, 60.0))
        yp = u + (ex - 1 - ku - ku ** 2 / 2 - ku ** 3 / 6) / e
        dyp = 1 + kappa * (ex - 1 - ku - ku ** 2 / 2) / e
        f = u * yp - re
        df = yp + u * dyp
        step = f / np.maximum(df, 1e-30)
        u = np.maximum(u - step, 0.0)
        if np.all(np.abs(step) <= 1e-10 * (1 + u)):
            break
    return u


def lvel_ratio(re: np.ndarray, kappa: float = KAPPA, e: float = E_WALL) -> np.ndarray:
    """nu_t / nu at the local Reynolds number ``|U| L / nu``."""
    ku = kappa * spalding_u_plus(re, kappa, e)
    ex = np.exp(np.minimum(ku, 60.0))
    return np.clip(kappa / e * (ex - 1 - ku - ku ** 2 / 2), 0.0, MAX_RATIO)


def cell_speed(u: np.ndarray, v: np.ndarray, w: np.ndarray) -> np.ndarray:
    """|U| at the cell centres from the face velocities."""
    uc = 0.5 * (u[1:] + u[:-1])
    vc = 0.5 * (v[:, 1:] + v[:, :-1])
    wc = 0.5 * (w[:, :, 1:] + w[:, :, :-1])
    return np.sqrt(uc * uc + vc * vc + wc * wc)


def eddy_viscosity(case, L: np.ndarray, u, v, w) -> np.ndarray:
    """LVEL's turbulent viscosity in each air cell (Pa s; 0 in solids)."""
    fl = case.fluid
    nu = fl.mu / fl.rho
    re = cell_speed(u, v, w) * L / nu
    mut = fl.mu * lvel_ratio(re)
    mut[case.solid] = 0.0
    return mut
