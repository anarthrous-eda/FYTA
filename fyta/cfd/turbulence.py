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

**The cap.** Bare LVEL treats every point as if it sat in a developed
turbulent wall layer, so far from walls (a channel's core) its viscosity
grows with ``|U| L`` without bound: 45 - 55 % too much heat transfer in a
channel. The electronics tools cap it. FloTHERM's LVEL_CAP ("Revised Algebraic") holds
``mu_t <= 0.01 rho L V`` with the user's length and speed (1/6 of the
channel's width and the inlet's mean speed, for a channel; the 0.01 set to
give a channel's pressure drop). Dhinsa's AUTO_CAP (K. Dhinsa, PhD thesis,
University of Greenwich, 2006, section 4.4, eq. 4.12 - 4.16, and 6.2) takes
both from the solve: L the largest wall distance over 3, V the air's
volume-averaged speed, and applies the cap only where ``L / D`` is over
0.125 (D the local largest length, ``sqrt(|grad phi|^2 + 2 phi)``: half the
gap between two plates), so the wall layers keep the law of the wall.
:class:`Lvel` holds those constants; FYTA uses AUTO_CAP's form. It brings a
channel to +16 % (friction +13 %); it does not change Meinders' cube
(+24 %), whose excess is in the faces' laminar boundary layers, which a
local model takes for turbulent ones (docs/meinders-cube-check.md,
*Tuning LVEL*).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import cache

import numpy as np

KAPPA = 0.417
E_WALL = 8.6
PR_T = 0.85
#: The eddy viscosity is held to at most this many times the air's.
MAX_RATIO = 1.0e4


@dataclass(frozen=True)
class Lvel:
    """LVEL's settings. *cap*: the coefficient C in ``mu_t <= C rho L V``
    (None: no cap); *cap_length*: L as a share of the largest wall distance;
    *cap_l_plus*: the cap applies where ``L / D`` is over this; *pr_t*: the
    turbulent Prandtl number. The defaults are Dhinsa's AUTO_CAP."""
    cap: float | None = 0.01
    cap_length: float = 1.0 / 3.0
    cap_l_plus: float = 0.125
    pr_t: float = PR_T

    def scales(self, case) -> tuple[np.ndarray, np.ndarray]:
        return wall_scales(case)


@dataclass(frozen=True)
class FixedWalls(Lvel):
    """Only for one coupled run. Grids, solids and wall masks stay fixed
    across exchanges, even as wall temperatures and inlet velocities change.
    A standalone solve still recomputes the distance on a mutable case.
    """

    _scales: dict = field(default_factory=dict, repr=False, compare=False, init=False)

    def scales(self, case) -> tuple[np.ndarray, np.ndarray]:
        key = id(case)
        if key not in self._scales:
            # Keep the case alive for as long as its id is used.
            self._scales[key] = (case, wall_scales(case))
        return self._scales[key][1]


#: Bare LVEL, without the cap (for comparison).
UNCAPPED = Lvel(cap=None)


def wall_distance(case) -> np.ndarray:
    """Each cell's distance to the nearest wall or solid (m), by the
    Poisson estimate. Openings and inlets are not walls (no gradient
    there); symmetry faces are not either."""
    return wall_scales(case)[0]


def wall_scales(case) -> tuple[np.ndarray, np.ndarray]:
    """Each cell's distance to the nearest wall, L, and its local largest
    length, ``D = sqrt(|grad phi|^2 + 2 phi)`` (half the gap between two
    plates), both in m and 0 in solids (:func:`wall_distance`)."""
    from fyta.cfd import fv3d, linsolve as ls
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
    D = np.sqrt(g * g + 2.0 * phi)
    L = D - g
    L[case.solid] = 0.0
    D[case.solid] = 0.0
    return np.maximum(L, 0.0), D


def _xp(a):
    """numpy, or cupy for an array on the card (the same code runs on
    both: :mod:`fyta.cfd.gpu_fv3d`)."""
    if type(a).__module__.startswith("cupy"):
        import cupy
        return cupy
    return np


@cache
def _spalding_kernel():
    """Four Newton steps per launch. The global convergence test is still
    made after every fourth step, exactly as on the processor."""
    import cupy as cp
    return cp.ElementwiseKernel(
        "float64 re, float64 u0, float64 kappa, float64 e",
        "float64 u, bool done",
        """
        u = u0;
        double step = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            double ku = kappa * u;
            double ex = exp(ku > 60.0 ? 60.0 : ku);
            double d = ex - 1.0 - ku - ku * ku / 2.0;
            double yp = u + (d - ku * ku * ku / 6.0) / e;
            double dyp = 1.0 + kappa * d / e;
            double df = yp + u * dyp;
            step = (u * yp - re) / (df < 1e-30 ? 1e-30 : df);
            u -= step;
            if (u < 0.0) u = 0.0;
        }
        done = fabs(step) <= 1e-10 * (1.0 + u);
        """, "fyta_spalding_four", options=("--fmad=false",))


def _initial_u(re, kappa: float = KAPPA, e: float = E_WALL):
    xp = _xp(re)
    return xp.minimum(xp.sqrt(re), xp.log(xp.maximum(e * re, 1.0) + 1.0) / kappa + 1.0)


def spalding_u_plus(re, kappa: float = KAPPA, e: float = E_WALL):
    """u+ with ``u+ y+(u+) = Re`` on Spalding's law (Newton)."""
    xp = _xp(re)
    re = xp.maximum(xp.asarray(re, dtype=float), 0.0)
    u = _initial_u(re, kappa, e)
    if xp is not np:
        advance = _spalding_kernel()
        for _ in range(10):
            u, done = advance(re, u, np.float64(kappa), np.float64(e))
            if bool(xp.all(done)):
                break
        return u
    for i in range(40):
        ku = kappa * u
        ex = xp.exp(xp.minimum(ku, 60.0))
        yp = u + (ex - 1 - ku - ku ** 2 / 2 - ku ** 3 / 6) / e
        dyp = 1 + kappa * (ex - 1 - ku - ku ** 2 / 2) / e
        f = u * yp - re
        df = yp + u * dyp
        step = f / xp.maximum(df, 1e-30)
        u = xp.maximum(u - step, 0.0)
        # (asked every few steps: on the card each asking waits for it)
        if i % 4 == 3 and bool(xp.all(xp.abs(step) <= 1e-10 * (1 + u))):
            break
    return u


def lvel_ratio(re, kappa: float = KAPPA, e: float = E_WALL):
    """nu_t / nu at the local Reynolds number ``|U| L / nu``."""
    return _ratio_from_u(spalding_u_plus(re, kappa, e), kappa, e)


def _ratio_from_u(u, kappa: float = KAPPA, e: float = E_WALL):
    xp = _xp(u)
    ku = kappa * u
    ex = xp.exp(xp.minimum(ku, 60.0))
    return xp.clip(kappa / e * (ex - 1 - ku - ku ** 2 / 2), 0.0, MAX_RATIO)


def cell_speed(u, v, w):
    """|U| at the cell centres from the face velocities."""
    xp = _xp(u)
    uc = 0.5 * (u[1:] + u[:-1])
    vc = 0.5 * (v[:, 1:] + v[:, :-1])
    wc = 0.5 * (w[:, :, 1:] + w[:, :, :-1])
    return xp.sqrt(uc * uc + vc * vc + wc * wc)


def cap_value(fluid, L, solid, vol, speed, opts: Lvel) -> float | None:
    """The cap ``C rho L V`` (Pa s), or None for none: L the largest wall
    distance times ``opts.cap_length``, V the air's volume-averaged speed
    (Dhinsa's eq. 4.14 - 4.16)."""
    if opts.cap is None:
        return None
    air = ~solid
    va = vol[air]
    if not va.size:
        return None
    v_mean = float((va * speed[air]).sum() / va.sum())
    l_cap = opts.cap_length * float(L.max())
    return opts.cap * fluid.rho * l_cap * v_mean


def eddy_viscosity(case, L, u, v, w, D=None, opts: Lvel | None = None, solid=None,
                   vol=None):
    """LVEL's turbulent viscosity in each air cell (Pa s; 0 in solids), with
    the cap of *opts* where ``L / D`` is over ``opts.cap_l_plus`` (no cap
    when *D* is not given). The arrays may be on the card (cupy); *solid*
    and *vol* (each cell's volume) are then given there too."""
    xp = _xp(L)
    opts = opts if opts is not None else Lvel()
    fl = case.fluid
    nu = fl.mu / fl.rho
    if solid is None:
        solid = xp.asarray(case.solid)
    speed = cell_speed(u, v, w)
    mut = fl.mu * lvel_ratio(speed * L / nu)
    if D is not None and opts.cap is not None:
        if vol is None:
            vol = xp.asarray(cell_volumes(case))
        cap = cap_value(fl, L, solid, vol, speed, opts)
        if cap is not None:
            far = L > opts.cap_l_plus * D
            mut = xp.where(far, xp.minimum(mut, cap), mut)
    return xp.where(solid, 0.0, mut)


def cell_volumes(case) -> np.ndarray:
    """Each cell's volume (m^3)."""
    dx, dy, dz = np.diff(case.xf), np.diff(case.yf), np.diff(case.zf)
    return dx[:, None, None] * dy[None, :, None] * dz[None, None, :]
