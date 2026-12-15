"""Phase-0 prototype: steady 2D laminar air with heat, on a Cartesian grid.

The method the electronics CFD tools use, in two dimensions so it can be
checked against published solutions before the 3D solver is written:

* **Grid**: a tensor-product Cartesian grid, stretched as wanted
  (``xf``, ``yf``: the cell faces). Pressure and temperature at the cell
  centres; ``u`` on the x-faces, ``v`` on the y-faces (the staggered or MAC
  arrangement, Harlow and Welch 1965), so no pressure checkerboarding.
* **Solids** are cells flagged solid: no flow in them (the faces round them
  have zero velocity and the wall's shear), conduction through them at
  their own ``k``, heat in by volume. Conduction across a face between two
  cells uses the harmonic mean of their conductivities (Patankar 1980,
  section 4.2-3), so a solid next to air is conjugate with no special
  treatment.
* **Equations**: steady incompressible Navier-Stokes with the Boussinesq
  buoyancy force ``-rho beta (T - T_ref) g``, and energy
  ``rho c_p u . grad T = div(k grad T) + q'''``. Constant properties.
* **Discretisation**: finite volumes; convection upwind in the matrix with a
  deferred correction to central differencing (``blend`` = 1: central,
  second order; 0: upwind), diffusion central.
* **Coupling**: SIMPLEC (Van Doormaal and Raithby 1984): momentum with
  under-relaxation ``alpha_u``, a pressure correction solved directly, the
  face velocities corrected to conserve mass, then energy.
* **Boundaries**, face by face along each side of the box (so a vent can be
  part of a wall): ``WALL`` (no slip; fixed temperature or adiabatic),
  ``INLET`` (velocity and temperature given), ``OPENING`` (the ambient at
  rest outside: static pressure 0 for air going out, total pressure 0 for air
  coming in, which then comes in at the given temperature) and
  ``SYMMETRY`` (no flow across, no shear, adiabatic).

Units are SI; the 2D problem is per metre of depth. The pressure solved for
is the pressure less the hydrostatic of air at ``t_ref``.

What it leaves out (it is a prototype): turbulence, radiation, temperature-
dependent properties, transients; the 3D solver adds them in later phases.
"""
from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from fyta._jit import cpu_kernels

njit, _ = cpu_kernels()

WALL, INLET, OPENING, SYMMETRY = 0, 1, 2, 3
KIND_NAMES = {WALL: "wall", INLET: "inlet", OPENING: "opening", SYMMETRY: "symmetry"}


# --- the case ----------------------------------------------------------------------------


@dataclass
class Side:
    """One side of the box, face by face (``n`` faces along it)."""
    kind: np.ndarray            # int, WALL / INLET / OPENING / SYMMETRY
    vn: np.ndarray              # normal velocity into the box, m/s (INLET)
    t: np.ndarray               # temperature, C: a fixed wall's, an inlet's, an opening's air
    t_fixed: np.ndarray         # bool: a WALL face held at ``t`` (else adiabatic)

    @classmethod
    def uniform(cls, n: int, kind: int, *, vn: float = 0.0, t: float = 0.0,
                t_fixed: bool = False) -> Side:
        return cls(np.full(n, kind, np.int64), np.full(n, float(vn)), np.full(n, float(t)),
                   np.full(n, bool(t_fixed)))


@dataclass
class Fluid:
    rho: float                  # kg/m^3
    mu: float                   # Pa s
    cp: float                   # J/(kg K)
    k: float                    # W/(m K)
    beta: float = 0.0           # 1/K
    #: Gravity, m/s^2: two components for the 2D solver, three for fv3d.
    g: tuple[float, ...] = (0.0, 0.0)
    t_ref: float = 0.0          # C: where the buoyancy force is zero

    @classmethod
    def air(cls, t_c: float = 25.0, g: tuple[float, ...] = (0.0, -9.80665),
            p_ratio: float = 1.0) -> Fluid:
        """FYTA's air (Incropera Table A.4) at *t_c*, as the correlations use."""
        from fyta.thermal.convection import KELVIN, air_at
        a = air_at(t_c + KELVIN, p_ratio)
        return cls(rho=a.rho, mu=a.rho * a.nu, cp=a.cp, k=a.k, beta=1.0 / (t_c + KELVIN),
                   g=g, t_ref=t_c)


@dataclass
class Case2D:
    xf: np.ndarray              # (nx + 1,) cell faces along x, m
    yf: np.ndarray              # (ny + 1,)
    fluid: Fluid
    west: Side                  # x = xf[0], ny faces
    east: Side
    south: Side                 # y = yf[0], nx faces
    north: Side
    # Per cell (nx, ny); left empty, filled in as all air at the air's k.
    solid: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), bool))
    k: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))       # W/(m K)
    q: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))       # W/m^3
    tfix: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))    # C, NaN where free

    def __post_init__(self) -> None:
        nx, ny = self.nx, self.ny
        if self.solid.size == 0:
            self.solid = np.zeros((nx, ny), bool)
        if self.k.size == 0:
            self.k = np.full((nx, ny), self.fluid.k)
        if self.q.size == 0:
            self.q = np.zeros((nx, ny))
        if self.tfix.size == 0:
            self.tfix = np.full((nx, ny), np.nan)

    @property
    def nx(self) -> int:
        return len(self.xf) - 1

    @property
    def ny(self) -> int:
        return len(self.yf) - 1

    @property
    def xc(self) -> np.ndarray:
        return 0.5 * (self.xf[1:] + self.xf[:-1])

    @property
    def yc(self) -> np.ndarray:
        return 0.5 * (self.yf[1:] + self.yf[:-1])

    def set_solid(self, x0: float, x1: float, y0: float, y1: float, k: float,
                  power_w_per_m: float = 0.0) -> np.ndarray:
        """Cells whose centres lie in the rectangle become solid of *k*, with
        *power_w_per_m* (W per metre of depth) spread over them by volume.
        Returns the mask."""
        m = ((self.xc[:, None] > x0) & (self.xc[:, None] < x1)
             & (self.yc[None, :] > y0) & (self.yc[None, :] < y1))
        self.solid |= m
        self.k[m] = k
        if power_w_per_m:
            vol = np.outer(np.diff(self.xf), np.diff(self.yf))
            self.q[m] += power_w_per_m / vol[m].sum()
        return m


def stretched(x0: float, x1: float, n: int, s: float = 0.0, *, one_sided: str = "") -> np.ndarray:
    """``n + 1`` faces from *x0* to *x1*, clustered at both ends by a tanh of
    strength *s* (0: uniform), or only at *x0* (``one_sided="lo"``) or only
    at *x1* (``"hi"``)."""
    xi = np.linspace(0.0, 1.0, n + 1)
    if s <= 0:
        f = xi
    elif one_sided == "lo":
        f = 1.0 + np.tanh(s * (xi - 1.0)) / math.tanh(s)
    elif one_sided == "hi":
        f = np.tanh(s * xi) / math.tanh(s)
    else:
        f = 0.5 * (1.0 + np.tanh(s * (2.0 * xi - 1.0)) / math.tanh(s))
    return x0 + (x1 - x0) * f


# --- the kernels (numba) ------------------------------------------------------------------


@njit(cache=True)
def _assemble_u(xf, yf, solid, fixed, fval, u, v, p, T,
                kW, kE, kS, kN, rho, mu, gb, t_ref, alpha, blend):
    """x-momentum on the x-faces ``u[i, j]`` (i = 0..nx, j = 0..ny-1);
    unknown ``r = i * ny + j``. y-momentum is this on the transposed grid.
    Returns (rows, cols, vals, b, d) with ``d`` the SIMPLEC coefficient."""
    nx = xf.size - 1
    ny = yf.size - 1
    dx = xf[1:] - xf[:-1]
    dy = yf[1:] - yf[:-1]
    xc = 0.5 * (xf[1:] + xf[:-1])
    yc = 0.5 * (yf[1:] + yf[:-1])
    n = (nx + 1) * ny
    rows = np.empty(5 * n, np.int64)
    cols = np.empty(5 * n, np.int64)
    vals = np.empty(5 * n)
    b = np.zeros(n)
    d = np.zeros(n)
    c = 0
    for i in range(nx + 1):
        for j in range(ny):
            r = i * ny + j
            if fixed[i, j]:
                rows[c] = r
                cols[c] = r
                vals[c] = 1.0
                c += 1
                b[r] = fval[i, j]
                continue
            xw = xc[i - 1] if i > 0 else xf[0]
            xe = xc[i] if i < nx else xf[nx]
            vol = (xe - xw) * dy[j]
            up = u[i, j]
            ap = 0.0
            sanb = 0.0
            bb = 0.0
            # east and west: along x, neighbours u[i +- 1, j]
            for s in range(2):
                ii = i + 1 if s == 0 else i - 1
                if 0 <= ii <= nx:
                    cc = i if s == 0 else i - 1          # the cell between them
                    un = u[ii, j]
                    F = rho * 0.5 * (up + un) * dy[j]
                    if s == 1:
                        F = -F                            # outward
                    D = mu * dy[j] / dx[cc]
                    an = D + max(-F, 0.0)
                    ap += D + max(F, 0.0)
                    if fixed[ii, j]:
                        bb += an * fval[ii, j]
                    else:
                        sanb += an
                        rows[c] = r
                        cols[c] = ii * ny + j
                        vals[c] = -an
                        c += 1
                    phi_up = up if F > 0 else un
                    bb -= blend * F * (0.5 * (up + un) - phi_up)
                else:
                    # the face is itself on the boundary (an opening): what leaves
                    # carries u_P; what comes in is taken as u_P too (no gradient)
                    F = rho * up * dy[j] * (1.0 if s == 0 else -1.0)
                    ap += max(F, 0.0)
            # north and south: neighbours u[i, j +- 1], per half of the CV
            for s in range(2):
                jn = j + 1 if s == 0 else j - 1
                fy = j + 1 if s == 0 else j               # the y-face index
                sg = 1.0 if s == 0 else -1.0
                F = 0.0
                d_nb = 0.0
                d_wall = 0.0
                for h in range(2):
                    cc = i - 1 if h == 0 else i
                    if cc < 0 or cc >= nx:
                        continue
                    w = 0.5 * dx[cc]
                    F += sg * rho * v[cc, fy] * w
                    if jn < 0 or jn >= ny:
                        kind = kN[cc] if s == 0 else kS[cc]
                        if kind == 0 or kind == 1:        # WALL, INLET: no slip
                            d_wall += mu * w / (0.5 * dy[j])
                    elif solid[cc, jn]:
                        d_wall += mu * w / (0.5 * dy[j])
                    else:
                        d_nb += mu * w / abs(yc[jn] - yc[j])
                if d_nb > 0.0:
                    an = d_nb + max(-F, 0.0)
                    ap += d_nb + max(F, 0.0) + d_wall
                    un = u[i, jn]
                    if fixed[i, jn]:
                        bb += an * fval[i, jn]
                    else:
                        sanb += an
                        rows[c] = r
                        cols[c] = i * ny + jn
                        vals[c] = -an
                        c += 1
                    phi_up = up if F > 0 else un
                    bb -= blend * F * (0.5 * (up + un) - phi_up)
                else:
                    ap += d_wall + max(F, 0.0)            # wall or inflow: value 0
            # pressure
            if 0 < i < nx:
                bb += (p[i - 1, j] - p[i, j]) * dy[j]
                tf = (T[i - 1, j] * dx[i] + T[i, j] * dx[i - 1]) / (dx[i - 1] + dx[i])
            elif i == 0:
                pb = -0.5 * rho * up * up if up > 0 else 0.0
                bb += (pb - p[0, j]) * dy[j]
                tf = T[0, j]
            else:
                pb = -0.5 * rho * up * up if up < 0 else 0.0
                bb += (p[nx - 1, j] - pb) * dy[j]
                tf = T[nx - 1, j]
            bb -= rho * gb * (tf - t_ref) * vol
            if ap <= 0.0:
                ap = mu * 1e-12 + 1e-300
            apr = ap / alpha
            bb += (1.0 - alpha) * apr * up
            rows[c] = r
            cols[c] = r
            vals[c] = apr
            c += 1
            b[r] = bb
            d[r] = dy[j] / max(apr - sanb, 1e-3 * apr)
    return rows[:c], cols[:c], vals[:c], b, d


@njit(cache=True)
def _assemble_t(xf, yf, k, q, tfix, u, v, T, rhocp,
                kW, kE, kS, kN, tW, tE, tS, tN, fW, fE, fS, fN, blend):
    """Energy on the cells; unknown ``r = i * ny + j``."""
    nx = xf.size - 1
    ny = yf.size - 1
    dx = xf[1:] - xf[:-1]
    dy = yf[1:] - yf[:-1]
    n = nx * ny
    rows = np.empty(5 * n, np.int64)
    cols = np.empty(5 * n, np.int64)
    vals = np.empty(5 * n)
    b = np.zeros(n)
    c = 0
    for i in range(nx):
        for j in range(ny):
            r = i * ny + j
            if not math.isnan(tfix[i, j]):
                rows[c] = r
                cols[c] = r
                vals[c] = 1.0
                c += 1
                b[r] = tfix[i, j]
                continue
            ap = 0.0
            bb = q[i, j] * dx[i] * dy[j]
            tp = T[i, j]
            for s in range(4):
                if s == 0:                    # east
                    ii, jj, area, F = i + 1, j, dy[j], rhocp * u[i + 1, j] * dy[j]
                    hp, hn = 0.5 * dx[i], 0.5 * dx[i + 1] if i + 1 < nx else 0.0
                elif s == 1:                  # west
                    ii, jj, area, F = i - 1, j, dy[j], -rhocp * u[i, j] * dy[j]
                    hp, hn = 0.5 * dx[i], 0.5 * dx[i - 1] if i > 0 else 0.0
                elif s == 2:                  # north
                    ii, jj, area, F = i, j + 1, dx[i], rhocp * v[i, j + 1] * dx[i]
                    hp, hn = 0.5 * dy[j], 0.5 * dy[j + 1] if j + 1 < ny else 0.0
                else:                         # south
                    ii, jj, area, F = i, j - 1, dx[i], -rhocp * v[i, j] * dx[i]
                    hp, hn = 0.5 * dy[j], 0.5 * dy[j - 1] if j > 0 else 0.0
                if 0 <= ii < nx and 0 <= jj < ny:
                    K = area / (hp / k[i, j] + hn / k[ii, jj])
                    an = K + max(-F, 0.0)
                    ap += K + max(F, 0.0)
                    tn = T[ii, jj]
                    if not math.isnan(tfix[ii, jj]):
                        bb += an * tfix[ii, jj]
                    else:
                        rows[c] = r
                        cols[c] = ii * ny + jj
                        vals[c] = -an
                        c += 1
                    w = hn / (hp + hn)
                    phi_up = tp if F > 0 else tn
                    bb -= blend * F * (w * tp + (1.0 - w) * tn - phi_up)
                    continue
                # a boundary face
                if s == 0:
                    kind, tb, fx = kE[j], tE[j], fE[j]
                elif s == 1:
                    kind, tb, fx = kW[j], tW[j], fW[j]
                elif s == 2:
                    kind, tb, fx = kN[i], tN[i], fN[i]
                else:
                    kind, tb, fx = kS[i], tS[i], fS[i]
                if kind == 0:                 # WALL
                    if fx:
                        K = area * k[i, j] / hp
                        ap += K
                        bb += K * tb
                elif kind == 1 or kind == 2:  # INLET, OPENING
                    if F > 0:
                        ap += F
                    else:
                        bb += -F * tb
            if ap <= 0.0:
                ap = 1e-300
            rows[c] = r
            cols[c] = r
            vals[c] = ap
            c += 1
            b[r] = bb
    return rows[:c], cols[:c], vals[:c], b


@njit(cache=True)
def _assemble_p(xf, yf, solid, du, dv, u, v, rho, kW, kE, kS, kN, pin):
    """The pressure correction on the cells. An opening's outside is p' = 0;
    with none, cell *pin* is held at 0. Returns (rows, cols, vals, b, imbalance)."""
    nx = xf.size - 1
    ny = yf.size - 1
    dx = xf[1:] - xf[:-1]
    dy = yf[1:] - yf[:-1]
    n = nx * ny
    rows = np.empty(5 * n, np.int64)
    cols = np.empty(5 * n, np.int64)
    vals = np.empty(5 * n)
    b = np.zeros(n)
    imb = 0.0
    c = 0
    for i in range(nx):
        for j in range(ny):
            r = i * ny + j
            if solid[i, j] or r == pin:
                rows[c] = r
                cols[c] = r
                vals[c] = 1.0
                c += 1
                continue
            ap = 0.0
            for s in range(4):
                if s == 0:
                    dd, area, ii, jj = du[i + 1, j], dy[j], i + 1, j
                elif s == 1:
                    dd, area, ii, jj = du[i, j], dy[j], i - 1, j
                elif s == 2:
                    dd, area, ii, jj = dv[i, j + 1], dx[i], i, j + 1
                else:
                    dd, area, ii, jj = dv[i, j], dx[i], i, j - 1
                if dd <= 0.0:
                    continue
                a = rho * dd * area
                ap += a
                if 0 <= ii < nx and 0 <= jj < ny:
                    rr = ii * ny + jj
                    if rr != pin:
                        rows[c] = r
                        cols[c] = rr
                        vals[c] = -a
                        c += 1
                # else: an opening's outside, p' = 0
            m = rho * ((u[i, j] - u[i + 1, j]) * dy[j] + (v[i, j] - v[i, j + 1]) * dx[i])
            imb += abs(m)
            if ap <= 0.0:
                ap = 1.0
                m = 0.0
            rows[c] = r
            cols[c] = r
            vals[c] = ap
            c += 1
            b[r] = m
    return rows[:c], cols[:c], vals[:c], b, imb


# --- the solve ----------------------------------------------------------------------------


@dataclass
class Result2D:
    case: Case2D
    u: np.ndarray               # (nx + 1, ny) m/s
    v: np.ndarray               # (nx, ny + 1)
    p: np.ndarray               # (nx, ny) Pa, less the hydrostatic
    T: np.ndarray               # (nx, ny) C
    iterations: int
    converged: bool
    seconds: float
    history: list[tuple[float, float, float]]   # (mass, du, dT) per iteration

    def boundary_heat(self) -> dict[str, np.ndarray]:
        """Heat leaving the box through each boundary face, W per metre of
        depth: conduction at fixed walls, the air's enthalpy (over ``t_ref``)
        at inlets and openings."""
        cs, f = self.case, self.case.fluid
        dx, dy = np.diff(cs.xf), np.diff(cs.yf)
        rhocp = f.rho * f.cp
        out = {}
        for name, side, un, tp, kk, area, h in (
                ("west", cs.west, -self.u[0, :], self.T[0, :], cs.k[0, :], dy, 0.5 * dx[0]),
                ("east", cs.east, self.u[-1, :], self.T[-1, :], cs.k[-1, :], dy, 0.5 * dx[-1]),
                ("south", cs.south, -self.v[:, 0], self.T[:, 0], cs.k[:, 0], dx, 0.5 * dy[0]),
                ("north", cs.north, self.v[:, -1], self.T[:, -1], cs.k[:, -1], dx, 0.5 * dy[-1])):
            q = np.zeros(len(side.kind))
            wall = (side.kind == WALL) & side.t_fixed
            q[wall] = (kk * area / h * (tp - side.t))[wall]
            flow = (side.kind == INLET) | (side.kind == OPENING)
            t_out = np.where(un > 0, tp, side.t)
            q[flow] = (rhocp * un * area * (t_out - f.t_ref))[flow]
            out[name] = q
        return out


def _solve_sparse(rows, cols, vals, b, n):
    """A direct solve: MKL PARDISO (pypardiso, as FYTA's board solve) when
    it loads, about ten times SuperLU's speed here; else SciPy's SuperLU.
    (2D only: the 3D solver will solve iteratively.)"""
    a = sp.csr_matrix((vals, (rows, cols)), shape=(n, n))
    try:
        import pypardiso
        return pypardiso.spsolve(a, b)
    except Exception:  # noqa: BLE001 - MKL missing or failing: SuperLU will do
        from scipy.sparse.linalg import spsolve
        return spsolve(a.tocsc(), b)


def solve(case: Case2D, *, max_iter: int = 5000, tol: float = 1e-6, alpha_u: float = 0.7,
          alpha_p: float = 1.0, alpha_t: float = 1.0, blend: float = 1.0,
          u_ref: float | None = None, dt_ref: float | None = None,
          init: Result2D | None = None,
          on_iter: Callable[[int, float, float, float], None] | None = None) -> Result2D:
    """Iterate SIMPLEC to a steady state. Converged when the mass imbalance
    (over the reference flow ``rho u_ref L``), the largest velocity change
    (over *u_ref*) and the largest temperature change (over *dt_ref*) of an
    iteration are all under *tol*."""
    t0 = time.perf_counter()
    cs, fl = case, case.fluid
    nx, ny = cs.nx, cs.ny
    sides = (cs.west, cs.east, cs.south, cs.north)
    kW, kE, kS, kN = (np.ascontiguousarray(s.kind, np.int64) for s in sides)
    vW, vE, vS, vN = (np.asarray(s.vn, float) for s in sides)
    solid = np.ascontiguousarray(cs.solid)

    # Fixed face velocities: walls, inlets, faces next to a solid.
    ufix = np.zeros((nx + 1, ny), bool)
    uval = np.zeros((nx + 1, ny))
    ufix[0, :] = kW != OPENING
    uval[0, :] = np.where(kW == INLET, vW, 0.0)
    ufix[-1, :] = kE != OPENING
    uval[-1, :] = np.where(kE == INLET, -vE, 0.0)
    ufix[1:-1, :] = solid[:-1, :] | solid[1:, :]
    vfix = np.zeros((nx, ny + 1), bool)
    vval = np.zeros((nx, ny + 1))
    vfix[:, 0] = kS != OPENING
    vval[:, 0] = np.where(kS == INLET, vS, 0.0)
    vfix[:, -1] = kN != OPENING
    vval[:, -1] = np.where(kN == INLET, -vN, 0.0)
    vfix[:, 1:-1] = solid[:, :-1] | solid[:, 1:]

    if init is not None:
        u, v, p, T = init.u.copy(), init.v.copy(), init.p.copy(), init.T.copy()
    else:
        u, v, p = uval.copy(), vval.copy(), np.zeros((nx, ny))
        T = np.full((nx, ny), fl.t_ref)
    u[ufix] = uval[ufix]
    v[vfix] = vval[vfix]
    free = np.isnan(cs.tfix)
    T[~free] = cs.tfix[~free]

    any_open = any((s.kind == OPENING).any() for s in sides)
    fluid_cells = np.flatnonzero(~solid.ravel())
    pin = -1 if any_open or not len(fluid_cells) else int(fluid_cells[0])
    L = max(cs.xf[-1] - cs.xf[0], cs.yf[-1] - cs.yf[0])
    if dt_ref is None:
        ts = [s.t[(s.kind == WALL) & s.t_fixed] for s in sides] + [cs.tfix[~np.isnan(cs.tfix)]]
        tv = np.concatenate([np.atleast_1d(t) for t in ts] + [[fl.t_ref]])
        # The spread of the given temperatures; 1 K when they are all one
        # (a box with every wall at the room's, heated from inside).
        dt_ref = float(np.ptp(tv)) if np.ptp(tv) > 1e-9 else 1.0
    if u_ref is None:
        gmag = math.hypot(*fl.g)
        u_nat = math.sqrt(max(gmag * fl.beta * dt_ref * L, 0.0))
        u_in = max([float(np.abs(s.vn).max()) for s in sides] + [0.0])
        u_ref = max(u_nat, u_in, 1e-6)
    m_ref = fl.rho * u_ref * L
    rhocp = fl.rho * fl.cp
    gx_b, gy_b = fl.beta * fl.g[0], fl.beta * fl.g[1]
    tW, tE, tS, tN = (np.asarray(s.t, float) for s in sides)
    fW, fE, fS, fN = (np.asarray(s.t_fixed, np.bool_) for s in sides)

    history: list[tuple[float, float, float]] = []
    converged = False
    it = 0
    for it in range(1, max_iter + 1):
        # x-momentum
        r_, c_, v_, b_, du = _assemble_u(cs.xf, cs.yf, solid, ufix, uval, u, v, p, T,
                                         kW, kE, kS, kN, fl.rho, fl.mu, gx_b, fl.t_ref,
                                         alpha_u, blend)
        u_new = _solve_sparse(r_, c_, v_, b_, (nx + 1) * ny).reshape(nx + 1, ny)
        du = du.reshape(nx + 1, ny)
        # y-momentum: the same on the transposed grid
        r_, c_, v_, b_, dv = _assemble_u(cs.yf, cs.xf, np.ascontiguousarray(solid.T),
                                         np.ascontiguousarray(vfix.T),
                                         np.ascontiguousarray(vval.T),
                                         np.ascontiguousarray(v.T), np.ascontiguousarray(u.T),
                                         np.ascontiguousarray(p.T), np.ascontiguousarray(T.T),
                                         kS, kN, kW, kE, fl.rho, fl.mu, gy_b, fl.t_ref,
                                         alpha_u, blend)
        v_new = _solve_sparse(r_, c_, v_, b_, (ny + 1) * nx).reshape(ny + 1, nx).T
        dv = dv.reshape(ny + 1, nx).T
        dvel = max(float(np.abs(u_new - u).max()), float(np.abs(v_new - v).max())) / u_ref
        u, v = u_new, np.ascontiguousarray(v_new)
        dv = np.ascontiguousarray(dv)
        # pressure correction
        r_, c_, v_, b_, imb = _assemble_p(cs.xf, cs.yf, solid, du, dv, u, v, fl.rho,
                                          kW, kE, kS, kN, pin)
        pc = _solve_sparse(r_, c_, v_, b_, nx * ny).reshape(nx, ny)
        pc[solid] = 0.0
        pw = np.vstack([np.zeros((1, ny)), pc])     # p' west of each x-face (0 outside)
        pe = np.vstack([pc, np.zeros((1, ny))])
        u += du * (pw - pe)
        ps = np.hstack([np.zeros((nx, 1)), pc])
        pn = np.hstack([pc, np.zeros((nx, 1))])
        v += dv * (ps - pn)
        u[ufix] = uval[ufix]
        v[vfix] = vval[vfix]
        p += alpha_p * pc
        # energy
        r_, c_, v_, b_ = _assemble_t(cs.xf, cs.yf, cs.k, cs.q, cs.tfix, u, v, T, rhocp,
                                     kW, kE, kS, kN, tW, tE, tS, tN, fW, fE, fS, fN, blend)
        t_new = _solve_sparse(r_, c_, v_, b_, nx * ny).reshape(nx, ny)
        t_new = T + alpha_t * (t_new - T)
        dtemp = float(np.abs(t_new - T).max()) / dt_ref
        T = t_new
        mass = imb / m_ref
        history.append((mass, dvel, dtemp))
        if on_iter is not None:
            on_iter(it, mass, dvel, dtemp)
        if not (math.isfinite(dvel) and math.isfinite(dtemp)):
            break
        if it > 5 and mass < tol and dvel < tol and dtemp < tol:
            converged = True
            break
    return Result2D(case, u, v, p, T, it, converged, time.perf_counter() - t0, history)
