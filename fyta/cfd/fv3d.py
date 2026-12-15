"""The solved air in 3D: steady laminar air with heat on a Cartesian grid,
conjugate with the solids in it. Phase 2's solver.

The method is the 2D prototype's (:mod:`fyta.cfd.fv2d`, checked against the
published solutions in docs/cfd-engine-study.md) in three dimensions:

* a staggered grid (``u`` on the x-faces, ``v`` on the y-faces, ``w`` on the
  z-faces; pressure and temperature at the cell centres), any grading;
* SIMPLEC, Boussinesq buoyancy; convection by deferred correction, central
  for momentum, bounded (van Leer TVD) for temperature, which central
  differencing overshoots on a coarse grid (air colder than every wall);
* solids as blocked cells with their own conductivity and heat;
* boundaries face by face on each of the six sides: wall (fixed temperature
  or adiabatic), inlet, opening, symmetry, and nested (a fine grid's side
  inside a coarse one, :mod:`fyta.cfd.nest`: an opening onto the coarse
  grid's air, its pressure, temperature and tangential velocity given);
* cells whose face velocities are given (``Case3D.ufix``): a coarse grid's
  cells where a fine grid nested in it has the answer.

**Threads.** Every loop over the grid runs on all the processor's cores
(Numba ``prange``): the assembly of each equation and the linear solves
(:mod:`fyta.cfd.linsolve`: multigrid-preconditioned conjugate gradients for
the pressure, BiCGStab for momentum and energy). Numba's thread count
(``NUMBA_NUM_THREADS``, default every core) sets how many.

**One kernel for all three momentum equations.** The y- and z-momentum
equations are the x-momentum equation on the grid with its axes permuted
(:func:`_permuted`), so there is one assembly to get right.

Units are SI (metres), the pressure is less the hydrostatic of air at
``t_ref``. Grids built by :mod:`fyta.cfd.mesh` are in millimetres:
:meth:`Case3D.from_grid` converts.

What it leaves out for now: turbulence (phase 3), radiation (phase 4),
temperature-dependent properties.
"""
from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from fyta._jit import cpu_kernels
from fyta.cfd.fv2d import INLET, OPENING, SYMMETRY, WALL, Fluid

njit, prange = cpu_kernels()

__all__ = ["INLET", "NESTED", "OPENING", "SYMMETRY", "WALL", "Case3D", "Fluid", "Result3D",
           "Side3D", "solve"]

#: A side of a fine grid nested in a coarse one: an opening whose outside
#: is the coarse grid's air (its pressure, :attr:`Side3D.p`; the incoming
#: air's temperature; the velocity along the side, :attr:`Case3D.side_vt`).
NESTED = 4

#: The six sides: (axis, end) -> index; W E S N B T.
SIDE_NAMES = ("west", "east", "south", "north", "bottom", "top")


@dataclass
class Side3D:
    """One side of the box, face by face: arrays over the side's two other
    axes in increasing order (x-side: (ny, nz); y-side: (nx, nz); z-side:
    (nx, ny))."""
    kind: np.ndarray
    vn: np.ndarray            # normal velocity into the box (inlet), m/s
    t: np.ndarray             # C: a fixed wall's, an inlet's, an opening's incoming air
    t_fixed: np.ndarray       # bool: a wall held at t (else adiabatic)
    #: A nested side's outside pressure (Pa, less the hydrostatic); None: 0.
    p: np.ndarray | None = None

    @classmethod
    def uniform(cls, shape: tuple[int, ...], kind: int, *, vn: float = 0.0, t: float = 0.0,
                t_fixed: bool = False) -> Side3D:
        return cls(np.full(shape, kind, np.int64), np.full(shape, float(vn)),
                   np.full(shape, float(t)), np.full(shape, bool(t_fixed)))


@dataclass
class Case3D:
    xf: np.ndarray
    yf: np.ndarray
    zf: np.ndarray
    fluid: Fluid
    #: west, east, south, north, bottom, top (x low, x high, y low, ...).
    sides: list[Side3D]
    solid: np.ndarray = field(default_factory=lambda: np.zeros((0, 0, 0), bool))
    k: np.ndarray = field(default_factory=lambda: np.zeros((0, 0, 0)))
    q: np.ndarray = field(default_factory=lambda: np.zeros((0, 0, 0)))       # W/m^3
    tfix: np.ndarray = field(default_factory=lambda: np.zeros((0, 0, 0)))    # C, NaN free
    #: Which solid each cell is part of (-1: air, or not given). Two cells of
    #: different solids pass no heat to each other: their joint is the board
    #: model's (an interface), not the grid's.
    zone: np.ndarray = field(default_factory=lambda: np.zeros((0, 0, 0), np.int64))
    #: Given face velocities (m/s), per axis, NaN where free: (nx+1, ny, nz),
    #: (nx, ny+1, nz), (nx, ny, nz+1). None: none given.
    ufix: list[np.ndarray] | None = None
    #: A nested side's tangential velocities: ``(side, axis)`` -> the
    #: velocity along *axis* on that side's faces, over the side's two other
    #: axes in order, *axis*'s at its faces (n + 1), the other's at centres.
    side_vt: dict[tuple[int, int], np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        s = self.shape
        if self.solid.size == 0:
            self.solid = np.zeros(s, bool)
        if self.k.size == 0:
            self.k = np.full(s, self.fluid.k)
        if self.q.size == 0:
            self.q = np.zeros(s)
        if self.tfix.size == 0:
            self.tfix = np.full(s, np.nan)
        if self.zone.size == 0:
            self.zone = np.full(s, -1, np.int64)
        if len(self.sides) != 6:
            raise ValueError("six sides: west, east, south, north, bottom, top")
        for a in range(3):
            want = tuple(s[b] for b in range(3) if b != a)
            for end in range(2):
                if self.sides[2 * a + end].kind.shape != want:
                    raise ValueError(f"side {SIDE_NAMES[2 * a + end]} must be {want}")

    @property
    def shape(self) -> tuple[int, int, int]:
        return (len(self.xf) - 1, len(self.yf) - 1, len(self.zf) - 1)

    @property
    def n_cells(self) -> int:
        nx, ny, nz = self.shape
        return nx * ny * nz

    def side_shape(self, axis: int) -> tuple[int, int]:
        s = self.shape
        a, b = (x for x in range(3) if x != axis)
        return (s[a], s[b])

    def centres(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return tuple(0.5 * (f[1:] + f[:-1]) for f in (self.xf, self.yf, self.zf))  # type: ignore[return-value]

    def set_solid(self, lo, hi, k: float, power_w: float = 0.0) -> np.ndarray:
        """Cells whose centres lie in the box *lo* - *hi* (m) become solid of
        *k*, with *power_w* spread over them by volume. Returns the mask."""
        xc, yc, zc = self.centres()
        m = ((xc[:, None, None] > lo[0]) & (xc[:, None, None] < hi[0])
             & (yc[None, :, None] > lo[1]) & (yc[None, :, None] < hi[1])
             & (zc[None, None, :] > lo[2]) & (zc[None, None, :] < hi[2]))
        self.solid |= m
        self.k[m] = k
        if power_w:
            vol = np.einsum("i,j,k->ijk", np.diff(self.xf), np.diff(self.yf), np.diff(self.zf))
            self.q[m] += power_w / vol[m].sum()
        return m


# --- kernels ---------------------------------------------------------------------------


@njit(cache=True)
def _momentum_plane(i, xf, yf, zf, solid, fixed, fval, u, v, w, p, T, kW, kE, pW, pE,
              kS, kN, kB, kT, tS, tN, tB, tT, rho, mu, mue, gb, t_ref, alpha, blend, A, b, d):
    """Momentum along axis 0 on its faces ``u[i, j, k]`` (i = 0..nx). *v*,
    *w*: the velocities along axes 1 and 2. *kS*, *kN* (nx, nz) and *kB*,
    *kT* (nx, ny): the kinds of the sides across axes 1 and 2 (for the
    tangential no-slip); *tS* ... *tT* (nx + 1, nz) / (nx + 1, ny): a
    nested side's tangential velocity at each face. *mue*: each cell's
    effective viscosity (the
    air's plus the turbulence's). Fills the stencil *A*, *b* and the
    SIMPLEC *d*."""
    nx = xf.size - 1
    ny = yf.size - 1
    nz = zf.size - 1
    dx = xf[1:] - xf[:-1]
    dy = yf[1:] - yf[:-1]
    dz = zf[1:] - zf[:-1]
    xc = 0.5 * (xf[1:] + xf[:-1])
    yc = 0.5 * (yf[1:] + yf[:-1])
    zc = 0.5 * (zf[1:] + zf[:-1])
    for j in range(ny):
        for k in range(nz):
            for m in range(7):
                A[m, i, j, k] = 0.0
            if fixed[i, j, k]:
                A[0, i, j, k] = 1.0
                b[i, j, k] = fval[i, j, k]
                d[i, j, k] = 0.0
                continue
            xw = xc[i - 1] if i > 0 else xf[0]
            xe = xc[i] if i < nx else xf[nx]
            ayz = dy[j] * dz[k]
            vol = (xe - xw) * ayz
            up = u[i, j, k]
            ap = 0.0
            sanb = 0.0
            bb = 0.0
            opening_face = False
            # along axis 0: the neighbouring faces i +- 1
            for s in range(2):
                ii = i + 1 if s == 0 else i - 1
                sg = 1.0 if s == 0 else -1.0
                if 0 <= ii <= nx:
                    c0 = i if s == 0 else i - 1
                    un = u[ii, j, k]
                    F = sg * rho * 0.5 * (up + un) * ayz
                    D = mue[c0, j, k] * ayz / dx[c0]
                    an = D + max(-F, 0.0)
                    # Continuity subtracted (Patankar): a_P = sum a_nb, so the
                    # equation is bounded before the mass balances too.
                    ap += an
                    if fixed[ii, j, k]:
                        bb += an * fval[ii, j, k]
                    else:
                        sanb += an
                        A[2 if s == 0 else 1, i, j, k] = an
                    phi_up = up if F > 0 else un
                    bb -= blend * F * (0.5 * (up + un) - phi_up)
                else:
                    # An opening's own face. Air going out carries u_P and air
                    # coming in is taken as u_P too (no gradient), so with
                    # continuity subtracted the flux adds nothing at the
                    # answer; but a face with next to nothing on its diagonal
                    # takes huge pressure corrections and the solve blows up
                    # (a fine grid's openings). The flux is put on both sides,
                    # lagged: a damping term that is zero once converged.
                    F = rho * abs(up) * ayz
                    ap += F
                    bb += F * up
                    opening_face = True
            # across axes 1 and 2, per half of the control volume
            for ax in range(2):
                for s in range(2):
                    sg = 1.0 if s == 0 else -1.0
                    F = 0.0
                    d_nb = 0.0
                    d_wall = 0.0
                    b_wall = 0.0
                    nest = False
                    ut = 0.0
                    jn = j
                    kn = k
                    if ax == 0:
                        jn = j + 1 if s == 0 else j - 1
                        fy = j + 1 if s == 0 else j
                        for h in range(2):
                            ch = i - 1 + h
                            if ch < 0 or ch >= nx:
                                continue
                            area = 0.5 * dx[ch] * dz[k]
                            F += sg * rho * v[ch, fy, k] * area
                            if jn < 0 or jn >= ny:
                                kind = kN[ch, k] if s == 0 else kS[ch, k]
                                if kind == 0 or kind == 1:
                                    d_wall += mue[ch, j, k] * area / (0.5 * dy[j])
                                elif kind == 4:
                                    ut = tN[i, k] if s == 0 else tS[i, k]
                                    c = mue[ch, j, k] * area / (0.5 * dy[j])
                                    d_wall += c
                                    b_wall += c * ut
                                    nest = True
                            elif solid[ch, jn, k]:
                                d_wall += mue[ch, j, k] * area / (0.5 * dy[j])
                            else:
                                m1 = mue[ch, j, k]
                                m2 = mue[ch, jn, k]
                                d_nb += 2 * m1 * m2 / (m1 + m2) * area / abs(yc[jn] - yc[j])
                    else:
                        kn = k + 1 if s == 0 else k - 1
                        fz = k + 1 if s == 0 else k
                        for h in range(2):
                            ch = i - 1 + h
                            if ch < 0 or ch >= nx:
                                continue
                            area = 0.5 * dx[ch] * dy[j]
                            F += sg * rho * w[ch, j, fz] * area
                            if kn < 0 or kn >= nz:
                                kind = kT[ch, j] if s == 0 else kB[ch, j]
                                if kind == 0 or kind == 1:
                                    d_wall += mue[ch, j, k] * area / (0.5 * dz[k])
                                elif kind == 4:
                                    ut = tT[i, j] if s == 0 else tB[i, j]
                                    c = mue[ch, j, k] * area / (0.5 * dz[k])
                                    d_wall += c
                                    b_wall += c * ut
                                    nest = True
                            elif solid[ch, j, kn]:
                                d_wall += mue[ch, j, k] * area / (0.5 * dz[k])
                            else:
                                m1 = mue[ch, j, k]
                                m2 = mue[ch, j, kn]
                                d_nb += 2 * m1 * m2 / (m1 + m2) * area / abs(zc[kn] - zc[k])
                    m = (4 if s == 0 else 3) if ax == 0 else (6 if s == 0 else 5)
                    bb += b_wall
                    if d_nb > 0.0:
                        an = d_nb + max(-F, 0.0)
                        ap += an + d_wall
                        un = u[i, jn, kn]
                        if fixed[i, jn, kn]:
                            bb += an * fval[i, jn, kn]
                        else:
                            sanb += an
                            A[m, i, j, k] = an
                        phi_up = up if F > 0 else un
                        bb -= blend * F * (0.5 * (up + un) - phi_up)
                    else:
                        # A wall, or air coming in at rest (its momentum 0);
                        # through a nested side, at the coarse grid's.
                        ap += d_wall + max(-F, 0.0)
                        if nest:
                            bb += max(-F, 0.0) * ut
            # pressure and buoyancy
            if 0 < i < nx:
                bb += (p[i - 1, j, k] - p[i, j, k]) * ayz
                tf = (T[i - 1, j, k] * dx[i] + T[i, j, k] * dx[i - 1]) / (dx[i - 1] + dx[i])
            elif i == 0:
                # an opening: static pressure out, total in (air coming in
                # from rest outside; it damps an inflow running away); a
                # nested side's outside pressure is the coarse grid's
                pb = -0.5 * rho * up * up if up > 0 else 0.0
                if kW[j, k] == 4:
                    pb += pW[j, k]
                bb += (pb - p[0, j, k]) * ayz
                tf = T[0, j, k]
            else:
                pb = -0.5 * rho * up * up if up < 0 else 0.0
                if kE[j, k] == 4:
                    pb += pE[j, k]
                bb += (p[nx - 1, j, k] - pb) * ayz
                tf = T[nx - 1, j, k]
            bb -= rho * gb * (tf - t_ref) * vol
            if ap <= 0.0:
                ap = mu * 1e-12 + 1e-300
            apr = ap / alpha
            bb += (1.0 - alpha) * apr * up
            A[0, i, j, k] = apr
            b[i, j, k] = bb
            # SIMPLEC's d, but SIMPLE's at an opening's own face (the
            # smaller: it has no neighbour outside to share the correction).
            if opening_face:
                d[i, j, k] = ayz / apr
            else:
                d[i, j, k] = ayz / max(apr - sanb, 1e-3 * apr)


@njit(parallel=True, cache=True)
def _momentum(xf, yf, zf, solid, fixed, fval, u, v, w, p, T, kW, kE, pW, pE, kS, kN, kB, kT,
              tS, tN, tB, tT, rho, mu, mue, gb, t_ref, alpha, blend, A, b, d):
    for i in prange(xf.size):
        _momentum_plane(np.int64(i), xf, yf, zf, solid, fixed, fval, u, v, w, p, T, kW, kE, pW, pE, kS, kN, kB, kT, tS, tN, tB, tT, rho, mu, mue, gb, t_ref, alpha, blend, A, b, d)

@njit(cache=True)
def _energy_plane(i, xf, yf, zf, kc, q, tfix, zone, u, v, w, T, rhocp, bk, bt, bf, blend, A, b):
    """Energy on the cells. *bk*, *bt*, *bf* (6, M1, M2): each side's kinds,
    temperatures and fixed flags (W E S N B T, over the side's two other
    axes in order)."""
    nx = xf.size - 1
    ny = yf.size - 1
    nz = zf.size - 1
    dx = xf[1:] - xf[:-1]
    dy = yf[1:] - yf[:-1]
    dz = zf[1:] - zf[:-1]
    for j in range(ny):
        for k in range(nz):
            for m in range(7):
                A[m, i, j, k] = 0.0
            if not math.isnan(tfix[i, j, k]):
                A[0, i, j, k] = 1.0
                b[i, j, k] = tfix[i, j, k]
                continue
            ap = 0.0
            bb = q[i, j, k] * dx[i] * dy[j] * dz[k]
            tp = T[i, j, k]
            for f in range(6):
                ax = f // 2
                hi = f % 2 == 1
                ii, jj, kk = i, j, k
                if ax == 0:
                    area = dy[j] * dz[k]
                    hp = 0.5 * dx[i]
                    ii = i + 1 if hi else i - 1
                    F = rhocp * area * (u[i + 1, j, k] if hi else -u[i, j, k])
                    inside = 0 <= ii < nx
                    hn = 0.5 * dx[ii] if inside else 0.0
                    s1, s2 = j, k
                elif ax == 1:
                    area = dx[i] * dz[k]
                    hp = 0.5 * dy[j]
                    jj = j + 1 if hi else j - 1
                    F = rhocp * area * (v[i, j + 1, k] if hi else -v[i, j, k])
                    inside = 0 <= jj < ny
                    hn = 0.5 * dy[jj] if inside else 0.0
                    s1, s2 = i, k
                else:
                    area = dx[i] * dy[j]
                    hp = 0.5 * dz[k]
                    kk = k + 1 if hi else k - 1
                    F = rhocp * area * (w[i, j, k + 1] if hi else -w[i, j, k])
                    inside = 0 <= kk < nz
                    hn = 0.5 * dz[kk] if inside else 0.0
                    s1, s2 = i, j
                m = 1 + f            # W E S N B T -> 1..6
                if inside:
                    K = area / (hp / kc[i, j, k] + hn / kc[ii, jj, kk])
                    zp, zn = zone[i, j, k], zone[ii, jj, kk]
                    if zp >= 0 and zn >= 0 and zp != zn:
                        K = 0.0                  # two solids: the board model's joint
                    an = K + max(-F, 0.0)
                    ap += an                 # continuity subtracted: bounded
                    tn = T[ii, jj, kk]
                    if not math.isnan(tfix[ii, jj, kk]):
                        bb += an * tfix[ii, jj, kk]
                    else:
                        A[m, i, j, k] = an
                    # Bounded (TVD) by deferred correction: the face value
                    # from the upwind cell, the downwind one and the one
                    # beyond the upwind, through van Leer's limiter; at an
                    # extremum it falls to upwind, so no overshoot.
                    di, dj, dk = ii - i, jj - j, kk - k
                    if F > 0:
                        tu, td = tp, tn
                        ui, uj, uk = i - di, j - dj, k - dk
                    else:
                        tu, td = tn, tp
                        ui, uj, uk = ii + di, jj + dj, kk + dk
                    if 0 <= ui < nx and 0 <= uj < ny and 0 <= uk < nz:
                        tuu = T[ui, uj, uk]
                    else:
                        tuu = tu
                    dd = td - tu
                    if abs(dd) > 1e-30:
                        r = (tu - tuu) / dd
                        psi = (r + abs(r)) / (1.0 + abs(r))
                    else:
                        psi = 0.0
                    face = tu + 0.5 * psi * dd
                    bb -= blend * F * (face - tu)
                    continue
                kind = bk[f, s1, s2]
                if kind == 0:
                    if bf[f, s1, s2]:
                        K = area * kc[i, j, k] / hp
                        ap += K
                        bb += K * bt[f, s1, s2]
                elif kind == 1 or kind == 2 or kind == 4:
                    # Out: carries T_P (nothing, continuity subtracted); in:
                    # (-F) (T_in - T_P).
                    if F < 0:
                        ap += -F
                        bb += -F * bt[f, s1, s2]
            if ap <= 0.0:
                ap = 1e-300
            A[0, i, j, k] = ap
            b[i, j, k] = bb


@njit(parallel=True, cache=True)
def _energy(xf, yf, zf, kc, q, tfix, zone, u, v, w, T, rhocp, bk, bt, bf, blend, A, b):
    for i in prange(xf.size - 1):
        _energy_plane(np.int64(i), xf, yf, zf, kc, q, tfix, zone, u, v, w, T, rhocp, bk, bt, bf, blend, A, b)

@njit(parallel=True, cache=True)
def _pressure(xf, yf, zf, solid, du, dv, dw, u, v, w, rho, pin, A, b):
    """The pressure correction on the cells; an opening's outside is p' = 0
    (a face with d > 0 on the boundary is an opening). Returns |imbalance|."""
    nx = xf.size - 1
    ny = yf.size - 1
    nz = zf.size - 1
    dx = xf[1:] - xf[:-1]
    dy = yf[1:] - yf[:-1]
    dz = zf[1:] - zf[:-1]
    imb = np.zeros(nx)
    for i0 in prange(nx):
        # prange's index is unsigned; i - 1 would then be typed float.
        i = np.int64(i0)
        acc = 0.0
        for j in range(ny):
            for k in range(nz):
                for m in range(7):
                    A[m, i, j, k] = 0.0
                b[i, j, k] = 0.0
                r = (i * ny + j) * nz + k
                if solid[i, j, k] or r == pin:
                    A[0, i, j, k] = 1.0
                    continue
                ap = 0.0
                for f in range(6):
                    if f == 0:
                        dd, area, ii, jj, kk = du[i, j, k], dy[j] * dz[k], i - 1, j, k
                    elif f == 1:
                        dd, area, ii, jj, kk = du[i + 1, j, k], dy[j] * dz[k], i + 1, j, k
                    elif f == 2:
                        dd, area, ii, jj, kk = dv[i, j, k], dx[i] * dz[k], i, j - 1, k
                    elif f == 3:
                        dd, area, ii, jj, kk = dv[i, j + 1, k], dx[i] * dz[k], i, j + 1, k
                    elif f == 4:
                        dd, area, ii, jj, kk = dw[i, j, k], dx[i] * dy[j], i, j, k - 1
                    else:
                        dd, area, ii, jj, kk = dw[i, j, k + 1], dx[i] * dy[j], i, j, k + 1
                    if dd <= 0.0:
                        continue
                    a = rho * dd * area
                    ap += a
                    if 0 <= ii < nx and 0 <= jj < ny and 0 <= kk < nz:
                        if (ii * ny + jj) * nz + kk != pin:
                            A[1 + f, i, j, k] = a
                mflux = rho * ((u[i, j, k] - u[i + 1, j, k]) * dy[j] * dz[k]
                               + (v[i, j, k] - v[i, j + 1, k]) * dx[i] * dz[k]
                               + (w[i, j, k] - w[i, j, k + 1]) * dx[i] * dy[j])
                acc += abs(mflux)
                if ap <= 0.0:
                    A[0, i, j, k] = 1.0
                    continue
                A[0, i, j, k] = ap
                b[i, j, k] = mflux
        imb[i] = acc
    return imb.sum()


# --- the axes permuted ---------------------------------------------------------------


def _perm_side_arrays(sides: list[Side3D], perm: tuple[int, int, int], attr: str):
    """The kinds (or another field) of the sides of the grid with its axes
    permuted by *perm* (new axis m = old axis perm[m]): six 2D arrays."""
    out = []
    for m in range(3):
        old = perm[m]
        n1, n2 = (a for a in range(3) if a != m)
        for end in range(2):
            arr = getattr(sides[2 * old + end], attr)
            # The old side's array is over the old axes other than `old`,
            # ascending; the new one over new axes n1 < n2, i.e. old axes
            # perm[n1], perm[n2].
            out.append(None if arr is None else arr if perm[n1] < perm[n2] else arr.T)
    return out


def _permuted(a: np.ndarray, perm: tuple[int, int, int]) -> np.ndarray:
    return np.ascontiguousarray(np.transpose(a, perm))


def _inverse(perm: tuple[int, int, int]) -> tuple[int, int, int]:
    inv = [0, 0, 0]
    for m, o in enumerate(perm):
        inv[o] = m
    return (inv[0], inv[1], inv[2])


#: For each velocity component (axis a), the permutation putting a first.
_PERMS: tuple[tuple[int, int, int], ...] = ((0, 1, 2), (1, 0, 2), (2, 1, 0))


# --- the result ------------------------------------------------------------------------


@dataclass
class Result3D:
    case: Case3D
    u: np.ndarray
    v: np.ndarray
    w: np.ndarray
    p: np.ndarray
    T: np.ndarray
    iterations: int
    converged: bool
    seconds: float
    history: list[tuple[float, float, float]]
    #: Seconds spent in each stage over the whole solve.
    stage_s: dict[str, float] = field(default_factory=dict)
    #: The turbulence's viscosity (Pa s) and each cell's conductivity with
    #: the turbulence's heat diffusion added (W/m K); None when laminar.
    mu_t: np.ndarray | None = None
    k_eff: np.ndarray | None = None

    def boundary_heat(self) -> list[np.ndarray]:
        """Heat leaving the box through each side's faces (W): conduction at
        fixed walls, the air's enthalpy (over ``t_ref``) at inlets and
        openings. In side order W E S N B T, each over the side's faces."""
        cs, fl = self.case, self.case.fluid
        d = [np.diff(cs.xf), np.diff(cs.yf), np.diff(cs.zf)]
        rhocp = fl.rho * fl.cp
        out = []
        vel = (self.u, self.v, self.w)
        for f in range(6):
            ax, hi = f // 2, f % 2 == 1
            side = cs.sides[f]
            idx: list[slice | int] = [slice(None)] * 3
            idx[ax] = -1 if hi else 0
            tp = self.T[tuple(idx)]
            kk = cs.k[tuple(idx)]
            vi: list[slice | int] = [slice(None)] * 3
            vi[ax] = -1 if hi else 0
            un = vel[ax][tuple(vi)] * (1.0 if hi else -1.0)     # outward
            o1, o2 = (a for a in range(3) if a != ax)
            area = np.outer(d[o1], d[o2])
            h = 0.5 * d[ax][-1 if hi else 0]
            qf = np.zeros(side.kind.shape)
            wall = (side.kind == WALL) & side.t_fixed
            qf[wall] = (kk * area / h * (tp - side.t))[wall]
            flow = (side.kind == INLET) | (side.kind == OPENING) | (side.kind == NESTED)
            t_out = np.where(un > 0, tp, side.t)
            qf[flow] = (rhocp * un * area * (t_out - fl.t_ref))[flow]
            out.append(qf)
        return out


# --- the solve -------------------------------------------------------------------------


def _fixed_faces(cs: Case3D, axis: int) -> tuple[np.ndarray, np.ndarray]:
    """The faces along *axis* whose velocity is set (walls, inlets, next to
    a solid) and their values."""
    s = list(cs.shape)
    s[axis] += 1
    fixed = np.zeros(s, bool)
    val = np.zeros(s)
    lo: list[slice | int] = [slice(None)] * 3
    hi: list[slice | int] = [slice(None)] * 3
    lo[axis], hi[axis] = 0, -1
    for end, sl in ((0, lo), (1, hi)):
        side = cs.sides[2 * axis + end]
        fixed[tuple(sl)] = (side.kind != OPENING) & (side.kind != NESTED)
        val[tuple(sl)] = np.where(side.kind == INLET, side.vn * (1.0 if end == 0 else -1.0), 0.0)
    inner = [slice(None)] * 3
    inner[axis] = slice(1, -1)
    a = [slice(None)] * 3
    c = [slice(None)] * 3
    a[axis] = slice(None, -1)
    c[axis] = slice(1, None)
    fixed[tuple(inner)] = cs.solid[tuple(a)] | cs.solid[tuple(c)]
    if cs.ufix is not None:
        m = np.isfinite(cs.ufix[axis])
        fixed |= m
        val[m] = cs.ufix[axis][m]
    return fixed, val


def _perm_side_vt(cs: Case3D, perm: tuple[int, int, int]):
    """The nested sides' tangential velocities of component ``perm[0]`` in
    the permuted grid's layout: tS, tN (n0 + 1, n2) and tB, tT (n0 + 1, n1);
    zeros where none is given."""
    a = perm[0]
    s = cs.shape
    out = []
    for m in (1, 2):
        old = perm[m]
        other = perm[3 - m]            # the permuted axis left on that side
        shape = (s[a] + 1, s[other])
        for end in range(2):
            arr = cs.side_vt.get((2 * old + end, a))
            if arr is None:
                out.append(np.zeros(shape))
                continue
            # stored over old axes (a, other) ascending
            out.append(np.ascontiguousarray(arr if a < other else arr.T))
    return out


def _pack_sides(sides: list[Side3D]):
    m1 = max(s.kind.shape[0] for s in sides)
    m2 = max(s.kind.shape[1] for s in sides)
    bk = np.zeros((6, m1, m2), np.int64)
    bt = np.zeros((6, m1, m2))
    bf = np.zeros((6, m1, m2), np.bool_)
    for f, s in enumerate(sides):
        a, c = s.kind.shape
        bk[f, :a, :c] = s.kind
        bt[f, :a, :c] = s.t
        bf[f, :a, :c] = s.t_fixed
    return bk, bt, bf


#: Sutherland's constants for air's viscosity and conductivity (K; White,
#: Viscous Fluid Flow, Table 1-2 and 1-3).
SUTHERLAND_MU_K = 110.4
SUTHERLAND_K_K = 194.0
KELVIN_C = 273.15


def air_properties(T, fluid):
    """Air at its own temperature: ``(buoyancy temperature, viscosity,
    conductivity)`` per cell (numpy or CuPy arrays, as *T*). Viscosity and
    conductivity by Sutherland's laws from the fluid's values at its
    reference temperature. The buoyancy temperature ``t_ref + (T - t_ref)
    T_ref / T`` (absolute temperatures), put where the Boussinesq term
    ``rho beta g (T - t_ref)`` takes *T*, makes it the ideal gas's exact
    ``(rho_ref - rho(T)) g``: at a 60 K rise 17 % less lift than the linear
    term, with 15 % more viscosity, which matter in a hot chimney (the
    vented module's paper: fixed properties read its boards 13 % cool)."""
    ta = T + KELVIN_C
    tr = fluid.t_ref + KELVIN_C
    s = (ta / tr) ** 1.5
    mu = fluid.mu * s * (tr + SUTHERLAND_MU_K) / (ta + SUTHERLAND_MU_K)
    k = fluid.k * s * (tr + SUTHERLAND_K_K) / (ta + SUTHERLAND_K_K)
    tb = fluid.t_ref + (T - fluid.t_ref) * tr / ta
    return tb, mu, k


@njit(parallel=True, cache=True, error_model="numpy")
def _update_properties(T, solid, solid_k, t_ref, mu_ref, k_ref, tb, mu, k):
    """Sutherland's laws as in air_properties, in one pass over the CPU grid."""
    tr = t_ref + KELVIN_C
    for i in prange(T.shape[0]):
        for j in range(T.shape[1]):
            for z in range(T.shape[2]):
                t = T[i, j, z]
                ta = t + KELVIN_C
                tb[i, j, z] = t_ref + (t - t_ref) * tr / ta
                if solid[i, j, z]:
                    mu[i, j, z] = mu_ref
                    k[i, j, z] = solid_k[i, j, z]
                else:
                    s = (ta / tr) ** 1.5
                    mu[i, j, z] = mu_ref * s * (tr + SUTHERLAND_MU_K) / (ta + SUTHERLAND_MU_K)
                    k[i, j, z] = k_ref * s * (tr + SUTHERLAND_K_K) / (ta + SUTHERLAND_K_K)


@njit(parallel=True, cache=True)
def _correct_velocity(axis, pc, d, v, fixed, values):
    """One pressure correction per staggered face. Outside pressure is zero."""
    nx, ny, nz = pc.shape
    for ii in prange(v.shape[0]):
        i = np.int64(ii)
        for j in range(v.shape[1]):
            for k in range(v.shape[2]):
                if fixed[i, j, k]:
                    v[i, j, k] = values[i, j, k]
                    continue
                if axis == 0:
                    lo = pc[i - 1, j, k] if i else 0.0
                    hi = pc[i, j, k] if i < nx else 0.0
                elif axis == 1:
                    lo = pc[i, j - 1, k] if j else 0.0
                    hi = pc[i, j, k] if j < ny else 0.0
                else:
                    lo = pc[i, j, k - 1] if k else 0.0
                    hi = pc[i, j, k] if k < nz else 0.0
                v[i, j, k] += d[i, j, k] * (lo - hi)


def _reference_scales(cs: Case3D, u_ref, dt_ref):
    """Rescale the stopping tests whenever the board temperatures change."""
    fl = cs.fluid
    L = max(g[-1] - g[0] for g in (cs.xf, cs.yf, cs.zf))
    if dt_ref is None:
        ts = [s.t[(s.kind == WALL) & s.t_fixed] for s in cs.sides]
        ts.append(cs.tfix[~np.isnan(cs.tfix)])
        tv = np.concatenate([np.ravel(t) for t in ts] + [np.array([fl.t_ref])])
        dt_ref = float(np.ptp(tv))
        if not dt_ref > 1e-9:
            dt_ref = 1.0
    if u_ref is None:
        gmag = math.sqrt(sum(g * g for g in fl.g)) if len(fl.g) else 0.0
        u_nat = math.sqrt(max(gmag * fl.beta * dt_ref * L, 0.0))
        u_in = max([float(np.abs(s.vn).max()) for s in cs.sides] + [0.0])
        u_ref = max(u_nat, u_in, 1e-6)
    m_ref = fl.rho * u_ref * L * L
    return u_ref, dt_ref, m_ref


def solve(case: Case3D, *, max_iter: int = 3000, tol: float = 1e-5, alpha_u: float = 0.7,
          alpha_p: float = 1.0, alpha_t: float = 1.0, blend: float = 1.0,
          u_ref: float | None = None, dt_ref: float | None = None,
          init: Result3D | None = None, inner_rtol: float = 0.4, p_rtol: float = 0.1,
          turbulence: str = "laminar", precision: str = "double", device: str = "cpu",
          lvel=None, variable_properties: bool = False, _card=None, draft_pressure: bool = False,
          on_iter: Callable[[int, float, float, float], None] | None = None,
          should_stop: Callable[[], bool] | None = None) -> Result3D:
    """Iterate SIMPLEC to a steady state (as :func:`fyta.cfd.fv2d.solve`):
    converged when the mass imbalance over ``rho u_ref L^2``, the largest
    velocity change over *u_ref* and the largest temperature change over
    *dt_ref* of an iteration are all under *tol*. *should_stop* is asked
    every iteration (a Cancel). *inner_rtol*: how far each iteration's
    momentum and energy solves go (a share of their starting residual);
    *p_rtol*: the pressure correction's, tighter, as a loose one lets mass
    errors grow where air can leave through an opening. *turbulence*:
    "laminar" or "lvel" (:mod:`fyta.cfd.turbulence`), with *lvel* its settings
    (a :class:`fyta.cfd.turbulence.Lvel`; None: the default, capped).
    *variable_properties*: the air's viscosity, conductivity and buoyancy at
    its own temperature (:func:`air_properties`), not fixed at ``t_ref``.
    *precision*: "double",
    or "single" for the equations' matrices and their solves (the fields
    stay double): half the memory each solve streams through. *device*:
    "cpu", or "gpu" for every iteration on an NVIDIA card
    (:mod:`fyta.cfd.gpu_fv3d`; the processor when there is none)."""
    t0 = time.perf_counter()
    cs, fl = case, case.fluid
    nx, ny, nz = cs.shape
    mt = np.float32 if precision == "single" else np.float64
    if device == "gpu":
        from fyta.cfd import gpu as _gpu
        if _gpu.available():
            # every iteration on the card (fyta.cfd.gpu_fv3d)
            from fyta.cfd import gpu_fv3d
            return gpu_fv3d.solve(case, max_iter=max_iter, tol=tol, alpha_u=alpha_u,
                                  alpha_p=alpha_p, alpha_t=alpha_t, blend=blend, u_ref=u_ref,
                                  dt_ref=dt_ref, init=init, inner_rtol=inner_rtol,
                                  p_rtol=p_rtol, precision=precision, on_iter=on_iter,
                                  should_stop=should_stop, turbulence=turbulence, lvel=lvel,
                                  variable_properties=variable_properties, session=_card,
                                  draft_pressure=draft_pressure)

    from fyta.cfd import linsolve as ls
    # Pressure and energy use the same grid in turn. Rebuild every coefficient
    # but keep the matrices and scratch vectors for the life of this solve.
    mg = None
    pressure_mg = None
    short, middle, _ = sorted(cs.shape)
    thin = draft_pressure and nx * ny * nz > ls.COARSEST and middle >= 6 * short

    def multigrid(A):
        nonlocal mg
        if mg is None:
            mg = ls.Multigrid.build(A)
        else:
            mg.refresh(A)
        return mg

    def solve_asym(A, b, x, mg_too: bool, maxiter: int):
        # BiCGStab, Jacobi (momentum) or multigrid (energy) preconditioned
        ls.bicgstab(A, b, x, multigrid(A) if mg_too else None, rtol=inner_rtol,
                    maxiter=maxiter)
        return x

    def solve_sym(A, b, x):
        nonlocal pressure_mg
        if thin:
            if pressure_mg is None:
                pressure_mg = ls.Multigrid.build(A, cutoff=128, nu1=1, nu2=1,
                                                coarse_sweeps=8, skip_fixed=True)
            else:
                pressure_mg.refresh(A)
            plan = pressure_mg
        else:
            plan = multigrid(A)
        ls.pcg(A, b, x, plan, rtol=p_rtol, maxiter=100)
        return x
    solid = np.ascontiguousarray(cs.solid)
    fixes = [_fixed_faces(cs, a) for a in range(3)]
    grids = (cs.xf, cs.yf, cs.zf)

    if init is not None:
        vel = [init.u.copy(), init.v.copy(), init.w.copy()]
        p, T = init.p.copy(), init.T.copy()
    else:
        vel = [f[1].copy() for f in fixes]
        p = np.zeros(cs.shape)
        T = np.full(cs.shape, fl.t_ref)
    for a in range(3):
        vel[a][fixes[a][0]] = fixes[a][1][fixes[a][0]]
    free = np.isnan(cs.tfix)
    T[~free] = cs.tfix[~free]

    any_open = any(((s.kind == OPENING) | (s.kind == NESTED)).any() for s in cs.sides)
    fluid_cells = np.flatnonzero(~solid.ravel())
    pin = -1 if any_open or not len(fluid_cells) else int(fluid_cells[0])
    u_ref, dt_ref, m_ref = _reference_scales(cs, u_ref, dt_ref)
    rhocp = fl.rho * fl.cp
    g = tuple(fl.g) + (0.0,) * (3 - len(fl.g))
    bk, bt, bf = _pack_sides(cs.sides)

    # The permuted grids and fixed faces, once.
    perm_static = []
    for a, perm in enumerate(_PERMS):
        pg = tuple(grids[perm[m]] for m in range(3))
        ps = _permuted(solid, perm)
        pfix = _permuted(fixes[a][0], perm)
        pval = _permuted(fixes[a][1], perm)
        kinds = _perm_side_arrays(cs.sides, perm, "kind")
        kW, kE, kS, kN, kB, kT = (np.ascontiguousarray(x) for x in kinds)
        pres = _perm_side_arrays(cs.sides, perm, "p")
        pW, pE = (np.zeros(kW.shape) if x is None else np.ascontiguousarray(x)
                  for x in pres[:2])
        tS, tN, tB, tT = _perm_side_vt(cs, perm)
        perm_static.append((pg, ps, pfix, pval, kW, kE, pW, pE, kS, kN, kB, kT,
                            tS, tN, tB, tT, fl.beta * g[a]))

    # Turbulence: the eddy viscosity in the momentum equations and its heat
    # diffusion in the energy equation, refreshed every other iteration.
    opts = None
    use_lvel = turbulence == "lvel"
    mut = None
    mu_base = mue = np.full(cs.shape, fl.mu)
    k_base = np.empty(cs.shape) if variable_properties else cs.k
    t_buoy = np.empty(cs.shape) if variable_properties else T
    keff = cs.k
    wall_l = wall_d = None
    if use_lvel:
        from fyta.cfd import turbulence as turb
        opts = lvel if lvel is not None else turb.Lvel()
        wall_l, wall_d = opts.scales(cs)
        mut = init.mu_t.copy() if init is not None and init.mu_t is not None \
            else np.zeros(cs.shape)
    history: list[tuple[float, float, float]] = []
    stage = dict.fromkeys(("permute", "momentum assembly", "momentum solve",
                           "pressure assembly", "pressure solve", "correct",
                           "energy assembly", "energy solve"), 0.0)
    clock = [time.perf_counter()]

    def lap(name: str) -> None:
        now = time.perf_counter()
        stage[name] += now - clock[0]
        clock[0] = now

    # The equations run sequentially. The largest staggered velocity grid
    # also has room for either cell-centred system. Each assembly writes all
    # seven coefficients and its RHS, including fixed and empty rows.
    capacity = max(v.size for v in vel)
    matrix = np.empty(7 * capacity, dtype=mt)
    rhs = np.empty(capacity, dtype=mt)
    guess = np.empty(capacity, dtype=mt)
    coeff = np.empty(capacity, dtype=mt)
    ds = [np.empty_like(v) for v in vel]
    new_vel = [np.empty_like(v) for v in vel]
    Ap = matrix[:7 * T.size].reshape(7, nx, ny, nz)
    bp = rhs[:T.size].reshape(cs.shape)
    cell_guess = guess[:T.size].reshape(cs.shape)
    converged = False
    it = 0
    for it in range(1, max_iter + 1):
        clock[0] = time.perf_counter()
        if opts is not None and wall_l is not None and mut is not None and \
                (it == 1 or it % 2 == 0):
            new_mut = turb.eddy_viscosity(cs, wall_l, vel[0], vel[1], vel[2], D=wall_d,
                                          opts=opts)
            mut = mut + 0.5 * (new_mut - mut)
        if variable_properties:
            _update_properties(T, solid, cs.k, fl.t_ref, fl.mu, fl.k, t_buoy, mu_base, k_base)
        else:
            t_buoy = T
        if mut is not None and opts is not None:
            mue = mu_base + mut
            keff = np.where(cs.solid, cs.k, k_base + fl.cp * mut / opts.pr_t)
        elif variable_properties:
            mue, keff = mu_base, k_base
        dvel = 0.0
        for a, perm in enumerate(_PERMS):
            pg, ps, pfix, pval, kW, kE, pW, pE, kS, kN, kB, kT, tS, tN, tB, tT, gb = \
                perm_static[a]
            # Only the stencil and the Krylov vectors need contiguous storage.
            pu = vel[a].transpose(perm)
            pv = vel[perm[1]].transpose(perm)
            pw = vel[perm[2]].transpose(perm)
            pp = p.transpose(perm)
            pT = t_buoy.transpose(perm)
            pmue = mue.transpose(perm)
            shape = pu.shape
            A = matrix[:7 * pu.size].reshape(7, *shape)
            b = rhs[:pu.size].reshape(shape)
            d = coeff[:pu.size].reshape(shape)
            lap("permute")
            _momentum(pg[0], pg[1], pg[2], ps, pfix, pval, pu, pv, pw, pp, pT, kW, kE, pW, pE,
                      kS, kN, kB, kT, tS, tN, tB, tT, fl.rho, fl.mu, pmue, gb, fl.t_ref, alpha_u, blend, A, b, d)
            lap("momentum assembly")
            x = guess[:pu.size].reshape(shape)
            np.copyto(x, pu)
            solve_asym(A, b, x, False, 100)
            lap("momentum solve")
            inv = _inverse(perm)
            xn = new_vel[a]
            np.copyto(xn, x.transpose(inv))
            dvel = max(dvel, float(np.abs(xn - vel[a]).max()) / u_ref)
            np.copyto(ds[a], d.transpose(inv))
        vel, new_vel = new_vel, vel
        # pressure correction
        imb = _pressure(cs.xf, cs.yf, cs.zf, solid, ds[0], ds[1], ds[2], vel[0], vel[1],
                        vel[2], fl.rho, pin, Ap, bp)
        lap("pressure assembly")
        cell_guess.fill(0)
        pc = solve_sym(Ap, bp, cell_guess).astype(np.float64, copy=False)
        lap("pressure solve")
        pc[solid] = 0.0
        for a in range(3):
            _correct_velocity(a, pc, ds[a], vel[a], fixes[a][0], fixes[a][1])
        p += alpha_p * pc
        lap("correct")
        # energy
        At, bt_ = Ap, bp
        _energy(cs.xf, cs.yf, cs.zf, keff, cs.q, cs.tfix, cs.zone, vel[0], vel[1], vel[2], T,
                rhocp,
                bk, bt, bf, blend, At, bt_)
        lap("energy assembly")
        np.copyto(cell_guess, T)
        tn = solve_asym(At, bt_, cell_guess, True, 200).astype(np.float64, copy=False)
        lap("energy solve")
        tn = T + alpha_t * (tn - T)
        dtemp = float(np.abs(tn - T).max()) / dt_ref
        T = tn
        mass = imb / m_ref
        history.append((mass, dvel, dtemp))
        if on_iter is not None:
            on_iter(it, mass, dvel, dtemp)
        if not (math.isfinite(dvel) and math.isfinite(dtemp)):
            break
        if it > 5 and mass < tol and dvel < tol and dtemp < tol:
            converged = True
            break
        if should_stop is not None and should_stop():
            break
    return Result3D(case, vel[0], vel[1], vel[2], p, T, it, converged,
                    time.perf_counter() - t0, history, stage, mut,
                    keff if use_lvel or variable_properties else None)
