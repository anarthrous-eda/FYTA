"""A coupled pressure-velocity solve in 2D, to measure what it would save
before building one in 3D (speed plan S3; docs/solved-air-report.md).

Each outer iteration solves both momentum equations and continuity as one
system, the pressure an unknown beside the velocities (the coupled approach
of the commercial pressure-based solvers), by a direct sparse solve; the
energy then follows, as in SIMPLEC. Everything else is the 2D prototype's
(:mod:`fyta.cfd.fv2d`): the same momentum assembly (taken without its
pressure term, which becomes the system's gradient blocks), the same
energy, boundaries and convergence test. So the iteration counts compare
the two couplings and nothing else.

``python -m studies.coupled2d.proto`` runs the cavity and the board in a
box both ways and writes ``results.json``.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from fyta.cfd import fv2d
from fyta.cfd.fv2d import INLET, OPENING, WALL, Result2D, _assemble_t, _assemble_u

OUT = Path(__file__).with_name("results.json")


def _sparse_solve(a, b):
    try:
        import pypardiso
        return pypardiso.spsolve(a.tocsr(), b)
    except Exception:  # noqa: BLE001
        from scipy.sparse.linalg import spsolve
        return spsolve(a.tocsc(), b)


def solve_coupled(case: fv2d.Case2D, *, max_iter: int = 2000, tol: float = 1e-6,
                  alpha_u: float = 0.9, alpha_t: float = 1.0, blend: float = 1.0) -> Result2D:
    t0 = time.perf_counter()
    cs, fl = case, case.fluid
    nx, ny = cs.nx, cs.ny
    sides = (cs.west, cs.east, cs.south, cs.north)
    kW, kE, kS, kN = (np.ascontiguousarray(s.kind, np.int64) for s in sides)
    vW, vE, vS, vN = (np.asarray(s.vn, float) for s in sides)
    solid = np.ascontiguousarray(cs.solid)
    dx, dy = np.diff(cs.xf), np.diff(cs.yf)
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
    u, v = uval.copy(), vval.copy()
    p = np.zeros((nx, ny))
    T = np.full((nx, ny), fl.t_ref)
    free = np.isnan(cs.tfix)
    T[~free] = cs.tfix[~free]
    any_open = any((s.kind == OPENING).any() for s in sides)
    fluid_cells = np.flatnonzero(~solid.ravel())
    pin = -1 if any_open or not len(fluid_cells) else int(fluid_cells[0])
    L = max(cs.xf[-1] - cs.xf[0], cs.yf[-1] - cs.yf[0])
    ts = [s.t[(s.kind == WALL) & s.t_fixed] for s in sides] + [cs.tfix[~np.isnan(cs.tfix)]]
    tv = np.concatenate([np.atleast_1d(t) for t in ts] + [[fl.t_ref]])
    dt_ref = float(np.ptp(tv)) if np.ptp(tv) > 1e-9 else 1.0
    gmag = math.hypot(*fl.g)
    u_ref = max(math.sqrt(max(gmag * fl.beta * dt_ref * L, 0.0)),
                max(float(np.abs(s.vn).max()) for s in sides), 1e-6)
    m_ref = fl.rho * u_ref * L
    rhocp = fl.rho * fl.cp
    gx_b, gy_b = fl.beta * fl.g[0], fl.beta * fl.g[1]
    tW, tE, tS, tN = (np.asarray(s.t, float) for s in sides)
    fW, fE, fS, fN = (np.asarray(s.t_fixed, np.bool_) for s in sides)
    nu_, nv_, np_ = (nx + 1) * ny, nx * (ny + 1), nx * ny
    zero_p = np.zeros((nx, ny))
    # the gradient blocks (fixed in the grid): u row (i, j) += dy (p[i] - p[i-1])
    gi, gj, gv = [], [], []
    for i in range(nx + 1):
        for j in range(ny):
            if ufix[i, j]:
                continue
            r = i * ny + j
            if i < nx:
                gi.append(r)
                gj.append(nu_ + nv_ + i * ny + j)
                gv.append(dy[j])
            if i > 0:
                gi.append(r)
                gj.append(nu_ + nv_ + (i - 1) * ny + j)
                gv.append(-dy[j])
    for i in range(nx):
        for jf in range(ny + 1):
            if vfix[i, jf]:
                continue
            r = nu_ + jf * nx + i                 # v unknowns in the transposed order
            if jf < ny:
                gi.append(r)
                gj.append(nu_ + nv_ + i * ny + jf)
                gv.append(dx[i])
            if jf > 0:
                gi.append(r)
                gj.append(nu_ + nv_ + i * ny + jf - 1)
                gv.append(-dx[i])
    # continuity rows: rho (u_e - u_w) dy + rho (v_n - v_s) dx = 0
    ci, cj, cv = [], [], []
    for i in range(nx):
        for j in range(ny):
            r = nu_ + nv_ + i * ny + j
            if solid[i, j] or r - nu_ - nv_ == pin:
                ci.append(r)
                cj.append(r)
                cv.append(1.0)
                continue
            for col, val in ((( i + 1) * ny + j, fl.rho * dy[j]), (i * ny + j, -fl.rho * dy[j]),
                             (nu_ + (j + 1) * nx + i, fl.rho * dx[i]),
                             (nu_ + j * nx + i, -fl.rho * dx[i])):
                ci.append(r)
                cj.append(col)
                cv.append(val)
    G = sp.coo_matrix((gv, (gi, gj)), shape=(nu_ + nv_ + np_,) * 2)
    C = sp.coo_matrix((cv, (ci, cj)), shape=(nu_ + nv_ + np_,) * 2)
    history = []
    converged = False
    it = 0
    for it in range(1, max_iter + 1):
        ru, cu, vu, bu, _du = _assemble_u(cs.xf, cs.yf, solid, ufix, uval, u, v, zero_p, T,
                                          kW, kE, kS, kN, fl.rho, fl.mu, gx_b, fl.t_ref,
                                          alpha_u, blend)
        rv, cv_, vv, bv, _dv = _assemble_u(cs.yf, cs.xf, np.ascontiguousarray(solid.T),
                                           np.ascontiguousarray(vfix.T),
                                           np.ascontiguousarray(vval.T),
                                           np.ascontiguousarray(v.T), np.ascontiguousarray(u.T),
                                           np.ascontiguousarray(zero_p.T),
                                           np.ascontiguousarray(T.T), kS, kN, kW, kE, fl.rho,
                                           fl.mu, gy_b, fl.t_ref, alpha_u, blend)
        M = sp.coo_matrix((np.concatenate([vu, vv]),
                           (np.concatenate([ru, rv + nu_]), np.concatenate([cu, cv_ + nu_]))),
                          shape=(nu_ + nv_ + np_,) * 2)
        rhs = np.concatenate([bu, bv, np.zeros(np_)])
        X = _sparse_solve((M + G + C).tocsr(), rhs)
        u_new = X[:nu_].reshape(nx + 1, ny)
        v_new = np.ascontiguousarray(X[nu_:nu_ + nv_].reshape(ny + 1, nx).T)
        p = X[nu_ + nv_:].reshape(nx, ny)
        dvel = max(float(np.abs(u_new - u).max()), float(np.abs(v_new - v).max())) / u_ref
        u, v = u_new, v_new
        imb = float(np.abs(fl.rho * ((u[:-1] - u[1:]) * dy[None, :]
                                     + (v[:, :-1] - v[:, 1:]) * dx[:, None]))[~solid].sum())
        r_, c_, v_, b_ = _assemble_t(cs.xf, cs.yf, cs.k, cs.q, cs.tfix, u, v, T, rhocp,
                                     kW, kE, kS, kN, tW, tE, tS, tN, fW, fE, fS, fN, blend)
        t_new = _sparse_solve(sp.csr_matrix((v_, (r_, c_)), shape=(np_, np_)), b_)
        t_new = T + alpha_t * (t_new.reshape(nx, ny) - T)
        dtemp = float(np.abs(t_new - T).max()) / dt_ref
        T = t_new
        mass = imb / m_ref
        history.append((mass, dvel, dtemp))
        if not (math.isfinite(dvel) and math.isfinite(dtemp)):
            break
        if it > 5 and mass < tol and dvel < tol and dtemp < tol:
            converged = True
            break
    return Result2D(case, u, v, p, T, it, converged, time.perf_counter() - t0, history)


def main() -> None:
    from studies.cfd_engine import cases
    out = []
    runs = [("cavity Ra 1e5, 64", lambda: cases.cavity(1e5, 64)),
            ("cavity Ra 1e6, 96", lambda: cases.cavity(1e6, 96, 2.0))]
    for name, make in runs:
        row = {"case": name}
        r = fv2d.solve(make(), max_iter=6000, tol=1e-6)
        m = cases.cavity_metrics(r, 1e5 if "1e5" in name else 1e6)
        row["simplec"] = {"iterations": r.iterations, "seconds": round(r.seconds, 1),
                          "converged": r.converged, "nu": m.nu_flux}
        # alpha_t 1: the temperature undamped (oscillates at Ra 1e6); 0.5: damped
        for a, at in ((0.9, 1.0), (0.98, 1.0), (0.9, 0.5)):
            r = solve_coupled(make(), max_iter=3000, tol=1e-6, alpha_u=a, alpha_t=at)
            m = cases.cavity_metrics(r, 1e5 if "1e5" in name else 1e6)
            row[f"coupled alpha {a}" + (f", temperature damped {at}" if at < 1 else "")] = {
                "iterations": r.iterations,
                                         "seconds": round(r.seconds, 1),
                                         "converged": r.converged, "nu": m.nu_flux}
        print(json.dumps(row), flush=True)
        out.append(row)
    OUT.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
