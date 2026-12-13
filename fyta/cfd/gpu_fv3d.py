"""The solved air's whole SIMPLEC iteration on an NVIDIA graphics card:
:func:`fyta.cfd.fv3d.solve`'s method, its kernels translated line for line
into CUDA (one thread per face or cell), the fields kept on the card from
the first iteration to the last.

``fv3d.solve(device="gpu")`` comes here, laminar or LVEL (LVEL's wall
distance is worked out once on the processor; its viscosity each other
iteration on the card, by :mod:`fyta.cfd.turbulence`'s own code). The
answer is the processor's to round-off (``tests/test_cfd_precision_gpu.py``).

The axis permutation that lets one momentum kernel serve all three
components stays: on the card a transpose is a cheap copy.
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from fyta.cfd import gpu as g

_MODS: dict[str, Any] = {}

_SRC = r"""
extern "C" {

__global__ void momentum_T(
    int n0, int n1, int n2,
    const double* xf, const double* yf, const double* zf,
    const unsigned char* solid, const unsigned char* fixed, const double* fval,
    const double* u, const double* v, const double* w, const double* p, const double* T,
    const long long* kW, const long long* kE, const double* pW, const double* pE,
    const long long* kS, const long long* kN, const long long* kB, const long long* kT,
    const double* tS, const double* tN, const double* tB, const double* tT,
    double rho, double mu, const double* mue, double gb, double t_ref, double alpha,
    double blend, T* A, T* b, T* d)
{
    long long id = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long nf = (long long)(n0 + 1) * n1 * n2;
    if (id >= nf) return;
    int k = id % n2; int j = (id / n2) % n1; int i = id / ((long long)n1 * n2);
    #define CI(a, b_, c) (((long long)(a) * n1 + (b_)) * n2 + (c))
    #define UI(a, b_, c) (((long long)(a) * n1 + (b_)) * n2 + (c))
    #define VI(a, b_, c) (((long long)(a) * (n1 + 1) + (b_)) * n2 + (c))
    #define WI(a, b_, c) (((long long)(a) * n1 + (b_)) * (n2 + 1) + (c))
    for (int m = 0; m < 7; ++m) A[m * nf + id] = (T)0;
    if (fixed[id]) { A[id] = (T)1; b[id] = (T)fval[id]; d[id] = (T)0; return; }
    double dyj = yf[j + 1] - yf[j], dzk = zf[k + 1] - zf[k];
    double xw = i > 0 ? 0.5 * (xf[i - 1] + xf[i]) : xf[0];
    double xe = i < n0 ? 0.5 * (xf[i] + xf[i + 1]) : xf[n0];
    double ayz = dyj * dzk;
    double vol = (xe - xw) * ayz;
    double up = u[id];
    double ap = 0.0, sanb = 0.0, bb = 0.0;
    bool opening_face = false;
    for (int s = 0; s < 2; ++s) {
        int ii = s == 0 ? i + 1 : i - 1;
        double sg = s == 0 ? 1.0 : -1.0;
        if (ii >= 0 && ii <= n0) {
            int c0 = s == 0 ? i : i - 1;
            double un = u[UI(ii, j, k)];
            double F = sg * rho * 0.5 * (up + un) * ayz;
            double D = mue[CI(c0, j, k)] * ayz / (xf[c0 + 1] - xf[c0]);
            double an = D + fmax(-F, 0.0);
            ap += an;
            if (fixed[UI(ii, j, k)]) bb += an * fval[UI(ii, j, k)];
            else { sanb += an; A[(s == 0 ? 2 : 1) * nf + id] = (T)an; }
            double phi_up = F > 0 ? up : un;
            bb -= blend * F * (0.5 * (up + un) - phi_up);
        } else {
            double F = rho * fabs(up) * ayz;
            ap += F; bb += F * up; opening_face = true;
        }
    }
    for (int ax = 0; ax < 2; ++ax) {
        for (int s = 0; s < 2; ++s) {
            double sg = s == 0 ? 1.0 : -1.0;
            double F = 0.0, d_nb = 0.0, d_wall = 0.0, b_wall = 0.0, ut = 0.0;
            bool nest = false;
            int jn = j, kn = k;
            if (ax == 0) {
                jn = s == 0 ? j + 1 : j - 1;
                int fy = s == 0 ? j + 1 : j;
                for (int h = 0; h < 2; ++h) {
                    int ch = i - 1 + h;
                    if (ch < 0 || ch >= n0) continue;
                    double area = 0.5 * (xf[ch + 1] - xf[ch]) * dzk;
                    F += sg * rho * v[VI(ch, fy, k)] * area;
                    if (jn < 0 || jn >= n1) {
                        long long kind = s == 0 ? kN[(long long)ch * n2 + k] : kS[(long long)ch * n2 + k];
                        if (kind == 0 || kind == 1) d_wall += mue[CI(ch, j, k)] * area / (0.5 * dyj);
                        else if (kind == 4) {
                            ut = s == 0 ? tN[(long long)i * n2 + k] : tS[(long long)i * n2 + k];
                            double c = mue[CI(ch, j, k)] * area / (0.5 * dyj);
                            d_wall += c; b_wall += c * ut; nest = true;
                        }
                    } else if (solid[CI(ch, jn, k)]) {
                        d_wall += mue[CI(ch, j, k)] * area / (0.5 * dyj);
                    } else {
                        double m1 = mue[CI(ch, j, k)], m2 = mue[CI(ch, jn, k)];
                        double yj = 0.5 * (yf[j] + yf[j + 1]), yn = 0.5 * (yf[jn] + yf[jn + 1]);
                        d_nb += 2 * m1 * m2 / (m1 + m2) * area / fabs(yn - yj);
                    }
                }
            } else {
                kn = s == 0 ? k + 1 : k - 1;
                int fz = s == 0 ? k + 1 : k;
                for (int h = 0; h < 2; ++h) {
                    int ch = i - 1 + h;
                    if (ch < 0 || ch >= n0) continue;
                    double area = 0.5 * (xf[ch + 1] - xf[ch]) * dyj;
                    F += sg * rho * w[WI(ch, j, fz)] * area;
                    if (kn < 0 || kn >= n2) {
                        long long kind = s == 0 ? kT[(long long)ch * n1 + j] : kB[(long long)ch * n1 + j];
                        if (kind == 0 || kind == 1) d_wall += mue[CI(ch, j, k)] * area / (0.5 * dzk);
                        else if (kind == 4) {
                            ut = s == 0 ? tT[(long long)i * n1 + j] : tB[(long long)i * n1 + j];
                            double c = mue[CI(ch, j, k)] * area / (0.5 * dzk);
                            d_wall += c; b_wall += c * ut; nest = true;
                        }
                    } else if (solid[CI(ch, j, kn)]) {
                        d_wall += mue[CI(ch, j, k)] * area / (0.5 * dzk);
                    } else {
                        double m1 = mue[CI(ch, j, k)], m2 = mue[CI(ch, j, kn)];
                        double zk = 0.5 * (zf[k] + zf[k + 1]), zn = 0.5 * (zf[kn] + zf[kn + 1]);
                        d_nb += 2 * m1 * m2 / (m1 + m2) * area / fabs(zn - zk);
                    }
                }
            }
            int m = ax == 0 ? (s == 0 ? 4 : 3) : (s == 0 ? 6 : 5);
            bb += b_wall;
            if (d_nb > 0.0) {
                double an = d_nb + fmax(-F, 0.0);
                ap += an + d_wall;
                double un = u[UI(i, jn, kn)];
                if (fixed[UI(i, jn, kn)]) bb += an * fval[UI(i, jn, kn)];
                else { sanb += an; A[m * nf + id] = (T)an; }
                double phi_up = F > 0 ? up : un;
                bb -= blend * F * (0.5 * (up + un) - phi_up);
            } else {
                ap += d_wall + fmax(-F, 0.0);
                if (nest) bb += fmax(-F, 0.0) * ut;
            }
        }
    }
    double tf;
    if (i > 0 && i < n0) {
        double dxa = xf[i] - xf[i - 1], dxb = xf[i + 1] - xf[i];
        bb += (p[CI(i - 1, j, k)] - p[CI(i, j, k)]) * ayz;
        tf = (T[CI(i - 1, j, k)] * dxb + T[CI(i, j, k)] * dxa) / (dxa + dxb);
    } else if (i == 0) {
        double pb = up > 0 ? -0.5 * rho * up * up : 0.0;
        if (kW[(long long)j * n2 + k] == 4) pb += pW[(long long)j * n2 + k];
        bb += (pb - p[CI(0, j, k)]) * ayz;
        tf = T[CI(0, j, k)];
    } else {
        double pb = up < 0 ? -0.5 * rho * up * up : 0.0;
        if (kE[(long long)j * n2 + k] == 4) pb += pE[(long long)j * n2 + k];
        bb += (p[CI(n0 - 1, j, k)] - pb) * ayz;
        tf = T[CI(n0 - 1, j, k)];
    }
    bb -= rho * gb * (tf - t_ref) * vol;
    if (ap <= 0.0) ap = mu * 1e-12 + 1e-300;
    double apr = ap / alpha;
    bb += (1.0 - alpha) * apr * up;
    A[id] = (T)apr;
    b[id] = (T)bb;
    d[id] = (T)(opening_face ? ayz / apr : ayz / fmax(apr - sanb, 1e-3 * apr));
}

__global__ void energy_T(
    int nx, int ny, int nz, const double* xf, const double* yf, const double* zf,
    const double* kc, const double* q, const double* tfix, const long long* zone,
    const double* u, const double* v, const double* w, const double* Tf, double rhocp,
    const long long* bk, const double* bt, const unsigned char* bf, int m1, int m2,
    double blend, T* A, T* b)
{
    long long c = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long n = (long long)nx * ny * nz;
    if (c >= n) return;
    int k = c % nz; int j = (c / nz) % ny; int i = c / ((long long)ny * nz);
    #define C3(a, b_, cc) (((long long)(a) * ny + (b_)) * nz + (cc))
    for (int m = 0; m < 7; ++m) A[m * n + c] = (T)0;
    if (!isnan(tfix[c])) { A[c] = (T)1; b[c] = (T)tfix[c]; return; }
    double dxi = xf[i + 1] - xf[i], dyj = yf[j + 1] - yf[j], dzk = zf[k + 1] - zf[k];
    double ap = 0.0, bb = q[c] * dxi * dyj * dzk, tp = Tf[c];
    for (int f = 0; f < 6; ++f) {
        int ax = f / 2; bool hi = f % 2 == 1;
        int ii = i, jj = j, kk = k, s1, s2;
        double area, hp, hn = 0.0, F;
        bool inside;
        if (ax == 0) {
            area = dyj * dzk; hp = 0.5 * dxi; ii = hi ? i + 1 : i - 1;
            F = rhocp * area * (hi ? u[((long long)(i + 1) * ny + j) * nz + k]
                                   : -u[((long long)i * ny + j) * nz + k]);
            inside = ii >= 0 && ii < nx; if (inside) hn = 0.5 * (xf[ii + 1] - xf[ii]);
            s1 = j; s2 = k;
        } else if (ax == 1) {
            area = dxi * dzk; hp = 0.5 * dyj; jj = hi ? j + 1 : j - 1;
            F = rhocp * area * (hi ? v[((long long)i * (ny + 1) + j + 1) * nz + k]
                                   : -v[((long long)i * (ny + 1) + j) * nz + k]);
            inside = jj >= 0 && jj < ny; if (inside) hn = 0.5 * (yf[jj + 1] - yf[jj]);
            s1 = i; s2 = k;
        } else {
            area = dxi * dyj; hp = 0.5 * dzk; kk = hi ? k + 1 : k - 1;
            F = rhocp * area * (hi ? w[((long long)i * ny + j) * (nz + 1) + k + 1]
                                   : -w[((long long)i * ny + j) * (nz + 1) + k]);
            inside = kk >= 0 && kk < nz; if (inside) hn = 0.5 * (zf[kk + 1] - zf[kk]);
            s1 = i; s2 = j;
        }
        int m = 1 + f;
        if (inside) {
            long long cn = C3(ii, jj, kk);
            double K = area / (hp / kc[c] + hn / kc[cn]);
            long long zp = zone[c], zn = zone[cn];
            if (zp >= 0 && zn >= 0 && zp != zn) K = 0.0;
            double an = K + fmax(-F, 0.0);
            ap += an;
            double tn = Tf[cn];
            if (!isnan(tfix[cn])) bb += an * tfix[cn];
            else A[m * n + c] = (T)an;
            int di = ii - i, dj = jj - j, dk = kk - k;
            double tu, td; int ui, uj, uk;
            if (F > 0) { tu = tp; td = tn; ui = i - di; uj = j - dj; uk = k - dk; }
            else { tu = tn; td = tp; ui = ii + di; uj = jj + dj; uk = kk + dk; }
            double tuu = (ui >= 0 && ui < nx && uj >= 0 && uj < ny && uk >= 0 && uk < nz)
                         ? Tf[C3(ui, uj, uk)] : tu;
            double dd = td - tu, psi = 0.0;
            if (fabs(dd) > 1e-30) { double r = (tu - tuu) / dd; psi = (r + fabs(r)) / (1.0 + fabs(r)); }
            double face = tu + 0.5 * psi * dd;
            bb -= blend * F * (face - tu);
            continue;
        }
        long long sidx = ((long long)f * m1 + s1) * m2 + s2;
        long long kind = bk[sidx];
        if (kind == 0) {
            if (bf[sidx]) { double K = area * kc[c] / hp; ap += K; bb += K * bt[sidx]; }
        } else if (kind == 1 || kind == 2 || kind == 4) {
            if (F < 0) { ap += -F; bb += -F * bt[sidx]; }
        }
    }
    if (ap <= 0.0) ap = 1e-300;
    A[c] = (T)ap; b[c] = (T)bb;
}

__global__ void pressure_T(
    int nx, int ny, int nz, const double* xf, const double* yf, const double* zf,
    const unsigned char* solid, const T* du, const T* dv, const T* dw,
    const double* u, const double* v, const double* w, double rho, long long pin,
    T* A, T* b, double* imb)
{
    long long c = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long n = (long long)nx * ny * nz;
    if (c >= n) return;
    int k = c % nz; int j = (c / nz) % ny; int i = c / ((long long)ny * nz);
    for (int m = 0; m < 7; ++m) A[m * n + c] = (T)0;
    b[c] = (T)0; imb[c] = 0.0;
    if (solid[c] || c == pin) { A[c] = (T)1; return; }
    double dxi = xf[i + 1] - xf[i], dyj = yf[j + 1] - yf[j], dzk = zf[k + 1] - zf[k];
    long long uw = ((long long)i * ny + j) * nz + k, ue = ((long long)(i + 1) * ny + j) * nz + k;
    long long vs = ((long long)i * (ny + 1) + j) * nz + k, vn = ((long long)i * (ny + 1) + j + 1) * nz + k;
    long long wb = ((long long)i * ny + j) * (nz + 1) + k, wt = wb + 1;
    double ap = 0.0;
    double dd[6] = {(double)du[uw], (double)du[ue], (double)dv[vs], (double)dv[vn],
                    (double)dw[wb], (double)dw[wt]};
    double ar[6] = {dyj * dzk, dyj * dzk, dxi * dzk, dxi * dzk, dxi * dyj, dxi * dyj};
    int ni[6] = {i - 1, i + 1, i, i, i, i};
    int nj[6] = {j, j, j - 1, j + 1, j, j};
    int nk[6] = {k, k, k, k, k - 1, k + 1};
    for (int f = 0; f < 6; ++f) {
        if (dd[f] <= 0.0) continue;
        double a = rho * dd[f] * ar[f];
        ap += a;
        if (ni[f] >= 0 && ni[f] < nx && nj[f] >= 0 && nj[f] < ny && nk[f] >= 0 && nk[f] < nz) {
            long long cn = ((long long)ni[f] * ny + nj[f]) * nz + nk[f];
            if (cn != pin) A[(1 + f) * n + c] = (T)a;
        }
    }
    double mflux = rho * ((u[uw] - u[ue]) * dyj * dzk + (v[vs] - v[vn]) * dxi * dzk
                          + (w[wb] - w[wt]) * dxi * dyj);
    imb[c] = fabs(mflux);
    if (ap <= 0.0) { A[c] = (T)1; return; }
    A[c] = (T)ap; b[c] = (T)mflux;
}
}
"""


def _fn(name: str, dtype) -> Any:
    tname = "float" if dtype == np.float32 else "double"
    if tname not in _MODS:
        src = _SRC.replace("_T(", f"_{tname}(").replace("T* A", f"{tname}* A") \
            .replace("T* b", f"{tname}* b").replace("T* d", f"{tname}* d") \
            .replace("const T* du", f"const {tname}* du").replace("const T* dv", f"const {tname}* dv") \
            .replace("const T* dw", f"const {tname}* dw").replace("(T)", f"({tname})")
        _MODS[tname] = g._cp.RawModule(code=src, options=("--std=c++14",))
    return _MODS[tname].get_function(f"{name}_{tname}")


def _launch(fn, n: int, args) -> None:
    fn(((n + g.BLOCK - 1) // g.BLOCK,), (g.BLOCK,), args)


def solve(case, *, max_iter: int, tol: float, alpha_u: float, alpha_p: float, alpha_t: float,
          blend: float, u_ref, dt_ref, init, inner_rtol: float, p_rtol: float,
          precision: str, on_iter, should_stop, turbulence: str = "laminar", lvel=None,
          variable_properties: bool = False):
    """:func:`fyta.cfd.fv3d.solve`, every iteration on the card, laminar or
    LVEL (its wall distance worked out on the processor once, its viscosity
    on the card, by the same code). Returns a :class:`fyta.cfd.fv3d.Result3D`
    (host arrays)."""
    from fyta.cfd import fv3d
    cp = g._cp
    t0 = time.perf_counter()
    cs, fl = case, case.fluid
    nx, ny, nz = cs.shape
    mt = np.float32 if precision == "single" else np.float64
    solid_h = np.ascontiguousarray(cs.solid)
    fixes = [fv3d._fixed_faces(cs, a) for a in range(3)]
    grids = (cs.xf, cs.yf, cs.zf)
    if init is not None:
        vel_h = [init.u.copy(), init.v.copy(), init.w.copy()]
        p_h, T_h = init.p.copy(), init.T.copy()
    else:
        vel_h = [f[1].copy() for f in fixes]
        p_h = np.zeros(cs.shape)
        T_h = np.full(cs.shape, fl.t_ref)
    for a in range(3):
        vel_h[a][fixes[a][0]] = fixes[a][1][fixes[a][0]]
    free = np.isnan(cs.tfix)
    T_h[~free] = cs.tfix[~free]
    any_open = any(((s.kind == fv3d.OPENING) | (s.kind == fv3d.NESTED)).any() for s in cs.sides)
    fluid_cells = np.flatnonzero(~solid_h.ravel())
    pin = -1 if any_open or not len(fluid_cells) else int(fluid_cells[0])
    L = max(gr[-1] - gr[0] for gr in grids)
    if dt_ref is None:
        ts = [s.t[(s.kind == fv3d.WALL) & s.t_fixed] for s in cs.sides]
        ts.append(cs.tfix[free == 0])
        tv = np.concatenate([np.ravel(t) for t in ts] + [np.array([fl.t_ref])])
        dt_ref = float(np.ptp(tv)) if np.ptp(tv) > 1e-9 else 1.0
    if u_ref is None:
        gmag = math.sqrt(sum(x * x for x in fl.g)) if len(fl.g) else 0.0
        u_nat = math.sqrt(max(gmag * fl.beta * dt_ref * L, 0.0))
        u_in = max([float(np.abs(s.vn).max()) for s in cs.sides] + [0.0])
        u_ref = max(u_nat, u_in, 1e-6)
    m_ref = fl.rho * u_ref * L * L
    rhocp = fl.rho * fl.cp
    gvec = tuple(fl.g) + (0.0,) * (3 - len(fl.g))
    bk, bt, bf = fv3d._pack_sides(cs.sides)
    dev = cp.asarray

    def i64(a):
        return dev(np.ascontiguousarray(a, dtype=np.int64))

    def f64(a):
        return dev(np.ascontiguousarray(a, dtype=np.float64))

    perm_static = []
    for a, perm in enumerate(fv3d._PERMS):
        pg = tuple(f64(grids[perm[m]]) for m in range(3))
        ps = dev(fv3d._permuted(solid_h, perm).astype(np.uint8))
        pfix = dev(fv3d._permuted(fixes[a][0], perm).astype(np.uint8))
        pval = f64(fv3d._permuted(fixes[a][1], perm))
        kinds = fv3d._perm_side_arrays(cs.sides, perm, "kind")
        kW, kE, kS, kN, kB, kT = (i64(x) for x in kinds)
        pres = fv3d._perm_side_arrays(cs.sides, perm, "p")
        pW, pE = (f64(np.zeros(kinds[0].shape)) if x is None else f64(x) for x in pres[:2])
        tS, tN, tB, tT = (f64(x) for x in fv3d._perm_side_vt(cs, perm))
        shape = tuple(int(x) for x in fv3d._permuted(fixes[a][0], perm).shape)
        perm_static.append((pg, ps, pfix, pval, kW, kE, pW, pE, kS, kN, kB, kT, tS, tN, tB,
                            tT, fl.beta * gvec[a], shape))
    xf, yf, zf = (f64(x) for x in grids)
    solid = dev(solid_h.astype(np.uint8))
    kc = f64(cs.k)
    q = f64(cs.q)
    tfix = f64(cs.tfix)
    zone = i64(cs.zone)
    bk_d, bt_d, bf_d = i64(bk), f64(bt), dev(bf.astype(np.uint8))
    m1, m2 = bk.shape[1], bk.shape[2]
    fix_d = [(dev(f[0]), f64(f[1])) for f in fixes]
    vel = [f64(x) for x in vel_h]
    p = f64(p_h)
    T = f64(T_h)
    mue = cp.full(cs.shape, fl.mu)
    keff = kc
    solid_vp = dev(solid_h)
    mut = None
    if turbulence == "lvel":
        from fyta.cfd import turbulence as turb
        opts = lvel if lvel is not None else turb.Lvel()
        wl_h, wd_h = turb.wall_scales(cs)
        wall_l, wall_d = f64(wl_h), f64(wd_h)
        solid_b = dev(solid_h)
        vol = f64(turb.cell_volumes(cs))
        mut = f64(init.mu_t) if init is not None and init.mu_t is not None \
            else cp.zeros(cs.shape)
    fmom, fen, fpr = _fn("momentum", mt), _fn("energy", mt), _fn("pressure", mt)
    history: list[tuple[float, float, float]] = []
    converged = False
    it = 0
    n = nx * ny * nz

    def tr(x, perm):
        return cp.ascontiguousarray(cp.transpose(x, perm))

    for it in range(1, max_iter + 1):
        if mut is not None and (it == 1 or it % 2 == 0):
            new_mut = turb.eddy_viscosity(cs, wall_l, vel[0], vel[1], vel[2], D=wall_d,
                                          opts=opts, solid=solid_b, vol=vol)
            mut = mut + 0.5 * (new_mut - mut)
        t_buoy = T
        if variable_properties:
            # the air at its own temperature (fv3d.air_properties, on the card)
            t_buoy, mu_t_, k_t_ = fv3d.air_properties(T, fl)
            mu_base = cp.where(solid_vp, fl.mu, mu_t_)
            k_base = cp.where(solid_vp, kc, k_t_)
        else:
            mu_base, k_base = fl.mu, kc
        if mut is not None:
            mue = mu_base + mut
            keff = cp.where(solid_vp, kc, k_base + fl.cp * mut / opts.pr_t)
        elif variable_properties:
            mue, keff = mu_base, k_base
        ds = []
        new_vel = []
        dvel = 0.0
        for a, perm in enumerate(fv3d._PERMS):
            (pg, ps, pfix, pval, kW, kE, pW, pE, kS, kN, kB, kT, tS, tN, tB, tT, gb,
             shape) = perm_static[a]
            pu = tr(vel[a], perm)
            pv = tr(vel[perm[1]], perm)
            pw = tr(vel[perm[2]], perm)
            pp, pT, pmue = tr(p, perm), tr(t_buoy, perm), tr(mue, perm)
            A = cp.empty((7, *shape), dtype=mt)
            b = cp.empty(shape, dtype=mt)
            d = cp.empty(shape, dtype=mt)
            n0, n1, n2 = shape[0] - 1, shape[1], shape[2]
            _launch(fmom, int(np.prod(shape)), (
                np.int32(n0), np.int32(n1), np.int32(n2), pg[0], pg[1], pg[2], ps, pfix, pval,
                pu, pv, pw, pp, pT, kW, kE, pW, pE, kS, kN, kB, kT, tS, tN, tB, tT,
                np.float64(fl.rho), np.float64(fl.mu), pmue, np.float64(gb),
                np.float64(fl.t_ref), np.float64(alpha_u), np.float64(blend), A, b, d))
            x = pu.astype(mt)
            g.bicgstab(A, b, x, None, rtol=inner_rtol, maxiter=100)
            inv = fv3d._inverse(perm)
            xn = tr(x, inv).astype(cp.float64)
            dvel = max(dvel, float(cp.abs(xn - vel[a]).max()) / u_ref)
            new_vel.append(xn)
            ds.append(tr(d, inv))
        vel = new_vel
        Ap = cp.empty((7, nx, ny, nz), dtype=mt)
        bp = cp.empty((nx, ny, nz), dtype=mt)
        imb_c = cp.empty((nx, ny, nz))
        _launch(fpr, n, (np.int32(nx), np.int32(ny), np.int32(nz), xf, yf, zf, solid,
                         ds[0], ds[1], ds[2], vel[0], vel[1], vel[2], np.float64(fl.rho),
                         np.int64(pin), Ap, bp, imb_c))
        imb = float(imb_c.sum())
        pc = cp.zeros((nx, ny, nz), dtype=mt)
        g.pcg(Ap, bp, pc, g.GpuMultigrid.build(Ap), rtol=p_rtol, maxiter=100)
        pc = pc.astype(cp.float64)
        pc[solid.astype(bool)] = 0.0
        for a in range(3):
            lo = [(0, 0)] * 3
            lo[a] = (1, 0)
            hi = [(0, 0)] * 3
            hi[a] = (0, 1)
            vel[a] += ds[a].astype(cp.float64) * (cp.pad(pc, lo) - cp.pad(pc, hi))
            fx, fv = fix_d[a]
            vel[a] = cp.where(fx, fv, vel[a])
        p += alpha_p * pc
        At = cp.empty((7, nx, ny, nz), dtype=mt)
        bt_ = cp.empty((nx, ny, nz), dtype=mt)
        _launch(fen, n, (np.int32(nx), np.int32(ny), np.int32(nz), xf, yf, zf, keff, q, tfix,
                         zone, vel[0], vel[1], vel[2], T, np.float64(rhocp), bk_d, bt_d, bf_d,
                         np.int32(m1), np.int32(m2), np.float64(blend), At, bt_))
        tn = T.astype(mt)
        g.bicgstab(At, bt_, tn, g.GpuMultigrid.build(At), rtol=inner_rtol, maxiter=200)
        tn = T + alpha_t * (tn.astype(cp.float64) - T)
        dtemp = float(cp.abs(tn - T).max()) / dt_ref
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
    host = cp.asnumpy
    return fv3d.Result3D(case, host(vel[0]), host(vel[1]), host(vel[2]), host(p), host(T), it,
                         converged, time.perf_counter() - t0, history, {"card": 0.0},
                         None if mut is None else host(mut),
                         None if mut is None and not variable_properties else host(keff))
