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

_SRC = g._STENCIL + r"""
extern "C" {

// Each axis supplies the normal coefficient for its own momentum
// equation and a tangential coefficient for the other two. At a wall
// both the area and the distance are halved, so the one-sided value
// is the normal coefficient. Powers of two scale the physical widths
// and viscosities exactly.
__global__ void viscous_T(
    int n0, int n1, int n2, const double* xf, const double* yf, const double* zf,
    const double* mue, double* nx, double* ny, double* nz,
    double* tx, double* ty, double* tz)
{
    int i, j, k; long long c;
    if (!cell(n0, n1, n2, i, j, k, c)) return;
    double dx = xf[i + 1] - xf[i], dy = yf[j + 1] - yf[j], dz = zf[k + 1] - zf[k];
    double mu = mue[c];
    nx[c] = mu * (dy * dz) / dx;
    ny[c] = mu * (dx * dz) / dy;
    nz[c] = mu * (dy * dx) / dz;
    if (i + 1 < n0) {
        double other = mue[c + (long long)n1 * n2];
        double xi = 0.5 * (xf[i] + xf[i + 1]), xn = 0.5 * (xf[i + 1] + xf[i + 2]);
        tx[c] = 2 * mu * other / (mu + other) * (0.5 * dy * dz) / fabs(xn - xi);
    }
    if (j + 1 < n1) {
        double other = mue[c + n2];
        double yj = 0.5 * (yf[j] + yf[j + 1]), yn = 0.5 * (yf[j + 1] + yf[j + 2]);
        ty[c] = 2 * mu * other / (mu + other) * (0.5 * dx * dz) / fabs(yn - yj);
    }
    if (k + 1 < n2) {
        double other = mue[c + 1];
        double zk = 0.5 * (zf[k] + zf[k + 1]), zn = 0.5 * (zf[k + 1] + zf[k + 2]);
        tz[c] = 2 * mu * other / (mu + other) * (0.5 * dx * dy) / fabs(zn - zk);
    }
}

__device__ __forceinline__ long long original_index(int a, int i, int j, int k,
                                                    int n0, int n1, int n2) {
    if (a == 0) return ((long long)i * n1 + j) * n2 + k;
    if (a == 1) return ((long long)j * n0 + i) * n2 + k;
    return ((long long)k * n1 + j) * n0 + i;
}

// Map the velocity face and its correction back together. Read both
// from the staggered component layout and write the canonical layout.
__global__ void take_velocity_T(int axis, int n0, int n1, int n2,
                                 const T* x, const T* d, const double* old,
                                 double* next, T* corrected, double* delta) {
    int i, j, k; long long c;
    if (!cell(n0, n1, n2, i, j, k, c)) return;
    long long source = axis == 0 ? c : axis == 1
        ? ((long long)j * n0 + i) * n2 + k : ((long long)k * n1 + j) * n0 + i;
    double value = x[source];
    next[c] = value;
    corrected[c] = d[source];
    delta[c] = fabs(value - old[c]);
}

__global__ void take_temperature_T(long long n, const T* x, double* field,
                                    double alpha, double* delta) {
    long long c = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;
    double before = field[c];
    double value = before + __dmul_rn(alpha, x[c] - before);
    field[c] = value;
    delta[c] = fabs(value - before);
}

__global__ void momentum_T(
    int n0, int n1, int n2,
    const double* xf, const double* yf, const double* zf,
    const unsigned char* solid, const unsigned char* fixed, const double* fval,
    const double* u, const double* v, const double* w, const double* p, const double* T,
    const long long* kW, const long long* kE, const double* pW, const double* pE,
    const long long* kS, const long long* kN, const long long* kB, const long long* kT,
    const double* tS, const double* tN, const double* tB, const double* tT,
    double rho, double mu, int component, double gb, double t_ref, double alpha,
    double blend, T* A, T* b, T* d, const double* gx, const double* gy, const double* gz,
    const double* wy, const double* wz)
{
    int i, j, k; long long id;
    if (!cell(n0 + 1, n1, n2, i, j, k, id)) return;
    long long nf = (long long)(n0 + 1) * n1 * n2;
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
            double D = gx[original_index(component, c0, j, k, n0, n1, n2)];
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
                        if (kind == 0 || kind == 1) d_wall += wy[original_index(component, ch, j, k, n0, n1, n2)];
                        else if (kind == 4) {
                            ut = s == 0 ? tN[(long long)i * n2 + k] : tS[(long long)i * n2 + k];
                            double c = wy[original_index(component, ch, j, k, n0, n1, n2)];
                            d_wall += c; b_wall += c * ut; nest = true;
                        }
                    } else if (solid[CI(ch, jn, k)]) {
                        d_wall += wy[original_index(component, ch, j, k, n0, n1, n2)];
                    } else {
                        d_nb += gy[original_index(component, ch, min(j, jn), k, n0, n1, n2)];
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
                        if (kind == 0 || kind == 1) d_wall += wz[original_index(component, ch, j, k, n0, n1, n2)];
                        else if (kind == 4) {
                            ut = s == 0 ? tT[(long long)i * n1 + j] : tB[(long long)i * n1 + j];
                            double c = wz[original_index(component, ch, j, k, n0, n1, n2)];
                            d_wall += c; b_wall += c * ut; nest = true;
                        }
                    } else if (solid[CI(ch, j, kn)]) {
                        d_wall += wz[original_index(component, ch, j, k, n0, n1, n2)];
                    } else {
                        d_nb += gz[original_index(component, ch, j, min(k, kn), n0, n1, n2)];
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

// The two energy rows sharing a face use the same thermal conductance.
__global__ void conductance_T(
    int nx, int ny, int nz, const double* xf, const double* yf, const double* zf,
    const double* hx, const double* hy, const double* hz,
    double* gx, double* gy, double* gz)
{
    int i, j, k; long long c;
    if (!cell(nx, ny, nz, i, j, k, c)) return;
    double dx = xf[i + 1] - xf[i], dy = yf[j + 1] - yf[j], dz = zf[k + 1] - zf[k];
    if (i + 1 < nx) gx[c] = (dy * dz) / (hx[c] + hx[c + (long long)ny * nz]);
    if (j + 1 < ny) gy[c] = (dx * dz) / (hy[c] + hy[c + nz]);
    if (k + 1 < nz) gz[c] = (dx * dy) / (hz[c] + hz[c + 1]);
}

__global__ void energy_T(
    int nx, int ny, int nz, const double* xf, const double* yf, const double* zf,
    const double* kc, const double* q, const double* tfix, const long long* zone,
    const double* u, const double* v, const double* w, const double* Tf, double rhocp,
    const long long* bk, const double* bt, const unsigned char* bf, int m1, int m2,
    double blend, T* A, T* b, const double* gx, const double* gy, const double* gz)
{
    int i, j, k; long long c;
    if (!cell(nx, ny, nz, i, j, k, c)) return;
    long long n = (long long)nx * ny * nz;
    #define C3(a, b_, cc) (((long long)(a) * ny + (b_)) * nz + (cc))
    for (int m = 0; m < 7; ++m) A[m * n + c] = (T)0;
    if (!isnan(tfix[c])) { A[c] = (T)1; b[c] = (T)tfix[c]; return; }
    double dxi = xf[i + 1] - xf[i], dyj = yf[j + 1] - yf[j], dzk = zf[k + 1] - zf[k];
    double ap = 0.0, bb = q[c] * dxi * dyj * dzk, tp = Tf[c];
    for (int f = 0; f < 6; ++f) {
        int ax = f / 2; bool hi = f % 2 == 1;
        int ii = i, jj = j, kk = k, s1, s2;
        double area, hp, F;
        bool inside;
        if (ax == 0) {
            area = dyj * dzk; hp = 0.5 * dxi; ii = hi ? i + 1 : i - 1;
            F = rhocp * area * (hi ? u[((long long)(i + 1) * ny + j) * nz + k]
                                   : -u[((long long)i * ny + j) * nz + k]);
            inside = ii >= 0 && ii < nx;
            s1 = j; s2 = k;
        } else if (ax == 1) {
            area = dxi * dzk; hp = 0.5 * dyj; jj = hi ? j + 1 : j - 1;
            F = rhocp * area * (hi ? v[((long long)i * (ny + 1) + j + 1) * nz + k]
                                   : -v[((long long)i * (ny + 1) + j) * nz + k]);
            inside = jj >= 0 && jj < ny;
            s1 = i; s2 = k;
        } else {
            area = dxi * dyj; hp = 0.5 * dzk; kk = hi ? k + 1 : k - 1;
            F = rhocp * area * (hi ? w[((long long)i * ny + j) * (nz + 1) + k + 1]
                                   : -w[((long long)i * ny + j) * (nz + 1) + k]);
            inside = kk >= 0 && kk < nz;
            s1 = i; s2 = j;
        }
        int m = 1 + f;
        if (inside) {
            long long cn = C3(ii, jj, kk);
            long long lower = hi ? c : cn;
            double K = ax == 0 ? gx[lower] : (ax == 1 ? gy[lower] : gz[lower]);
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
            if (fabs(dd) > 1e-30) {
                double r = (tu - tuu) / dd;
                // A finite non-positive ratio gives exactly +0. Preserve NaNs and infinities.
                if (r > 0.0 || !isfinite(r)) psi = (r + fabs(r)) / (1.0 + fabs(r));
            }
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
    int i, j, k; long long c;
    if (!cell(nx, ny, nz, i, j, k, c)) return;
    long long n = (long long)nx * ny * nz;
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

// Correct each face once, reading zero pressure outside the grid and
// inside solids. Restore prescribed velocities in field (double) precision.
__device__ void correct_face(long long id, double delta, const double* before, double* vel,
                             const T* d,
                             const unsigned char* fixed, const double* fval) {
    vel[id] = fixed[id] ? fval[id] : before[id] + __dmul_rn(d[id], delta);
}

__global__ void correct_T(int nx, int ny, int nz, const unsigned char* solid,
                          const T* pc, double* p, double alpha,
                          const double* up, double* u, const T* du, const unsigned char* fu, const double* u0,
                          const double* vp, double* v, const T* dv, const unsigned char* fv, const double* v0,
                          const double* wp, double* w, const T* dw, const unsigned char* fw, const double* w0,
                          const double* xf, const double* yf, const double* zf,
                          const double* kc, double* hx, double* hy, double* hz) {
    int i, j, k; long long c;
    if (!cell(nx, ny, nz, i, j, k, c)) return;
    long long plane = (long long)ny * nz;
    double here = solid[c] ? 0.0 : (double)pc[c];
    double west = i > 0 && !solid[c - plane] ? pc[c - plane] : 0.0;
    double south = j > 0 && !solid[c - nz] ? pc[c - nz] : 0.0;
    double below = k > 0 && !solid[c - 1] ? pc[c - 1] : 0.0;
    p[c] += __dmul_rn(alpha, here);
    long long iu = c, iv = c + (long long)i * nz, iw = c + (long long)i * ny + j;
    correct_face(iu, west - here, up, u, du, fu, u0);
    correct_face(iv, south - here, vp, v, dv, fv, v0);
    correct_face(iw, below - here, wp, w, dw, fw, w0);
    if (i == nx - 1) correct_face(iu + plane, here, up, u, du, fu, u0);
    if (j == ny - 1) correct_face(iv + nz, here, vp, v, dv, fv, v0);
    if (k == nz - 1) correct_face(iw + 1, here, wp, w, dw, fw, w0);
    // Both neighbours use the same resistance through their half of this cell.
    hx[c] = 0.5 * (xf[i + 1] - xf[i]) / kc[c];
    hy[c] = 0.5 * (yf[j + 1] - yf[j]) / kc[c];
    hz[c] = 0.5 * (zf[k + 1] - zf[k]) / kc[c];
}

__global__ void properties_T(long long n, const double* Tf, const double* kc,
                             const unsigned char* solid, double ref, double mu, double k,
                             double kelvin, double cm, double ck,
                             double* buoy, double* mue, double* keff) {
    long long c = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;
    double t = Tf[c], ta = t + kelvin, tr = ref + kelvin;
    double scale = pow(ta / tr, 1.5);
    buoy[c] = ref + (t - ref) * tr / ta;
    mue[c] = solid[c] ? mu : mu * scale * (tr + cm) / (ta + cm);
    keff[c] = solid[c] ? kc[c] : k * scale * (tr + ck) / (ta + ck);
}
}
"""


def _fn(name: str, dtype) -> Any:
    tname = "float" if dtype == np.float32 else "double"
    if tname not in _MODS:
        src = (_SRC.replace("_T(", f"_{tname}(").replace("T*", f"{tname}*")
               .replace("(T)", f"({tname})"))
        _MODS[tname] = g._cp.RawModule(code=src, options=("--std=c++14",))
    return _MODS[tname].get_function(f"{name}_{tname}")


def _launch(fn, n: int, args) -> None:
    fn(((n + g.BLOCK - 1) // g.BLOCK,), (g.BLOCK,), args)


class _PackedCap:
    """The LVEL cap on one fixed air grid. Only speed changes each update."""

    def __init__(self, case, opts, length, distance, fluid_cells):
        from fyta.cfd import turbulence as turb
        cp = g._cp
        # Taking the same C-order air indices preserves the order and length
        # of the two reductions over the original Boolean selections.
        self.air = cp.asarray(fluid_cells)
        vol = turb.cell_volumes(case).ravel()[fluid_cells]
        self.vol = cp.asarray(vol, dtype=cp.float64)
        self.total = self.vol.sum()
        self.far = length > opts.cap_l_plus * distance
        bound = opts.cap_length * float(length.max())
        self.scale = np.float64(opts.cap * case.fluid.rho * bound)

    def value(self, speed):
        mean = (self.vol * speed.ravel()[self.air]).sum() / self.total
        return mean * self.scale


class _DeviceLvel:
    """Fixed-address GPU work for LVEL, local to a single solve or session."""

    def __init__(self, case, opts, length, distance, fluid_cells, solid):
        from fyta.cfd import turbulence as turb
        cp = g._cp
        self.length, self.solid = length, solid
        self.mu = case.fluid.mu
        self.nu = self.mu / case.fluid.rho
        self.cap = None
        if opts.cap is not None and fluid_cells.size:
            self.cap = _PackedCap(case, opts, length, distance, fluid_cells)
        self.limit = cp.empty((), dtype=cp.float64)
        self.re = cp.empty_like(length)
        self.u = cp.empty_like(length)
        self.done = cp.empty(length.shape, dtype=cp.bool_)
        self.ready = cp.empty((), dtype=cp.bool_)
        self.advance = turb._spalding_kernel()

    def _start(self, vel):
        from fyta.cfd import turbulence as turb
        speed = turb.cell_speed(*vel)
        if self.cap is not None:
            self.limit[...] = self.cap.value(speed)
        self.re[:] = g._cp.maximum(speed * self.length / self.nu, 0.0)
        self.u[:] = turb._initial_u(self.re)
        self._four()

    def _four(self):
        from fyta.cfd import turbulence as turb
        # The pointwise Newton step reads and updates only its own cell.
        self.advance(self.re, self.u, np.float64(turb.KAPPA), np.float64(turb.E_WALL),
                     self.u, self.done)
        g._cp.all(self.done, out=self.ready)

    def _finish(self, mut):
        from fyta.cfd import turbulence as turb
        cp = g._cp
        new = self.mu * turb._ratio_from_u(self.u)
        if self.cap is not None:
            new = cp.where(self.cap.far, cp.minimum(new, self.limit), new)
        new = cp.where(self.solid, 0.0, new)
        mut[:] = mut + 0.5 * (new - mut)

    def update(self, replay, vel, mut):
        # Match the global four-step test and iteration limit exactly.
        for batch in range(10):
            if batch == 0:
                replay.run("lvel.start", self._start, vel)
            else:
                replay.run("lvel.four", self._four)
            if bool(self.ready):
                break
        replay.run("lvel.finish", self._finish, mut)


class CoupledSession:
    """Hold one fixed grid on the card for the duration of a coupled run.

    Private to solve_coupled. Between exchanges it only changes the heat
    sources, solid and side temperatures. Geometry, inlet velocities and
    fluid properties must stay fixed. A fan run uses fresh plans instead.
    The host fields of a returned result are read-only from our perspective.
    """

    def __init__(self, *, cancel_raises=False, pin_snapshots=False):
        # The desktop check raises and discards the run. Returning a
        # partial solution on request must instead stop at the exact step.
        self.cancel_raises = cancel_raises
        self.pin_snapshots = pin_snapshots
        self.previous: Any = None
        self.key: tuple | None = None
        self.advance: Any = None
        self._pool: Any = None
        self._buffers = 0

    def snapshot(self, fields):
        """Read all fields on the current stream and wait once. Only the
        private coupling loop uses pinned memory for intermediate answers.
        """
        if not self.pin_snapshots:
            return None
        cp = g._cp
        size = sum(f.nbytes for f in fields if f is not None)
        # One fixed shape per session. Keep at most two 32 MiB buffers
        # so a failed exchange still has its independent last good state.
        if size > 32 << 20:
            return None
        try:
            if self._pool is None:
                self._pool = cp.cuda.PinnedMemoryPool()
            if not self._pool.n_free_blocks():
                if self._buffers >= 2:
                    return None
                self._buffers += 1
            memory = self._pool.malloc(size)
        except (MemoryError, cp.cuda.runtime.CUDARuntimeError):
            self.pin_snapshots = False
            return None
        out = []
        offset = 0
        try:
            for f in fields:
                if f is None:
                    out.append(None)
                    continue
                view = np.ndarray(f.shape, f.dtype, buffer=memory, offset=offset)
                f.get(out=view, blocking=False)
                offset += f.nbytes
                out.append(view)
        finally:
            cp.cuda.get_current_stream().synchronize()
        return out

    def finish(self, result):
        """The returned solution owns ordinary arrays, with no locked pages."""
        if result is self.previous and self._pool is not None:
            for key in ("u", "v", "w", "p", "T", "mu_t", "k_eff"):
                field = getattr(result, key)
                if field is not None and not field.flags.owndata:
                    setattr(result, key, field.copy())
        self.clear()

    def clear(self):
        self.previous = self.key = self.advance = None
        self._pool = None
        self._buffers = 0


def solve(case, *, max_iter: int, tol: float, alpha_u: float, alpha_p: float, alpha_t: float,
          blend: float, u_ref, dt_ref, init, inner_rtol: float, p_rtol: float,
          precision: str, on_iter, should_stop, turbulence: str = "laminar", lvel=None,
          variable_properties: bool = False, session: CoupledSession | None = None,
          draft_pressure: bool = False):
    """:func:`fyta.cfd.fv3d.solve`, every iteration on the card, laminar or
    LVEL (its wall distance worked out on the processor once, its viscosity
    on the card, by the same code). Returns a :class:`fyta.cfd.fv3d.Result3D`
    (host arrays)."""
    from fyta.cfd import fv3d
    t0 = time.perf_counter()
    scales = fv3d._reference_scales(case, u_ref, dt_ref)
    key = (draft_pressure, alpha_u, alpha_p, alpha_t, blend, inner_rtol, p_rtol, precision, turbulence,
           id(lvel), variable_properties, g._cp.cuda.runtime.getDevice())
    resume = (session is not None and session.key == key and init is not None
              and init is session.previous and init.case is case)
    if resume:
        advance = session.advance
    else:
        if session is not None:
            session.clear()
        advance = _prepare(case, init, alpha_u, alpha_p, alpha_t, blend, inner_rtol,
                           p_rtol, precision, turbulence, lvel, variable_properties, draft_pressure,
                           session is not None)
    if session is not None:
        session.previous = None  # a failed step must reinitialise on retry
    result = advance(max_iter, tol, *scales, on_iter, should_stop, t0, resume, session)
    if session is not None:
        session.advance, session.key, session.previous = advance, key, result
    return result


def _prepare(case, init, alpha_u, alpha_p, alpha_t, blend, inner_rtol,
             p_rtol, precision, turbulence, lvel, variable_properties, draft_pressure,
             use_loop=False):
    """Build one fixed set of device pointers for the CUDA graphs."""
    from fyta.cfd import fv3d
    cp = g._cp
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
    rhocp = fl.rho * fl.cp
    gvec = tuple(fl.g) + (0.0,) * (3 - len(fl.g))
    bk, bt, bf = fv3d._pack_sides(cs.sides)
    dev = cp.asarray

    def i64(a):
        return dev(np.ascontiguousarray(a, dtype=np.int64))

    def f64(a):
        return dev(np.ascontiguousarray(a, dtype=np.float64))

    # Prescribed faces already hold their fixed values in vel. The
    # correction leaves them unchanged. A caller can supply a narrower
    # initial array, which may have rounded a prescribed value on input.
    reuse_fixed = all(v.dtype == np.float64 for v in vel_h)
    perm_static = []
    for a, perm in enumerate(fv3d._PERMS):
        pg = tuple(f64(grids[perm[m]]) for m in range(3))
        ps = dev(fv3d._permuted(solid_h, perm).astype(np.uint8))
        pfix = dev(fv3d._permuted(fixes[a][0], perm).astype(np.uint8))
        pval = None if reuse_fixed else f64(fv3d._permuted(fixes[a][1], perm))
        kinds = fv3d._perm_side_arrays(cs.sides, perm, "kind")
        kW, kE, kS, kN, kB, kT = (i64(x) for x in kinds)
        pres = fv3d._perm_side_arrays(cs.sides, perm, "p")
        pW, pE = (f64(np.zeros(kinds[0].shape)) if x is None else f64(x) for x in pres[:2])
        tS, tN, tB, tT = (f64(x) for x in fv3d._perm_side_vt(cs, perm))
        shape = tuple(int(x) for x in fv3d._permuted(fixes[a][0], perm).shape)
        perm_static.append((pg, ps, pfix, pval, kW, kE, pW, pE, kS, kN, kB, kT, tS, tN, tB,
                            tT, fl.beta * gvec[a], shape))
    # The first component is already in the cell grid's axis order.
    xf, yf, zf = perm_static[0][0]
    solid = perm_static[0][1]
    kc = f64(cs.k)
    q = f64(cs.q)
    tfix = f64(cs.tfix)
    zone = i64(cs.zone)
    bk_d, bt_d, bf_d = i64(bk), f64(bt), dev(bf.astype(np.uint8))
    m1, m2 = bk.shape[1], bk.shape[2]
    vel = [f64(x) for x in vel_h]
    fixed_masks = [perm_static[0][2], dev(fixes[1][0]), dev(fixes[2][0])]
    fixed_values = vel if reuse_fixed else [f64(f[1]) for f in fixes]
    fix_d = list(zip(fixed_masks, fixed_values, strict=True))
    p = f64(p_h)
    T = f64(T_h)
    solid_vp = solid.view(cp.bool_) if solid_h.dtype == np.bool_ else dev(solid_h)
    mut = None
    if turbulence == "lvel":
        from fyta.cfd import turbulence as turb
        opts = lvel if lvel is not None else turb.Lvel()
        wl_h, wd_h = opts.scales(cs)
        eddy = _DeviceLvel(cs, opts, f64(wl_h), f64(wd_h), fluid_cells, solid_vp)
        mut = f64(init.mu_t) if init is not None and init.mu_t is not None \
            else cp.zeros(cs.shape)
    fmom, fen, fpr = _fn("momentum", mt), _fn("energy", mt), _fn("pressure", mt)
    fcor, fprops = _fn("correct", mt), _fn("properties", mt)
    changes = cp.empty(5, dtype=cp.float64)
    measures = np.frombuffer(cp.cuda.alloc_pinned_memory(40), dtype=np.float64, count=5)
    slots = [changes[i:i + 1].reshape(()) for i in range(5)]
    n = nx * ny * nz

    # The first velocity, pressure and energy always share a matrix and
    # vectors. The other velocities may run in parallel in a retained graph.
    size = max(u.size for u in vel)
    work = cp.empty((18, size), dtype=mt)
    d = cp.empty(size, dtype=mt)

    def velocity_plans(overlap):
        buffers = [work] * 3
        slopes = [d] * 3
        if overlap:
            for a in (1, 2):
                extra = cp.empty((19, size), dtype=mt)
                buffers[a], slopes[a] = extra[:18], extra[18]
        plans = [g.LinearPlan.on(buffers[a], row[-1], symmetric=False, jacobi=True,
                                 rtol=inner_rtol, maxiter=100) for a, row in enumerate(perm_static)]
        # Assembly borrows the idle solution and Krylov rows for five
        # transposes. Keep the advected component clear of its destination x.
        transposes = [b[8:18].ravel().view(cp.float64)[:5 * size].reshape((5, size))
                      for b in buffers]
        return plans, slopes, transposes

    def permute(a, slot, field, perm):
        source = field.transpose(perm)
        target = packed[a][slot, :field.size].reshape(source.shape)
        target[:] = source
        return target

    fvisc = _fn("viscous", mt)
    fheat = _fn("conductance", mt)
    # Krylov scratch is idle during assembly. Even for single-precision
    # matrices six rows fit three double fields. Starting on an even row
    # keeps the address double-aligned for odd grid sizes too.
    faces = tuple(work[10:16].ravel().view(cp.float64)[:3 * n].reshape((3, n)))
    pressure = g.LinearPlan.on(work, cs.shape, symmetric=True, jacobi=False,
                               rtol=p_rtol, maxiter=100, draft_pressure=draft_pressure)
    energy = g.LinearPlan.on(work, cs.shape, symmetric=False, jacobi=False,
                             rtol=inner_rtol, maxiter=200, pressure=pressure.mg)
    new_vel = [cp.empty_like(v) for v in vel]
    ds = [cp.empty(v.shape, dtype=mt) for v in vel]
    imb_c = cp.empty(cs.shape)

    # The first two tangents are needed through the z assembly.
    # The third is last read by y. Uncorrected velocities and the
    # imbalance are written only after the respective last reads.
    def cells(field):
        return field.ravel()[:n].reshape(cs.shape)

    tangents = imb_c, cells(new_vel[2]), cells(new_vel[1])
    normal_z = cells(ds[2]) if mt == np.float64 else cp.empty_like(T)
    normals = cp.empty_like(T), cp.empty_like(T), normal_z
    if variable_properties:
        # The viscosity is consumed by the first assembly before the
        # Krylov scratch is needed for the first momentum solve.
        t_buoy, mu_base, k_base = cp.empty_like(T), cells(faces[0]), cp.empty_like(T)
    else:
        t_buoy, mu_base, k_base = T, fl.mu, kc
    if mut is not None:
        mue, keff = cells(faces[1]), cp.empty_like(T)
    elif variable_properties:
        mue, keff = mu_base, k_base
    else:
        mue, keff = cp.full(cs.shape, fl.mu), kc

    def properties():
        if variable_properties:
            # fv3d.air_properties with both solid-cell masks in one pass.
            _launch(fprops, n, (np.int64(n), T, kc, solid, np.float64(fl.t_ref),
                               np.float64(fl.mu), np.float64(fl.k), np.float64(fv3d.KELVIN_C),
                               np.float64(fv3d.SUTHERLAND_MU_K), np.float64(fv3d.SUTHERLAND_K_K),
                               t_buoy, mu_base, k_base))
        if mut is not None:
            mue[:] = mu_base + mut
            keff[:] = cp.where(solid_vp, kc, k_base + fl.cp * mut / opts.pr_t)

    ftake = _fn("take_velocity", mt)
    ftemperature = _fn("take_temperature", mt)
    # A solve has finished before the velocities or temperature are
    # unpacked. Its Krylov scratch stays free until the next assembly.
    delta = work[10:12].ravel().view(cp.float64)[:size]

    def take_velocity(a):
        x = momentum[a].x
        shape = vel[a].shape
        ftake(*g._stencil(shape), (np.int32(a), *map(np.int32, shape),
                                  x, slopes[a], vel[a], new_vel[a], ds[a], delta))
        delta[:x.size].reshape(vel[a].shape).max(out=slots[a])

    def prepare_momentum():
        properties()
        fvisc(*g._stencil(cs.shape), (*map(np.int32, cs.shape), xf, yf, zf, mue,
                                      *normals, *tangents))

    def assemble_momentum(a):
        if not parallel:
            if a == 0:
                prepare_momentum()
            else:
                take_velocity(a - 1)
        perm = fv3d._PERMS[a]
        (pg, ps, pfix, pval, kW, kE, pW, pE, kS, kN, kB, kT, tS, tN, tB, tT, gb,
         shape) = perm_static[a]
        eq = momentum[a]
        n0, n1, n2 = shape[0] - 1, shape[1], shape[2]
        if a == 0:
            pu, pv, pw = vel
            pp, pT = p, t_buoy
        else:
            pu = permute(a, 4, vel[a], perm)
            pv = permute(a, 0, vel[perm[1]], perm)
            pw = permute(a, 1, vel[perm[2]], perm)
            pp = permute(a, 2, p, perm)
            pT = permute(a, 3, t_buoy, perm)
        force = normals[a], tangents[perm[1]], tangents[perm[2]]
        walls = normals[perm[1]], normals[perm[2]]
        if pval is None:
            pval = pu
        fmom(*g._stencil(shape), (
            np.int32(n0), np.int32(n1), np.int32(n2), pg[0], pg[1], pg[2], ps, pfix, pval,
            pu, pv, pw, pp, pT, kW, kE, pW, pE, kS, kN, kB, kT, tS, tN, tB, tT,
            np.float64(fl.rho), np.float64(fl.mu), np.int32(a), np.float64(gb),
            np.float64(fl.t_ref), np.float64(alpha_u), np.float64(blend),
            eq.A, eq.b, slopes[a], *force, *walls))
        eq.x[:] = pu

    def assemble_pressure():
        if parallel:
            # All three branches have finished reading the shared tangents.
            take_velocity(0)
            take_velocity(1)
        take_velocity(2)
        fpr(*g._stencil(cs.shape), (np.int32(nx), np.int32(ny), np.int32(nz), xf, yf, zf, solid,
                         *ds, *new_vel, np.float64(fl.rho), np.int64(pin),
                         pressure.A, pressure.b, imb_c))
        imb_c.sum(out=slots[3])
        pressure.x.fill(0)

    def correct_and_assemble_energy():
        fcor(*g._stencil(cs.shape), (np.int32(nx), np.int32(ny), np.int32(nz), solid, pressure.x, p,
                          np.float64(alpha_p), new_vel[0], vel[0], ds[0], *fix_d[0],
                          new_vel[1], vel[1], ds[1], *fix_d[1],
                          new_vel[2], vel[2], ds[2], *fix_d[2],
                          xf, yf, zf, keff, *faces))
        # The uncorrected velocities are dead now. Each staggered
        # field has room for one flat cell-centred double field.
        fheat(*g._stencil(cs.shape), (*map(np.int32, cs.shape), xf, yf, zf, *faces, *new_vel))
        fen(*g._stencil(cs.shape), (np.int32(nx), np.int32(ny), np.int32(nz), xf, yf, zf, keff, q, tfix,
                         zone, *vel, T, np.float64(rhocp), bk_d, bt_d, bf_d,
                         np.int32(m1), np.int32(m2), np.float64(blend), energy.A, energy.b, *new_vel))
        energy.x[:] = T

    def take_temperature():
        _launch(ftemperature, n, (np.int64(n), energy.x, T, np.float64(alpha_t), delta))
        delta[:n].reshape(T.shape).max(out=slots[4])

    steps = g.Replay()

    def solve_pressure():
        steps.run("pressure", assemble_pressure)
        pressure.solve()

    def solve_momentum():
        for a, eq in enumerate(momentum):
            steps.run(a, assemble_momentum, a)
            eq.solve()

    def solve_energy():
        steps.run("energy", correct_and_assemble_energy)
        energy.solve()
        steps.run("T", take_temperature)

    def record():
        from collections.abc import Callable
        from functools import partial

        equations: list[tuple[g.LinearPlan, Callable[[], None]]] = [
            (eq, partial(assemble_momentum, a)) for a, eq in enumerate(momentum)]
        equations.extend([(pressure, assemble_pressure), (energy, correct_and_assemble_energy)])
        # LVEL updates viscosity outside the five equations every other step.
        residuals = changes if mut is None else None
        if parallel:
            return gpu_loop.prepare(equations, take_temperature, changes=residuals,
                                    momentum=prepare_momentum)
        return gpu_loop.prepare(equations, take_temperature, changes=residuals)

    loop = None
    if use_loop:
        from fyta.cfd import gpu_loop
        if gpu_loop.can_overlap(2 * 19 * size * np.dtype(mt).itemsize):
            try:
                momentum, slopes, packed = velocity_plans(True)
            except (MemoryError, cp.cuda.memory.OutOfMemoryError):
                pass
            else:
                parallel = True
                loop = record()
                if loop is None:
                    del momentum, slopes, packed
    if loop is None:
        parallel = False
        momentum, slopes, packed = velocity_plans(False)
        if use_loop:
            loop = record()

    def iterations(max_iter, tol, u_ref, dt_ref, m_ref, width):
        if loop is not None and loop.window is not None:
            start = 0
            while start < max_iter:
                count = min(width, max_iter - start, loop.window.size)
                results = loop.window.run(loop, count, start, tol, u_ref, dt_ref, m_ref)
                for row in results:
                    start += 1
                    yield start, row
                if len(results) < count:
                    raise RuntimeError("Host and device air convergence tests disagree")
            return
        for it in range(1, max_iter + 1):
            if mut is not None and (it == 1 or it % 2 == 0):
                eddy.update(steps, vel, mut)
            if loop is not None:
                loop.launch()
            else:
                solve_momentum()
                solve_pressure()
                solve_energy()
            changes.get(out=measures)
            yield it, measures

    def advance(max_iter, tol, u_ref, dt_ref, m_ref, on_iter, should_stop, t0, resume, session):
        if resume:
            # Replacing an array would leave captured kernels pointing at
            # an old allocation. Keep every input at its original address.
            tfix.set(np.ascontiguousarray(cs.tfix, dtype=np.float64))
            q.set(np.ascontiguousarray(cs.q, dtype=np.float64))
            _, bt_now, bf_now = fv3d._pack_sides(cs.sides)
            bt_d.set(bt_now)
            bf_d.set(bf_now.astype(np.uint8))
            cp.copyto(T, tfix, where=~cp.isnan(tfix))
        history: list[tuple[float, float, float]] = []
        converged = False
        it = 0
        width = max_iter
        if should_stop is not None:
            width = 8 if session is not None and session.cancel_raises else 1
        if on_iter is not None:
            width = 1
        for it, row in iterations(max_iter, tol, u_ref, dt_ref, m_ref, width):
            dvel = max(0.0, *(float(v) / u_ref for v in row[:3]))
            mass = float(row[3]) / m_ref
            dtemp = float(row[4]) / dt_ref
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
        k = (keff if it else kc) if mut is not None or variable_properties else None
        fields = (*vel, p, T, mut, k)
        host = session.snapshot(fields) if session is not None else None
        if host is None:
            host = [None if f is None else cp.asnumpy(f) for f in fields]
        u, v, w, pressure, temp, mu_t, k_eff = host
        assert u is not None and v is not None and w is not None
        assert pressure is not None and temp is not None
        return fv3d.Result3D(case, u, v, w, pressure, temp, it, converged,
                             time.perf_counter() - t0, history, {"card": 0.0}, mu_t, k_eff)

    return advance
