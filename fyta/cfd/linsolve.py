"""Linear solves on a structured 3D grid, multithreaded (Numba ``prange``).

A matrix is the 7-point stencil of a finite-volume equation on an
``(n0, n1, n2)`` grid, held as one array ``A`` of shape ``(7, n0, n1, n2)``:
``A[0]`` the centre coefficient and ``A[1:7]`` the west, east, south,
north, bottom and top neighbours' (positive), so a row reads

    A[0] x[i,j,k] - A[1] x[i-1] - A[2] x[i+1] - A[3] x[j-1] - A[4] x[j+1]
                  - A[5] x[k-1] - A[6] x[k+1]  =  b[i,j,k]

with a coefficient towards a neighbour outside the grid zero.

* :func:`pcg`: conjugate gradients for a symmetric matrix (the pressure
  correction), preconditioned by one multigrid V-cycle;
* :func:`bicgstab`: BiCGStab for any matrix (momentum, energy), Jacobi or
  multigrid preconditioned;
* the multigrid is **additive correction** (Hutchinson and Raithby 1986,
  "A multigrid method based on the additive correction strategy", Numer.
  Heat Transfer 9, 511-537): blocks of 2 x 2 x 2 cells are merged, the
  coarse equations are the sums of the fine ones over each block
  (piecewise-constant prolongation, Galerkin), so it needs no geometry and
  any coefficients will do: graded grids, blocked solids, conjugate
  conductivities a thousand to one. Smoothing is red-black Gauss-Seidel,
  which threads.

Every array keeps the matrix's type: a single-precision matrix (half the
memory to stream; ``fv3d.solve(precision="single")``) is solved in single,
its dot products summed in double.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import njit, prange

#: The coarsest level's cells at most; solved by many sweeps there.
COARSEST = 512


@njit(parallel=True, cache=True)
def matvec(A, x, out):
    n0, n1, n2 = x.shape
    for i in prange(n0):
        for j in range(n1):
            for k in range(n2):
                s = A[0, i, j, k] * x[i, j, k]
                if i > 0:
                    s -= A[1, i, j, k] * x[i - 1, j, k]
                if i < n0 - 1:
                    s -= A[2, i, j, k] * x[i + 1, j, k]
                if j > 0:
                    s -= A[3, i, j, k] * x[i, j - 1, k]
                if j < n1 - 1:
                    s -= A[4, i, j, k] * x[i, j + 1, k]
                if k > 0:
                    s -= A[5, i, j, k] * x[i, j, k - 1]
                if k < n2 - 1:
                    s -= A[6, i, j, k] * x[i, j, k + 1]
                out[i, j, k] = s


@njit(parallel=True, cache=True)
def residual(A, x, b, out):
    n0, n1, n2 = x.shape
    for i in prange(n0):
        for j in range(n1):
            for k in range(n2):
                s = A[0, i, j, k] * x[i, j, k]
                if i > 0:
                    s -= A[1, i, j, k] * x[i - 1, j, k]
                if i < n0 - 1:
                    s -= A[2, i, j, k] * x[i + 1, j, k]
                if j > 0:
                    s -= A[3, i, j, k] * x[i, j - 1, k]
                if j < n1 - 1:
                    s -= A[4, i, j, k] * x[i, j + 1, k]
                if k > 0:
                    s -= A[5, i, j, k] * x[i, j, k - 1]
                if k < n2 - 1:
                    s -= A[6, i, j, k] * x[i, j, k + 1]
                out[i, j, k] = b[i, j, k] - s


@njit(parallel=True, cache=True)
def dot(a, b):
    n0 = a.shape[0]
    s = 0.0
    for i in prange(n0):
        t = 0.0
        for j in range(a.shape[1]):
            for k in range(a.shape[2]):
                t += a[i, j, k] * b[i, j, k]
        s += t
    return s


@njit(parallel=True, cache=True)
def _axpby(alpha, x, beta, y, out):
    """out = alpha x + beta y"""
    n0 = x.shape[0]
    for i in prange(n0):
        for j in range(x.shape[1]):
            for k in range(x.shape[2]):
                out[i, j, k] = alpha * x[i, j, k] + beta * y[i, j, k]


@njit(parallel=True, cache=True)
def _rbgs_colour(A, b, x, colour):
    n0, n1, n2 = x.shape
    for i in prange(n0):
        for j in range(n1):
            k0 = (i + j + colour) % 2
            for k in range(k0, n2, 2):
                ap = A[0, i, j, k]
                if ap == 0.0:
                    continue
                s = b[i, j, k]
                if i > 0:
                    s += A[1, i, j, k] * x[i - 1, j, k]
                if i < n0 - 1:
                    s += A[2, i, j, k] * x[i + 1, j, k]
                if j > 0:
                    s += A[3, i, j, k] * x[i, j - 1, k]
                if j < n1 - 1:
                    s += A[4, i, j, k] * x[i, j + 1, k]
                if k > 0:
                    s += A[5, i, j, k] * x[i, j, k - 1]
                if k < n2 - 1:
                    s += A[6, i, j, k] * x[i, j, k + 1]
                x[i, j, k] = s / ap


def smooth(A, b, x, sweeps: int, forward: bool = True) -> None:
    """Red-black Gauss-Seidel: red then black (*forward*) or black then
    red (its adjoint, so a V-cycle with one of each is symmetric)."""
    order = (0, 1) if forward else (1, 0)
    for _ in range(sweeps):
        for c in order:
            _rbgs_colour(A, b, x, c)


@njit(cache=True)
def _coarsen(A, Ac):
    """Ac = R A P for 2 x 2 x 2 blocks (piecewise constant)."""
    n0, n1, n2 = A.shape[1], A.shape[2], A.shape[3]
    Ac[:] = 0.0
    for i in range(n0):
        I = i // 2
        for j in range(n1):
            J = j // 2
            for k in range(n2):
                K = k // 2
                Ac[0, I, J, K] += A[0, i, j, k]
                # west / east
                if i > 0:
                    if (i - 1) // 2 == I:
                        Ac[0, I, J, K] -= A[1, i, j, k]
                    else:
                        Ac[1, I, J, K] += A[1, i, j, k]
                if i < n0 - 1:
                    if (i + 1) // 2 == I:
                        Ac[0, I, J, K] -= A[2, i, j, k]
                    else:
                        Ac[2, I, J, K] += A[2, i, j, k]
                if j > 0:
                    if (j - 1) // 2 == J:
                        Ac[0, I, J, K] -= A[3, i, j, k]
                    else:
                        Ac[3, I, J, K] += A[3, i, j, k]
                if j < n1 - 1:
                    if (j + 1) // 2 == J:
                        Ac[0, I, J, K] -= A[4, i, j, k]
                    else:
                        Ac[4, I, J, K] += A[4, i, j, k]
                if k > 0:
                    if (k - 1) // 2 == K:
                        Ac[0, I, J, K] -= A[5, i, j, k]
                    else:
                        Ac[5, I, J, K] += A[5, i, j, k]
                if k < n2 - 1:
                    if (k + 1) // 2 == K:
                        Ac[0, I, J, K] -= A[6, i, j, k]
                    else:
                        Ac[6, I, J, K] += A[6, i, j, k]


@njit(parallel=True, cache=True)
def _restrict(r, rc):
    """rc = the sum of r over each block."""
    n0, n1, n2 = rc.shape
    for I in prange(n0):
        for J in range(n1):
            for K in range(n2):
                s = 0.0
                for i in range(2 * I, min(2 * I + 2, r.shape[0])):
                    for j in range(2 * J, min(2 * J + 2, r.shape[1])):
                        for k in range(2 * K, min(2 * K + 2, r.shape[2])):
                            s += r[i, j, k]
                rc[I, J, K] = s


@njit(parallel=True, cache=True)
def _prolong_add(xc, x):
    n0, n1, n2 = x.shape
    for i in prange(n0):
        for j in range(n1):
            for k in range(n2):
                x[i, j, k] += xc[i // 2, j // 2, k // 2]


@njit(cache=True)
def _fix_empty_rows(A):
    """A row with nothing on its diagonal (a decoupled coarse block) gets
    a 1, so its correction is 0."""
    n0, n1, n2 = A.shape[1], A.shape[2], A.shape[3]
    for i in range(n0):
        for j in range(n1):
            for k in range(n2):
                if A[0, i, j, k] <= 1e-300:
                    A[0, i, j, k] = 1.0
                    for m in range(1, 7):
                        A[m, i, j, k] = 0.0


@dataclass
class Multigrid:
    levels: list[np.ndarray]           # the matrices, fine to coarse
    nu1: int = 2
    nu2: int = 2
    coarse_sweeps: int = 60

    @classmethod
    def build(cls, A: np.ndarray, **kw) -> Multigrid:
        levels = [A]
        while True:
            n = levels[-1].shape[1:]
            if n[0] * n[1] * n[2] <= COARSEST or max(n) <= 2:
                break
            nc = tuple((m + 1) // 2 for m in n)
            Ac = np.empty((7, *nc), dtype=A.dtype)
            _coarsen(levels[-1], Ac)
            _fix_empty_rows(Ac)
            levels.append(Ac)
        return cls(levels, **kw)

    def vcycle(self, b: np.ndarray, level: int = 0) -> np.ndarray:
        """One V-cycle on A x = b from x = 0; returns x."""
        A = self.levels[level]
        x = np.zeros_like(b)
        if level == len(self.levels) - 1:
            smooth(A, b, x, self.coarse_sweeps, True)
            smooth(A, b, x, self.coarse_sweeps, False)
            return x
        smooth(A, b, x, self.nu1, True)
        r = np.empty_like(b)
        residual(A, x, b, r)
        nc = self.levels[level + 1].shape[1:]
        rc = np.empty(nc, dtype=b.dtype)
        _restrict(r, rc)
        xc = self.vcycle(rc, level + 1)
        _prolong_add(xc, x)
        smooth(A, b, x, self.nu2, False)
        return x


@dataclass
class SolveInfo:
    iterations: int
    residual: float          # final |r| over the starting |r|
    converged: bool


def pcg(A: np.ndarray, b: np.ndarray, x: np.ndarray, mg: Multigrid | None = None, *,
        rtol: float = 1e-2, maxiter: int = 200) -> SolveInfo:
    """(Both solvers stop when the residual is *rtol* of where it started.)
    Conjugate gradients on the symmetric *A*, in place on *x*,
    preconditioned by a V-cycle of *mg* (built on *A* when None)."""
    mg = mg or Multigrid.build(A)
    r = np.empty_like(b)
    residual(A, x, b, r)
    rn = math.sqrt(dot(r, r))
    # Relative to the starting residual, not to b: an outer iteration's
    # right-hand side carries large terms (under-relaxation) that would
    # make a tolerance on |b| stop before anything moved.
    bn = rn or 1.0
    if rn <= rtol * bn:
        return SolveInfo(0, rn / bn, True)
    z = mg.vcycle(r)
    p = z.copy()
    rz = dot(r, z)
    q = np.empty_like(b)
    for it in range(1, maxiter + 1):
        matvec(A, p, q)
        pq = dot(p, q)
        if pq == 0.0:
            break
        a = rz / pq
        _axpby(1.0, x, a, p, x)
        _axpby(1.0, r, -a, q, r)
        rn = math.sqrt(dot(r, r))
        if rn <= rtol * bn:
            return SolveInfo(it, rn / bn, True)
        z = mg.vcycle(r)
        rz_new = dot(r, z)
        _axpby(1.0, z, rz_new / rz, p, p)
        rz = rz_new
    return SolveInfo(maxiter, rn / bn, False)


def bicgstab(A: np.ndarray, b: np.ndarray, x: np.ndarray, mg: Multigrid | None = None, *,
             rtol: float = 1e-2, maxiter: int = 200) -> SolveInfo:
    """BiCGStab on *A*, in place on *x*; right-preconditioned by a V-cycle
    of *mg*, or by the diagonal (Jacobi) when None."""
    if mg is None:
        dinv = np.where(A[0] != 0.0, 1.0 / np.where(A[0] != 0.0, A[0], 1.0), 0.0)

        def prec(v):
            return dinv * v
    else:
        prec = mg.vcycle
    r = np.empty_like(b)
    residual(A, x, b, r)
    rn = math.sqrt(dot(r, r))
    # Relative to the starting residual, not to b: an outer iteration's
    # right-hand side carries large terms (under-relaxation) that would
    # make a tolerance on |b| stop before anything moved.
    bn = rn or 1.0
    if rn <= rtol * bn:
        return SolveInfo(0, rn / bn, True)
    r0 = r.copy()
    rho = alpha = omega = 1.0
    v = np.zeros_like(b)
    p = np.zeros_like(b)
    s = np.empty_like(b)
    t = np.empty_like(b)
    for it in range(1, maxiter + 1):
        rho_new = dot(r0, r)
        if rho_new == 0.0:
            break
        beta = (rho_new / rho) * (alpha / omega) if it > 1 else 0.0
        rho = rho_new
        # p = r + beta (p - omega v)
        _axpby(1.0, p, -omega, v, p)
        _axpby(1.0, r, beta, p, p)
        ph = prec(p)
        matvec(A, ph, v)
        r0v = dot(r0, v)
        if r0v == 0.0:
            break
        alpha = rho / r0v
        _axpby(1.0, r, -alpha, v, s)
        sn = math.sqrt(dot(s, s))
        if sn <= rtol * bn:
            _axpby(1.0, x, alpha, ph, x)
            return SolveInfo(it, sn / bn, True)
        sh = prec(s)
        matvec(A, sh, t)
        tt = dot(t, t)
        omega = dot(t, s) / tt if tt > 0 else 0.0
        _axpby(1.0, x, alpha, ph, x)
        _axpby(1.0, x, omega, sh, x)
        _axpby(1.0, s, -omega, t, r)
        rn = math.sqrt(dot(r, r))
        if rn <= rtol * bn:
            return SolveInfo(it, rn / bn, True)
        if omega == 0.0:
            break
    return SolveInfo(maxiter, rn / bn, False)
