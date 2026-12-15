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
from dataclasses import dataclass, field

import numpy as np
from numba import njit, prange

#: The coarsest level's cells at most; solved by many sweeps there.
COARSEST = 512
#: Below this point a barrier per colour costs more than sharing the cells saves.
SERIAL_CELLS = 8192
#: Above this size the parallel stencil usually beats a packed serial pass.
PACKED_CELLS = 32_768


@njit(inline="always")
def _row(A, x, i, j, k):
    """Preserve the neighbour order and rounding in every matrix product."""
    n0, n1, n2 = x.shape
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
    return s


@njit(parallel=True, cache=True)
def matvec(A, x, out):
    n0, n1, n2 = x.shape
    for i in prange(n0):
        for j in range(n1):
            for k in range(n2):
                out[i, j, k] = _row(A, x, i, j, k)


def _residual_loop(A, x, b, out):
    n0, n1, n2 = x.shape
    for i in prange(n0):
        for j in range(n1):
            for k in range(n2):
                out[i, j, k] = b[i, j, k] - _row(A, x, i, j, k)


@njit(parallel=True, cache=True)
def _product_dot(A, x, out, v):
    """Fill A x and reduce its dot product with v before leaving the plane."""
    n0, n1, n2 = x.shape
    total = 0.0
    for i in prange(n0):
        t = 0.0
        for j in range(n1):
            for k in range(n2):
                out[i, j, k] = _row(A, x, i, j, k)
                t += out[i, j, k] * v[i, j, k]
        total += t
    return total


@njit(parallel=True, cache=True, error_model="numpy")
def _initial_norm(A, x, b, r, ph):
    """r = b - A x, dot(r, r) and the optional first Jacobi direction.

    Most momentum solves need a single half step. Form the reciprocal
    in matrix precision, just as in the reused Jacobi preconditioner.
    """
    n0, n1, n2 = x.shape
    zero, one = A.dtype.type(0), A.dtype.type(1)
    total = 0.0
    for i in prange(n0):
        t = 0.0
        for j in range(n1):
            for k in range(n2):
                r[i, j, k] = b[i, j, k] - _row(A, x, i, j, k)
                v = r[i, j, k]
                if ph is not None:
                    diag = A[0, i, j, k]
                    ph[i, j, k] = (one / diag if diag != 0 else zero) * v
                t += v * v
        total += t
    return total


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


@njit(inline="always")
def _rbgs_plane(i, A, b, x, colour):
    n0, n1, n2 = x.shape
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


@njit(parallel=True, cache=True)
def _rbgs_colour(A, b, x, colour):
    for i in prange(x.shape[0]):
        _rbgs_plane(i, A, b, x, colour)


@njit(cache=True)
def _smooth_serial(A, b, x, sweeps, forward):
    # Within one colour, all neighbours have the opposite colour.
    first = 0 if forward else 1
    for _ in range(sweeps):
        for c in (first, 1 - first):
            for i in range(x.shape[0]):
                _rbgs_plane(i, A, b, x, c)


def smooth(A, b, x, sweeps: int, forward: bool = True) -> None:
    """Red-black Gauss-Seidel: red then black (*forward*) or black then
    red (its adjoint, so a V-cycle with one of each is symmetric)."""
    if x.size <= SERIAL_CELLS:
        _smooth_serial(A, b, x, sweeps, forward)
        return
    order = (0, 1) if forward else (1, 0)
    for _ in range(sweeps):
        for c in order:
            _rbgs_colour(A, b, x, c)


@njit(inline="always", error_model="numpy")
def _packed_colour(weights, rhs, other, out, plane, row):
    # The halo makes each offset valid, including in the padded tail.
    # Unsigned indices avoid Python negative-index wrapping and let LLVM
    # vectorise consecutive loads, products and the final division.
    for t in range(rhs.size):
        v = rhs[t]
        v += weights[1, t] * other[t]
        v += weights[2, t] * other[np.uint64(t + 2 * plane)]
        v += weights[3, t] * other[np.uint64(t + plane - row)]
        v += weights[4, t] * other[np.uint64(t + plane + row)]
        v += weights[5, t] * other[np.uint64(t + plane - 1)]
        v += weights[6, t] * other[np.uint64(t + plane)]
        v += weights[7, t] * other[np.uint64(t + plane + 1)]
        out[np.uint64(t + plane)] = v / weights[0, t]


@njit(cache=True)
def _pack_stencil(A, weights, plane, row):
    """Pair consecutive k cells, one of each colour, in the same slot.

    The two k neighbours then have offsets -1 and 0 for even k, or
    0 and 1 for odd k. Missing neighbours keep their zero weight.
    """
    n0, n1, n2 = A[0].shape
    for i in range(n0):
        for j in range(n1):
            for k in range(n2):
                if A[0, i, j, k] == 0:
                    return False
                c = (i + j + k) & 1
                t = i * plane + j * row + k // 2
                weights[c, 0, t] = A[0, i, j, k]
                if i > 0:
                    weights[c, 1, t] = A[1, i, j, k]
                if i + 1 < n0:
                    weights[c, 2, t] = A[2, i, j, k]
                if j > 0:
                    weights[c, 3, t] = A[3, i, j, k]
                if j + 1 < n1:
                    weights[c, 4, t] = A[4, i, j, k]
                if k > 0:
                    weights[c, 5 + (k & 1), t] = A[5, i, j, k]
                if k + 1 < n2:
                    weights[c, 6 + (k & 1), t] = A[6, i, j, k]
    return True


@njit(inline="always")
def _unpack(sides, plane, row, x):
    n0, n1, n2 = x.shape
    for i in range(n0):
        for j in range(n1):
            t = (i + 1) * plane + j * row
            c = (i + j) & 1
            for k in range(n2 // 2):
                x[i, j, 2*k] = sides[c, t+k]
                x[i, j, 2*k+1] = sides[1-c, t+k]
            if n2 % 2:
                x[i, j, -1] = sides[c, t + row - 1]


@njit(inline="always")
def _packed_residual(weights, rhs, other, x, r, plane, row):
    # Keep the subtractions in _row's order, before subtracting from b.
    for t in range(rhs.size):
        v = weights[0, t] * x[np.uint64(t + plane)]
        v -= weights[1, t] * other[t]
        v -= weights[2, t] * other[np.uint64(t + 2 * plane)]
        v -= weights[3, t] * other[np.uint64(t + plane - row)]
        v -= weights[4, t] * other[np.uint64(t + plane + row)]
        v -= weights[5, t] * other[np.uint64(t + plane - 1)]
        v -= weights[6, t] * other[np.uint64(t + plane)]
        v -= weights[7, t] * other[np.uint64(t + plane + 1)]
        r[t] = rhs[t] - v


@njit(cache=True, error_model="numpy")
def _packed_start(b, weights, plane, row, rhs, sides, r, sweeps, rc, x):
    """Start from zero. On the last level finish both sets of sweeps here."""
    n0, n1, n2 = b.shape
    for i in range(n0):
        for j in range(n1):
            t = i * plane + j * row
            c = (i + j) & 1
            for k in range(n2 // 2):
                rhs[c, t+k] = b[i, j, 2*k]
                rhs[1-c, t+k] = b[i, j, 2*k+1]
            if n2 % 2:
                rhs[c, t + row - 1] = b[i, j, -1]
    # The first red sweep has no black neighbours yet.
    for t in range(rhs.shape[1]):
        sides[0, np.uint64(t + plane)] = rhs[0, t] / weights[0, 0, t]
    if rc is None:
        # The last forward and first backward black updates are identical.
        for _ in range(2 * sweeps - 1):
            _packed_colour(weights[1], rhs[1], sides[0], sides[1], plane, row)
            _packed_colour(weights[0], rhs[0], sides[1], sides[0], plane, row)
        _unpack(sides, plane, row, x)
        return
    for step in range(2 * sweeps - 1):
        c = 1 - step % 2
        _packed_colour(weights[c], rhs[c], sides[1-c], sides[c], plane, row)
    for c in range(2):
        _packed_residual(weights[c], rhs[c], sides[1-c], sides[c], r[c], plane, row)
    # Read each pair in k order, so the coarse RHS rounds as in _restrict.
    for I in range(rc.shape[0]):
        for J in range(rc.shape[1]):
            for K in range(rc.shape[2]):
                s = 0.0
                for i in range(2*I, min(2*I + 2, n0)):
                    for j in range(2*J, min(2*J + 2, n1)):
                        t = i * plane + j * row + K
                        c = (i + j) & 1
                        s += r[c, t]
                        if 2*K + 1 < n2:
                            s += r[1-c, t]
                rc[I, J, K] = s


@njit(cache=True, error_model="numpy")
def _packed_finish(weights, plane, row, rhs, sides, sweeps, xc, x):
    # The first reverse sweep overwrites black, so only prolong to red.
    for i in range(x.shape[0]):
        for j in range(x.shape[1]):
            t = (i + 1) * plane + j * row
            for k in range(row):
                sides[0, np.uint64(t + k)] += xc[i // 2, j // 2, k]
    for step in range(2 * sweeps):
        c = 1 - step % 2
        _packed_colour(weights[c], rhs[c], sides[1-c], sides[c], plane, row)
    _unpack(sides, plane, row, x)


class _Colours:
    """Reuse the halo and the coefficient layout between V-cycles."""

    def __init__(self, A):
        n0, n1, n2 = A.shape[1:]
        row = (n2 + 1) // 2
        plane = row * n1
        width = (n0 * plane + 31) // 32 * 32
        weights = np.zeros((2, 8, width), A.dtype)
        weights[:, 0, :] = 1
        rhs = np.zeros((2, width), A.dtype)
        sides = np.zeros((2, width + 2 * plane), A.dtype)
        self.arrays = (weights, plane, row, rhs, sides)
        self.residual = np.empty_like(rhs)
        self.ready: bool | None = None

    def prepare(self, A):
        if self.ready is None:
            self.ready = _pack_stencil(A, *self.arrays[:3])
        return self.ready


@njit(inline="always")
def _coarsen_plane(i, A, Ac, skip_fixed):
    n0, n1, n2 = A.shape[1], A.shape[2], A.shape[3]
    I = i // 2
    for j in range(n1):
        J = j // 2
        for k in range(n2):
            K = k // 2
            # Fixed pressure cells already have exact corrections. An
            # isolated unit diagonal swamps nearby fluid rows when summed.
            if (skip_fixed and A[0, i, j, k] == 1
                    and A[1, i, j, k] == 0 and A[2, i, j, k] == 0
                    and A[3, i, j, k] == 0 and A[4, i, j, k] == 0
                    and A[5, i, j, k] == 0 and A[6, i, j, k] == 0):
                continue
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


@njit(cache=True)
def _coarsen_serial(A, Ac, skip_fixed=False):
    Ac.fill(0)
    for i in range(A.shape[1]):
        _coarsen_plane(i, A, Ac, skip_fixed)


@njit(parallel=True, cache=True)
def _coarsen_parallel(A, Ac, skip_fixed=False):
    # Both fine planes contributing to a given coarse plane belong to
    # the same thread. This preserves the summation order at every cell.
    for plane in prange(Ac.shape[1]):
        for m in range(7):
            Ac[m, plane].fill(0)
        for i in range(2 * plane, min(A.shape[1], 2 * plane + 2)):
            _coarsen_plane(i, A, Ac, skip_fixed)


def _coarsen(A, Ac, skip_fixed=False):
    """Ac = R A P for 2 x 2 x 2 blocks (piecewise constant)."""
    if A[0].size <= SERIAL_CELLS or Ac.shape[1] == 1:
        _coarsen_serial(A, Ac, skip_fixed)
    else:
        _coarsen_parallel(A, Ac, skip_fixed)


def _restrict_loop(r, rc):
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


def _prolong_loop(xc, x):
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


# Compile the same loops serially for small grids. These inline copies live
# in their callers' cache, separate from the parallel kernels' cache.
residual = njit(parallel=True, cache=True)(_residual_loop)
_restrict = njit(parallel=True, cache=True)(_restrict_loop)
_prolong_add = njit(parallel=True, cache=True)(_prolong_loop)
_serial_residual = njit(inline="always")(_residual_loop)
_serial_restrict = njit(inline="always")(_restrict_loop)
_serial_prolong = njit(inline="always")(_prolong_loop)


@njit(cache=True)
def _residual_restrict_serial(A, x, b, r, rc):
    _serial_residual(A, x, b, r)
    _serial_restrict(r, rc)


@njit(cache=True)
def _prolong_serial(xc, x):
    _serial_prolong(xc, x)


@dataclass
class Multigrid:
    levels: list[np.ndarray]           # the matrices, fine to coarse
    nu1: int = 2
    nu2: int = 2
    coarse_sweeps: int = 60
    skip_fixed: bool = False
    _scratch: dict = field(default_factory=dict, init=False, repr=False)
    _colours: dict[int, _Colours] = field(default_factory=dict, init=False, repr=False)

    def refresh(self, A: np.ndarray) -> None:
        """Rebuild the hierarchy after any change, including in-place edits to A."""
        if A.shape != self.levels[0].shape or A.dtype != self.levels[0].dtype:
            raise ValueError("A multigrid refresh needs the original grid and precision")
        self.levels[0] = A
        for colours in self._colours.values():
            colours.ready = None
        for level in range(1, len(self.levels)):
            Ac = self.levels[level]
            _coarsen(self.levels[level - 1], Ac, self.skip_fixed)
            _fix_empty_rows(Ac)

    @classmethod
    def build(cls, A: np.ndarray, *, cutoff: int = COARSEST, **kw) -> Multigrid:
        levels = [A]
        while True:
            n = levels[-1].shape[1:]
            if n[0] * n[1] * n[2] <= cutoff or max(n) <= 2:
                break
            nc = tuple((m + 1) // 2 for m in n)
            levels.append(np.empty((7, *nc), dtype=A.dtype))
        mg = cls(levels, **kw)
        mg.refresh(A)
        return mg

    def vcycle(self, b: np.ndarray, level: int = 0) -> np.ndarray:
        """One V-cycle on A x = b from x = 0; returns x."""
        # The caller may retain two preconditioned vectors simultaneously
        # (BiCGStab's ph and sh), so the returned correction always belongs
        # to the caller. Only internal arrays are reused.
        x = np.zeros_like(b)
        return self._cycle(b, x, level)

    def _cycle(self, b, x, level):
        A = self.levels[level]
        last = level == len(self.levels) - 1
        pack = (self.coarse_sweeps >= 8 if last else self.nu1 > 0 and self.nu2 > 0)
        colours = None
        if pack and 16 <= x.size <= PACKED_CELLS and b.dtype == A.dtype:
            if level not in self._colours:
                self._colours[level] = _Colours(A)
            candidate = self._colours[level]
            if candidate.prepare(A):
                colours = candidate
        if last:
            if colours is not None:
                _packed_start(b, *colours.arrays, colours.residual, self.coarse_sweeps, None, x)
            else:
                smooth(A, b, x, self.coarse_sweeps, True)
                smooth(A, b, x, self.coarse_sweeps, False)
            return x
        key = (level, b.dtype)
        if key not in self._scratch:
            nc = self.levels[level + 1].shape[1:]
            self._scratch[key] = (np.empty_like(b), np.empty(nc, dtype=b.dtype),
                                  np.empty(nc, dtype=b.dtype))
        r, rc, xc = self._scratch[key]
        small = x.size <= SERIAL_CELLS
        if colours is not None:
            _packed_start(b, *colours.arrays, colours.residual, self.nu1, rc, x)
        else:
            smooth(A, b, x, self.nu1, True)
            if small:
                _residual_restrict_serial(A, x, b, r, rc)
            else:
                residual(A, x, b, r)
                _restrict(r, rc)
        xc.fill(0)
        self._cycle(rc, xc, level + 1)
        if colours is not None:
            _packed_finish(*colours.arrays, self.nu2, xc, x)
            return x
        if small:
            _prolong_serial(xc, x)
        else:
            _prolong_add(xc, x)
        smooth(A, b, x, self.nu2, False)
        return x


@dataclass
class SolveInfo:
    iterations: int
    residual: float          # final |r| over the starting |r|
    converged: bool


@njit(parallel=True, cache=True)
def _pcg_update(x, p, r, q, a):
    """Update x and r, summing r.r in the order of dot(r, r).

    Read back the stored residual so the product is rounded in the
    matrix precision, then accumulate in double.
    """
    norm = 0.0
    for i in prange(x.shape[0]):
        t = 0.0
        for j in range(x.shape[1]):
            for k in range(x.shape[2]):
                x[i, j, k] += a * p[i, j, k]
                r[i, j, k] -= a * q[i, j, k]
                t += r[i, j, k] * r[i, j, k]
        norm += t
    return norm


@njit(parallel=True, cache=True)
def _difference_norm(r, v, a, out):
    """One BiCGStab half step and the norm of the rounded result."""
    norm = 0.0
    for i in prange(r.shape[0]):
        t = 0.0
        for j in range(r.shape[1]):
            for k in range(r.shape[2]):
                out[i, j, k] = r[i, j, k] - a * v[i, j, k]
                t += out[i, j, k] * out[i, j, k]
        norm += t
    return norm


def pcg(A: np.ndarray, b: np.ndarray, x: np.ndarray, mg: Multigrid | None = None, *,
        rtol: float = 1e-2, maxiter: int = 200) -> SolveInfo:
    """(Both solvers stop when the residual is *rtol* of where it started.)
    Conjugate gradients on the symmetric *A*, in place on *x*,
    preconditioned by a V-cycle of *mg* (built on *A* when None)."""
    mg = mg or Multigrid.build(A)
    r = np.empty_like(b)
    rr = _initial_norm(A, x, b, r, None)
    rn = math.sqrt(rr)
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
    it = 0
    for it in range(1, maxiter + 1):
        pq = _product_dot(A, p, q, p)
        if pq == 0.0:
            break
        a = rz / pq
        rn = math.sqrt(_pcg_update(x, p, r, q, a))
        if rn <= rtol * bn:
            return SolveInfo(it, rn / bn, True)
        z = mg.vcycle(r)
        rz_new = dot(r, z)
        _axpby(1.0, z, rz_new / rz, p, p)
        rz = rz_new
    return SolveInfo(it, rn / bn, False)


def bicgstab(A: np.ndarray, b: np.ndarray, x: np.ndarray, mg: Multigrid | None = None, *,
             rtol: float = 1e-2, maxiter: int = 200) -> SolveInfo:
    """BiCGStab on *A*, in place on *x*; right-preconditioned by a V-cycle
    of *mg*, or by the diagonal (Jacobi) when None."""
    r0 = np.empty_like(b)
    ph = np.empty_like(b, dtype=np.result_type(A, b)) if mg is None else None
    rr = _initial_norm(A, x, b, r0, ph)
    rn = math.sqrt(rr)
    # Relative to the starting residual, not to b: an outer iteration's
    # right-hand side carries large terms (under-relaxation) that would
    # make a tolerance on |b| stop before anything moved.
    bn = rn or 1.0
    if rn <= rtol * bn:
        return SolveInfo(0, rn / bn, True)
    rho = alpha = omega = 1.0
    v = np.empty_like(b)
    s = np.empty_like(b)
    # Until the first half step ends, r and p are both the initial
    # residual. Preserve r0 for later iterations and only allocate the
    # remaining vectors and inverse diagonal if the second half runs.
    r = p = r0
    dinv = None
    it = 0
    for it in range(1, maxiter + 1):
        rho_new = rr if it == 1 else dot(r0, r)
        if rho_new == 0.0:
            break
        if it > 1:
            beta = (rho_new / rho) * (alpha / omega)
            dest = np.empty_like(b) if it == 2 else p
            _axpby(1.0, p, -omega, v, dest)
            _axpby(1.0, r, beta, dest, dest)
            p = dest
        rho = rho_new
        if mg is not None:
            ph = mg.vcycle(p)
        elif it > 1:
            assert dinv is not None
            ph = dinv * p
        r0v = _product_dot(A, ph, v, r0)
        if r0v == 0.0:
            break
        alpha = rho / r0v
        sn = math.sqrt(_difference_norm(r, v, alpha, s))
        if sn <= rtol * bn:
            _axpby(1.0, x, alpha, ph, x)
            return SolveInfo(it, sn / bn, True)
        if it == 1:
            t = np.empty_like(b)
            r = np.empty_like(b)
            if mg is None:
                dinv = np.zeros_like(A[0])
                np.divide(1.0, A[0], out=dinv, where=A[0] != 0.0)
        sh = mg.vcycle(s) if mg is not None else dinv * s
        ts = _product_dot(A, sh, t, s)
        tt = dot(t, t)
        omega = ts / tt if tt > 0 else 0.0
        _axpby(1.0, x, alpha, ph, x)
        _axpby(1.0, x, omega, sh, x)
        rn = math.sqrt(_difference_norm(s, t, omega, r))
        if rn <= rtol * bn:
            return SolveInfo(it, rn / bn, True)
        if omega == 0.0:
            break
    return SolveInfo(it, rn / bn, False)
