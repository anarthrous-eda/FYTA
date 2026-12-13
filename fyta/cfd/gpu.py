"""The solved air's linear solves on an NVIDIA graphics card (CuPy), the
same methods as :mod:`fyta.cfd.linsolve`: conjugate gradients and BiCGStab
on the 7-point stencil ``A (7, n0, n1, n2)``, preconditioned by the additive
correction multigrid with red-black Gauss-Seidel.

Optional: :func:`available` says whether CuPy and a card are there; without
them nothing here is imported. ``fv3d.solve(device="gpu")`` assembles each
equation on the processor as before, copies the matrix to the card, solves
there and copies the answer back: the assembly stays where it is checked,
the solves (most of an iteration) move.

Each kernel is one thread per cell, written once in CUDA C for single and
double precision. Dot products are summed in double.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

_cp: Any = None
#: Why the card is not used (CuPy missing, no driver, ...), once found.
_why_not: str | None = None
_KERNELS: dict[str, Any] = {}
#: The coarsest multigrid level's cells at most (as the processor's).
COARSEST = 512
#: The coarsest grid is smoothed in one launch (one block) up to this size.
COARSE_ONE_LAUNCH = 8192
BLOCK = 256


def available() -> bool:
    """Whether CuPy imports and sees a CUDA card."""
    global _cp
    if _cp is not None:
        return True
    try:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            import cupy
        if cupy.cuda.runtime.getDeviceCount() < 1:
            return False
    except Exception as exc:  # noqa: BLE001 - no CuPy, no driver, no card: the processor
        global _why_not
        if _why_not is None:
            _why_not = f"{type(exc).__name__}: {exc}"
            logging.getLogger(__name__).info("No graphics card for solved air (%s)", _why_not)
        return False
    _cp = cupy
    return True


def device_name() -> str:
    """The card's own name (e.g. "NVIDIA GeForce RTX 5080"), "" if unknown."""
    if not available():
        return ""
    try:
        name = _cp.cuda.runtime.getDeviceProperties(_cp.cuda.Device().id)["name"]
    except Exception:  # noqa: BLE001 - only a label
        return ""
    return name.decode(errors="replace") if isinstance(name, bytes) else str(name)


_SRC = r"""
#define IDX(i, j, k) (((long long)(i) * n1 + (j)) * n2 + (k))
extern "C" {

__global__ void residual_T(const T* A, const T* x, const T* b, T* out,
                           int n0, int n1, int n2, int mode) {
    long long c = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long n = (long long)n0 * n1 * n2;
    if (c >= n) return;
    int k = c % n2; int j = (c / n2) % n1; int i = c / ((long long)n1 * n2);
    double s = (double)A[c] * x[c];
    if (i > 0)      s -= (double)A[1 * n + c] * x[IDX(i - 1, j, k)];
    if (i < n0 - 1) s -= (double)A[2 * n + c] * x[IDX(i + 1, j, k)];
    if (j > 0)      s -= (double)A[3 * n + c] * x[IDX(i, j - 1, k)];
    if (j < n1 - 1) s -= (double)A[4 * n + c] * x[IDX(i, j + 1, k)];
    if (k > 0)      s -= (double)A[5 * n + c] * x[IDX(i, j, k - 1)];
    if (k < n2 - 1) s -= (double)A[6 * n + c] * x[IDX(i, j, k + 1)];
    out[c] = mode ? (T)(b[c] - s) : (T)s;      // mode 1: b - A x; 0: A x
}

__global__ void rbgs_T(const T* A, const T* b, T* x, int n0, int n1, int n2, int colour) {
    long long c = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long n = (long long)n0 * n1 * n2;
    if (c >= n) return;
    int k = c % n2; int j = (c / n2) % n1; int i = c / ((long long)n1 * n2);
    if ((i + j + k + colour) & 1) return;
    double ap = A[c];
    if (ap == 0.0) return;
    double s = b[c];
    if (i > 0)      s += (double)A[1 * n + c] * x[IDX(i - 1, j, k)];
    if (i < n0 - 1) s += (double)A[2 * n + c] * x[IDX(i + 1, j, k)];
    if (j > 0)      s += (double)A[3 * n + c] * x[IDX(i, j - 1, k)];
    if (j < n1 - 1) s += (double)A[4 * n + c] * x[IDX(i, j + 1, k)];
    if (k > 0)      s += (double)A[5 * n + c] * x[IDX(i, j, k - 1)];
    if (k < n2 - 1) s += (double)A[6 * n + c] * x[IDX(i, j, k + 1)];
    x[c] = (T)(s / ap);
}

// The coarsest grid's smoothing in one launch, one block: *sweeps* red-black
// sweeps forward (red then black) then as many backward (black then red),
// each thread taking every blockDim-th cell, the block waiting for itself
// between colours. The same updates as rbgs_T launched sweep by sweep (a
// colour's cells read only the other colour's), without 4 x sweeps launches.
__global__ void coarse_rbgs_T(const T* A, const T* b, T* x, int n0, int n1, int n2,
                              int sweeps) {
    long long n = (long long)n0 * n1 * n2;
    for (int s = 0; s < 2 * sweeps; ++s) {
        for (int half = 0; half < 2; ++half) {
            int colour = s < sweeps ? half : 1 - half;
            for (long long c = threadIdx.x; c < n; c += blockDim.x) {
                int k = c % n2; int j = (c / n2) % n1; int i = c / ((long long)n1 * n2);
                if ((i + j + k + colour) & 1) continue;
                double ap = A[c];
                if (ap == 0.0) continue;
                double v = b[c];
                if (i > 0)      v += (double)A[1 * n + c] * x[IDX(i - 1, j, k)];
                if (i < n0 - 1) v += (double)A[2 * n + c] * x[IDX(i + 1, j, k)];
                if (j > 0)      v += (double)A[3 * n + c] * x[IDX(i, j - 1, k)];
                if (j < n1 - 1) v += (double)A[4 * n + c] * x[IDX(i, j + 1, k)];
                if (k > 0)      v += (double)A[5 * n + c] * x[IDX(i, j, k - 1)];
                if (k < n2 - 1) v += (double)A[6 * n + c] * x[IDX(i, j, k + 1)];
                x[c] = (T)(v / ap);
            }
            __syncthreads();
        }
    }
}

// Ac = R A P over 2 x 2 x 2 blocks, one thread per coarse cell (a gather:
// every coarse coefficient comes from its own block's fine rows).
__global__ void coarsen_T(const T* A, T* Ac, int n0, int n1, int n2,
                          int m0, int m1, int m2) {
    long long C = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long nc = (long long)m0 * m1 * m2;
    if (C >= nc) return;
    int K = C % m2; int J = (C / m2) % m1; int I = C / ((long long)m1 * m2);
    long long n = (long long)n0 * n1 * n2;
    double a[7] = {0, 0, 0, 0, 0, 0, 0};
    for (int i = 2 * I; i < 2 * I + 2 && i < n0; ++i)
    for (int j = 2 * J; j < 2 * J + 2 && j < n1; ++j)
    for (int k = 2 * K; k < 2 * K + 2 && k < n2; ++k) {
        long long c = IDX(i, j, k);
        a[0] += A[c];
        if (i > 0)      { if ((i - 1) / 2 == I) a[0] -= A[1 * n + c]; else a[1] += A[1 * n + c]; }
        if (i < n0 - 1) { if ((i + 1) / 2 == I) a[0] -= A[2 * n + c]; else a[2] += A[2 * n + c]; }
        if (j > 0)      { if ((j - 1) / 2 == J) a[0] -= A[3 * n + c]; else a[3] += A[3 * n + c]; }
        if (j < n1 - 1) { if ((j + 1) / 2 == J) a[0] -= A[4 * n + c]; else a[4] += A[4 * n + c]; }
        if (k > 0)      { if ((k - 1) / 2 == K) a[0] -= A[5 * n + c]; else a[5] += A[5 * n + c]; }
        if (k < n2 - 1) { if ((k + 1) / 2 == K) a[0] -= A[6 * n + c]; else a[6] += A[6 * n + c]; }
    }
    if (a[0] <= 1e-300) {          // a decoupled block: its correction 0
        a[0] = 1.0;
        for (int m = 1; m < 7; ++m) a[m] = 0.0;
    }
    for (int m = 0; m < 7; ++m) Ac[m * nc + C] = (T)a[m];
}

__global__ void restrict_T(const T* r, T* rc, int n0, int n1, int n2,
                           int m0, int m1, int m2) {
    long long C = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (C >= (long long)m0 * m1 * m2) return;
    int K = C % m2; int J = (C / m2) % m1; int I = C / ((long long)m1 * m2);
    double s = 0.0;
    for (int i = 2 * I; i < 2 * I + 2 && i < n0; ++i)
    for (int j = 2 * J; j < 2 * J + 2 && j < n1; ++j)
    for (int k = 2 * K; k < 2 * K + 2 && k < n2; ++k) s += r[IDX(i, j, k)];
    rc[C] = (T)s;
}

__global__ void prolong_T(const T* xc, T* x, int n0, int n1, int n2, int m1, int m2) {
    long long c = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= (long long)n0 * n1 * n2) return;
    int k = c % n2; int j = (c / n2) % n1; int i = c / ((long long)n1 * n2);
    x[c] += xc[((long long)(i / 2) * m1 + j / 2) * m2 + k / 2];
}
}
"""


def _kernel(name: str, dtype) -> Any:
    tname = "float" if dtype == np.float32 else "double"
    key = f"{name}_{tname}"
    if key not in _KERNELS:
        src = _SRC.replace("_T(", f"_{tname}(").replace("const T*", f"const {tname}*") \
            .replace("T* ", f"{tname}* ").replace("(T)", f"({tname})")
        mod = _cp.RawModule(code=src, options=("--std=c++14",))
        for n in ("residual", "rbgs", "coarse_rbgs", "coarsen", "restrict", "prolong"):
            _KERNELS[f"{n}_{tname}"] = mod.get_function(f"{n}_{tname}")
    return _KERNELS[key]


def _grid(n: int) -> tuple[tuple[int], tuple[int]]:
    return ((n + BLOCK - 1) // BLOCK,), (BLOCK,)


def _residual(A, x, b, out, mode: int = 1) -> None:
    n0, n1, n2 = x.shape
    g, blk = _grid(x.size)
    _kernel("residual", x.dtype)(g, blk, (A, x, b if b is not None else x, out,
                                          np.int32(n0), np.int32(n1), np.int32(n2),
                                          np.int32(mode)))


def _dot(a, b) -> float:
    return float(_cp.sum(a * b, dtype=_cp.float64))


@dataclass
class GpuMultigrid:
    levels: list[Any]
    nu1: int = 2
    nu2: int = 2
    coarse_sweeps: int = 60

    @classmethod
    def build(cls, A) -> GpuMultigrid:
        levels = [A]
        while True:
            n = levels[-1].shape[1:]
            if n[0] * n[1] * n[2] <= COARSEST or max(n) <= 2:
                break
            nc = tuple((m + 1) // 2 for m in n)
            Ac = _cp.empty((7, *nc), dtype=A.dtype)
            g, blk = _grid(int(np.prod(nc)))
            _kernel("coarsen", A.dtype)(g, blk, (levels[-1], Ac, *(np.int32(v) for v in n),
                                                  *(np.int32(v) for v in nc)))
            levels.append(Ac)
        return cls(levels)

    def _smooth(self, A, b, x, sweeps: int, forward: bool) -> None:
        n0, n1, n2 = x.shape
        g, blk = _grid(x.size)
        k = _kernel("rbgs", x.dtype)
        order = (0, 1) if forward else (1, 0)
        for _ in range(sweeps):
            for c in order:
                k(g, blk, (A, b, x, np.int32(n0), np.int32(n1), np.int32(n2), np.int32(c)))

    def vcycle(self, b, level: int = 0):
        A = self.levels[level]
        x = _cp.zeros_like(b)
        if level == len(self.levels) - 1:
            if x.size <= COARSE_ONE_LAUNCH:
                n0, n1, n2 = x.shape
                _kernel("coarse_rbgs", x.dtype)((1,), (BLOCK,), (
                    A, b, x, np.int32(n0), np.int32(n1), np.int32(n2),
                    np.int32(self.coarse_sweeps)))
            else:                       # (a grid too small to coarsen at all)
                self._smooth(A, b, x, self.coarse_sweeps, True)
                self._smooth(A, b, x, self.coarse_sweeps, False)
            return x
        self._smooth(A, b, x, self.nu1, True)
        r = _cp.empty_like(b)
        _residual(A, x, b, r)
        nc = self.levels[level + 1].shape[1:]
        rc = _cp.empty(nc, dtype=b.dtype)
        g, blk = _grid(int(np.prod(nc)))
        _kernel("restrict", b.dtype)(g, blk, (r, rc, *(np.int32(v) for v in b.shape),
                                              *(np.int32(v) for v in nc)))
        xc = self.vcycle(rc, level + 1)
        g, blk = _grid(x.size)
        _kernel("prolong", b.dtype)(g, blk, (xc, x, *(np.int32(v) for v in x.shape),
                                             np.int32(nc[1]), np.int32(nc[2])))
        self._smooth(A, b, x, self.nu2, False)
        return x


def pcg(A, b, x, mg: GpuMultigrid | None = None, *, rtol: float = 1e-2,
        maxiter: int = 200) -> int:
    """As :func:`fyta.cfd.linsolve.pcg`, on device arrays, in place on *x*.
    Returns the iterations."""
    mg = mg or GpuMultigrid.build(A)
    r = _cp.empty_like(b)
    _residual(A, x, b, r)
    rn = math.sqrt(_dot(r, r))
    bn = rn or 1.0
    if rn <= rtol * bn:
        return 0
    z = mg.vcycle(r)
    p = z.copy()
    rz = _dot(r, z)
    q = _cp.empty_like(b)
    for it in range(1, maxiter + 1):
        _residual(A, p, None, q, mode=0)
        pq = _dot(p, q)
        if pq == 0.0:
            return it
        a = rz / pq
        x += a * p
        r -= a * q
        rn = math.sqrt(_dot(r, r))
        if rn <= rtol * bn:
            return it
        z = mg.vcycle(r)
        rz_new = _dot(r, z)
        p *= rz_new / rz
        p += z
        rz = rz_new
    return maxiter


def bicgstab(A, b, x, mg: GpuMultigrid | None = None, *, rtol: float = 1e-2,
             maxiter: int = 200) -> int:
    """As :func:`fyta.cfd.linsolve.bicgstab`, on device arrays, in place on
    *x*; Jacobi-preconditioned when *mg* is None. Returns the iterations."""
    if mg is None:
        d = A[0]
        dinv = _cp.where(d != 0, 1.0 / _cp.where(d != 0, d, 1.0), 0.0).astype(b.dtype)

        def prec(v):
            return dinv * v
    else:
        prec = mg.vcycle
    r = _cp.empty_like(b)
    _residual(A, x, b, r)
    rn = math.sqrt(_dot(r, r))
    bn = rn or 1.0
    if rn <= rtol * bn:
        return 0
    r0 = r.copy()
    rho = alpha = omega = 1.0
    v = _cp.zeros_like(b)
    p = _cp.zeros_like(b)
    t = _cp.empty_like(b)
    for it in range(1, maxiter + 1):
        rho_new = _dot(r0, r)
        if rho_new == 0.0:
            return it
        beta = (rho_new / rho) * (alpha / omega) if it > 1 else 0.0
        rho = rho_new
        p = r + beta * (p - omega * v)
        ph = prec(p)
        _residual(A, ph, None, v, mode=0)
        r0v = _dot(r0, v)
        if r0v == 0.0:
            return it
        alpha = rho / r0v
        s = r - alpha * v
        sn = math.sqrt(_dot(s, s))
        if sn <= rtol * bn:
            x += alpha * ph
            return it
        sh = prec(s)
        _residual(A, sh, None, t, mode=0)
        tt = _dot(t, t)
        omega = _dot(t, s) / tt if tt > 0 else 0.0
        x += alpha * ph + omega * sh
        r = s - omega * t
        rn = math.sqrt(_dot(r, r))
        if rn <= rtol * bn:
            return it
        if omega == 0.0:
            return it
    return maxiter


def to_device(a: np.ndarray):
    return _cp.asarray(a)


def to_host(a) -> np.ndarray:
    return _cp.asnumpy(a)
