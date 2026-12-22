"""Sparse board solves on the card for coupled air or correlations.

The outer conjugate gradient iteration always uses the current double
precision matrix. A symmetric multigrid cycle built from the first matrix
acts as a fixed preconditioner. Optionally, only this cycle uses single
precision. Each later assembly replaces just the changing entries on
the card. Every candidate must pass the ordinary
host residual test before it can affect the board or air.

One BoardSolver belongs to one caller at a time. It owns its stream,
allocator, pinned staging buffer, graph, and every array the graph names.
Correlations can reuse a hierarchy after a matching edit. No model stores
device state and no coupled run receives a previous hierarchy.
"""
from __future__ import annotations

import logging
import weakref
from contextlib import suppress
from typing import Any, NamedTuple

import numpy as np

from fyta.thermal import _compiled_exchange, fem
from fyta.thermal._aggregation import hierarchy

log = logging.getLogger(__name__)

MIN_ROWS = 100_000
_MAX_NNZ = 30_000_000
_MAX_ITERATIONS = 180
_THREADS = 256
_LONG_ROW = 96
# Keep at most the current answer and one previous answer in pinned
# memory. Arrays kept by a caller must never become another solve's scratch.
_PINNED_ANSWER_LIMIT = 32 * 2**20

# Sparse rows normally have only a handful of neighbours. A large footprint
# can also couple a single body to thousands of nodes. Give such a row a
# whole block instead of holding a warp up behind one thread.
_ROW_SOURCE = f"#define THREADS {_THREADS}\n" + r"""
#ifdef SINGLE_ROWS
using Entry = float;
#else
using Entry = double;
#endif
// THREADS comes from _THREADS: every block launch uses that many threads.
static_assert(THREADS % 32 == 0 && THREADS >= 32 && THREADS <= 1024, "THREADS");
template<class Number>
__device__ Number block_sum(Number v) {
    __shared__ Number warp[THREADS / 32];
    for (int s = 16; s; s >>= 1) v += __shfl_down_sync(0xffffffff, v, s);
    if (!(threadIdx.x & 31)) warp[threadIdx.x >> 5] = v;
    __syncthreads();
    v = threadIdx.x < THREADS / 32 ? warp[threadIdx.x] : 0.;
    for (int s = 16; s; s >>= 1) v += __shfl_down_sync(0xffffffff, v, s);
    return v;
}
extern "C" {
__device__ Entry apply(int kind, int i, Entry ax, const Entry* x, const Entry* b,
                        const Entry* d) {
    if (kind == 1) return b[i] - ax;
    if (kind == 2) return b[i] + ax;
    if (kind == 3) return x[i] + d[i] * (b[i] - ax);
    return ax;
}
__global__ void pack(int n, const int* ip, const int* jj, const Entry* values,
                     const int* off, const int* row, const int* len, int* col, Entry* a) {
    int t = threadIdx.x + blockIdx.x * blockDim.x;
    if (t >= n) return;
    int start = ip[row[t]], base = off[t >> 5] + (t & 31);
    for (int k = 0; k < len[t]; ++k) {
        col[base + 32*k] = jj[start + k];
        a[base + 32*k] = values[start + k];
    }
}
__global__ void sliced(int n, const int* __restrict__ off, const int* __restrict__ row,
                       const int* __restrict__ len, const int* __restrict__ col,
                       const Entry* __restrict__ a, const Entry* __restrict__ x,
                       const Entry* b, const Entry* d, Entry* out, int kind) {
    int t = threadIdx.x + blockIdx.x * blockDim.x;
    if (t >= n) return;
    int i = row[t], base = off[t >> 5] + (t & 31), m = len[t];
    Entry ax = 0.;
    #pragma unroll 8
    for (int k = 0; k < m; ++k) ax += a[base + 32*k] * x[col[base + 32*k]];
    out[i] = apply(kind, i, ax, x, b, d);
}
__global__ void rows(int n, const int* ip, const int* col, const Entry* a,
                     const Entry* x, const Entry* b, const Entry* d, Entry* out, int kind) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i >= n || ip[i+1] - ip[i] > LONG_ROW) return;
    Entry ax = 0.;
    for (int k = ip[i]; k < ip[i+1]; ++k) ax += a[k] * x[col[k]];
    out[i] = apply(kind, i, ax, x, b, d);
}
__global__ void wide(const int* which, const int* ip, const int* col, const Entry* a,
                     const Entry* x, const Entry* b, const Entry* d, Entry* out, int kind) {
    int i = which[blockIdx.x];
    Entry ax = 0.;
    for (int k = ip[i] + threadIdx.x; k < ip[i+1]; k += blockDim.x) ax += a[k] * x[col[k]];
    ax = block_sum(ax);
    if (!threadIdx.x) out[i] = apply(kind, i, ax, x, b, d);
}
__global__ void coarse(int n, const Entry* inverse, const Entry* b, Entry* x) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i >= n) return;
    Entry v = 0.;
    for (int j = 0; j < n; ++j) v += inverse[j*n+i] * b[j];
    x[i] = v;
}
__global__ void diagonal(int n, const Entry* b, const Entry* d, Entry* x) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i < n) x[i] = b[i] * d[i];
}
__global__ void direction(int n, double* p, const Entry* z, const double* state) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i < n && !state[4]) p[i] = (double)z[i] + state[1] * p[i];
}
// On the finest grid, reduce r.z as each smoothing correction is written.
// Read the original residual once for both the sweep and the dot product.
__global__ void sweep_dot(int n, const int* ip, const int* col, const Entry* a,
                          const Entry* x, const Entry* d, const double* r,
                          Entry* z, double* out) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    double term = 0.;
    if (i < n) {
        double ri = r[i];
        Entry zi;
        if (ip[i+1] - ip[i] > LONG_ROW) {
            zi = z[i];
        } else {
            Entry ax = 0.;
            for (int k = ip[i]; k < ip[i+1]; ++k) ax += a[k] * x[col[k]];
            zi = x[i] + d[i] * ((Entry)ri - ax);
            z[i] = zi;
        }
        term = ri * (double)zi;
    }
    double v = block_sum(term);
    if (!threadIdx.x) out[blockIdx.x] = v;
}
}
"""

_SOURCE = _ROW_SOURCE + r"""
extern "C" {
__global__ void first_sweep(int n, const double* r, const float* d, float* rhs, float* x) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i >= n) return;
    float v = (float)r[i];
    rhs[i] = v;
    x[i] = v * d[i];
}
__global__ void scatter(int n, const int* slot, const double* values, double* a) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i < n) a[slot[i]] = values[i];
}
// Wide rows are ready before this launch. Every row contributes in its
// ordinary lane, preserving the original block sum and reduction order.
__global__ void product_dot(int n, const int* ip, const int* col, const double* a,
                            const double* p, double* q, double* out) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    double term = 0.;
    if (i < n) {
        double ax = 0.;
        if (ip[i+1] - ip[i] > LONG_ROW) {
            ax = q[i];
        } else {
            for (int k = ip[i]; k < ip[i+1]; ++k) ax += a[k] * p[col[k]];
            q[i] = ax;
        }
        term = p[i] * ax;
    }
    double v = block_sum(term);
    if (!threadIdx.x) out[blockIdx.x] = v;
}
// State holds r.z, beta, alpha, residual squared, status, steps and target squared.
__global__ void reduce_dot(int n, const double* partial, double* state, int kind) {
    double v = 0.;
    for (int i = threadIdx.x; i < n; i += blockDim.x) v += partial[i];
    v = block_sum(v);
    if (threadIdx.x || state[4]) return;
    if (!isfinite(v) || (kind != 2 && !(v > 0.))) {
        state[4] = -1.;
    } else if (kind == 0) {
        state[1] = state[5] ? v / state[0] : 0.;
        state[0] = v;
    } else if (kind == 1) {
        state[2] = state[0] / v;
    } else {
        state[5] += 1.;
        state[3] = v;
        if (v <= state[6]) state[4] = 1.;
    }
}
__global__ void update(int n, double* x, double* r, double* p, const double* q,
                       const double* state, double* out) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    double term = 0.;
    if (i < n && !state[4]) {
        x[i] += state[2] * p[i];
        double value = r[i] - state[2] * q[i];
        r[i] = value;
        term = value * value;
    }
    double v = block_sum(term);
    if (!threadIdx.x) out[blockIdx.x] = v;
}
}
"""


def _upload(cp, a, dtype=None):
    wide = np.flatnonzero(np.diff(a.indptr) > _LONG_ROW).astype(np.int32)
    return (cp.asarray(a.indptr, dtype=cp.int32), cp.asarray(a.indices, dtype=cp.int32),
            cp.asarray(a.data, dtype=dtype), cp.asarray(wide))


def _slots(merged):
    if not len(merged._at):
        # One entry per exposed row, already in CSR order.
        return merged._diag.astype(np.int32)
    return np.unique(np.concatenate((merged._diag, merged._at)).astype(np.int32))


def _slices(ip):
    """Group nearby rows by length. Reserve one slot per lane at each depth."""
    n = len(ip) - 1
    # A byte key permits a stable radix sort. The padding in the last
    # group is discarded alongside the rows handled by wide().
    sizes = np.full(n + (-n % 128), _LONG_ROW + 1, np.uint8)
    sizes[:n] = np.minimum(np.diff(ip), _LONG_ROW + 1)
    groups = np.argsort(sizes.reshape(-1, 128), axis=1, kind="stable").astype(np.int32)
    groups += np.arange(0, n, 128, dtype=np.int32)[:, None]
    order = groups.ravel()
    order = order[sizes[order] <= _LONG_ROW]
    length = sizes[order].astype(np.int32)
    ptr = np.zeros((len(order) + 31) // 32 + 1, np.int32)
    if len(order):
        ptr[1:] = np.maximum.reduceat(length, np.arange(0, len(order), 32))
        np.cumsum(ptr * 32, out=ptr)
    return ptr, order, length


class _Columns(NamedTuple):
    rows: tuple
    long: tuple | None


def _sliced_upload(cp, a, pack, dtype=None):
    """Reserve column-major slices for large, immutable, irregular rows."""
    n = a.shape[0]
    if n < 16_384 or a.nnz < n * 14:
        return _upload(cp, a, dtype)
    ptr, order, length = _slices(a.indptr)
    short = length.sum(dtype=np.int64)
    if not short or ptr[-1] - short > 0.2 * a.nnz:
        return _upload(cp, a, dtype)
    # Transpose on the card. The host only transfers actual CSR entries,
    # even if a slice has padding. Each row keeps its summation order.
    col = cp.empty(int(ptr[-1]), cp.int32)
    data = cp.empty(int(ptr[-1]), dtype=dtype)
    rows = (cp.asarray(ptr), cp.asarray(order), cp.asarray(length), col, data)
    blocks = (len(order) + _THREADS - 1) // _THREADS
    pack((blocks,), (_THREADS,), (np.int32(len(order)), cp.asarray(a.indptr, dtype=cp.int32),
                                  cp.asarray(a.indices, dtype=cp.int32),
                                  cp.asarray(a.data, dtype=dtype), *rows))
    if len(order) == n:
        return _Columns(rows, None)
    # Keep the original wide-row summation tree for the longest rows.
    sizes = np.diff(a.indptr)
    wide = np.flatnonzero(sizes > _LONG_ROW).astype(np.int32)
    tail = a[wide]
    ip = np.zeros(n + 1, np.int32)
    ip[wide + 1] = sizes[wide]
    np.cumsum(ip, out=ip)
    return _Columns(rows, (cp.asarray(ip), cp.asarray(tail.indices, dtype=cp.int32),
                           cp.asarray(tail.data, dtype=dtype), cp.asarray(wide)))


class _System:
    """Capture one double precision PCG iteration including its stopping test."""

    def __init__(self, cp, matrix, slots, *, mixed=False):
        levels, inverse = hierarchy(matrix)
        self.stream = cp.cuda.get_current_stream()
        options = ("--std=c++14", f"-DLONG_ROW={_LONG_ROW}")
        self.module = cp.RawModule(code=_SOURCE, options=options)
        rows = ("rows", "wide", "pack", "sliced", "coarse", "diagonal", "direction",
                "sweep_dot")
        names = (*rows, "scatter", "reduce_dot", "update", "first_sweep", "product_dot")
        self.kernel = {name: self.module.get_function(name) for name in names}
        self.smooth = self.kernel
        dtype = cp.float32 if mixed else cp.float64
        if mixed:
            # Only the approximate inverse runs in single precision. All
            # products with the true equation and CG updates remain double.
            self.cycle_module = cp.RawModule(code=_ROW_SOURCE, options=(*options, "-DSINGLE_ROWS"))
            self.smooth = {name: self.cycle_module.get_function(name) for name in rows}
        self.levels = []
        for a, p, r, d in levels:
            scratch = [cp.empty(len(d), dtype) for _ in range(3)]
            rhs = cp.empty(p.shape[1], dtype)
            pack = self.smooth["pack"]
            if self.levels:
                op = _sliced_upload(cp, a, pack, dtype)
            else:
                # Upload the full equation once. The finest smoother keeps a
                # private copy while later assemblies refresh the equation.
                self.matrix = _upload(cp, a, cp.float64)
                ip, col, values, wide = self.matrix
                op = ip, col, values.astype(dtype), wide
            if mixed:
                # Keep the interpolation unchanged. Raising the relaxation
                # bound of the smoother from 1.35 to 1.70 keeps it below 2.
                d = d * (1.70 / 1.35)
            self.levels.append((op, _upload(cp, p, dtype), _sliced_upload(cp, r, pack, dtype),
                                cp.asarray(d, dtype=dtype), scratch, rhs))
        self.inverse = cp.asarray(inverse.T, dtype=dtype, order="C")
        self.coarse = cp.empty(len(inverse), dtype)
        self.slots = slots
        self._gather = _compiled_exchange.kernels().gather
        self.index = cp.asarray(slots)
        self.values = cp.empty(len(slots), cp.float64)
        pinned = cp.cuda.alloc_pinned_memory(8 * len(slots))
        self.packed = np.frombuffer(pinned, dtype=np.float64, count=len(slots))
        self.n = n = matrix.shape[0]
        self.x, self.r, self.p, self.q = [cp.empty(n, cp.float64) for _ in range(4)]
        self._pin = cp.cuda.alloc_pinned_memory if self.x.nbytes <= _PINNED_ANSWER_LIMIT else None
        self._answers: list[weakref.ReferenceType] = []
        # q is not needed until the current search direction is ready.
        # Reuse it for the single precision cycle's right-hand side.
        self.single_rhs = self.q.view(cp.float32)[:n] if mixed else None
        self.state = cp.empty(7, cp.float64)
        self.partial = cp.empty((n + _THREADS - 1) // _THREADS, cp.float64)
        self.stream.synchronize()
        from fyta.cfd.gpu_loop import board_loop
        self.loop = board_loop(self._iteration, self.state, _MAX_ITERATIONS)
        if self.loop is None:
            self.stream.begin_capture()
            try:
                self._iteration()
            finally:
                self.graph = self.stream.end_capture()

    def _launch(self, name, n, *args, cycle=False):
        blocks = (n + _THREADS - 1) // _THREADS
        kernels = self.smooth if cycle else self.kernel
        kernels[name]((blocks,), (_THREADS,), (np.int32(n), *args))

    def _product(self, matrix, x, out, kind=0, b=None, d=None):
        args = (x, x if b is None else b, x if d is None else d, out, np.int32(kind))
        cycle = out.dtype == np.float32
        values = matrix.rows[-1] if isinstance(matrix, _Columns) else matrix[2]
        if x.dtype != out.dtype or values.dtype != out.dtype:
            raise TypeError("Inconsistent sparse product precision")
        if isinstance(matrix, _Columns):
            self._launch("sliced", len(matrix.rows[1]), *matrix.rows, *args, cycle=cycle)
            if matrix.long is None:
                return
            ip, col, data, wide = matrix.long
        else:
            ip, col, data, wide = matrix
            self._launch("rows", len(out), ip, col, data, *args, cycle=cycle)
        if len(wide):
            kernels = self.smooth if cycle else self.kernel
            kernels["wide"]((len(wide),), (_THREADS,), (wide, ip, col, data, *args))

    def _cycle(self, level, r):
        if level == len(self.levels):
            self._launch("coarse", len(r), self.inverse, r, self.coarse, cycle=True)
            return self.coarse
        a, p, restriction, d, (x, tmp, q), rhs = self.levels[level]
        original = r
        if level == 0 and self.single_rhs is not None:
            self._launch("first_sweep", len(r), r, d, self.single_rhs, x)
            r = self.single_rhs
        else:
            self._launch("diagonal", len(r), r, d, x, cycle=True)
        self._product(a, x, q, 1, r)                     # r - A x
        self._product(restriction, q, rhs)
        correction = self._cycle(level + 1, rhs)
        self._product(p, correction, tmp, 2, x)           # x + P correction
        if level:
            self._product(a, tmp, x, 3, r, d)            # matching Jacobi sweep
        else:
            ip, col, data, wide = a
            if len(wide):
                args = (wide, ip, col, data, tmp, r, d, x, np.int32(3))
                self.smooth["wide"]((len(wide),), (_THREADS,), args)
            self._launch("sweep_dot", self.n, ip, col, data, tmp, d, original,
                         x, self.partial, cycle=True)
        return x

    def _reduce(self, kind):
        args = (np.int32(len(self.partial)), self.partial, self.state, np.int32(kind))
        self.kernel["reduce_dot"]((1,), (_THREADS,), args)

    def _iteration(self):
        z = self._cycle(0, self.r)
        self._reduce(0)
        self._launch("direction", self.n, self.p, z, self.state, cycle=True)
        ip, col, data, wide = self.matrix
        if len(wide):
            args = (wide, ip, col, data, self.p, self.p, self.p, self.q, np.int32(0))
            self.kernel["wide"]((len(wide),), (_THREADS,), args)
        self._launch("product_dot", self.n, ip, col, data, self.p, self.q, self.partial)
        self._reduce(1)
        self._launch("update", self.n, self.x, self.r, self.p, self.q, self.state, self.partial)
        self._reduce(2)

    def replace(self, a, slots):
        """Check graph indices and load every coefficient of an edited model.

        Only the symmetric preconditioner can keep its previous values.
        Leave all captured device pointers intact.
        """
        ip, columns, data, _ = self.matrix
        if (a.shape != (self.n, self.n) or a.dtype != np.float64
                or not a.data.flags.c_contiguous or a.data.size != data.size
                or not np.array_equal(slots, self.slots)
                or not np.array_equal(a.indptr, ip.get())
                or not np.array_equal(a.indices, columns.get())):
            raise ValueError("Edited board matrix pattern changed")
        data.set(a.data)

    def refresh(self, data):
        self._gather(data, self.slots, self.packed)
        self.values.set(self.packed)
        self._launch("scatter", len(self.slots), self.index, self.values, self.matrix[2])

    def _answer(self):
        """Return an independent array. Pinned host memory lets the card
        write it directly, without staging a second copy on the CPU."""
        if self._pin is not None:
            self._answers = [ref for ref in self._answers if ref() is not None]
            if len(self._answers) < 2:
                try:
                    buf = self._pin(self.x.nbytes)
                except Exception:
                    self._pin = None
                else:
                    out = np.frombuffer(buf, np.float64, count=self.n)
                    self.x.get(out=out)
                    self._answers.append(weakref.ref(out))
                    return out
        return self.x.get()

    def solve(self, residual, x0, stop):
        self.state.set(np.array([0., 0., 0., 0., 0., 0., stop * stop]))
        self.p.fill(0.)
        self.r.set(np.ascontiguousarray(residual))
        self.x.set(np.ascontiguousarray(x0))
        if self.loop is not None:
            self.loop.launch()
            state = self.state.get()
        else:
            for _ in range(0, _MAX_ITERATIONS, 3):
                # The graph tests every step and freezes x, r and p
                # immediately. Only the host synchronisation is batched.
                for _ in range(3):
                    self.graph.launch(self.stream)
                state = self.state.get()
                if state[4]:
                    break
        if state[4] != 1.0:
            raise ArithmeticError("GPU board iteration did not converge")
        return self._answer(), int(state[5])


def _fits(matrix, cp) -> bool:
    """Budget both sparse hierarchies before building any of their levels."""
    rows, nnz = matrix.shape[0], matrix.nnz
    if (rows < MIN_ROWS or rows > _MAX_NNZ or not rows <= nnz <= _MAX_NNZ
            or matrix.dtype != np.float64 or matrix.shape[1] != rows):
        return False
    # At most six times the original entries across the hierarchy,
    # a second set of current values, scratch vectors and staging space.
    budget = 112 * nnz + 256 * rows + 16 * 2**20
    free = fem._free_memory_mb()
    if free is not None and budget > 0.35 * free * 2**20:
        return False
    available, _ = cp.cuda.runtime.memGetInfo()
    return budget <= 0.35 * available


class BoardSolver:
    """Fall back to the host for this and all later steps on any failure."""

    def __init__(self, device=None, *, mixed=False):
        self.device = device
        self.mixed = mixed
        self.system: _System | None = None
        self.pattern: object | None = None
        self.stream: Any = None
        self.pool: Any = None
        self.disabled = False
        self.steps = 0
        self._resume = False

    def resume(self):
        """Require a full matrix update on the first nontrivial edited solve."""
        self._resume = True
        self.steps = 0

    def disable(self):
        """Finish outstanding transfers and return this solve's private blocks."""
        self.disabled = True
        if self.pool is not None:
            # A different UI worker may close the model.
            with suppress(Exception):
                from fyta.cfd import gpu
                with gpu._cp.cuda.Device(self.stream.device_id):
                    self._clear()
                return
        self._clear()

    def _clear(self):
        if self.stream is not None:
            # A failed launch can still leave earlier transfers in flight.
            with suppress(Exception):
                self.stream.synchronize()
        # Drop the arrays before trimming the pool. Free blocks can stay
        # allocated on the card after the Python pool has gone away.
        self.system = None
        if self.pool is not None:
            with suppress(Exception):
                self.pool.free_all_blocks()
        self.stream = self.pool = None

    def __del__(self):
        # Normal callers close explicitly, including on cancellation.
        try:
            if self.pool is not None:
                self.disable()
        except Exception:
            pass

    def solve(self, a, b, x0, merged, mv, kernels, rtol, forcing):
        if self.disabled:
            return None
        try:
            return self._solve(a, b, x0, merged, mv, kernels, rtol, forcing)
        except Exception as exc:
            log.debug("Board solve on the graphics card failed", exc_info=True)
            reason = f"{type(exc).__name__}: {exc}"
        # Leave the exception handler first. Its traceback can own arrays,
        # so the warning carries only the message, not the exception.
        log.warning("The board solve failed on the graphics card (%s); using the processor "
                    "for the board for the rest of this run", reason)
        self.disable()
        return None

    def _solve(self, a, b, x0, merged, mv, kernels, rtol, forcing):
        if self.device is not None:
            device = self.device.result()
            self.device = None
            if device != "gpu":
                self.disable()
                return None
        if (merged.pattern is None or not np.shares_memory(a.data, merged._data)
                or x0.dtype != np.float64 or b.dtype != np.float64):
            raise ValueError("No updatable sparse board pattern")
        tight = rtol * float(np.linalg.norm(b))
        residual = fem._residual(a, b, x0, mv, kernels)
        norm = float(np.linalg.norm(residual))
        stop = max(tight, forcing * norm)
        if not (np.isfinite(norm) and np.isfinite(stop) and 0 <= tight <= stop
                and np.isfinite(forcing) and 0 <= forcing < 1):
            raise ArithmeticError("Invalid GPU board residual or tolerance")
        if norm <= stop:
            x = mv.checked_copy(x0) if isinstance(mv, fem._CompiledProduct) else x0.copy()
            return x, norm <= tight

        from fyta.cfd import gpu
        cp = gpu._cp
        if self.stream is None:
            if cp is None or not _fits(a, cp):
                self.disable()
                return None
            self.stream = cp.cuda.Stream(non_blocking=True)
            self.pool = cp.cuda.MemoryPool()
        with self.stream, cp.cuda.using_allocator(self.pool.malloc):
            if self.system is None:
                slots = _slots(merged)
                self.system = _System(cp, a, slots, mixed=self.mixed)
                self.pattern = merged.pattern
            elif self._resume:
                slots = _slots(merged)
                try:
                    self.system.replace(a, slots)
                except ValueError:
                    # Another pattern after all: build this matrix's own levels.
                    self.system = None
                    self.system = _System(cp, a, slots, mixed=self.mixed)
                self.pattern = merged.pattern
                self._resume = False
            elif self.pattern is not merged.pattern:
                raise ValueError("Board matrix pattern changed")
            else:
                self.system.refresh(a.data)

            # Recursive residuals can drift. Only accept the answer against
            # the actual CSR matrix, with one restart for rounding errors.
            x = x0
            for _ in range(2):
                x, steps = self.system.solve(residual, x, stop * 0.99999)
                self.steps += steps
                residual = fem._residual(a, b, x, mv, kernels)
                norm = float(np.linalg.norm(residual))
                if np.isfinite(norm) and norm <= stop:
                    return x, norm <= tight
                if not np.isfinite(norm):
                    break
            raise ArithmeticError("GPU board residual above tolerance")
