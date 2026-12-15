"""The solved air's linear solves on an NVIDIA graphics card (CuPy), the
same methods as :mod:`fyta.cfd.linsolve`: conjugate gradients and BiCGStab
on the 7-point stencil ``A (7, n0, n1, n2)``, preconditioned by the additive
correction multigrid with red-black Gauss-Seidel.

Optional: :func:`available` says whether CuPy sees a card. The full iteration
in :mod:`fyta.cfd.gpu_fv3d` builds these matrices on the device.

Each kernel is one thread per cell, written once in CUDA C for single and
double precision. Dot products are summed in double.
"""
from __future__ import annotations

import logging
import math
import weakref
from dataclasses import InitVar, dataclass
from typing import Any

import numpy as np

_cp: Any = None
#: Why the card is not used (CuPy missing, no driver, ...), once found.
_why_not: str | None = None
_KERNELS: dict[str, Any] = {}
#: The coarsest multigrid level's cells at most (as the processor's).
COARSEST = 512
BLOCK = 256
_NULL = np.uint64(0)  # absent state or product buffer in CUDA kernels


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


# A three-dimensional launch lets the device recover i, j, k without
# 64-bit division. The x lanes run through contiguous k values in memory.
_STENCIL = r"""
__device__ __forceinline__ bool cell(int n0, int n1, int n2,
                                     int& i, int& j, int& k, long long& c) {
    if (gridDim.y == 1 && gridDim.z == 1 && blockDim.y == 1 && blockDim.z == 1) {
        c = (long long)blockIdx.x * blockDim.x + threadIdx.x;
        if (c >= (long long)n0 * n1 * n2) return false;
        k = c % n2;
        j = (c / n2) % n1;
        i = c / ((long long)n1 * n2);
    } else {
        i = blockIdx.x * blockDim.z + threadIdx.z;
        j = blockIdx.y * blockDim.y + threadIdx.y;
        k = blockIdx.z * blockDim.x + threadIdx.x;
        if (i >= n0 || j >= n1 || k >= n2) return false;
        c = ((long long)i * n1 + j) * n2 + k;
    }
    return true;
}
"""


def _stencil(shape, threads: int = BLOCK):
    i, j, k = shape
    x = min(threads, k)
    y = min(threads // x, j)
    z = min(64, threads // (x * y), i)
    grid = ((i + z - 1) // z, (j + y - 1) // y, (k + x - 1) // x)
    if grid[1] > 65535 or grid[2] > 65535:
        return _grid(i * j * k)
    return grid, (x, y, z)


_SRC = _STENCIL + r"""
#define IDX(i, j, k) (((long long)(i) * n1 + (j)) * n2 + (k))
extern "C" {

// Per-equation state, reset from the initial residual on EVERY solve. A
// negative result means "keep going". Once the Krylov tests set result,
// later steps in the queue may compute scratch values but never change x.
struct State {
    double result, threshold, step, rho, alpha, beta, omega, half;
};

// A single-precision row that needs a double sum still rounds to float.
// Reuse a double reciprocal on the last grid and in PCG. Elsewhere
// refine a float reciprocal in double. Uncertain cases use division.
__device__ __forceinline__ T smooth_divide(double sum, double diagonal,
                                          bool cached = false, double inverse = 0.0) {
    if (sizeof(T) == 4) {
        double inv = cached ? inverse : (double)__frcp_rn((float)diagonal);
        double first = __dmul_rn(sum, inv);
        double q = first;
        if (!cached) q = __fma_rn(__fma_rn(-diagonal, first, sum), inv, first);
        // A normal float drops 29 low fraction bits. Near their midpoint
        // use direct division. The cached product is within four double
        // ulps. Refinement squares the float reciprocal's relative error
        // (at most 2^-22 even if subnormal), so 1024 ulps cover roundoff.
        constexpr unsigned midpoint = 1u << (52 - 23 - 1);
        unsigned guard = cached ? 4 : 1024;
        unsigned tail = __double2loint(q) & (2 * midpoint - 1);
        // The high word without the sign bit is ordered by magnitude.
        // Accept [2^-126, infinity), excluding infinity and NaNs.
        constexpr unsigned min_normal = 0x38100000u;
        constexpr unsigned infinity = 0x7ff00000u;
        unsigned hi = __double2hiint(q) & 0x7fffffffu;
        unsigned lo = __double2loint(q);
        bool normal = hi - min_normal < infinity - min_normal;
        if (tail - (midpoint - guard) > 2 * guard &&
            (normal || (cached && (hi | lo) == 0))) return (T)q;
        if (!cached && sum == 0.0 && isfinite(first)) return (T)first;
    }
    if (sizeof(T) == 8 && cached) {
        // Keep both magnitudes in [2^-400, 2^400) so no intermediate
        // overflows or underflows. The reciprocal and both FMAs must
        // round to nearest. See docs/perf-gpu.md for the midpoint bound.
        constexpr unsigned low = (1023u - 400u) << 20;
        constexpr unsigned span = 800u << 20;
        unsigned top = __double2hiint(sum) & 0x7fffffffu;
        unsigned den = __double2hiint(diagonal) & 0x7fffffffu;
        bool zero = (top | __double2loint(sum)) == 0;
        if (den - low < span && (zero || top - low < span)) {
            double q = __dmul_rn(sum, inverse);
            if (zero) return q;  // preserve signed zero
            return __fma_rn(__fma_rn(-diagonal, q, sum), inverse, q);
        }
    }
    return (T)(sum / diagonal);
}

// Up to six neighbours plus the diagonal and right-hand side.
// Accumulate a leading float and its lost bits. Accept a candidate
// only if the original double row must round to it. See docs/perf-gpu.md.
// All operations requiring separate rounding use explicit intrinsics.
struct ShortSum {
    bool empty = true;
    float leading, rest, peak;
    __device__ __forceinline__ ShortSum(float first) :
        leading(first), rest(0.0f), peak(fabsf(first)) {}
    // Multiplying two finite floats is exact in double. The FMA recovers
    // its low bits for the single-precision check.
    __device__ __forceinline__ ShortSum(float a, float b) :
        empty(a == 0.0f || b == 0.0f), leading(__fmul_rn(a, b)),
        rest(__fmaf_rn(a, b, -leading)), peak(fabsf(leading)) {}
    // Combine independent face pairs on the last grid. FastTwoSum
    // recovers the rounding error of the addition. Keep the largest
    // intermediate magnitude from both parts for the final check.
    // See docs/perf-gpu.md for the bound relative to the original row.
    __device__ __forceinline__ void merge(const ShortSum& other) {
        bool larger = fabsf(leading) >= fabsf(other.leading);
        float hi = larger ? leading : other.leading;
        float lo = larger ? other.leading : leading;
        leading = __fadd_rn(leading, other.leading);
        float error = __fadd_rn(__fsub_rn(hi, leading), lo);
        rest = __fadd_rn(__fadd_rn(rest, other.rest), error);
        peak = fmaxf(fabsf(leading), fmaxf(peak, other.peak));
        empty &= other.empty;
    }
    __device__ __forceinline__ void term(float a, float b) {
        empty &= a == 0.0f || b == 0.0f;
        float s = leading;
        float t = __fmaf_rn(a, b, s);
        // TwoSum gives s - t = d + corr. Adding a*b to d by FMA
        // captures the error of the first FMA to nearly full precision.
        float d = __fsub_rn(s, t);
        bool larger = fabsf(s) >= fabsf(t);
        float hi = larger ? s : -t;
        float lo = larger ? -t : s;
        float corr = __fadd_rn(__fsub_rn(hi, d), lo);
        float tail = __fmaf_rn(a, b, d);
        rest = __fadd_rn(rest, __fadd_rn(tail, corr));
        peak = fmaxf(peak, fabsf(t));
        leading = t;
    }
    // An absent face adds negative zero, preserving either zero sign.
    __device__ __forceinline__ void subtract(T weight, const T* x, long long index, bool present) {
        term(present ? -weight : -1.0f, present ? x[index] : 0.0f);
    }
    __device__ __forceinline__ bool result(float diagonal, float& value) const {
        if (empty && leading == 0.0f && isfinite(diagonal) && diagonal != 0.0f) {
            // Every product is exactly signed zero, so the float FMA
            // trajectory has the same zero sign as the double one.
            value = __fmul_rn(leading, diagonal);
            return true;
        }
        return proposal(diagonal, __frcp_rn(diagonal), value);
    }
    // The final grid reuses a reciprocal over all sweeps. It enters
    // here directly so an uncertain result, including any zero, always
    // goes through the double row in its original order.
    __device__ __forceinline__ bool proposal(float diagonal, float inv, float& value) const {
        // The reciprocal is only a proposal. Check the actual
        // candidate against both rounding boundaries in numerator units.
        float first = __fmul_rn(leading, inv);
        float update = __fadd_rn(__fmaf_rn(-first, diagonal, leading), rest);
        float q = __fmaf_rn(update, inv, first);
        float residual = __fadd_rn(__fmaf_rn(-q, diagonal, leading), rest);
        unsigned bits = __float_as_uint(fabsf(q));
        unsigned power = bits >> 23;
        unsigned loss = 24 + ((bits & 0x7fffffu) == 0u);
        float half = __uint_as_float((power - loss) << 23);
        float width = __fmul_rd(half, fabsf(diagonal));
        // 256 u^2 * peak, with u = 2^-24. Use the smaller
        // midpoint distance at powers of two.
        float safe = __fmaf_rd(-9.094947017729282e-13f, peak, width);
        value = q;
        // [2^-48, 2^80) leaves room for intermediate values and
        // accounts for subnormals flushed to zero by some CUDA builds.
        return peak >= 3.552713678800501e-15f && peak < 1.2089258196146292e24f &&
               power > 25 && power < 255 && isfinite(diagonal) &&
               __fmul_ru(fabsf(residual), 1.0000002384185791f) < safe;
    }
};

// Every cycle starts from zero. The same update can start the first
// red sweep while producing the right-hand side. Keep its zero products
// to preserve signed zeros and the handling of non-finite inputs.
__device__ __forceinline__ double row_sum(
    const T* A, const T* x, T rhs, long long c, int i, int j, int k,
    int n0, int n1, int n2, bool zero) {
    long long n = (long long)n0 * n1 * n2;
    double s = rhs;
    if (i > 0)      s += (double)A[1 * n + c] * (zero ? 0.0 : x[IDX(i - 1, j, k)]);
    if (i < n0 - 1) s += (double)A[2 * n + c] * (zero ? 0.0 : x[IDX(i + 1, j, k)]);
    if (j > 0)      s += (double)A[3 * n + c] * (zero ? 0.0 : x[IDX(i, j - 1, k)]);
    if (j < n1 - 1) s += (double)A[4 * n + c] * (zero ? 0.0 : x[IDX(i, j + 1, k)]);
    if (k > 0)      s += (double)A[5 * n + c] * (zero ? 0.0 : x[IDX(i, j, k - 1)]);
    if (k < n2 - 1) s += (double)A[6 * n + c] * (zero ? 0.0 : x[IDX(i, j, k + 1)]);
    return s;
}

__device__ __forceinline__ T first_red(const T* A, T rhs, long long c, int i, int j, int k,
                                       int n0, int n1, int n2, const State* state) {
    if (state && (state->result >= 0 || state->half)) return (T)0;
    double ap = A[c];
    if (ap == 0.0) return (T)0;
    if (sizeof(T) == 4) {
        long long n = (long long)n0 * n1 * n2;
        // Products by zero can only change a sign or propagate a
        // non-finite operand. Keep them in their original order.
        float zero = 0.0f;
        float sum = rhs;
        if (i > 0) sum = __fmaf_rn(A[1 * n + c], zero, sum);
        if (i < n0 - 1) sum = __fmaf_rn(A[2 * n + c], zero, sum);
        if (j > 0) sum = __fmaf_rn(A[3 * n + c], zero, sum);
        if (j < n1 - 1) sum = __fmaf_rn(A[4 * n + c], zero, sum);
        if (k > 0) sum = __fmaf_rn(A[5 * n + c], zero, sum);
        if (k < n2 - 1) sum = __fmaf_rn(A[6 * n + c], zero, sum);
        // A ratio of two floats with a normal result stays more
        // than 2^-48 from the nearest midpoint after scaling into
        // [1, 2). A double division rounds by at most 2^-53 relative.
        // See docs/perf-gpu.md. Leave the extremes on the old path.
        float candidate = __fdiv_rn(sum, A[c]);
        unsigned bits = __float_as_uint(candidate) & 0x7fffffffu;
        bool normal = bits - 0x00800001u < 0x7f800000u - 0x00800001u;
        if (normal || (sum == 0.0f && isfinite(A[c]))) return candidate;
    }
    return smooth_divide(row_sum(A, nullptr, rhs, c, i, j, k, n0, n1, n2, true), ap);
}

__global__ void initialise_T(const T* A, const T* b, T* x, int n0, int n1, int n2,
                              const State* state) {
    int i, j, k; long long c;
    if (!cell(n0, n1, (n2 + 1) / 2, i, j, k, c)) return;
    k = 2 * k + ((i + j) & 1);
    if ((k ^ 1) < n2) x[IDX(i, j, k ^ 1)] = 0;
    if (k >= n2) return;
    c = IDX(i, j, k);
    x[c] = first_red(A, b[c], c, i, j, k, n0, n1, n2, state);
}

__global__ void inverse_T(const T* A, double* inverse, long long n) {
    long long c = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (c < n) inverse[c] = A[c] ? __ddiv_rn(1.0, (double)A[c]) : 0.0;
}

__device__ __forceinline__ double apply_row(const T* A, const T* x,
    int n0, int n1, int n2, int i, int j, int k, long long c) {
    long long n = (long long)n0 * n1 * n2;
    double s = (double)A[c] * x[c];
    if (i > 0)      s -= (double)A[1 * n + c] * x[IDX(i - 1, j, k)];
    if (i < n0 - 1) s -= (double)A[2 * n + c] * x[IDX(i + 1, j, k)];
    if (j > 0)      s -= (double)A[3 * n + c] * x[IDX(i, j - 1, k)];
    if (j < n1 - 1) s -= (double)A[4 * n + c] * x[IDX(i, j + 1, k)];
    if (k > 0)      s -= (double)A[5 * n + c] * x[IDX(i, j, k - 1)];
    if (k < n2 - 1) s -= (double)A[6 * n + c] * x[IDX(i, j, k + 1)];
    return s;
}

// Propose A x or b - A x in the original order.
__device__ __forceinline__ bool propose_row(const T* A, const T* x, const T* b,
    long long n, long long c, long long plane, long long offset, int k, int n2, T& value) {
    ShortSum dot(A[c], x[c]);
    dot.subtract(A[1 * n + c], x, c - plane, c >= plane);
    dot.subtract(A[2 * n + c], x, c + plane, c < n - plane);
    dot.subtract(A[3 * n + c], x, c - n2, offset >= n2);
    dot.subtract(A[4 * n + c], x, c + n2, offset < plane - n2);
    dot.subtract(A[5 * n + c], x, c - 1, k > 0);
    dot.subtract(A[6 * n + c], x, c + 1, k < n2 - 1);
    float before = dot.leading;
    if (b) dot.term(-1.0f, b[c]);
    float proposal;
    if (!dot.result(1.0f, proposal)) return false;
    // For an all-zero row keep the original subtraction order
    // to preserve its sign. Opposite signs otherwise round alike.
    value = b ? (proposal == 0 ? __fsub_rn(b[c], before) : -proposal) : proposal;
    return true;
}

// A difficult cancellation in one row would otherwise make the whole
// warp wait for a double stencil. Collect such rows within each block
// so a few warps can redo them. The order of this list cannot affect
// the answer. Every row writes its own result and the reduction still
// reads those results in the original order.
__global__ void compact_rows_T(const T* A, const T* x, const T* b, T* out, T* product,
                          int n0, int n1, int n2) {
    extern __shared__ int retry[];  // one slot per thread
    __shared__ int count;
    int thread = threadIdx.x;
    if (thread == 0) count = 0;
    __syncthreads();
    int plane = n1 * n2, n = n0 * plane;
    int c = blockIdx.x * blockDim.x + thread;
    T value;
    if (c < n) {
        if (propose_row(A, x, b, n, c, plane, c % plane, c % n2, n2, value)) {
            out[c] = value;
            if (product) product[c] = (b ? value : x[c]) * value;
        } else {
            retry[atomicAdd(&count, 1)] = c;
        }
    }
    __syncthreads();
    if (thread >= count) return;
    c = retry[thread];
    double s = apply_row(A, x, n0, n1, n2, c / plane, (c / n2) % n1, c % n2, c);
    value = b ? (T)(b[c] - s) : (T)s;
    out[c] = value;
    if (product) product[c] = (b ? value : x[c]) * value;
}

__global__ void residual_T(const T* A, const T* x, const T* b, T* out,
                           int n0, int n1, int n2, int mode, T* product) {
    int i, j, k; long long c;
    if (!cell(n0, n1, n2, i, j, k, c)) return;
    double s = apply_row(A, x, n0, n1, n2, i, j, k, c);
    T value = mode ? (T)(b[c] - s) : (T)s;  // mode 1: b - A x; 0: A x
    out[c] = value;
    // PCG needs p * (A p), and initialisation needs r * r. Round
    // the stencil to T before either product, as in the separate pass.
    if (product) product[c] = (mode ? value : x[c]) * value;
}

__device__ __forceinline__ void colour_step(
    const T* A, const T* b, T* x, int n0, int n1, int n2, int colour,
    const State* state, const double* inverse, bool cached) {
    if (state && (state->result >= 0 || state->half)) return;
    int i, j, k; long long c;
    if (!cell(n0, n1, (n2 + 1) / 2, i, j, k, c)) return;
    // Each lane updates exactly one point of the selected checkerboard colour.
    k = 2 * k + ((i + j + colour) & 1);
    if (k >= n2) return;
    c = IDX(i, j, k);
    T ap = A[c];
    if (ap == 0) return;
    if (sizeof(T) == 4) {
        long long n = (long long)n0 * n1 * n2;
        ShortSum dot(b[c]);
        if (i > 0) dot.term(A[1 * n + c], x[IDX(i - 1, j, k)]);
        if (i < n0 - 1) dot.term(A[2 * n + c], x[IDX(i + 1, j, k)]);
        if (j > 0) dot.term(A[3 * n + c], x[IDX(i, j - 1, k)]);
        if (j < n1 - 1) dot.term(A[4 * n + c], x[IDX(i, j + 1, k)]);
        if (k > 0) dot.term(A[5 * n + c], x[IDX(i, j, k - 1)]);
        if (k < n2 - 1) dot.term(A[6 * n + c], x[IDX(i, j, k + 1)]);
        float value;
        if (dot.result(A[c], value)) {
            x[c] = value;
            return;
        }
    }
    double s = row_sum(A, x, b[c], c, i, j, k, n0, n1, n2, false);
    x[c] = smooth_divide(s, ap, cached, cached ? inverse[c] : 0.0);
}

__global__ void rbgs_T(const T* A, const T* b, T* x, int n0, int n1, int n2, int colour,
                       const State* state) {
    colour_step(A, b, x, n0, n1, n2, colour, state, nullptr, false);
}

// Keep the guarded division choice constant throughout each kernel.
__global__ void inverse_rbgs_T(const T* A, const T* b, T* x, int n0, int n1, int n2, int colour,
                               const State* state, const double* inverse) {
    colour_step(A, b, x, n0, n1, n2, colour, state, inverse, true);
}

// Keep the original double coefficient for retries. Convert a second
// copy once for the float check, outside the colour loop.
struct PaddedFace {
    double coefficient;
    float weight;
    int offset;
    __device__ __forceinline__ PaddedFace(double value, int index, bool present, int pad) :
        coefficient(value), weight(present ? __double2float_rn(value) : -1.0f),
        offset(present ? index : pad) {}
    __device__ __forceinline__ ShortSum product(const T* values) const {
        return ShortSum(weight, values[offset]);
    }
    __device__ __forceinline__ void add(ShortSum& dot, const T* values) const {
        dot.term(weight, values[offset]);
    }
};

// The last grid fits in one block. Keep each stencil row in registers,
// share only x, and put each colour in its own group of warps. Flattened
// pairs 2k, 2k + 1 always have opposite colours: a pair can cross a row
// only when that row has odd length (likewise for planes).
__global__ void coarse_rbgs_T(const T* A, const T* b, T* x, int n0, int n1, int n2,
                              int sweeps, const State* state) {
    if (state && (state->result >= 0 || state->half)) return;
    // Pad absent neighbours with -1 times positive zero. This preserves
    // even a negative zero in the running sum and lets the float check
    // run without a branch per face. The double path still skips them.
    __shared__ T val[COARSE_LIMIT + (sizeof(T) == 4)];
    // The launch gives each colour whole warps, so a warp never
    // contains both active and waiting threads from different colours.
    int n = n0 * n1 * n2, half = blockDim.x / 2;
    int colour = threadIdx.x >= half;
    int c = 2 * (threadIdx.x - colour * half);
    c += (c % n2 + (c / n2) % n1 + c / (n1 * n2) + colour) & 1;
    int k = c % n2, j = (c / n2) % n1, i = c / (n1 * n2);
    double ap = c < n ? A[c] : 0.0;
    T rhs = c < n ? b[c] : 0;
    constexpr int pad = COARSE_LIMIT;
    PaddedFace west(c < n ? A[n + c] : 0.0, c - n1 * n2, i > 0, pad);
    PaddedFace east(c < n ? A[2 * n + c] : 0.0, c + n1 * n2, i < n0 - 1, pad);
    PaddedFace south(c < n ? A[3 * n + c] : 0.0, c - n2, j > 0, pad);
    PaddedFace north(c < n ? A[4 * n + c] : 0.0, c + n2, j < n1 - 1, pad);
    PaddedFace bottom(c < n ? A[5 * n + c] : 0.0, c - 1, k > 0, pad);
    PaddedFace top(c < n ? A[6 * n + c] : 0.0, c + 1, k < n2 - 1, pad);
    float reciprocal = sizeof(T) == 4 ? __frcp_rn((float)ap) : 0.0f;
    double inv = sizeof(T) == 8 && ap != 0.0 ? __ddiv_rn(1.0, ap) : 0.0;
    T prev = c < n ? x[c] : 0;
    if (c < n) val[c] = prev;
    if (sizeof(T) == 4 && threadIdx.x == 0) val[pad] = 0;
    __syncthreads();
    // Forward then backward, omitting the repeated black step at the turn.
    // Vote only after black. An unchanged black leaves every red
    // input unchanged too. The final visit updates only red.
    for (int sweep = 0; sweep < 2 * sweeps; ++sweep) {
        bool stop = false;
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            if (pass && sweep + 1 == 2 * sweeps) break;
            int changed = 0;
            if (colour == pass && ap != 0.0) {
                T next;
                bool accepted = false;
                if (sizeof(T) == 4) {
                    ShortSum dot(rhs);
                    west.add(dot, val);
                    // Form products independently before merging the
                    // contributions in pairs. Only the proposal uses
                    // this order. The double retry stays unchanged.
                    ShortSum east_sum = east.product(val);
                    ShortSum south_sum = south.product(val);
                    ShortSum north_sum = north.product(val);
                    ShortSum bottom_sum = bottom.product(val);
                    ShortSum top_sum = top.product(val);
                    dot.merge(east_sum);
                    south_sum.merge(north_sum);
                    bottom_sum.merge(top_sum);
                    dot.merge(south_sum);
                    dot.merge(bottom_sum);
                    float candidate;
                    accepted = dot.proposal((float)ap, reciprocal, candidate);
                    next = candidate;
                }
                if (!accepted) {
                    double v = rhs;
                    if (i > 0) v += west.coefficient * val[c - n1 * n2];
                    if (i < n0 - 1) v += east.coefficient * val[c + n1 * n2];
                    if (j > 0) v += south.coefficient * val[c - n2];
                    if (j < n1 - 1) v += north.coefficient * val[c + n2];
                    if (k > 0) v += bottom.coefficient * val[c - 1];
                    if (k < n2 - 1) v += top.coefficient * val[c + 1];
                    next = sizeof(T) == 4 ? (T)__ddiv_rn(v, ap) : smooth_divide(v, ap, true, inv);
                }
                changed = sizeof(T) == 4 ? __float_as_int(next) != __float_as_int(prev)
                                         : __double_as_longlong(next) != __double_as_longlong(prev);
                val[c] = prev = next;
            }
            if (!pass) __syncthreads();
            else stop = !__syncthreads_or(changed);
        }
        if (stop) break;
    }
    if (c < n) x[c] = prev;
}

// On a two-plane grid each column has one point of each colour.
// Put a colour in its own warps. One bit per lane records which
// values changed at the last visit to that colour. Each plane has
// its own zero pad for the same boundary treatment as coarse_rbgs.
__device__ __forceinline__ void plane_pair(const T* A, const T* b, T* x, int n0, int n1, int n2,
                            int sweeps, const State* state, bool first_axis) {
    if (state && (state->result >= 0 || state->half)) return;
    __shared__ T val[2][COARSE_LIMIT / 2 + (sizeof(T) == 4)];
    __shared__ unsigned masks[2][COARSE_LIMIT / 64 + 2];
    int n = 2 * n0 * n1, half = blockDim.x / 2;
    int colour = threadIdx.x >= half;
    int row = threadIdx.x - colour * half;
    int warp = row / 32 + 1, lane = row % 32;
    int stride = first_axis ? n0 : n1;
    int major = row / stride, minor = row % stride;
    int i = first_axis ? minor : major, j = first_axis ? major : minor;
    int di = first_axis ? 1 : n1, dj = first_axis ? n0 : 1;
    int k = (i + j + colour) & 1;
    int c = row < n / 2 ? 2 * (i * n1 + j) + k : n;
    double ap = c < n ? A[c] : 0.0;
    T rhs = c < n ? b[c] : 0;
    constexpr int pad = COARSE_LIMIT / 2;
    PaddedFace west(c < n ? A[n + c] : 0.0, row - di, i > 0, pad);
    PaddedFace east(c < n ? A[2 * n + c] : 0.0, row + di, i < n0 - 1, pad);
    PaddedFace south(c < n ? A[3 * n + c] : 0.0, row - dj, j > 0, pad);
    PaddedFace north(c < n ? A[4 * n + c] : 0.0, row + dj, j < n1 - 1, pad);
    PaddedFace across(c < n ? A[(k ? 5 : 6) * n + c] : 0.0, row, true, pad);
    float reciprocal = sizeof(T) == 4 ? __frcp_rn((float)ap) : 0.0f;
    double inv = sizeof(T) == 8 && ap != 0.0 ? __ddiv_rn(1.0, ap) : 0.0;
    T prev = c < n ? x[c] : 0;
    if (c < n) val[colour][row] = prev;
    if (row == 0) {
        if (sizeof(T) == 4) val[colour][pad] = 0;
        masks[colour][0] = 0;
        masks[colour][half / 32 + 1] = 0;
    }
    __syncthreads();
    const T* other = val[1 - colour];
    // Vote only after black. An unchanged black leaves every red
    // input unchanged too. The final visit updates only red.
    for (int sweep = 0; sweep < 2 * sweeps; ++sweep) {
        bool stop = false;
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            if (pass && sweep + 1 == 2 * sweeps) break;
            int changed = 0;
            if (colour == pass) {
                bool active = true;
                if (sweep > 0) {
                    // A row can change only if a neighbour did. Check
                    // the facing plane and both offsets in each direction.
                    // A shift across a row boundary can only add work.
                    unsigned left = masks[1 - colour][warp - 1];
                    unsigned word = masks[1 - colour][warp];
                    unsigned right = masks[1 - colour][warp + 1];
                    unsigned nearby = word | __funnelshift_r(left, word, 31)
                        | __funnelshift_r(word, right, 1)
                        | __funnelshift_r(left, word, 32 - stride)
                        | __funnelshift_r(word, right, stride);
                    active = (nearby >> lane) & 1;
                }
                if (active && ap != 0.0) {
                    T next;
                    bool accepted = false;
                    if (sizeof(T) == 4) {
                        ShortSum dot(rhs);
                        // Five products and the right-hand side make
                        // three independent pairs on a two-plane grid.
                        ShortSum across_sum = across.product(other);
                        ShortSum west_sum = west.product(other);
                        ShortSum east_sum = east.product(other);
                        ShortSum south_sum = south.product(other);
                        ShortSum north_sum = north.product(other);
                        dot.merge(across_sum);
                        west_sum.merge(east_sum);
                        south_sum.merge(north_sum);
                        dot.merge(west_sum);
                        dot.merge(south_sum);
                        float candidate;
                        accepted = dot.proposal((float)ap, reciprocal, candidate);
                        next = candidate;
                    }
                    if (!accepted) {
                        double v = rhs;
                        if (i > 0) v += west.coefficient * other[row - di];
                        if (i < n0 - 1) v += east.coefficient * other[row + di];
                        if (j > 0) v += south.coefficient * other[row - dj];
                        if (j < n1 - 1) v += north.coefficient * other[row + dj];
                        v += across.coefficient * other[row];
                        next = sizeof(T) == 4 ? (T)__ddiv_rn(v, ap)
                                              : smooth_divide(v, ap, true, inv);
                    }
                    changed = sizeof(T) == 4 ? __float_as_int(next) != __float_as_int(prev)
                                             : __double_as_longlong(next) != __double_as_longlong(prev);
                    val[colour][row] = prev = next;
                }
                unsigned tag = __ballot_sync(0xffffffffu, changed != 0);
                if (lane == 0) masks[colour][warp] = tag;
            }
            if (!pass) __syncthreads();
            else stop = !__syncthreads_or(changed);
        }
        if (stop) break;
    }
    if (c < n) x[c] = prev;
}

__global__ void last_pair_T(const T* A, const T* b, T* x, int n0, int n1, int n2,
                            int sweeps, const State* state) {
    plane_pair(A, b, x, n0, n1, n2, sweeps, state, true);
}

__global__ void last_flip_T(const T* A, const T* b, T* x, int n0, int n1, int n2,
                            int sweeps, const State* state) {
    plane_pair(A, b, x, n0, n1, n2, sweeps, state, false);
}

// Ac = R A P over 2 x 2 x 2 blocks, one thread per coarse cell (a gather:
// every coarse coefficient comes from its own block's fine rows).
__global__ void coarsen_T(const T* A, T* Ac, int n0, int n1, int n2,
                          int m0, int m1, int m2, int skip_fixed, double* inverse) {
    int I, J, K; long long C;
    if (!cell(m0, m1, m2, I, J, K, C)) return;
    long long nc = (long long)m0 * m1 * m2;
    long long n = (long long)n0 * n1 * n2;
    double a[7] = {0, 0, 0, 0, 0, 0, 0};
    for (int i = 2 * I; i < 2 * I + 2 && i < n0; ++i)
    for (int j = 2 * J; j < 2 * J + 2 && j < n1; ++j)
    for (int k = 2 * K; k < 2 * K + 2 && k < n2; ++k) {
        long long c = IDX(i, j, k);
        // Optional thin-grid pressure preconditioner. The fine smoother
        // solves isolated unit rows exactly. Their diagonal otherwise
        // overwhelms all fluid rows sharing the same coarse cell.
        if (skip_fixed && A[c] == 1 && !A[n + c] && !A[2 * n + c] && !A[3 * n + c]
                       && !A[4 * n + c] && !A[5 * n + c] && !A[6 * n + c]) continue;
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
    if (sizeof(T) == 8 && inverse) inverse[C] = __ddiv_rn(1.0, a[0]);
}

// Group 32 coarse cells per block. Each warp computes one of the
// eight fine positions, all the same colour. The last black sweep
// leaves nearly cancelled residuals on black rows. Reserve the float
// check for red rows, which usually pass. All lanes reach the barrier.
__global__ void aggregate_T(const T* A, const T* x, const T* b,
                            int n0, int n1, int n2, T* rc, T* xc, const T* Ac,
                            int m0, int m1, int m2, const State* state) {
    constexpr int span = 32;
    __shared__ T part[8][span];
    int position = threadIdx.x / span;
    int slot = threadIdx.x % span;
    int flat = blockIdx.x * span + slot;
    int I = flat / (m1 * m2);
    int J = (flat / m2) % m1;
    int K = flat % m2;
    int fi = position / 4, fj = (position / 2) & 1, fk = position & 1;
    int i = 2 * I + fi, j = 2 * J + fj, k = 2 * K + fk;
    T r = 0;
    if (i < n0 && j < n1 && k < n2) {
        long long c = IDX(i, j, k);
        long long plane = (long long)n1 * n2;
        bool red = ((fi + fj + fk) & 1) == 0;
        if (!red || !propose_row(A, x, b, n0 * plane, c, plane, (long long)j * n2 + k, k, n2, r))
            r = (T)(b[c] - apply_row(A, x, n0, n1, n2, i, j, k, c));
    }
    part[position][slot] = r;
    __syncthreads();
    if (position != 0 || I >= m0) return;
    // Preserve the i, j, k order of restrict_T, including odd edges.
    double s = 0.0;
    #pragma unroll
    for (int i = 2 * I; i < 2 * I + 2 && i < n0; ++i)
    #pragma unroll
    for (int j = 2 * J; j < 2 * J + 2 && j < n1; ++j)
    for (int k = 2 * K; k < 2 * K + 2 && k < n2; ++k)
        s += part[4 * (i & 1) + 2 * (j & 1) + (k & 1)][slot];
    T value = (T)s;
    rc[flat] = value;
    xc[flat] = Ac && ((I + J + K) & 1) == 0
        ? first_red(Ac, value, flat, I, J, K, m0, m1, m2, state) : (T)0;
}

__global__ void restrict_T(const T* r, T* rc, int n0, int n1, int n2,
                           int m0, int m1, int m2, T* xc, const T* Ac, const State* state) {
    int I, J, K; long long C;
    if (!cell(m0, m1, m2, I, J, K, C)) return;
    double s = 0.0;
    for (int i = 2 * I; i < 2 * I + 2 && i < n0; ++i)
    for (int j = 2 * J; j < 2 * J + 2 && j < n1; ++j)
    for (int k = 2 * K; k < 2 * K + 2 && k < n2; ++k) s += r[IDX(i, j, k)];
    T value = (T)s;
    rc[C] = value;
    xc[C] = Ac && ((I + J + K) & 1) == 0
        ? first_red(Ac, value, C, I, J, K, m0, m1, m2, state) : (T)0;
}

__global__ void prolong_T(const T* xc, T* x, int n0, int n1, int n2, int m1, int m2) {
    int i, j, k; long long c;
    if (!cell(n0, n1, n2, i, j, k, c)) return;
    x[c] += xc[((long long)(i / 2) * m1 + j / 2) * m2 + k / 2];
}

__global__ void coefficients_T(State* s, const double* dot, double rtol, int op, int bi) {
    double a = dot[0];
    if (op == INITIAL) {
        double norm = sqrt(a);
        s->threshold = rtol * (norm == 0.0 ? 1.0 : norm);
        s->step = 0;
        s->result = norm <= s->threshold ? 0 : -1;
        s->alpha = s->omega = s->rho = 1.0;
        s->half = 0.0;
    } else if (s->result < 0) {
        if (op == DIRECTION) {
            ++s->step;
            if (bi && a == 0.0) s->result = s->step;
            s->beta = s->step == 1 ? 0.0 : (a / s->rho) * (bi ? s->alpha / s->omega : 1.0);
            s->rho = a;
        } else if (op == ALPHA) {
            if (a == 0.0) s->result = s->step;
            else s->alpha = s->rho / a;
        } else if (op == HALF) {
            if (sqrt(a) <= s->threshold) s->half = 1.0;
        } else if (op == OMEGA) {
            s->omega = a > 0.0 ? dot[1] / a : 0.0;
        } else if (op == FINISH) {
            if (s->half || sqrt(a) <= s->threshold || s->omega == 0.0) s->result = s->step;
        }
    }
}

// CuPy's separate multiply and add round the product to the matrix
// precision. Keep that rounding in the fused updates.
__device__ T mul(T a, T b) {
    return sizeof(T) == 4 ? (T)__fmul_rn(a, b) : (T)__dmul_rn(a, b);
}

__global__ void direction_T(const State* s, long long n, const T* r, T* p,
                            const T* v, const T* A, T* ph, int bi, int jacobi) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    T val = r[i];
    if (s->step > 1) {
        T old = bi ? p[i] - mul(s->omega, v[i]) : p[i];
        val += mul(s->beta, old);
    }
    p[i] = val;
    if (jacobi) ph[i] = A[i] == 0 ? 0 : ((T)1 / A[i]) * val;
}

__global__ void cg_update_T(const State* s, long long n, T* x, T* r, const T* p, const T* q,
                            T* product) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    T value = r[i];
    if (s->result < 0) {
        x[i] += mul(s->alpha, p[i]);
        value -= mul(s->alpha, q[i]);
        r[i] = value;
    }
    product[i] = mul(value, value);
}

__global__ void bi_half_T(const State* s, long long n, const T* r, const T* v,
                          T* mid, const T* A, T* sh, int jacobi) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    T val = r[i] - mul(s->alpha, v[i]);
    mid[i] = val;
    if (jacobi) sh[i] = A[i] == 0 ? 0 : ((T)1 / A[i]) * val;
}

__global__ void bi_update_T(const State* s, long long n, T* x, T* r, const T* mid,
                            const T* ph, const T* sh, const T* t) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || s->result >= 0) return;
    T val = mul(s->alpha, ph[i]);
    if (!s->half) {
        val += mul(s->omega, sh[i]);
        r[i] = mid[i] - mul(s->omega, t[i]);
    }
    x[i] += val;
}
}
"""


def _kernel(name: str, dtype) -> Any:
    tname = "float" if dtype == np.float32 else "double"
    key = f"{name}_{tname}"
    if key not in _KERNELS:
        prefix = (f"using T = {tname};\nconstexpr int COARSE_LIMIT = {COARSEST};\n"
                  f"enum Op {{{', '.join(_ACTIONS)}}};\n")
        src = prefix + _SRC.replace("_T(", f"_{tname}(")
        mod = _cp.RawModule(code=src, options=("--std=c++14",))
        for n in ("inverse", "compact_rows", "residual", "rbgs", "inverse_rbgs", "coarse_rbgs",
                  "last_pair", "last_flip", "coarsen", "initialise", "aggregate", "restrict", "prolong",
                  "coefficients", "direction", "cg_update", "bi_half", "bi_update"):
            _KERNELS[f"{n}_{tname}"] = mod.get_function(f"{n}_{tname}")
    return _KERNELS[key]


def _grid(n: int) -> tuple[tuple[int], tuple[int]]:
    return ((n + BLOCK - 1) // BLOCK,), (BLOCK,)


def _residual(A, x, b, out, mode: int = 1, product=_NULL) -> None:
    n0, n1, n2 = x.shape
    # Krylov products use a block-local list of int32 indices. Reserve
    # space for a full block even if every proposal needs another pass.
    rhs = x if b is None else b
    if x.dtype == np.float32 and 0 < x.size < 2**30 and (not mode or product is not _NULL):
        _kernel("compact_rows", x.dtype)(*_grid(x.size), (
            A, x, rhs if mode else _NULL, out, product,
            np.int32(n0), np.int32(n1), np.int32(n2)), shared_mem=4 * BLOCK)
        return
    g, blk = _stencil(x.shape)
    _kernel("residual", x.dtype)(g, blk, (A, x, rhs, out,
                                          np.int32(n0), np.int32(n1), np.int32(n2),
                                          np.int32(mode), product))


@dataclass
class GpuMultigrid:
    levels: list[Any]
    nu1: int = 2
    nu2: int = 2
    coarse_sweeps: int = 60
    skip_fixed: bool = False
    buffers: InitVar[list[Any] | None] = None

    def __post_init__(self, buffers) -> None:
        self._inverse: Any = None
        self._coarse_inverses: dict[int, Any] = {}
        if buffers is not None:
            self._work = buffers
            return
        # Work arrays have fixed addresses for the life of a captured cycle.
        self._work = []
        for A, C in zip(self.levels[:-1], self.levels[1:], strict=True):
            # The grouped kernel needs no full-sized fine residual.
            # Allow int32 coordinates even after doubling the final
            # padded block of 32 coarse slots into fine positions.
            grouped = A.dtype == np.float32 and 0 < math.prod(C.shape[1:]) < 2**30
            residual = None if grouped else _cp.empty_like(A[0])
            self._work.append((residual, _cp.empty_like(C[0]), _cp.empty_like(C[0])))

    @classmethod
    def _allocate(cls, A, *, draft_pressure: bool = False) -> GpuMultigrid:
        # Only Draft pressure on a thin grid uses the faster, different
        # preconditioner. The fine equation and its stopping test stay put.
        short, middle, _ = sorted(A.shape[1:])
        thin = draft_pressure and A[0].size > COARSEST and middle >= 6 * short
        cutoff = 128 if thin else COARSEST
        levels = [A]
        while levels[-1][0].size > cutoff:
            nc = tuple((m + 1) // 2 for m in levels[-1].shape[1:])
            levels.append(_cp.empty((7, *nc), dtype=A.dtype))
        if thin:
            return cls(levels, nu1=1, nu2=1, coarse_sweeps=8, skip_fixed=True)
        return cls(levels)

    @classmethod
    def build(cls, A) -> GpuMultigrid:
        mg = cls._allocate(A)
        mg._refresh()
        return mg

    def _refresh(self) -> None:
        if self._inverse is not None:
            A = self.levels[0]
            n = A[0].size
            _kernel("inverse", A.dtype)(*_grid(n), (A, self._inverse, np.int64(n)))
        for A, C in zip(self.levels[:-1], self.levels[1:], strict=True):
            g, blk = _stencil(C.shape[1:])
            _kernel("coarsen", A.dtype)(g, blk, (A, C, *map(np.int32, A.shape[1:]),
                                                  *map(np.int32, C.shape[1:]),
                                                  np.int32(self.skip_fixed),
                                                  self._coarse_inverses.get(id(C), _NULL)))

    def _smooth(self, A, b, x, sweeps: int, forward: bool, state=_NULL, first=False) -> None:
        n0, n1, n2 = x.shape
        # A colour spans at most five contiguous lanes on a thin grid.
        # Smaller blocks distribute the short rows across more processors.
        g, blk = _stencil((n0, n1, (n2 + 1) // 2), 96 if n2 <= 10 else BLOCK)
        table = self._inverse if A is self.levels[0] else self._coarse_inverses.get(id(A))
        inverse = table is not None
        k = _kernel("inverse_rbgs" if inverse else "rbgs", x.dtype)
        order = (0, 1) if forward else (1, 0)
        args = (A, b, x, *map(np.int32, x.shape))
        extra = (state, table) if inverse else (state,)
        for sweep in range(sweeps):
            for c in order:
                if first and sweep == 0 and c == 0:
                    continue
                k(g, blk, (*args, np.int32(c), *extra))

    def vcycle(self, b, level: int = 0):
        x = _cp.empty_like(b)
        self._cycle(b, x, level)
        return x

    def _cycle(self, b, x, level: int = 0, state=_NULL, ready=False) -> None:
        # Restriction can initialise the next correction and perform the
        # first red update before the recursive call. A terminal grid
        # always starts at zero and uses its own complete sweep sequence.
        A = self.levels[level]
        if not ready:
            if self.nu1 > 0 and level + 1 < len(self.levels):
                n0, n1, n2 = x.shape
                _kernel("initialise", b.dtype)(*_stencil((n0, n1, (n2 + 1) // 2)), (
                    A, b, x, np.int32(n0), np.int32(n1), np.int32(n2), state))
                ready = True
            else:
                x.fill(0)
        if level == len(self.levels) - 1:
            if x.size <= COARSEST:
                threads = ((x.size + 63) // 64) * 64
                narrow = x.shape[2] == 2 and x.size > 256
                kernel = "coarse_rbgs"
                if narrow:
                    # The shorter axis is at most 16 cells on this
                    # terminal grid. A row then spans at most two warps.
                    kernel = "last_pair" if x.shape[0] <= x.shape[1] else "last_flip"
                _kernel(kernel, x.dtype)((1,), (threads,), (
                    A, b, x, *map(np.int32, x.shape), np.int32(self.coarse_sweeps), state))
            else:                       # manually truncated hierarchy
                self._smooth(A, b, x, self.coarse_sweeps, True, state)
                self._smooth(A, b, x, self.coarse_sweeps, False, state)
            return
        self._smooth(A, b, x, self.nu1, True, state, first=ready)
        r, rc, xc = self._work[level]
        pre = self.nu1 > 0 and level + 2 < len(self.levels)
        Ac = self.levels[level + 1] if pre else _NULL
        if r is None:
            g = ((rc.size + 31) // 32,)
            _kernel("aggregate", b.dtype)(g, (256,), (
                A, x, b, *map(np.int32, b.shape), rc, xc, Ac, *map(np.int32, rc.shape), state))
        else:
            _residual(A, x, b, r)
            g, blk = _stencil(rc.shape)
            _kernel("restrict", b.dtype)(g, blk, (
                r, rc, *map(np.int32, b.shape), *map(np.int32, rc.shape), xc, Ac, state))
        self._cycle(rc, xc, level + 1, state, ready=True)
        g, blk = _stencil(x.shape)
        _kernel("prolong", b.dtype)(g, blk, (xc, x, *map(np.int32, x.shape),
                                             *map(np.int32, xc.shape[1:])))
        self._smooth(A, b, x, self.nu2, False, state)


# The op numbers also supply the CUDA enum used by coefficients_T.
_ACTIONS = ("INITIAL", "DIRECTION", "ALPHA", "HALF", "OMEGA", "FINISH")


def _graph_pool(owner):
    """Reuse scratch blocks but retain their backing memory with the graphs.

    Temporary arrays go out of scope after capture, so their blocks count as
    free. Under allocation pressure a CuPy pool can trim free blocks before
    a later capture. The earlier graph still needs those addresses.
    """
    owners: list[Any] = []

    def allocate(size: int):
        memory = _cp.cuda.Memory(size)
        owners.append(memory)
        return _cp.cuda.MemoryPointer(memory, 0)

    pool = _cp.cuda.MemoryPool(allocate)
    device = _cp.cuda.Device()

    def release():
        # A session can be cleared on another worker or card.
        with device:
            pool.free_all_blocks()

    # Dropping a private CuPy pool alone can leave its free blocks on
    # the device. Trim only this pool when the graph goes away, including
    # a partially recorded branch. Do not run CUDA at interpreter exit.
    weakref.finalize(owner, release).atexit = False
    return pool, owners


class Replay:
    """Record sequences on a private stream, replay on the caller's stream.

    CuPy's reductions can allocate temporary buffers even with an explicit
    output. Keep their private pool alive with the graphs. The same stream
    captures each sequence so they can share scratch storage. A caller
    supplies stable arrays for all inputs and outputs, and runs the sequences
    serially. Unsupported capture falls back to ordinary launches.
    """

    def __init__(self) -> None:
        self._graphs: dict[Any, Any] = {}
        self._pool, self._backing = _graph_pool(self)
        self._stream = _cp.cuda.Stream(non_blocking=True)
        self._enabled = True

    def run(self, key, fn, *args) -> None:
        if self._enabled and key not in self._graphs:
            try:
                with self._stream, _cp.cuda.using_allocator(self._pool.malloc):
                    self._stream.begin_capture()
                    try:
                        fn(*args)
                    finally:
                        graph = self._stream.end_capture()
                self._graphs[key] = graph
            except (_cp.cuda.runtime.CUDARuntimeError, NotImplementedError) as exc:
                logging.getLogger(__name__).info("CUDA graph capture unavailable (%s)", exc)
                self._enabled = False
        if self._enabled:
            self._graphs[key].launch()
        else:
            fn(*args)


class LinearPlan:
    """One of SIMPLEC's five equations, with stable buffers for CUDA graphs.

    Equations running in sequence can share one allocation. Overlapping
    velocities need private workspaces. The hierarchy's coefficients
    must be rebuilt for every new matrix. The owner retains all captured
    addresses until the last solve on this grid has finished.
    """

    def __init__(self, A, b, x, mg, *, symmetric: bool, rtol: float, maxiter: int,
                 work=None) -> None:
        self.A, self.b, self.x = A, b, x
        self.mg = mg
        self.symmetric = symmetric
        self.rtol = np.float64(rtol)
        self.maxiter = maxiter
        self._batch = 3 if symmetric else 1
        self._rebuild = work is not None
        self._replay = Replay() if self._rebuild else None
        if work is None:
            work = _cp.empty((9, b.size), dtype=b.dtype)
        (self.r, self.r0, self.p, self.v, self.ph, self.sh, self.t, self.mid,
         self.tmp) = (row[:b.size].reshape(b.shape) for row in work)
        self._state = _cp.empty(8, dtype=_cp.float64)
        self._dots = _cp.empty(2, dtype=_cp.float64)
        self._result = self._state[:1]
        self._host = np.frombuffer(_cp.cuda.alloc_pinned_memory(8), dtype=np.float64, count=1)
        self._n = np.int64(b.size)
        self._grid, self._block = _grid(b.size)

    @classmethod
    def on(cls, work, shape, *, symmetric: bool, jacobi: bool, rtol: float, maxiter: int,
           draft_pressure: bool = False, pressure: GpuMultigrid | None = None):
        n = math.prod(shape)
        A = work[:7].ravel()[:7 * n].reshape((7, *shape))
        b = work[7, :n].reshape(shape)
        x = work[8, :n].reshape(shape)
        if pressure is not None:
            # Like the fine matrix, coarse matrices are rebuilt on every
            # solve. Energy follows pressure on this stream. Reuse only
            # their common grids, retaining energy's own sweeps and cutoff.
            first = pressure.levels[0]
            if (jacobi or symmetric or first.shape != A.shape or first.dtype != A.dtype
                    or first.data.ptr != A.data.ptr):
                raise ValueError("energy and pressure must use the same matrix workspace")
            end = next(i for i, level in enumerate(pressure.levels) if level[0].size <= COARSEST)
            mg = GpuMultigrid(pressure.levels[:end + 1], buffers=pressure._work[:end])
        else:
            mg = None if jacobi else GpuMultigrid._allocate(
                A, draft_pressure=symmetric and draft_pressure)
        if (symmetric and mg is not None and len(mg.levels) > 1
                and A.dtype in (np.float32, np.float64) and work.data.ptr % 8 == 0):
            # In PCG the BiCGStab vectors sh and t are idle. Reuse their
            # contiguous storage for a binary64 reciprocal per fine row.
            scratch = work[14:16].ravel().view(_cp.float64)
            mg._inverse = scratch[:n].reshape(shape)
            if A.dtype == np.float64:
                # The second idle vector can hold intermediate levels.
                # The last level already caches each reciprocal in a register.
                offset = n
                for C in mg.levels[1:-1]:
                    m = math.prod(C.shape[1:])
                    if offset + m > scratch.size:
                        break
                    mg._coarse_inverses[id(C)] = scratch[offset:offset + m].reshape(C.shape[1:])
                    offset += m
        return cls(A, b, x, mg, symmetric=symmetric, rtol=rtol, maxiter=maxiter, work=work[9:])

    def _vector(self, name, *args) -> None:
        _kernel(name, self.b.dtype)(self._grid, self._block, (self._state, self._n, *args))

    def _dot(self, a, b, i=0) -> None:
        _cp.multiply(a, b, out=self.tmp)
        self._sum_product(i)

    def _sum_product(self, i=0) -> None:
        # Some kernels already wrote the products in matrix precision.
        # Keep CuPy's original double reduction and its summation order.
        _cp.sum(self.tmp, dtype=_cp.float64, out=self._dots[i:i + 1].reshape(()))

    def _update(self, op: str) -> None:
        _kernel("coefficients", self.b.dtype)((1,), (1,), (
            self._state, self._dots, self.rtol, np.int32(_ACTIONS.index(op)),
            np.int32(not self.symmetric)))

    def _initial(self) -> None:
        if self.mg is not None and self._rebuild:
            self.mg._refresh()
        _residual(self.A, self.x, self.b, self.r, product=self.tmp)
        self._sum_product()
        self._update("INITIAL")

    def _cg(self, state=_NULL) -> None:
        A, x, r, p, v, mg = self.A, self.x, self.r, self.p, self.v, self.mg
        assert mg is not None
        z = self.ph
        mg._cycle(r, z, state=state)
        self._dot(r, z)
        self._update("DIRECTION")
        self._vector("direction", z, p, v, A, z, np.int32(0), np.int32(0))
        _residual(A, p, None, v, mode=0, product=self.tmp)
        self._sum_product()
        self._update("ALPHA")
        self._vector("cg_update", x, r, p, v, self.tmp)
        self._sum_product()
        self._update("FINISH")

    def _step(self, first: bool, *, pause: bool = False) -> None:
        if first:
            self._initial()
        if self.symmetric:
            # In a fixed batch the previous queued step may have converged.
            self._cg(self._state)
        else:
            A, r, p, v, mg = self.A, self.r, self.p, self.v, self.mg
            r0, ph, sh, mid = self.r0, self.ph, self.sh, self.mid
            jacobi = np.int32(mg is None)
            if first:
                _cp.copyto(r0, r)  # first rho is the initial squared norm
            else:
                self._dot(r0, r)
            self._update("DIRECTION")
            self._vector("direction", r, p, v, A, ph, np.int32(1), jacobi)
            if mg is not None:
                mg._cycle(p, ph, state=self._state)
            _residual(A, ph, None, v, mode=0)
            self._dot(r0, v)
            self._update("ALPHA")
            self._vector("bi_half", r, v, mid, A, sh, jacobi)
            self._dot(mid, mid)
            self._update("HALF")
            if not pause:
                self._omega()
                self._finish_bi()

    def _omega(self):
        if self.mg is not None:
            self.mg._cycle(self.mid, self.sh, state=self._state)
        _residual(self.A, self.sh, None, self.t, mode=0)
        self._dot(self.t, self.t)
        self._dot(self.t, self.mid, 1)
        self._update("OMEGA")

    def _finish_bi(self):
        self._vector("bi_update", self.x, self.r, self.mid, self.ph, self.sh, self.t)
        self._dot(self.r, self.r)
        self._update("FINISH")

    def _submit(self, first: bool) -> None:
        if self._replay is None:
            self._step(first)
        else:
            self._replay.run(first, self._step, first)

    def _status(self) -> int:
        """One number read back, the stopping iteration or -1 to continue."""
        self._result.get(out=self._host)
        return int(self._host[0])

    def solve(self) -> int:
        """Stop on the original residual tests. Only status goes to the host."""
        # Most successive pressure systems need similar numbers of steps.
        # Check the host status near the previous finish, then every two
        # steps. The device still checks and freezes the first solution
        # satisfying the original residual tolerance on every step.
        left = self.maxiter
        batch = self._batch
        while left > 0:
            n = min(batch, left)
            batch = 2 if self.symmetric else 1
            for _ in range(n):
                self._submit(left == self.maxiter)
                left -= 1
            result = self._status()
            if result >= 0:
                if self.symmetric:
                    self._batch = min(8, max(1, result))
                return result
        return self.maxiter


def pcg(A, b, x, mg: GpuMultigrid | None = None, *, rtol: float = 1e-2,
        maxiter: int = 200) -> int:
    """Preconditioned conjugate gradients on device arrays, updating x in place."""
    mg = mg or GpuMultigrid.build(A)
    return LinearPlan(A, b, x, mg, symmetric=True, rtol=rtol, maxiter=maxiter).solve()


def bicgstab(A, b, x, mg: GpuMultigrid | None = None, *, rtol: float = 1e-2,
             maxiter: int = 200) -> int:
    """BiCGStab on device arrays, using Jacobi when no hierarchy is supplied."""
    return LinearPlan(A, b, x, mg, symmetric=False, rtol=rtol, maxiter=maxiter).solve()


def to_device(a: np.ndarray):
    return _cp.asarray(a)


def to_host(a) -> np.ndarray:
    return _cp.asnumpy(a)
