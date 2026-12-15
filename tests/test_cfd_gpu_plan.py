"""GPU optimisations must preserve the iterate, even with work queued ahead."""
from __future__ import annotations

import math
from functools import partial

import numpy as np
import pytest

from fyta.cfd import gpu

pytestmark = pytest.mark.skipif(not gpu.available(), reason="no CUDA card / CuPy")


def _stencil(shape, dtype, *, symmetric=True):
    """A diagonally dominant 7-point stencil with differently sized faces."""
    rng = np.random.default_rng(71)
    A = np.zeros((7, *shape), dtype)
    for axis in range(3):
        left = [slice(None)] * 3
        right = [slice(None)] * 3
        left[axis] = slice(1, None)
        right[axis] = slice(None, -1)
        w, e = A[2 * axis + 1][tuple(left)], A[2 * axis + 2][tuple(right)]
        w[:] = 0.5 + rng.random(w.shape)
        e[:] = w if symmetric else 0.5 + rng.random(e.shape)
    A[0] = A[1:].sum(axis=0) + 0.05
    return gpu.to_device(A), gpu.to_device(rng.random(shape).astype(dtype))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("shape", [(8, 8, 8), (7, 5, 9), (1, 1, 5), (6, 11, 1), (512, 1, 1)])
def test_coarse_warps_cover_every_cell(shape, dtype):
    """Even rows, odd rows, incomplete warps and a single unpaired cell."""
    A, b = _stencil(shape, dtype)
    mg = gpu.GpuMultigrid([A])
    # Make all first-colour RHS values zero. An unchanged first half-sweep
    # alone must not terminate smoothing.
    b[gpu.to_device(np.indices(shape).sum(0) % 2 == 0)] = 0
    x = gpu._cp.zeros_like(b)
    mg._smooth(A, b, x, mg.coarse_sweeps, True)
    mg._smooth(A, b, x, mg.coarse_sweeps, False)
    np.testing.assert_array_equal(mg.vcycle(b).get(), x.get())


def _reference(A, b, x, mg, *, symmetric, rtol, maxiter):
    """Unfused CuPy expressions, inspecting every residual on the host."""
    cp = gpu._cp

    def dot(a, b):
        return float(cp.sum(a * b, dtype=cp.float64))

    def prec(v):
        return mg.vcycle(v) if mg is not None else (1.0 / A[0]) * v

    def mv(v):
        y = cp.empty_like(v)
        gpu._residual(A, v, None, y, mode=0)
        return y

    r = cp.empty_like(x)
    gpu._residual(A, x, b, r)
    norm = math.sqrt(dot(r, r))
    threshold = rtol * (norm or 1.0)
    if norm <= threshold:
        return 0
    r0 = r.copy()
    rho = alpha = omega = 1.0
    p = v = cp.zeros_like(r)
    for step in range(1, maxiter + 1):
        if symmetric:
            z = prec(r)
            new = dot(r, z)
            p = z if step == 1 else z + (new / rho) * p
            rho = new
            v = mv(p)
            alpha = rho / dot(p, v)
            x += alpha * p
            r -= alpha * v
        else:
            new = dot(r0, r)
            beta = (new / rho) * (alpha / omega) if step > 1 else 0.0
            rho = new
            p = r + beta * (p - omega * v)
            ph = prec(p)
            v = mv(ph)
            alpha = rho / dot(r0, v)
            mid = r - alpha * v
            if math.sqrt(dot(mid, mid)) <= threshold:
                x += alpha * ph
                return step
            sh = prec(mid)
            t = mv(sh)
            omega = dot(t, mid) / dot(t, t)
            x += alpha * ph + omega * sh
            r = mid - omega * t
        if math.sqrt(dot(r, r)) <= threshold:
            return step
    return maxiter


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(("symmetric", "jacobi"), [(True, False), (False, False), (False, True)])
def test_replayed_krylov_step_matches_unfused_updates(dtype, symmetric, jacobi):
    shape = (13, 11, 9)
    A, b = _stencil(shape, dtype, symmetric=symmetric)
    cp = gpu._cp
    work = cp.empty((18, b.size + 9), dtype)
    plan = gpu.LinearPlan.on(work, shape, jacobi=jacobi, symmetric=symmetric,
                             rtol=1e-4, maxiter=11)
    for shift in (0.0, 0.3, 4.0):
        # Deliberately change both the coefficients and right-hand side at
        # the same addresses. Reusing the old hierarchy would change x.
        A[0] += shift
        b += shift
        x = cp.full_like(b, 0.5)
        mg = None if jacobi else gpu.GpuMultigrid.build(A)
        plan.A[:] = A
        plan.b[:] = b
        plan.x[:] = x
        steps = _reference(A, b, x, mg, symmetric=symmetric, rtol=1e-4, maxiter=11)
        assert plan.solve() == steps
        np.testing.assert_array_equal(plan.x.get(), x.get())

    plan.A.fill(0)
    plan.A[0].fill(1)
    plan.b[:] = b
    plan.x.fill(0)
    # BiCGStab stops after just its first half. CG may have two more steps
    # queued. Neither may change the converged answer.
    assert plan.solve() == 1
    np.testing.assert_array_equal(plan.x.get(), b.get())
    assert plan.solve() == 0
    np.testing.assert_array_equal(plan.x.get(), b.get())
    # With a zero matrix the first denominator vanishes, so x stays fixed.
    plan.A.fill(0)
    assert plan.solve() == 1
    np.testing.assert_array_equal(plan.x.get(), b.get())


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_thin_grid_products_match_separate_multiplication(dtype):
    """Odd checkerboard rows and a short final warp share the same reduction."""
    cp = gpu._cp
    shape = (31, 17, 9)
    A, b = _stencil(shape, dtype)
    x = 0.75 - b
    x.ravel()[::23] = -0.0
    product = cp.empty_like(b)
    actual, expected = cp.empty_like(b), cp.empty_like(b)

    def exact(a, ref):
        np.testing.assert_array_equal(a.get().view("u1"), ref.get().view("u1"))

    for mode in (0, 1):
        gpu._residual(A, x, b, expected, mode=mode)
        gpu._residual(A, x, b, actual, mode=mode, product=product)
        exact(actual, expected)
        exact(product, (expected if mode else x) * expected)

    plan = gpu.LinearPlan.on(cp.empty((18, b.size + 7), dtype), shape, symmetric=True,
                             jacobi=False, rtol=1e-4, maxiter=8)
    plan.A[:] = A
    plan.b[:] = b
    plan.x[:] = x
    plan._submit(True)
    exact(plan.tmp, plan.r * plan.r)
    # A queued step after convergence must leave the solution and the
    # squared norm at the first acceptable iterate.
    plan.A.fill(0)
    plan.A[0].fill(1)
    plan.x.fill(0)
    plan._submit(True)
    assert plan._status() == 1
    plan._submit(False)
    exact(plan.tmp, plan.r * plan.r)
    exact(plan.x, b)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(("shape", "nu1"), [((33, 21, 9), 2), ((1, 513, 1), 1), ((25, 11, 7), 0)])
def test_first_colour_matches_zero_fill_then_separate_smoothing(dtype, shape, nu1):
    """Visit odd edges, a one-cell thickness and multiple levels."""
    cp = gpu._cp
    A, b = _stencil(shape, dtype)
    A[0] += 3.0
    b.ravel()[::7] = -0.0
    A[0].ravel()[::53] = 0.0
    mg = gpu.GpuMultigrid.build(A)
    mg.nu1 = nu1

    def separate(rhs, level=0):
        matrix = mg.levels[level]
        value = cp.zeros_like(rhs)
        if level == len(mg.levels) - 1:
            mg._smooth(matrix, rhs, value, mg.coarse_sweeps, True)
            mg._smooth(matrix, rhs, value, mg.coarse_sweeps, False)
            return value
        mg._smooth(matrix, rhs, value, mg.nu1, True)
        residual = cp.empty_like(value)
        gpu._residual(matrix, value, rhs, residual)
        coarse = cp.zeros(mg.levels[level + 1].shape[1:], cp.float64)
        for i, j, k in np.ndindex((2, 2, 2)):
            part = residual[i::2, j::2, k::2]
            coarse[tuple(slice(d) for d in part.shape)] += part
        correction = separate(coarse.astype(dtype), level + 1)
        for axis in range(3):
            correction = cp.repeat(correction, 2, axis=axis)
        value += correction[tuple(slice(d) for d in rhs.shape)]
        mg._smooth(matrix, rhs, value, mg.nu2, False)
        return value

    expected = separate(b).get()
    actual = mg.vcycle(b).get()
    np.testing.assert_array_equal(actual.view("u1"), expected.view("u1"))


def test_graph_capture_failure_keeps_the_gpu_and_iteration_callbacks(monkeypatch):
    """Older drivers can refuse capture. A normal launch has the same result."""
    from fyta.cfd import fv3d
    from studies.gpu_overhead.measure import case

    solve = partial(fv3d.solve, case(4.0), device="gpu", precision="single",
                    variable_properties=True, tol=1e-12, alpha_t=0.8, alpha_p=0.6)
    empty = solve(max_iter=0)
    assert empty.iterations == 0 and empty.k_eff is not None
    np.testing.assert_array_equal(empty.k_eff, empty.case.k)
    recorded = solve(max_iter=4)
    original = gpu.Replay.__init__

    class Unsupported:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def begin_capture(self):
            raise NotImplementedError

    def no_graphs(replay):
        original(replay)
        replay._stream = Unsupported()

    monkeypatch.setattr(gpu.Replay, "__init__", no_graphs)
    calls = []
    eager = solve(max_iter=30, on_iter=lambda *v: calls.append(v),
                  should_stop=lambda: len(calls) == 4)
    assert [v[0] for v in calls] == [1, 2, 3, 4]
    assert recorded.iterations == eager.iterations == 4
    assert "card" in eager.stage_s
    for name in ("u", "v", "w", "p", "T", "k_eff", "history"):
        np.testing.assert_array_equal(getattr(recorded, name), getattr(eager, name))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_draft_pressure_is_opt_in_and_changes_only_coarse_grids(dtype):
    """One isolated unit row should not anchor all its fluid neighbours."""
    cp = gpu._cp
    shape = (64, 48, 5)
    A, b = _stencil(shape, dtype)
    A[:, 0, 0, 0] = 0
    A[0, 0, 0, 0] = 1
    b[0, 0, 0] = 0
    A[1, 1, 0, 0] = A[3, 0, 1, 0] = A[5, 0, 0, 1] = 0

    def plan(shape, **options):
        work = cp.empty((18, math.prod(shape)), dtype)
        return gpu.LinearPlan.on(work, shape, jacobi=False, rtol=0.1, maxiter=60, **options)

    standard = plan(shape, symmetric=True)
    draft = plan(shape, symmetric=True, draft_pressure=True)
    assert not standard.mg.skip_fixed
    assert draft.mg.skip_fixed
    assert len(draft.mg.levels) == len(standard.mg.levels) + 1
    assert not plan(shape, symmetric=False, draft_pressure=True).mg.skip_fixed
    assert not plan((32, 24, 16), symmetric=True, draft_pressure=True).mg.skip_fixed
    assert not plan((16, 16, 1), symmetric=True, draft_pressure=True).mg.skip_fixed
    for eq in (standard, draft):
        eq.A[:] = A
        eq.b[:] = b
        eq.x.fill(0)
        assert 0 < eq.solve() < eq.maxiter
        np.testing.assert_array_equal(eq.A.get(), A.get())
        residual = cp.empty_like(b)
        gpu._residual(A, eq.x, b, residual)
        assert float(cp.linalg.norm(residual)) <= 0.1 * float(cp.linalg.norm(b))
        assert float(eq.x[0, 0, 0]) == 0
    a = float(standard.mg.levels[1][0, 0, 0, 0])
    d = float(draft.mg.levels[1][0, 0, 0, 0])
    assert a - d == pytest.approx(1, abs=2e-5)


def test_captured_temporaries_remain_owned_after_pool_trim():
    """A later capture must never evict addresses used in an earlier graph."""
    cp = gpu._cp
    replay = gpu.Replay()
    src = cp.arange(8192, dtype=cp.float64)
    dst = cp.empty_like(src)

    def square_after_shift():
        shifted = cp.empty_like(src)
        cp.add(src, 0.5, out=shifted)
        cp.multiply(shifted, shifted, out=dst)

    replay.run(0, square_after_shift)
    np.testing.assert_array_equal(dst.get(), (src.get() + 0.5) ** 2)
    if not replay._enabled:
        pytest.skip("CUDA graph capture is unavailable")
    # CuPy can trim these free blocks on allocation pressure. The graph
    # still needs their underlying memory for each future replay.
    addresses = [m.ptr for m in replay._backing]
    assert addresses
    replay._pool.free_all_blocks()
    assert [m.ptr for m in replay._backing] == addresses
    src += 2
    replay.run(0, square_after_shift)
    np.testing.assert_array_equal(dst.get(), (src.get() + 0.5) ** 2)


def test_single_precision_smoother_rounds_just_above_and_below_a_midpoint():
    """Force the red update near the tie between 1 and the next float."""
    cp = gpu._cp
    shape = (1, 1, 512)
    rng = np.random.default_rng(311)
    diagonal = np.ldexp(rng.uniform(1, 2, 256), rng.integers(-90, 91, 256)).astype("f")
    limits = np.finfo(np.float32)
    diagonal[:3] = limits.tiny, limits.max, limits.smallest_subnormal
    term = np.ldexp(diagonal, -24)
    term[1::3] = np.nextafter(term[1::3], np.float32(0))
    term[2::3] = np.nextafter(term[2::3], np.float32(np.inf))
    A = np.zeros((7, *shape), np.float32)
    A[0].fill(1)
    A[0, 0, 0, ::2] = diagonal
    A[6, 0, 0, ::2] = term
    M = gpu.to_device(A)
    rhs = M[0].copy()
    # Odd cells stay at one. The even numerator is the diagonal plus a
    # term below, at or above half an ulp. Compare to direct CUDA division
    # because subnormal inputs can be flushed on promotion to double.
    direct = cp.RawKernel(r"""
        extern "C" __global__ void direct(const float* a, const float* t,
                                         float* fine, float* coarse) {
            int i = 2 * threadIdx.x;
            double d = a[i];
            if (d != 0.0) fine[i] = coarse[i] = (float)__ddiv_rn(d + t[i], d);
            else coarse[i] = 0;
        }
    """, "direct", options=("--std=c++14",))
    fine, coarse = cp.ones_like(rhs), cp.ones_like(rhs)
    direct((1,), (256,), (M[0], M[6], fine, coarse))
    assert np.any(fine.get() > 1.0)
    mg = gpu.GpuMultigrid([M])
    x = cp.ones_like(rhs)
    mg._smooth(M, rhs, x, 1, True)
    np.testing.assert_array_equal(x.get(), fine.get())
    np.testing.assert_array_equal(mg.vcycle(rhs).get(), coarse.get())

    # A large pressure solve reuses the double reciprocals of the
    # fine diagonal. A padded odd workspace still has to align them.
    fine_shape = (1, 1, 1024)
    plan = gpu.LinearPlan.on(cp.empty((18, 1025), cp.float32), fine_shape, symmetric=True,
                             jacobi=False, rtol=0.1, maxiter=10)
    plan.A[:] = cp.concatenate((M, M), axis=3)
    plan.b[:] = plan.A[0]
    plan.x.fill(1)
    plan.mg._refresh()
    plan.mg._smooth(plan.A, plan.b, plan.x, 1, True)
    expected = cp.concatenate((fine, fine), axis=2)
    np.testing.assert_array_equal(plan.x.get(), expected.get())


def test_pressure_uses_reciprocals_only_in_aligned_storage():
    """External callers may pass a slice starting at an odd float."""
    cp = gpu._cp
    shape = (13, 19, 5)
    A, b = _stencil(shape, np.float32)
    expected = gpu.GpuMultigrid.build(A).vcycle(b).get()
    n = b.size
    for offset in (1, 2):
        work = cp.empty(18 * n + offset, cp.float32)[offset:].reshape(18, n)
        plan = gpu.LinearPlan.on(work, shape, symmetric=True, jacobi=False, rtol=0.1, maxiter=10)
        assert (plan.mg._inverse is not None) == (offset == 2)
        plan.A[:] = A
        plan.mg._refresh()
        got = plan.mg.vcycle(b).get()
        np.testing.assert_array_equal(got.view("u1"), expected.view("u1"))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("shape", [
    (12, 21, 2), (21, 12, 2), (1, 157, 2), (16, 16, 2), (31, 8, 2), (32, 8, 2), (16, 8, 2)])
def test_two_plane_coarse_sweeps_match_all_updates(shape, dtype):
    """A change crosses warp boundaries in either orientation, even after quiet rows."""
    cp = gpu._cp
    A, b = _stencil(shape, dtype)
    mg = gpu.GpuMultigrid([A])
    for sparse in (True, False):
        if sparse:
            # The first colour stays at zero. One black value then changes.
            rhs = cp.zeros_like(b)
            rhs[0, 0, 1] = 1
        else:
            rhs = b
            A[0, :, ::3] += 1000
            A[0].ravel()[::29] = 0
            rhs.ravel()[::17] = -0.0
        expected = cp.zeros_like(rhs)
        mg._smooth(A, rhs, expected, mg.coarse_sweeps, True)
        mg._smooth(A, rhs, expected, mg.coarse_sweeps, False)
        actual = mg.vcycle(rhs)
        np.testing.assert_array_equal(actual.get().view("u1"), expected.get().view("u1"))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("shape", [(7, 11, 3), (24, 29, 2), (13, 17, 11)])
def test_energy_reuses_pressure_storage_but_rebuilds_its_own_matrices(dtype, shape):
    cp = gpu._cp
    n = int(np.prod(shape))
    work = cp.empty((18, n + 1), dtype=dtype)
    pressure = gpu.LinearPlan.on(work, shape, symmetric=True, jacobi=False, rtol=.1,
                                 maxiter=12, draft_pressure=True)
    make_energy = partial(gpu.LinearPlan.on, shape=shape, symmetric=False, jacobi=False,
                          rtol=.02, maxiter=12)
    energy = make_energy(work, pressure=pressure.mg)
    independent = make_energy(cp.empty_like(work))
    assert pressure.mg is not None and energy.mg is not None and independent.mg is not None
    assert energy.mg._inverse is None
    assert (energy.mg.nu1, energy.mg.nu2, energy.mg.coarse_sweeps) == (2, 2, 60)
    assert not energy.mg.skip_fixed
    assert len(energy.mg.levels) == len(independent.mg.levels)
    for i, level in enumerate(energy.mg.levels):
        assert level is pressure.mg.levels[i]
        if i:
            assert energy.mg._work[i - 1] is pressure.mg._work[i - 1]
    if shape == (24, 29, 2):
        assert pressure.mg.skip_fixed
        assert len(pressure.mg.levels) > len(energy.mg.levels)

    def run(plan, A, b):
        plan.A[:] = A
        plan.b[:] = b
        plan.x.fill(0)
        return plan.solve(), plan.x.get().view("u1")

    P, q = _stencil(shape, dtype)
    M, b = _stencil(shape, dtype, symmetric=False)
    expected_p = run(pressure, P, q)
    for i in range(3):
        target = run(independent, M, b)
        actual = run(energy, M, b)
        assert target[0] == actual[0]
        np.testing.assert_array_equal(target[1], actual[1])
        after = run(pressure, P, q)
        assert expected_p[0] == after[0]
        np.testing.assert_array_equal(expected_p[1], after[1])
        M[0] += 0.1 + i
        b *= -0.9
    with pytest.raises(ValueError, match="matrix workspace"):
        make_energy(cp.empty_like(work), pressure=pressure.mg)


def test_single_precision_rows_match_direct_double_accumulation():
    """Check every product sign, large cancellation, tiny rows and rounding ties."""
    cp = gpu._cp
    rng = np.random.default_rng(1607)
    n = 8192
    rows = rng.standard_normal((14, n), dtype=np.float32)
    # One centre and six independent neighbours per row. Odd centres mean
    # the first red pass can be skipped without changing any inputs.
    rows[1] += np.copysign(np.float32(0.01), rows[1])
    rows[:, :1024] = rng.choice(np.array([0., -0.], "f"), (14, 1024))
    rows[1, :1024] = rng.choice([-1., 1.], 1024)
    rows[3::2, :512] = rng.standard_normal((6, 512), dtype=np.float32)
    for i in (2, 6, 10):
        rows[i + 2, 1024:2048] = -rows[i, 1024:2048]
        rows[i + 3, 1024:2048] = rows[i + 1, 1024:2048]
    rows[0, 1024:2048] *= np.float32(2.0**-35)
    rows[:, 2048:3072] = 0
    rows[0:2, 2048:3072] = 1
    rows[2, 2048:3072] = np.float32(-2.0**-25)
    rows[3, 2048:3072] = 1
    rows[4, 2048:3072] = rng.choice([-1., 0., 1.], 1024)
    rows[5, 2048:3072] = np.float32(2.0**-50)
    rows[:, 3072:4096] = np.ldexp(rows[:, 3072:4096], rng.integers(-128, 126, (14, 1024)))

    shape = (3, 3, 4 * n)
    A = cp.zeros((7, *shape), cp.float32)
    b = cp.zeros(shape, cp.float32)
    initial = cp.zeros_like(b)
    centre = (1, 1, slice(1, None, 4))
    inputs = gpu.to_device(rows)
    A[0][centre] = inputs[1]
    b[centre] = inputs[0]
    for face in range(6):
        offset = 1 if face % 2 else -1
        index = list(centre)
        if face < 4:
            index[face // 2] = 1 + offset
        else:
            index[2] = slice(1 + offset, None, 4)
        A[1 + face][centre] = inputs[2 + 2 * face]
        initial[tuple(index)] = inputs[3 + 2 * face]

    direct = cp.RawKernel(r"""
        extern "C" __global__ void direct(int n, const float* row, float* out) {
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            double value = row[i];
            for (int j = 2; j < 14; j += 2)
                value += (double)row[j * n + i] * row[(j + 1) * n + i];
            double a = row[n + i];
            out[i] = a == 0 ? 0 : (float)__ddiv_rn(value, a);
        }
    """, "direct", options=("--std=c++14",))
    expected = cp.empty(n, cp.float32)
    direct((n // 256,), (256,), (np.int32(n), inputs, expected))
    plan = gpu.LinearPlan.on(cp.empty((18, b.size), cp.float32), shape, symmetric=True,
                             jacobi=False, rtol=0.1, maxiter=10)
    plan.A[:] = A
    plan.mg._refresh()
    for mg in (gpu.GpuMultigrid([A]), plan.mg):
        x = initial.copy()
        mg._smooth(mg.levels[0], b, x, 1, True, first=True)
        np.testing.assert_array_equal(x[centre].get().view("u1"), expected.get().view("u1"))


def test_first_colour_rounds_ratios_close_to_a_midpoint():
    """Ratios one integer unit to either side of a scaled midpoint."""
    cp = gpu._cp
    numerator = np.array([8_388_608, 10_687_687, 16_748_654, 16_720_453], np.int64)
    denominator = np.array([16_777_215, 16_776_501, 16_727_235, 16_687_251], np.int64)
    shift = np.where(numerator < denominator, 25, 24)
    midpoint, remainder = np.divmod(numerator << shift, denominator)
    midpoint += remainder > denominator // 2
    difference = (numerator << shift) - midpoint * denominator
    np.testing.assert_array_equal(midpoint % 2, np.ones(4))
    np.testing.assert_array_equal(difference, [1, -1, -1, 1])

    # A midpoint equals an odd integer times 2^-shift. Choose the
    # adjacent even numerator from the exact sign of the difference.
    target = np.ldexp((midpoint + difference).astype(np.float32), -shift)
    shape = (1, 1, 16)
    A = cp.zeros((7, *shape), cp.float32)
    b = cp.zeros(shape, cp.float32)
    A[0, 0, 0, ::2] = cp.asarray(np.tile(denominator, 2), cp.float32)
    b[0, 0, ::2] = cp.asarray(np.r_[numerator, -numerator], cp.float32)
    x = cp.empty_like(b)
    gpu._kernel("initialise", x.dtype)(*gpu._stencil((1, 1, 8)), (
        A, b, x, *map(np.int32, shape), gpu._NULL))
    np.testing.assert_array_equal(x[0, 0, ::2].get(), np.r_[target, -target])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("shape", [(3, 5, 7), (7, 5, 2)])
def test_final_red_update_matches_separate_colour_sweeps(shape, dtype):
    """Exercise the shortest final levels and an unpaired last red half-sweep."""
    cp = gpu._cp
    A, b = _stencil(shape, dtype)
    mg = gpu.GpuMultigrid([A])
    b.fill(0)
    b[0, 0, 1] = 1
    for count in (0, 1, 2, 8):
        mg.coarse_sweeps = count
        expected = cp.zeros_like(b)
        mg._smooth(A, b, expected, count, True)
        mg._smooth(A, b, expected, count, False)
        actual = mg.vcycle(b)
        np.testing.assert_array_equal(actual.get().view("u1"), expected.get().view("u1"))


def test_double_smoother_reuses_reciprocals_without_changing_a_bit():
    """Exercise a real stencil at near-midpoints, ties, cancellation and infinities."""
    cp = gpu._cp
    tiny = np.nextafter(0., 1.)
    # Each red row starts with rhs and adds the last coefficient times
    # a unit neighbour. The first four ratios lie one integer unit from
    # a midpoint when scaled by the denominator and 2**53 or 2**54.
    rows = np.array([
        (4_503_599_627_370_496, 9_007_199_254_740_991, 0.),
        (7_505_999_378_950_824, 9_007_199_254_740_989, 0.),
        (6_755_399_441_055_746, 4_503_599_627_370_497, 0.),
        (6_755_399_441_055_745, 4_503_599_627_370_497, 0.),
        (tiny, 2., 0.), (3 * tiny, 2., 0.), (1., 3., -1.),
        (1., -7., -np.nextafter(1., 0.)), (1., 7., -np.nextafter(1., 2.)),
        (0., -3., -0.), (-0., 3., -0.), (1., np.inf, 0.),
        (-np.inf, 2., 0.), (1., 0., 0.), (np.inf, -np.inf, 0.),
        (1., 3., np.inf), (np.nan, 2., 0.),
    ])
    edge = np.array([2.**-400, 2.**400])
    limits = np.r_[np.nextafter(edge, 0.), edge, np.nextafter(edge, np.inf)]
    rows = np.vstack((rows, [(a, -b, 0.) for a in limits for b in limits]))
    rhs, diagonal, weight = cp.asarray(np.tile(rows, (16, 1))).T
    shape = (1, 1, 2 * rhs.size)
    plan = gpu.LinearPlan.on(cp.empty((18, shape[-1]), cp.float64), shape, symmetric=True,
                             jacobi=False, rtol=0.01, maxiter=20)
    plan.A.fill(0)
    plan.b.fill(0)
    plan.A[0, 0, 0, ::2] = diagonal
    plan.A[5, 0, 0, ::2] = -0.
    plan.A[6, 0, 0, ::2] = weight
    plan.b[0, 0, ::2] = rhs
    plan.mg._refresh()
    assert plan.mg._inverse is not None
    expected = cp.ones_like(plan.b)
    actual = expected.copy()
    launch = gpu._stencil((1, 1, rhs.size))
    args = *map(np.int32, shape), np.int32(0), gpu._NULL
    gpu._kernel("rbgs", plan.A.dtype)(*launch, (plan.A, plan.b, expected, *args))
    gpu._kernel("inverse_rbgs", plan.A.dtype)(*launch, (
        plan.A, plan.b, actual, *args, plan.mg._inverse))
    np.testing.assert_array_equal(actual.get().view("u1"), expected.get().view("u1"))
    # Exact halfway cases on the subnormal grid round to an even low bit.
    np.testing.assert_array_equal(actual[0, 0, 8:12:2].get(), [0., 2 * tiny])


@pytest.mark.parametrize("shape", [(8, 8, 8), (16, 16, 2)])
def test_double_final_grid_matches_direct_division_at_extremes(shape):
    cp = gpu._cp
    tiny = np.nextafter(0., 1.)
    A = cp.zeros((7, *shape), cp.float64)
    b = cp.zeros(shape, cp.float64)
    A[0].ravel()[:] = cp.asarray(np.resize([2., -3., np.inf, 2.**400, 2.**-400], b.size))
    b.ravel()[:] = cp.asarray(np.resize([tiny, 3 * tiny, -0., 1., 2.**-401, 2.**399], b.size))
    mg = gpu.GpuMultigrid([A])
    expected = cp.zeros_like(b)
    mg._smooth(A, b, expected, 2, True)
    mg._smooth(A, b, expected, 2, False)
    mg.coarse_sweeps = 2
    actual = mg.vcycle(b)
    np.testing.assert_array_equal(actual.get().view("u1"), expected.get().view("u1"))


@pytest.mark.parametrize("shape", [(1, 1, 513), (97, 7, 1), (7, 9, 13), (10, 8, 8)])
def test_restrict_matches_separate_residual_at_edges(shape):
    """Include partial warps, odd faces, ties and cancelled rows."""
    cp = gpu._cp
    A, b = _stencil(shape, np.float32)
    x = cp.ones_like(b)
    mg = gpu.GpuMultigrid.build(A)
    missing, rc, xc = mg._work[0]
    assert missing is None
    # Selected red rows have x=1 and residual b - (1 - weight).
    # Include both signs of zero in the other coefficients.
    rows = cp.asarray([
        (0., -(2.**-24)), (0., 2.**-25), (1., 0.), (1., 2.**-40),
        (1., -(2.**-50)), (np.inf, 1.), (0., -np.inf), (0., np.nan),
    ], dtype=cp.float32)
    if shape[-1] > 1:
        rows = rows[:shape[-1] // 2]
        front = (0, 0, slice(0, 2 * len(rows), 2))
        A[(slice(None), *front)] = -0.
        A[(0, *front)] = 1.
        A[(5, *front)] = 0.
        A[(6, *front)] = rows[:, 1]
        b[front] = rows[:, 0]
    r = cp.empty_like(b)
    gpu._residual(A, x, b, r)
    expected_b, expected_x = cp.empty_like(rc), cp.empty_like(xc)
    fine = tuple(map(np.int32, shape))
    coarse = tuple(map(np.int32, rc.shape))
    stopped = cp.zeros(8, cp.float64)
    for ac, state in [(gpu._NULL, gpu._NULL), (mg.levels[1], gpu._NULL), (mg.levels[1], stopped)]:
        gpu._kernel("restrict", b.dtype)(*gpu._stencil(rc.shape), (
            r, expected_b, *fine, *coarse, expected_x, ac, state))
        gpu._kernel("aggregate", b.dtype)(((rc.size + 31) // 32,), (256,), (
            A, x, b, *fine, rc, xc, ac, *coarse, state))
        for result, expected in [(rc, expected_b), (xc, expected_x)]:
            np.testing.assert_array_equal(result.get().view("u1"), expected.get().view("u1"))


@pytest.mark.parametrize("shape", [(1, 1, 513), (7, 11, 13), (8, 8, 8)])
def test_compact_matrix_rows_match_original_double_stencil(shape):
    """A whole block can need the fallback, including the partial last block."""
    cp = gpu._cp
    A, b = _stencil(shape, np.float32, symmetric=False)
    x = cp.ones_like(b)
    expected, actual = cp.empty_like(x), cp.empty_like(x)
    expected_dot, actual_dot = cp.empty_like(x), cp.empty_like(x)

    def check():
        for mode in (0, 1):
            gpu._kernel("residual", x.dtype)(*gpu._stencil(shape), (
                A, x, b, expected, *map(np.int32, shape), np.int32(mode), expected_dot))
            gpu._residual(A, x, b, actual, mode=mode, product=actual_dot)
            np.testing.assert_array_equal(actual.get().view("u1"), expected.get().view("u1"))
            np.testing.assert_array_equal(actual_dot.get().view("u1"), expected_dot.get().view("u1"))
            if not mode:
                # The non-symmetric equations need just the matrix product.
                gpu._residual(A, x, None, actual, mode=0)
                np.testing.assert_array_equal(actual.get().view("u1"), expected.get().view("u1"))

    check()
    # Coefficients at absent faces are not part of the row.
    A[1, 0] = np.nan
    A[4, :, -1] = np.inf
    A[6, :, :, -1] = -np.inf
    check()
    A.fill(0)
    A[0].fill(1.)
    b.fill(0)
    check()
    # Every row now cancels a nonzero diagonal product. Every thread
    # must have a space in the shared list for a second calculation.
    A[5, :, :, 1:] = 1.
    A[6, :, :, 0] = 1.
    check()
    # Add halfway cases, signed zero, extreme scales and non-finite values.
    values = [0., -0., -2.**-24, 2.**-25, 2.**-126, 2.**100, np.inf, -np.inf, np.nan]
    A[5].ravel()[:] = cp.asarray(np.resize(values, x.size), dtype=x.dtype)
    b.ravel()[::3] = -0.
    x.ravel()[7::11] = -0.
    check()


@pytest.mark.parametrize("shape", [(1, 1, 13), (5, 5, 4), (12, 21, 2), (21, 12, 2), (16, 16, 2)])
def test_final_float_grid_skips_missing_neighbours(shape):
    """At edges even non-finite, invisible coefficients must have no effect."""
    cp = gpu._cp
    A, rhs = _stencil(shape, np.float32)
    for d in range(3):
        for direction, side in enumerate((0, -1)):
            edge = [slice(None)] * 3
            edge[d] = side
            A[1 + 2 * d + direction][tuple(edge)] = np.nan
    mg = gpu.GpuMultigrid([A], coarse_sweeps=4)
    for special in (False, True):
        if special:
            # Force both exact zeros and uncertain quotients. Leave the
            # missing neighbours as NaNs to catch any unpadded read.
            limits = np.finfo(np.float32)
            diagonal = [1, -1, limits.tiny, 0, limits.max, np.inf, 1, 1, 1]
            A[0].ravel()[:] = cp.asarray(np.resize(diagonal, rhs.size), dtype=A.dtype)
            A[1:] = cp.where(cp.isnan(A[1:]), A[1:], -0.0)
            values = np.resize([-0., 1., -0., 0., -1.], rhs.size)
            rhs.ravel()[:] = cp.asarray(values, dtype=rhs.dtype)
        expected = cp.zeros_like(rhs)
        mg._smooth(A, rhs, expected, mg.coarse_sweeps, True)
        mg._smooth(A, rhs, expected, mg.coarse_sweeps, False)
        actual = mg.vcycle(rhs)
        np.testing.assert_array_equal(actual.get().view("u1"), expected.get().view("u1"))


@pytest.mark.parametrize("shape", [(5, 5, 4), (12, 21, 2), (21, 12, 2)])
def test_terminal_proposals_keep_the_original_double_rounding(shape):
    """Every black cell is one. Red tests straddle a tie or cancel exactly."""
    cp = gpu._cp
    A = np.zeros((7, *shape), np.float32)
    A[0].fill(1)
    i, j, k = np.indices(shape)
    red = (i > 0) & (i + 1 < shape[0]) & ((i + j + k) % 2 == 0)
    size = np.count_nonzero(red)
    A[1][red] = np.resize([2.**-24] * 5 + [2.**60], size)
    A[2][red] = np.resize([0., 2.**-48, -2.**-48, 2.**-37, -2.**-37, -2.**60], size)
    # In double, adding 1 to 2**60 loses the 1. A reordering of the
    # exact row could give 1, so keep the large intermediate in the bound.
    expected = (1. + A[1].astype(np.float64) + A[2]).astype(np.float32)
    mg = gpu.GpuMultigrid([cp.asarray(A)], coarse_sweeps=2)
    result = mg.vcycle(cp.ones(shape, dtype=cp.float32))
    np.testing.assert_array_equal(result.get().view("u4"), expected.view("u4"))
