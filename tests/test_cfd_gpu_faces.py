"""The face cache and pressure queue preserve the requested update."""
from __future__ import annotations

import numpy as np
import pytest

from fyta.cfd import gpu, gpu_fv3d

pytestmark = pytest.mark.skipif(not gpu.available(), reason="requires CUDA")


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("shape", [(5, 7, 9), (1, 2, 3), (6, 8, 1)])
def test_faces_match_direct_stencils_on_both_sides(shape, dtype):
    """Unequal cell widths and properties, including a one-cell axis."""
    cp = gpu._cp
    rng = np.random.default_rng(98)
    grids = [np.cumsum(rng.uniform(1e-4, 2e-3, n + 1)) for n in shape]
    widths = [np.diff(g) for g in grids]
    values = np.exp(rng.uniform(-8, 6, shape))
    n = int(np.prod(shape))
    scratch = cp.empty((18, n), dtype=dtype)
    output = tuple(scratch[10:16].ravel().view(cp.float64)[:3 * n].reshape((3, *shape)))
    for thermal in (True, False):
        kernel = gpu_fv3d._fn("conductance" if thermal else "viscous", dtype)
        args = (*map(np.int32, shape), *map(cp.asarray, grids))
        properties = cp.asarray(values)
        if thermal:
            corrections = []
            for axis in range(3):
                dims = list(shape)
                dims[axis] += 1
                corrections.extend((cp.zeros(dims), cp.empty(dims), cp.zeros(dims, dtype=dtype),
                                    cp.zeros(dims, dtype=cp.uint8), cp.zeros(dims)))
            halves = cp.empty((3, *shape))
            gpu_fv3d._fn("correct", dtype)(*gpu._stencil(shape), (
                *map(np.int32, shape), cp.zeros(shape, dtype=cp.uint8), cp.zeros(shape, dtype=dtype),
                cp.zeros(shape), np.float64(1), *corrections, *args[3:], properties, *halves))
            kernel(*gpu._stencil(shape), (*args, *halves, *output))
        else:
            normal = cp.empty((3, *shape))
            kernel(*gpu._stencil(shape), (*args, properties, *normal, *output))
            normal_values = normal.get()
        result = [v.get() for v in output]
        for pos in np.ndindex(shape):
            val = values[pos]
            dx, dy, dz = (widths[i][pos[i]] for i in range(3))
            for axis in range(3):
                area = (dy * dz, dx * dz, dx * dy)[axis]
                if not thermal:
                    normal_value = normal_values[axis][pos]
                    assert normal_value == val * area / widths[axis][pos[axis]]
                    assert normal_value == val * (0.5 * area) / (0.5 * widths[axis][pos[axis]])
                face = grids[axis]
                i = pos[axis]
                for j in (i - 1, i + 1):
                    if not 0 <= j < shape[axis]:
                        continue
                    other = (*pos[:axis], j, *pos[axis + 1:])
                    adj = values[other]
                    if thermal:
                        hp, hn = 0.5 * widths[axis][i], 0.5 * widths[axis][j]
                        ref = area / (hp / val + hn / adj)
                    else:
                        here = 0.5 * (face[i] + face[i + 1])
                        there = 0.5 * (face[j] + face[j + 1])
                        half = 0.5 * area
                        ref = 2 * val * adj / (val + adj) * half / abs(there - here)
                    assert result[axis][min(pos, other)] == ref


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_pressure_prediction_cannot_overstep_convergence(dtype):
    """Switch abruptly from a long solve to identity, then zero residual."""
    cp = gpu._cp
    shape = (9, 17, 13)
    n = int(np.prod(shape))
    plan = gpu.LinearPlan.on(cp.empty((18, n), dtype), shape, symmetric=True, jacobi=False,
                             rtol=0.0, maxiter=9)
    plan.A.fill(0)
    plan.A[0].fill(2.01)
    plan.A[1, 1:] = 1
    plan.A[2, :-1] = 1
    rhs = cp.asarray(np.random.default_rng(53).random(shape), dtype=dtype)
    plan.b[:] = rhs
    plan.x.fill(0)
    assert plan.solve() == 9

    plan.A.fill(0)
    plan.A[0].fill(1)
    plan.x.fill(0)
    assert plan.solve() == 1
    np.testing.assert_array_equal(plan.x.get(), rhs.get())
    assert plan.solve() == 0
    np.testing.assert_array_equal(plan.x.get(), rhs.get())


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("shape", [(4, 7, 3), (1, 2, 9), (7, 5, 11)])
def test_unpacking_and_local_changes_match_separate_expressions(shape, dtype):
    """Use nonsymmetric strides and retain the separate multiply rounding."""
    from fyta.cfd import fv3d

    cp = gpu._cp
    rng = np.random.default_rng(131)
    gather = gpu_fv3d._fn("take_velocity", dtype)
    for axis, perm in enumerate(fv3d._PERMS):
        dims = list(shape)
        dims[axis] += 1
        field = rng.standard_normal(dims).astype(dtype)
        field.ravel()[::17] = -0.0
        weight = rng.uniform(1e-14, 1e-3, dims).astype(dtype)
        old = cp.asarray(rng.standard_normal(dims))
        out, delta = cp.empty_like(old), cp.empty_like(old)
        corrected = cp.empty(dims, dtype=dtype)
        x = cp.asarray(field.transpose(perm).copy())
        d = cp.asarray(weight.transpose(perm).copy())
        gather(*gpu._stencil(dims), (np.int32(axis), *map(np.int32, dims),
                                    x, d, old, out, corrected, delta))
        np.testing.assert_array_equal(out.get().view("u1"), field.astype("d").view("u1"))
        np.testing.assert_array_equal(corrected.get().view("u1"), weight.view("u1"))
        np.testing.assert_array_equal(delta.get(), cp.abs(out - old).get())

    temperature = gpu_fv3d._fn("take_temperature", dtype)
    fixed = cp.asarray(rng.normal(30, 6, shape))
    solution = cp.asarray(rng.normal(30, 6, shape), dtype=dtype)
    delta = cp.empty_like(fixed)
    for alpha in (0.1, 0.85, 1.0):
        output = fixed.copy()
        result = fixed + alpha * (solution.astype(cp.float64) - fixed)
        gpu_fv3d._launch(temperature, fixed.size,
                         (np.int64(fixed.size), solution, output, np.float64(alpha), delta))
        np.testing.assert_array_equal(output.get().view("u1"), result.get().view("u1"))
        np.testing.assert_array_equal(delta.get(), cp.abs(result - fixed).get())


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_energy_limiter_preserves_turns_and_nonfinite_ratios(dtype):
    """One outward flow on a three-cell line isolates the deferred heat flux."""
    cp = gpu._cp
    shape = (3, 1, 1)
    launch = gpu_fv3d._fn("energy", dtype)
    grids = tuple(cp.arange(n + 1, dtype=cp.float64) for n in shape)
    zero = cp.zeros(shape)
    kinds = cp.full((6, 3, 3), 3, dtype=cp.int64)
    u = cp.zeros((4, 1, 1))
    u[2] = 1
    v = cp.zeros((3, 2, 1))
    w = cp.zeros((3, 1, 2))
    A, b = cp.empty((7, *shape), dtype), cp.empty(shape, dtype)
    for before, after in [(1.0, 2.0), (0.0, -2.0), (-3.0, -1.0), (-4.0, 2.0),
                          (2.0, -1.0), (-2.0, 0.0), (1e300, 1e-20)]:
        field = cp.asarray([before, 0.0, after]).reshape(shape)
        launch(*gpu._stencil(shape), (
            *map(np.int32, shape), *grids, cp.ones_like(zero), zero, cp.full(shape, cp.nan),
            cp.full(shape, -1, dtype=cp.int64), u, v, w, field, np.float64(1),
            kinds, cp.zeros(kinds.shape), cp.zeros(kinds.shape, dtype=cp.uint8),
            np.int32(3), np.int32(3), np.float64(1), A, b, zero, zero, zero))
        ratio = -before / after if after else 0.0
        limiter = (ratio + abs(ratio)) / (1.0 + abs(ratio))
        # The row starts at +0 and subtracts the face correction.
        expected = dtype(0.0 - (0.0 + 0.5 * limiter * after))
        np.testing.assert_equal(b.get()[1, 0, 0], expected)


@pytest.mark.parametrize("precision", ["single", "double"])
@pytest.mark.parametrize("initial_dtype", [np.float64, np.float32])
def test_prescribed_velocities_stay_exact_after_restart(precision, initial_dtype):
    from fyta.cfd import fv3d
    from tests.test_cfd_precision_gpu import _cube

    case = _cube(n=9)
    case.sides[0].kind[1:3, 3] = fv3d.INLET
    case.sides[0].vn[1:3, 3] = 0.3123456789
    case.sides[1].kind[:] = fv3d.OPENING
    case.solid[3:5, 6, 1:3] = True
    initial = []
    prescribed = []
    for axis in range(3):
        shape = fv3d._fixed_faces(case, axis)[0].shape
        initial.append(np.full(shape, 0.01, dtype=initial_dtype))
        values = np.full(shape, np.nan)
        values[3, 2, 1] = (axis + 1) * np.nextafter(0.125, 1.0)
        values[4, 2, 3] = -0.0
        prescribed.append(values)
    case.ufix = prescribed
    session = gpu_fv3d.CoupledSession()
    u, v, w = initial
    current = fv3d.Result3D(case, u, v, w, np.zeros(case.shape), np.full(case.shape, 0.5),
                            0, False, 0.0, [])
    for _ in range(2):
        current = fv3d.solve(case, max_iter=4, device="gpu", precision=precision,
                             init=current, _card=session)
        for axis, field in enumerate((current.u, current.v, current.w)):
            mask, target = fv3d._fixed_faces(case, axis)
            np.testing.assert_array_equal(field[mask].view("u8"), target[mask].view("u8"))
    session.clear()
