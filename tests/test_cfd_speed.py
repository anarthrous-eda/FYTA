"""Numerical checks for work reused within one air solve."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from fyta.cfd import fv3d, linsolve as ls, radiation

pytestmark = pytest.mark.threads


def test_exchange_change_includes_every_layer_body_and_sink():
    from fyta.cfd.coupling import _exchange_change
    from fyta.thermal import _exchange

    def state():
        return SimpleNamespace(t_nodes=np.zeros((4, 15)), bodies_c={"U1": 30.0},
                               sinks={"HS1": SimpleNamespace(t_c=20.0)})

    old, new = state(), state()
    new.sinks["HS1"].t_c -= 2.0
    for expected in (2.0, 3.0, 4.0):
        if expected == 3.0:
            new.bodies_c["U1"] += 3.0
        if expected == 4.0:
            new.t_nodes[-1, -1] = -4.0
        assert _exchange_change(new, old, _exchange) == _exchange_change(new, old) == expected
    new.t_nodes[1, 5] = np.nan
    assert np.isnan(_exchange_change(new, old, _exchange))


@pytest.mark.parametrize("initial", [False, True])
def test_columns_preserve_relaxation_of_each_node(initial):
    from fyta.cfd.coupling import _FaceColumns
    from fyta.thermal.fem import Face

    rng = np.random.default_rng(627)
    shape = (8, 12, 4)
    # Repeated patches in some columns, none in others. Pairs of nodes
    # in the same column can also start with different film coefficients.
    nodes = np.arange(192) % (shape[0] * shape[1])
    ij = np.unravel_index(nodes, shape[:2])
    solid = rng.integers([7, 12, 4], size=(450, 3))
    area = rng.random(len(solid)) * 1e-6
    patches = SimpleNamespace(solid=solid, area=area)
    mask = rng.random(len(solid)) > 0.4
    selected = tuple(solid[mask, :2].T)
    h, rise = (rng.random((2, nodes.size)) if initial else (None, None))
    face = Face(solved_h=h, solved_air_rise=rise)
    lookup = _FaceColumns(face, nodes, shape, patches, mask)

    for relaxation in (0.7, 1.0, 0.3, 0.7):
        def blend(old, new, r=relaxation):
            return new if old is None else old + r * (new - old)

        k, air = rng.random(len(solid)), rng.uniform(20, 90, len(solid))
        lookup.update(k, air, 31., blend)
        kk, ka, aa = np.zeros((3, *shape[:2]))
        np.add.at(kk, selected, k[mask])
        np.add.at(ka, selected, k[mask] * air[mask])
        np.add.at(aa, selected, area[mask])
        h = blend(h, np.where(aa > 0, kk / np.maximum(aa, 1e-30), 0.)[ij])
        rise = blend(rise, np.where(kk > 0, ka / np.maximum(kk, 1e-30), 31.)[ij] - 31.)
        assert face.solved_h is not None and face.solved_air_rise is not None
        np.testing.assert_array_equal(face.solved_h, h)
        np.testing.assert_array_equal(face.solved_air_rise, rise)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_fused_updates_use_the_stored_residual_for_the_norm(dtype):
    rng = np.random.default_rng(719)
    shape = (37, 19, 13)
    x, p, r, q = [rng.normal(size=shape).astype(dtype) for _ in range(4)]
    expected_x = np.empty_like(x)
    expected_r = np.empty_like(r)
    a = 0.37121300723
    ls._axpby(1.0, x, a, p, expected_x)
    ls._axpby(1.0, r, -a, q, expected_r)
    expected_norm = ls.dot(expected_r, expected_r)
    out = np.empty_like(r)
    assert ls._difference_norm(r, q, a, out) == expected_norm
    np.testing.assert_array_equal(out, expected_r)
    assert ls._pcg_update(x, p, r, q, a) == expected_norm
    np.testing.assert_array_equal(x, expected_x)
    np.testing.assert_array_equal(r, expected_r)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_coarsening_by_plane_preserves_odd_boundary_blocks(dtype):
    rng = np.random.default_rng(291)
    A = rng.uniform(0, 1, (7, 39, 32, 19)).astype(dtype)
    A[0] += 8
    original = A.copy()
    expected = np.empty((7, 20, 16, 10), dtype)
    actual = np.full_like(expected, np.nan)
    ls._coarsen_serial(A, expected)
    ls._coarsen_parallel(A, actual)
    np.testing.assert_array_equal(expected, actual)
    np.testing.assert_array_equal(A, original)


def test_thin_pressure_policy_only_omits_isolated_unit_rows_on_coarsening():
    A = np.zeros((7, 4, 2, 2))
    A[0] = 1.0
    A[0, 0, 0, 0] = 0.25
    A[1, 1, 0, 0] = 0.125  # a non-isolated unit diagonal
    original = A.copy()
    coarse = ls.Multigrid.build(A, cutoff=2, skip_fixed=True).levels[-1]
    expected = np.zeros((7, 2, 1, 1))
    expected[0, 0] = 0.25 + 1 - 0.125
    expected[0, 1] = 1  # isolated whole block gets a safe diagonal
    np.testing.assert_array_equal(coarse, expected)
    np.testing.assert_array_equal(A, original)
    default = ls.Multigrid.build(A, cutoff=2).levels[-1]
    np.testing.assert_array_equal(default[0, :, 0, 0], [7.125, 8])


def test_krylov_breakdown_counts_only_the_steps_attempted():
    # A zero denominator ends the iteration immediately. Previously this
    # looked like 100 steps, masking the source of an apparent slow solve.
    A = np.zeros((7, 4, 3, 2))
    b = np.ones(A.shape[1:])
    for solver in (ls.pcg, ls.bicgstab):
        for cap, expected in ((100, 1), (0, 0)):
            x = np.zeros_like(b)
            info = solver(A, b, x, maxiter=cap)
            assert not info.converged and info.iterations == expected
            assert info.residual == 1.0
            np.testing.assert_array_equal(x, np.zeros_like(x))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_serial_sweeps_and_coarse_work_match_parallel(dtype):
    rng = np.random.default_rng(719)
    shape = (11, 8, 5)
    A = rng.uniform(0, 1, (7, *shape)).astype(dtype)
    A[0] = 7
    A[0, 1, 2, 3] = 0
    b = rng.normal(size=shape).astype(dtype)
    x = rng.normal(size=shape).astype(dtype)
    ref = x.copy()
    for forward, sweeps in ((True, 60), (False, 60), (True, 2)):
        ls.smooth(A, b, x, sweeps, forward)
        for _ in range(sweeps):
            for c in ((0, 1) if forward else (1, 0)):
                ls._rbgs_colour(A, b, ref, c)
        np.testing.assert_array_equal(x, ref)
    r = np.empty_like(x)
    rc = np.empty((6, 4, 3), dtype)
    want = np.empty_like(rc)
    ls.residual(A, ref, b, r)
    ls._restrict(r, want)
    ls._residual_restrict_serial(A, x, b, r, rc)
    np.testing.assert_array_equal(rc, want)
    ls._prolong_add(want, ref)
    ls._prolong_serial(rc, x)
    np.testing.assert_array_equal(x, ref)


def test_coarse_work_is_reset_and_previous_corrections_survive():
    rng = np.random.default_rng(72)
    shape = (26, 18, 13)
    A = rng.uniform(0.0, 1.0, (7, *shape))
    A[0] = 8
    b = rng.normal(size=shape)
    mg = ls.Multigrid.build(A)
    before = mg.vcycle(b)
    keep = before.copy()
    B = A * 2
    mg.refresh(B)
    np.testing.assert_array_equal(mg.vcycle(3*b), ls.Multigrid.build(B).vcycle(3*b))
    np.testing.assert_array_equal(before, keep)
    np.testing.assert_array_equal(mg.vcycle(np.zeros_like(b)), 0.0)
    with pytest.raises(ValueError):
        mg.refresh(B.astype(np.float32))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("shape", [(1, 513, 1), (41, 20, 5), (25, 23, 15), (38, 35, 32)])
@pytest.mark.parametrize("sweeps", [(1, 1), (2, 2), (2, 3)])
def test_packed_intermediate_levels_keep_the_original_vcycle(dtype, shape, sweeps, monkeypatch):
    rng = np.random.default_rng(141)
    A = rng.uniform(-0.2, 0.9, (7, *shape)).astype(dtype)
    A[0] += 7
    b = rng.standard_normal(shape).astype(dtype)
    mg = ls.Multigrid.build(A, nu1=sweeps[0], nu2=sweeps[1])
    for iteration in range(4):
        if iteration == 2:
            # A zero pivot must keep its prolonged correction.
            A[0, 0, 2, 0] = 0
            mg.refresh(A)
        if iteration == 3:
            A[0] += 3
            A[1:] *= 0.75
            mg.refresh(A)
        with monkeypatch.context() as mp:
            mp.setattr(ls, "PACKED_CELLS", 0)
            expected = mg.vcycle(b)
        np.testing.assert_array_equal(mg.vcycle(b), expected)
        b *= -2
    assert mg._colours


@pytest.mark.parametrize("axis", range(3))
def test_staggered_correction_matches_padding(axis):
    rng = np.random.default_rng(axis)
    pc = rng.normal(size=(5, 4, 3))
    shape = list(pc.shape)
    shape[axis] += 1
    v, d, values = rng.normal(size=(3, *shape))
    fixed = rng.random(size=shape) < 0.2
    lo, hi = [(0, 0)] * 3, [(0, 0)] * 3
    lo[axis], hi[axis] = (1, 0), (0, 1)
    expected = np.where(fixed, values, v + d * (np.pad(pc, lo) - np.pad(pc, hi)))
    fv3d._correct_velocity(axis, pc, d, v, fixed, values)
    np.testing.assert_array_equal(v, expected)


def test_sutherland_and_conducting_solids():
    f = SimpleNamespace(t_ref=21.0, mu=1.81e-5, k=0.026)
    t = np.linspace(-40, 260, 60).reshape(5, 4, 3)
    solid = t > 140
    solid_k = np.full_like(t, 200)
    tb, mu, k = (np.empty_like(t) for _ in range(3))
    fv3d._update_properties(t, solid, solid_k, f.t_ref, f.mu, f.k, tb, mu, k)
    want, viscosity, conduction = fv3d.air_properties(t, f)
    np.testing.assert_array_equal(tb, want)
    np.testing.assert_allclose(mu, np.where(solid, f.mu, viscosity), rtol=1e-14)
    np.testing.assert_allclose(k, np.where(solid, solid_k, conduction), rtol=1e-14)


def test_radiation_uses_current_surface_and_side_temperatures():
    # Two rays hit a solid and one leaves by the bottom side. Air values
    # (including NaNs) must never enter the average.
    hits = np.array([[1, -5, 1]], np.int32)
    view = radiation.View(hits, (2, 1, 1))
    for surface, bottom in ((45.0, 20.0), (55.0, 31.0)):
        cells = np.array([np.nan, surface]).reshape(view.shape)
        walls = [99.0] * 6
        walls[4] = bottom
        k = radiation.KELVIN
        expected = ((2 * (k + surface)**4 + (k + bottom)**4) / 3)**0.25 - k
        assert view.surroundings(cells, walls)[0] == pytest.approx(expected, abs=1e-11)
    with pytest.raises(ValueError):
        view.surroundings(np.ones((1, 1, 1)), walls)


def test_wall_distance_is_reused_only_for_each_grid_of_one_run(monkeypatch):
    from fyta.cfd import turbulence as turb

    calls = []

    def measure(case):
        calls.append(case)
        return np.ones(1), np.ones(1)

    monkeypatch.setattr(turb, "wall_scales", measure)
    inner, outer = object(), object()
    run = turb.FixedWalls()
    assert run.scales(inner) is run.scales(inner)
    assert run.scales(outer) is run.scales(outer)
    assert len(calls) == 2
    assert turb.FixedWalls().scales(inner) is not run.scales(inner)
    assert turb.Lvel().scales(inner) is not turb.Lvel().scales(inner)
    assert calls == [inner, outer, inner, inner, inner]


def test_gpu_lvel_newton_agrees_with_numpy():
    from fyta.cfd import gpu, turbulence as turb

    if not gpu.available():
        pytest.skip("CUDA unavailable")
    reynolds = np.r_[-1.0, 0.0, np.logspace(-14, 10, 5000)]
    got = turb.spalding_u_plus(gpu.to_device(reynolds))
    np.testing.assert_allclose(gpu.to_host(got), turb.spalding_u_plus(reynolds),
                               rtol=2e-13, atol=1e-14)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_product_and_first_jacobi_step_use_matrix_precision(dtype):
    rng = np.random.default_rng(392)
    shape = (17, 19, 29)
    A = rng.uniform(-0.3, 1, (7, *shape)).astype(dtype)
    A[0, ::3, 1::3, :] = 0
    x, b = [rng.normal(size=shape).astype(dtype) for _ in range(2)]
    expected = np.empty_like(b)
    result = np.empty_like(b)
    ph = np.empty_like(b)
    ls.matvec(A, x, expected)
    norm = ls._product_dot(A, x, result, b)
    assert norm == ls.dot(expected, b)
    np.testing.assert_array_equal(result, expected)

    inverse = np.zeros_like(A[0])
    np.divide(1.0, A[0], out=inverse, where=A[0] != 0)
    ls.residual(A, x, b, expected)
    for direction in (None, ph):
        norm = ls._initial_norm(A, x, b, result, direction)
        assert norm == ls.dot(expected, expected)
        np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(ph, inverse * expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("shape", [(1, 23, 1), (1, 1, 17), (7, 7, 5), (12, 21, 2), (8, 8, 8)])
def test_packed_coarsest_level_matches_both_sweep_directions(dtype, shape):
    rng = np.random.default_rng(311)
    # Deliberately non-zero coefficients pointing outside the grid should
    # never contribute. Include zero pivots and incomplete colour pairs.
    A = rng.uniform(-0.3, 1.0, (7, *shape)).astype(dtype)
    A[0] += 8
    A[0, ::3, ::5, ::3] = 0
    mg = ls.Multigrid.build(A)
    for scale in (1, 2):
        matrix = A * scale
        mg.refresh(matrix)
        b = rng.normal(size=shape).astype(dtype)
        ref = np.zeros_like(b)
        ls.smooth(matrix, b, ref, mg.coarse_sweeps, True)
        ls.smooth(matrix, b, ref, mg.coarse_sweeps, False)
        np.testing.assert_array_equal(mg.vcycle(b), ref)
