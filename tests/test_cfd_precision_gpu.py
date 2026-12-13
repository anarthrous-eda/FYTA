"""The solved air's single precision and graphics-card solves give the
double-precision processor solve's answer (fyta.cfd.fv3d ``precision``,
``device``; fyta.cfd.gpu). The card's tests are skipped without one."""
from __future__ import annotations

import numpy as np
import pytest

from fyta.cfd import fv2d, fv3d
from fyta.cfd import linsolve as ls


def _cube(ra: float = 1e5, n: int = 16) -> fv3d.Case3D:
    f = fv2d.stretched(0.0, 1.0, n, 1.5)
    pr = 0.71
    fl = fv3d.Fluid(rho=1.0, mu=pr, cp=1.0, k=1.0, beta=1.0, g=(0.0, -ra * pr, 0.0), t_ref=0.5)
    sides = []
    for a in range(3):
        sh = tuple(n for b in range(3) if b != a)
        for end in range(2):
            sides.append(fv3d.Side3D.uniform(sh, fv3d.WALL, t=1.0 - end, t_fixed=True) if a == 0
                         else fv3d.Side3D.uniform(sh, fv3d.WALL))
    return fv3d.Case3D(f.copy(), f.copy(), f.copy(), fl, sides)


def _nu(res: fv3d.Result3D) -> float:
    return float(-res.boundary_heat()[0].sum())


@pytest.fixture(scope="module")
def double_cpu() -> float:
    return _nu(fv3d.solve(_cube(), max_iter=800, tol=1e-6))


def test_single_precision_gives_the_same_answer(double_cpu):
    res = fv3d.solve(_cube(), max_iter=800, tol=1e-6, precision="single")
    assert res.converged
    assert _nu(res) == pytest.approx(double_cpu, rel=1e-4)


def test_the_multigrid_keeps_the_matrix_type():
    A = np.zeros((7, 8, 8, 8), np.float32)
    A[1:] = 1.0
    A[0] = 6.5
    mg = ls.Multigrid.build(A)
    assert all(lv.dtype == np.float32 for lv in mg.levels)
    assert mg.vcycle(np.ones((8, 8, 8), np.float32)).dtype == np.float32


def _gpu():
    from fyta.cfd import gpu
    return gpu if gpu.available() else None


needs_gpu = pytest.mark.skipif(_gpu() is None, reason="no CUDA card / CuPy")


@needs_gpu
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_the_cards_solvers_match_the_processors(dtype):
    gpu = _gpu()
    assert gpu is not None
    rng = np.random.default_rng(0)
    n = (24, 18, 12)
    A = np.zeros((7, *n))
    for m in range(1, 7):
        A[m] = 1.0 + 0.5 * rng.random(n)
    A[1][0] = A[2][-1] = 0.0
    A[3][:, 0] = A[4][:, -1] = 0.0
    A[5][:, :, 0] = A[6][:, :, -1] = 0.0
    A[0] = A[1:].sum(0) + 0.01
    A = A.astype(dtype)
    b = rng.random(n).astype(dtype)
    tol = 1e-12 if dtype == np.float64 else 1e-4
    xc = np.zeros(n, dtype)
    ls.pcg(A, b, xc, rtol=1e-8, maxiter=500)
    xg = gpu.to_device(np.zeros(n, dtype))
    gpu.pcg(gpu.to_device(A), gpu.to_device(b), xg, rtol=1e-8, maxiter=500)
    assert np.abs(gpu.to_host(xg) - xc).max() <= tol * max(np.abs(xc).max(), 1.0) + 1e-6
    # the coarse levels are the processor's
    mgc = ls.Multigrid.build(A.copy())
    mgg = gpu.GpuMultigrid.build(gpu.to_device(A))
    assert [lv.shape for lv in mgc.levels] == [tuple(lv.shape) for lv in mgg.levels]
    assert np.allclose(gpu.to_host(mgg.levels[1]), mgc.levels[1], rtol=1e-5)


@needs_gpu
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_the_coarsest_smoothing_in_one_launch_is_the_sweeps(dtype):
    """The coarsest grid's 2 x 60 red-black sweeps in one kernel launch give
    exactly what the sweeps launched one by one give."""
    gpu = _gpu()
    assert gpu is not None
    cp = gpu._cp
    rng = np.random.default_rng(1)
    n = (8, 7, 9)
    A = np.zeros((7, *n))
    for m in range(1, 7):
        A[m] = 1.0 + rng.random(n)
    A[1][0] = A[2][-1] = 0.0
    A[3][:, 0] = A[4][:, -1] = 0.0
    A[5][:, :, 0] = A[6][:, :, -1] = 0.0
    A[0] = A[1:].sum(0) + 0.05
    Ad = gpu.to_device(A.astype(dtype))
    b = gpu.to_device(rng.random(n).astype(dtype))
    mg = gpu.GpuMultigrid([Ad])
    one = mg.vcycle(b)                                   # the coarsest: one launch
    x = cp.zeros_like(b)
    mg._smooth(Ad, b, x, mg.coarse_sweeps, True)
    mg._smooth(Ad, b, x, mg.coarse_sweeps, False)
    assert np.array_equal(gpu.to_host(one), gpu.to_host(x))


@needs_gpu
def test_the_card_gives_the_processors_answer(double_cpu):
    res = fv3d.solve(_cube(), max_iter=800, tol=1e-6, device="gpu")
    assert res.converged
    assert _nu(res) == pytest.approx(double_cpu, rel=1e-6)
    res = fv3d.solve(_cube(), max_iter=800, tol=1e-6, device="gpu", precision="single")
    assert _nu(res) == pytest.approx(double_cpu, rel=1e-4)


def _channel_case():
    """A small channel with an inlet, an opening, walls, symmetry, a held
    block and a conducting one: every boundary and solid path of the
    kernels."""
    from studies.meinders_cube import case as mc
    cc = mc.build(4440, fine_mm=2.0, max_mm=6.0, up_h=2.0, down_h=4.0, half_width_h=2.0)
    return cc.case


@needs_gpu
def test_the_full_card_iteration_is_the_processors():
    """Laminar, double precision: the card's every-iteration path gives the
    processor's fields to round-off after the same iterations."""
    cpu = fv3d.solve(_channel_case(), max_iter=40, tol=1e-12)
    card = fv3d.solve(_channel_case(), max_iter=40, tol=1e-12, device="gpu")
    assert card.iterations == cpu.iterations == 40
    for a, b in ((card.u, cpu.u), (card.v, cpu.v), (card.w, cpu.w), (card.T, cpu.T)):
        assert np.abs(a - b).max() <= 1e-6 * max(np.abs(b).max(), 1.0)


@needs_gpu
@pytest.mark.parametrize("cap", [True, False])
def test_lvel_on_the_card_is_the_processors(cap):
    """LVEL, capped and bare: the card works out the eddy viscosity with the
    processor's code, so the fields and the viscosity match to round-off."""
    from fyta.cfd import turbulence as turb
    opts = turb.Lvel() if cap else turb.UNCAPPED
    cpu = fv3d.solve(_channel_case(), max_iter=40, tol=1e-12, turbulence="lvel", lvel=opts)
    card = fv3d.solve(_channel_case(), max_iter=40, tol=1e-12, turbulence="lvel", lvel=opts,
                      device="gpu")
    assert card.mu_t is not None and cpu.mu_t is not None
    assert card.mu_t.max() > 0
    for a, b in ((card.u, cpu.u), (card.T, cpu.T), (card.mu_t, cpu.mu_t)):
        assert np.abs(a - b).max() <= 1e-6 * max(np.abs(b).max(), 1.0)


@needs_gpu
def test_nested_sides_on_the_card_are_the_processors():
    """A fine grid nested in a coarse one, its sides given by the coarse
    answer: the card's kernels take them as the processor's do."""
    from fyta.cfd import mesh
    from fyta.cfd.nest import Nest
    lo, hi = (-60.0, -60.0, -51.6), (160.0, 120.0, 120.0)
    solids = [mesh.Solid("board", (0.0, 0.0, -1.6), (100.0, 60.0, 0.0)),
              mesh.Solid("part", (30.0, 20.0, 0.0), (50.0, 40.0, 4.0))]
    fl = fv3d.Fluid.air(25.0, g=(0.0, 0.0, -9.80665))

    def case_of(g):
        xf, yf, zf = (np.asarray(f) * 1e-3 for f in (g.xf, g.yf, g.zf))
        sides = [fv3d.Side3D.uniform(tuple(g.shape[b] for b in range(3) if b != f // 2),
                                     fv3d.OPENING, t=25.0) for f in range(6)]
        cs = fv3d.Case3D(xf, yf, zf, fl, sides)
        held = g.owner >= 0
        cs.solid = held.copy()
        cs.k = np.where(held, 1e4, fl.k)
        cs.tfix = np.where(g.owner == 0, 45.0, np.where(g.owner == 1, 70.0, np.nan))
        cs.zone = np.where(held, g.owner, -1).astype(np.int64)
        return cs

    n = mesh.build_nested(lo, hi, solids, fine_mm=4.0, max_mm=10.0)
    assert n is not None
    outs = []
    for dev in ("cpu", "gpu"):
        nest = Nest(n, case_of(n.inner), case_of(n.outer))
        ri, _ro = nest.solve(60, None, None, tol=1e-12, device=dev)
        outs.append(ri)
    a, b = outs
    assert np.abs(a.T - b.T).max() < 1e-6 * np.abs(b.T).max()
    assert np.abs(a.w - b.w).max() < 1e-6 * max(np.abs(b.w).max(), 1e-3)
