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
def test_the_card_gives_the_processors_answer(double_cpu):
    res = fv3d.solve(_cube(), max_iter=800, tol=1e-6, device="gpu")
    assert res.converged
    assert _nu(res) == pytest.approx(double_cpu, rel=1e-6)
    res = fv3d.solve(_cube(), max_iter=800, tol=1e-6, device="gpu", precision="single")
    assert _nu(res) == pytest.approx(double_cpu, rel=1e-4)
