"""The structured solvers (fyta.cfd.linsolve) against SciPy's direct solve."""
from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

from fyta.cfd import linsolve as ls

pytestmark = pytest.mark.threads


def _to_csr(A):
    n0, n1, n2 = A.shape[1:]
    idx = np.arange(n0 * n1 * n2).reshape(n0, n1, n2)
    rows, cols, vals = [idx.ravel()], [idx.ravel()], [A[0].ravel()]
    for m, (di, dj, dk) in enumerate(((-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0),
                                      (0, 0, -1), (0, 0, 1)), start=1):
        sl_from = tuple(slice(max(0, -d), n - max(0, d)) for d, n in zip((di, dj, dk),
                                                                       (n0, n1, n2), strict=True))
        sl_to = tuple(slice(max(0, d), n - max(0, -d)) for d, n in zip((di, dj, dk),
                                                                      (n0, n1, n2), strict=True))
        rows.append(idx[sl_from].ravel())
        cols.append(idx[sl_to].ravel())
        vals.append(-A[m][sl_from].ravel())
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                         shape=(idx.size, idx.size))


def _diffusion(k: np.ndarray, conv: float = 0.0) -> np.ndarray:
    """A 7-point conduction matrix on a unit-spaced grid with conductivity
    *k* (harmonic means across faces), Dirichlet 0 outside, and an upwind
    convection along +x of strength *conv*."""
    n0, n1, n2 = k.shape
    A = np.zeros((7, n0, n1, n2))
    for m, ax, d in ((1, 0, -1), (2, 0, 1), (3, 1, -1), (4, 1, 1), (5, 2, -1), (6, 2, 1)):
        kn = np.roll(k, -d, axis=ax)
        c = 2 * k * kn / (k + kn)
        edge = [slice(None)] * 3
        edge[ax] = 0 if d < 0 else -1
        A[m] = c
        A[0] += c
        A[m][tuple(edge)] = 0.0             # the outside is a fixed 0: stays on the diagonal
    A[1] += conv                             # inflow from the west
    A[0] += conv
    A[1][0] = 0.0
    return A


def test_pcg_matches_a_direct_solve():
    rng = np.random.default_rng(0)
    A = _diffusion(np.ones((20, 17, 9)))
    b = rng.normal(size=(20, 17, 9))
    x = np.zeros_like(b)
    info = ls.pcg(A, b, x, rtol=1e-10, maxiter=300)
    assert info.converged and info.iterations < 60
    ref = spsolve(_to_csr(A).tocsc(), b.ravel()).reshape(b.shape)
    assert np.abs(x - ref).max() < 1e-7 * np.abs(ref).max()


def test_bicgstab_on_a_nonsymmetric_matrix():
    rng = np.random.default_rng(1)
    A = _diffusion(np.ones((16, 12, 10)), conv=3.0)
    b = rng.normal(size=(16, 12, 10))
    for mg in (None, ls.Multigrid.build(A)):
        x = np.zeros_like(b)
        info = ls.bicgstab(A, b, x, mg, rtol=1e-10, maxiter=400)
        assert info.converged
        ref = spsolve(_to_csr(A).tocsc(), b.ravel()).reshape(b.shape)
        assert np.abs(x - ref).max() < 1e-7 * np.abs(ref).max()


def test_multigrid_copes_with_a_thousandfold_conductivity_jump():
    k = np.full((24, 24, 12), 0.026)
    k[8:16, 8:16, 4:8] = 30.0                # a solid block in air
    A = _diffusion(k)
    b = np.zeros(k.shape)
    b[10:14, 10:14, 5:7] = 1.0
    x = np.zeros_like(b)
    info = ls.pcg(A, b, x, rtol=1e-9, maxiter=300)
    assert info.converged and info.iterations < 80
    ref = spsolve(_to_csr(A).tocsc(), b.ravel()).reshape(b.shape)
    assert np.abs(x - ref).max() == pytest.approx(0.0, abs=1e-6 * np.abs(ref).max())
