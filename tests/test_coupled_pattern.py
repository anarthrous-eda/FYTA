"""The changed pattern's diagonal gives the same one-based solver indices."""
from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from fyta.thermal import fem as F


@pytest.mark.parametrize("n", [1, 7, 41])
@pytest.mark.parametrize("density", [0.0, 0.15, 1.0])
def test_couplings_keep_both_the_diagonal_and_the_upper_triangle(monkeypatch, n, density):
    k = sp.random(n, n, 0.17, random_state=21, format="csr") + sp.eye(n, format="csr")
    k.sort_indices()
    more = sp.random(n, n, density, random_state=17, format="csr")
    more.sort_indices()
    original = F._diagonal_positions(k)
    assert original is not None
    indptr, indices, diag, at, keep = F._coupled_pattern(
        k.indptr.astype(np.int64), k.indices, original, more)
    both = k + more
    both.sort_indices()
    assert np.array_equal(indptr, both.indptr)
    assert np.array_equal(indices, both.indices)
    expected = F._diagonal_positions(both)
    assert expected is not None and np.array_equal(diag, expected)
    assert np.array_equal(indices[at], more.indices)
    if keep is not None:
        assert np.array_equal(indices[keep], k.indices)
    unchanged = F._diagonal_positions(k)
    assert unchanged is not None and np.array_equal(original, unchanged)

    # Inspect the actual inputs to the optional runtime without requiring it.
    monkeypatch.setattr(F, "_new_pardiso", lambda _: None)
    monkeypatch.setattr(F._Pardiso, "_call", lambda self, phase: None)
    plain, shifted = F._Pardiso(), F._Pardiso(diag)
    plain.analyse(indptr, indices)
    shifted.analyse(indptr, indices)
    for name in ("_ia", "_ja", "_upper"):
        assert np.array_equal(getattr(plain, name), getattr(shifted, name))
    plain.release()
    shifted.release()
