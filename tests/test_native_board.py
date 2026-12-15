"""Compare the optional Windows board setup with the standard Numba implementation."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from scipy import sparse

from fyta.thermal import _aggregation as setup
from fyta.thermal import _native


def test_optional_import(monkeypatch):
    def unavailable(name):
        raise ImportError(name)

    monkeypatch.setattr(_native, "import_module", unavailable)
    setup._extension.cache_clear()
    try:
        assert setup._extension() is None
    finally:
        setup._extension.cache_clear()


@pytest.fixture
def compiled():
    module = pytest.importorskip("fyta.thermal._board_setup")
    if not all(hasattr(module, name) for name in ("prolongation", "coarse_matrix")):
        pytest.skip("Extension lacks one or more hierarchy operations")
    return module


@pytest.mark.parametrize("missing", [None, "prolongation", "coarse_matrix"])
def test_hierarchy_values_and_order(compiled, monkeypatch, missing):
    n = 16_773
    a = sparse.diags([-1., -.35, -.2, 3.5, -.2, -.35, -1.],
                     [-130, -3, -1, 0, 1, 3, 130], shape=(n, n), format="csr")
    assert setup._extension() is compiled
    with monkeypatch.context() as patch:
        patch.setattr(setup, "_extension", lambda: None)
        levels, inverse = setup.hierarchy(a)

    def unexpected(*_):
        pytest.fail("Used Numba during the compiled trial")

    if missing:
        available = "prolongation" if missing == "coarse_matrix" else "coarse_matrix"
        partial = SimpleNamespace(**{available: getattr(compiled, available)})
        monkeypatch.setattr(setup, "_extension", lambda: partial)
    if missing != "prolongation":
        monkeypatch.setattr(setup, "_weights", unexpected)
    if missing != "coarse_matrix":
        monkeypatch.setattr(setup, "_galerkin", unexpected)
    actual, last = setup.hierarchy(a)
    assert last.tobytes() == inverse.tobytes()
    for before, after in zip(levels, actual, strict=True):
        assert before[3].tobytes() == after[3].tobytes()
        for x, y in zip(before[:3], after[:3], strict=True):
            for old, new in zip(setup._arrays(x), setup._arrays(y), strict=True):
                assert old.tobytes() == new.tobytes()


def test_validate_sparse_storage(compiled):
    a = sparse.eye(16, format="csr")
    ip, jj, val = setup._arrays(a)
    for invalid in ((ip, jj + 1, val), (ip, jj - 1, val), (ip[::-1], jj, val),
                    (ip, jj, val[1:]), (ip, jj, val.astype("f")), (ip, jj.astype("q"), val),
                    (ip, jj, val.reshape(-1, 1)), (ip.astype(">i4"), jj, val)):
        with pytest.raises(ValueError):
            compiled.prolongation(invalid, 2, 20, .3, .055)
        with pytest.raises(ValueError):
            compiled.coarse_matrix(setup._arrays(a), invalid, setup._arrays(a), 80, 2)


def test_product_with_full_and_overflowing_segments(compiled):
    rng = np.random.default_rng(23)
    # Some workers run out of room for their rows even though the whole
    # matrix fits. Compaction must reproduce the same entries in order.
    a = sparse.random(6103, 6103, density=.0007, format="csr", random_state=rng)
    p = sparse.random(6103, 753, density=.003, format="csr", random_state=rng)
    r = p.T.tocsr()
    expected = setup._galerkin(r, a, p, 753**2, 4)
    args = tuple(map(setup._arrays, (r, a, p)))
    for workers in (1, 4, 20):
        actual = compiled.coarse_matrix(*args, expected.nnz, workers)
        for before, after in zip(setup._arrays(expected), actual, strict=True):
            assert before.tobytes() == after.tobytes()
        with pytest.raises(ValueError, match="too dense"):
            compiled.coarse_matrix(*args, expected.nnz - 1, workers)
