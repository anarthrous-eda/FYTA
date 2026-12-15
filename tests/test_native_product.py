"""The optional board product must preserve CSR row order and reject bad storage."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from scipy import sparse

from fyta.thermal import _exchange, _native, fem


def _matrix(sheets):
    width = 517
    base = 3 * width + 2
    plane = sparse.diags([-0.8, 4.0, -0.8], [-1, 0, 1], shape=(width, width))
    a = sparse.block_diag([sparse.eye(base)] + [plane] * sheets, format="csr")
    # The first and last hidden sheets meet the second and third copper layers.
    path = [width, *(base + k * width for k in range(sheets)), 2 * width]
    ends = np.array(path)[:, None] + np.arange(width)
    i, j = ends[:-1].ravel(), ends[1:].ravel()
    link = np.tile(np.linspace(-0.1, -0.5, width), len(path) - 1)
    more = sparse.csr_matrix((link, (i, j)), shape=a.shape)
    out = (a + more + more.T).tocsr()
    out.sort_indices()
    return out, base, width


def _arrays(a):
    return a.indptr, a.indices, a.data


@pytest.fixture
def compiled():
    module = pytest.importorskip("fyta.thermal._board_setup")
    if not all(hasattr(module, name) for name in ("prepare_laminate", "laminate_product")):
        pytest.skip("Extension has no laminate support")
    return module


@pytest.mark.parametrize("sheets", [2, 3])
def test_frozen_pattern_and_changing_surface_values(compiled, sheets):
    a, base, w = _matrix(sheets)
    n = a.shape[0]
    cut = a.indptr[base]
    plan = compiled.prepare_laminate(_arrays(a), base, w, w, sheets)
    assert plan is not None
    truth = a.copy()
    a.data[cut:] = np.nan
    a.indices.fill(-1)
    a.indptr.fill(-1)
    rng = np.random.default_rng(29)
    out = np.empty(n)
    for workers in (1, 4, 20):
        truth.data[:cut] = rng.normal(size=cut)
        x = rng.normal(size=n)
        for b in (None, rng.normal(size=n)):
            compiled.laminate_product(plan, workers, truth.data[:cut], x, out, b)
            expected = truth @ x if b is None else b - truth @ x
            assert expected.tobytes() == out.tobytes()


def test_unmatched_sheets_and_invalid_storage(compiled):
    a, base, w = _matrix(3)
    n = a.shape[0]
    plan = compiled.prepare_laminate(_arrays(a), base, w, w, 3)
    v = np.zeros(n)
    values = a.data[:a.indptr[base]]
    call = compiled.laminate_product
    for bad in (np.zeros(n - 1), v.astype("f"), v.astype(">d"), np.zeros(2 * n)[::2]):
        with pytest.raises(ValueError):
            call(plan, 1, values, bad, v.copy(), None)
    for output, source in ((v, None), (v.copy(), np.zeros(2)), (np.broadcast_to(0.0, n), None)):
        with pytest.raises(ValueError):
            call(plan, 1, values, v, output, source)
    with pytest.raises(ValueError):
        call(plan, 1, values, v.copy(), v, v)
    with pytest.raises(ValueError):
        call(plan, 1, values[:-1], v, v.copy(), None)
    with pytest.raises(ValueError):
        call(plan, 0, values, v, v.copy(), None)
    with pytest.raises(ValueError):
        call(None, 1, values, v, v.copy(), None)

    for r in (base, base + w, base + 2 * w):
        for k in range(a.indptr[r], a.indptr[r + 1]):
            changed = a.copy()
            changed.data[k] = np.nextafter(a.data[k], np.inf)
            assert compiled.prepare_laminate(_arrays(changed), base, w, w, 3) is None
    with pytest.raises(ValueError):
        compiled.prepare_laminate(_arrays(a), base, w, w, 2)
    a.indices[0] = n
    with pytest.raises(ValueError):
        compiled.prepare_laminate(_arrays(a), base, w, w, 3)


def test_missing_laminate_operation_uses_the_standard_path(monkeypatch):
    m = SimpleNamespace(extras=[], inner_sheets=[0, 3])
    a, _, _ = _matrix(3)
    merged = SimpleNamespace(_data=a.data)

    def unexpected(*_):
        pytest.fail("Cannot use an incomplete extension")

    for available in ("prepare_laminate", "laminate_product"):
        obj = SimpleNamespace(**{available: unexpected})
        monkeypatch.setattr(_native, "board_setup", lambda obj=obj: obj)
        assert _exchange.laminate_plan(m, merged, a) is None


def test_repeated_pattern_and_new_coupling(compiled):
    k, base, w = _matrix(3)
    m = SimpleNamespace(extras=[], inner_sheets=[0, 3], mesh=SimpleNamespace(n_nodes=w),
                        _inner_base=lambda: base)
    merged = fem._Merged(k, fem._diagonal_positions(k), kernels=_exchange, film_rows=base)
    a = merged.matrix(np.ones(base), None)
    product = merged.laminate_product(m, a)
    assert product is not None
    a = merged.matrix(np.zeros(base), None)
    assert merged.laminate_product(m, a) is product
    x = np.arange(a.shape[0], dtype=np.float64)
    out = np.empty_like(x)
    product(a.data, x, out, fem._EMPTY)
    assert out.tobytes() == (a @ x).tobytes()
    add = sparse.csr_matrix(([0.1], ([base], [0])), shape=k.shape)
    a = merged.matrix(np.ones(base), add)
    assert merged.laminate_product(m, a) is None
    a = merged.matrix(np.ones(base), None)
    assert merged.laminate_product(m, a) is not None
