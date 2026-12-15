"""The optional board loops keep the portable sums and protect caller buffers."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from scipy import sparse

from fyta.thermal import _compiled_exchange as exchange
from fyta.thermal import _native
from fyta.thermal.convection import KELVIN, SIGMA_SB


def test_incomplete_extension_uses_portable_kernels(monkeypatch):
    from fyta.thermal import _exchange

    monkeypatch.setattr(_native, "board_setup", lambda: SimpleNamespace(peak_change=lambda: 1))
    assert exchange.kernels() is _exchange


@pytest.mark.parametrize("kind", [np.int32, np.intc, np.int64, ">i4", np.uint32])
def test_native_index_view_preserves_width_endian_stride_and_values(kind):
    a = np.arange(10, dtype=kind)[::2]
    a.setflags(write=False)
    result = _native.indices(a)
    assert np.shares_memory(a, result) and a.strides == result.strides
    assert not result.flags.writeable
    np.testing.assert_array_equal(result, a)
    if a.dtype == np.int32:
        assert result.dtype.num == np.dtype(np.int32).num
    else:
        assert result is a


@pytest.fixture
def engine(monkeypatch):
    pytest.importorskip("fyta.thermal._board_setup")
    if _native.board_setup() is None:
        pytest.skip("Board extension is out of date")

    def unexpected():
        pytest.fail("Unexpected portable fallback")

    monkeypatch.setattr(exchange, "_portable", unexpected)
    return exchange.kernels()


def test_strided_and_wide_inputs_keep_the_portable_path(engine, monkeypatch):
    calls = []
    stub = SimpleNamespace(maximum=lambda *a: calls.append("maximum"),
                           matvec=lambda *a: calls.append("matvec"))
    monkeypatch.setattr(exchange, "_portable", lambda: stub)
    x = np.ones(6)
    engine.maximum(x[::2], np.zeros(0))
    engine.matvec(np.arange(7, dtype=np.int64), np.arange(6), x, x, np.empty(6), np.zeros(0))
    assert calls == ["maximum", "matvec"]


@pytest.mark.parametrize("size, workers", [(1, 8), (3997, 1), (75413, 12)])
def test_native_face_and_linearisation(engine, size, workers):
    rng = np.random.default_rng(421)
    engine.workers = workers
    t = rng.uniform(-100., 830., size) + KELVIN
    s = rng.uniform(-50., 200., size)
    area = rng.uniform(0., 78., size)
    room = 22.5
    eps = 0.91
    air, gc, gr, c, diag, extra, newton = rng.random((7, size))
    diag0, extra0, newton0 = diag.copy(), extra.copy(), newton.copy()
    cube = np.empty_like(t)
    engine.cube(t, cube)
    np.testing.assert_array_equal(cube, t**3)
    engine.surface(t, room, s, area, eps, air, gc, cube, gr, c, cube, diag, extra, newton)
    absolute = s + KELVIN
    divisor = (t + absolute) * (t*t + absolute*absolute)
    w = eps * SIGMA_SB * (t + absolute) * (t*t + absolute*absolute) * area
    g = w * 1e-6
    tangent = g * (4. * (t**3) / divisor - 1.)
    for got, expected in ((cube, w), (gr, g), (c, tangent), (diag, diag0 + g + gc),
                          (extra, extra0 + g * (s - room) + gc * air), (newton, newton0 + tangent)):
        np.testing.assert_array_equal(got, expected)
    rise, power = rng.standard_normal((2, size + 71))
    diag0, extra0 = diag.copy(), extra.copy()
    engine.complete(rise, power, diag, extra, newton)
    np.testing.assert_array_equal(diag, diag0 + newton)
    np.testing.assert_array_equal(extra, power[:size] + (extra0 + newton * rise[:size]))


def test_native_peak_preserves_nonfinite_state(engine):
    a = np.linspace(-9., 1., 83217)
    b = -a
    assert engine.maximum(a, np.zeros(0)) == 9.
    assert engine.maximum(a, b) == 18.
    a[87] = np.inf
    assert np.isposinf(engine.maximum(a, b))
    a[-1] = np.nan
    assert np.isnan(engine.maximum(a, b))
    assert np.isnan(engine.maximum(a, np.zeros(0)))
    with pytest.raises(ValueError):
        engine.maximum(a, b[1:])


@pytest.mark.parametrize("n, workers", [(1, 8), (8191, 1), (247901, 16)])
def test_native_cg_preserves_the_separate_roundings(engine, n, workers):
    rng = np.random.default_rng(3901)
    engine.workers = workers
    x, p, r, ap, z = rng.standard_normal((5, n))
    before = x.copy()
    initial = x.copy()
    initial.setflags(write=False)
    out = np.empty_like(x)
    for step in range(3):
        alpha, beta = rng.normal(size=2)
        x = x + alpha * p
        expected = r - alpha * ap
        engine.update(out, initial if step == 0 else out, p, r, ap, alpha)
        np.testing.assert_array_equal(initial, before)
        np.testing.assert_array_equal(out.view(np.uint64), x.view(np.uint64))
        np.testing.assert_array_equal(r.view(np.uint64), expected.view(np.uint64))
        direction = p * beta + z
        engine.direction(p, z, beta)
        np.testing.assert_array_equal(p.view(np.uint64), direction.view(np.uint64))


def test_native_cg_validates_before_writing(engine):
    lib = engine.native
    arrays = np.arange(21., dtype=np.float64)
    p, ap, out, r, x = arrays[:20].reshape(5, 4)
    expected = arrays.copy()
    readonly = p.copy()
    readonly.setflags(write=False)
    for bad in (p, r, arrays[15:19], readonly, p[:1], p.astype(">f8"), p[::2], None):
        with pytest.raises(ValueError):
            lib.cg_update(2, (p, ap, bad, r), x, 0.5)
    for start in (arrays[7:11], r, p[:2], p.astype(np.float32), p.reshape(2, 2), object()):
        with pytest.raises(ValueError):
            lib.cg_update(2, (p, ap, out, r), start, 0.5)
    for pair in ((p, p), (ap, readonly), (ap, p[:1]), (x, r, p), (p, arrays[1:5]), None):
        with pytest.raises(ValueError):
            lib.cg_direction(2, 4, pair, 0.5)
    with pytest.raises(ValueError):
        lib.cg_direction(0, 4, (x, p), 1.)
    np.testing.assert_array_equal(arrays, expected)


def test_cg_fallback_for_older_extensions_and_strides(monkeypatch):
    calls = []
    portable = SimpleNamespace(update=lambda *args: calls.append("update"),
                               direction=lambda *args: calls.append("direction"))
    monkeypatch.setattr(exchange, "_portable", lambda: portable)
    engine = exchange._Compiled(SimpleNamespace())
    x = np.ones(8)
    engine.update(x, x, x, x, x, 1.)
    engine.direction(x, x, 0.)
    engine.native = SimpleNamespace(cg_direction=lambda *a: pytest.fail("strided input"))
    engine.direction(x[::2], x[::2], 1.)
    assert calls == ["update", "direction", "direction"]


@pytest.mark.parametrize("kind", [np.intc, np.int32, np.int64])
def test_diagonal_and_gather_only_address_listed_entries(engine, kind):
    rng = np.random.default_rng(78)
    a = rng.random(287631)
    positions = np.arange(0, len(a), 7, dtype=kind)
    packed = np.empty(len(positions))
    a.setflags(write=False)
    engine.gather(a, positions, packed)
    np.testing.assert_array_equal(packed, a[positions])
    a = a.copy()
    expected = a.copy()
    delta = rng.standard_normal(len(positions))
    expected[positions] += delta
    packed.setflags(write=False)
    engine.diagonal(a, positions, packed, delta)
    np.testing.assert_array_equal(a, expected)


@pytest.mark.parametrize("positions", [[-1, 4], [1, 1], [4, 3], [1, 6], [3, 2**51]])
def test_invalid_positions_rejected_before_writes(engine, positions):
    a = np.arange(6.)
    before = a.copy()
    with pytest.raises(ValueError):
        engine.diagonal(a, np.array(positions, np.int64), np.ones(2), np.ones(2))
    np.testing.assert_array_equal(a, before)


@pytest.mark.parametrize("kind", [np.intc, np.int32])
def test_native_product_and_residual_equal_scipy(engine, kind):
    rng = np.random.default_rng(799)
    n = 31451
    a = sparse.csr_matrix((rng.standard_normal(n*9), rng.integers(0, n, n*9),
                           np.arange(n+1) * 9), shape=(n, n))
    indptr = a.indptr.astype(kind)
    indices = a.indices.astype(kind)
    rhs, x = rng.random((2, n))
    out = np.empty(n)
    engine.matvec(indptr, indices, a.data, x, out, np.zeros(0))
    np.testing.assert_array_equal(out, a @ x)
    engine.matvec(indptr, indices, a.data, x, out, rhs)
    np.testing.assert_array_equal(out, rhs - a @ x)
    indices[-2] = n
    with pytest.raises(ValueError):
        engine.matvec(indptr, indices, a.data, x, out, rhs)


def test_native_rejects_overlapping_short_and_read_only_storage(engine):
    lib = engine.native
    x = np.ones(4)
    data = np.empty(4)
    ids = np.arange(4, dtype=np.int32)
    csr = (np.arange(5, dtype=np.int32), ids, data)
    with pytest.raises(ValueError):
        lib.matrix_vector(2, csr, x, data, None)
    with pytest.raises(ValueError):
        lib.matrix_vector(0, csr, x, np.zeros(4), None)
    with pytest.raises(ValueError):
        lib.change_entries(2, data, ids, data, None)
    with pytest.raises(ValueError):
        lib.change_entries(2, data, ids, x[:1], x)
    with pytest.raises(ValueError):
        lib.change_entries(2, data, data.view(np.int32)[:4], x, x)
    with pytest.raises(ValueError):
        lib.finish_terms(2, 4, (x, x, x, data, data))
    with pytest.raises(ValueError):
        lib.face_terms(2, 4, (x,) * 11, 17., 1., KELVIN)
    data.setflags(write=False)
    with pytest.raises(ValueError):
        lib.change_entries(2, data, ids, x, x)
    with pytest.raises(ValueError):
        lib.matrix_vector(2, csr, x, data, None)
