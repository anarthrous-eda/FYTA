"""A card solve must meet the original board equation and tolerate a missing card."""
from __future__ import annotations

from concurrent.futures import Future
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import sparse

from fyta.cfd import gpu
from fyta.thermal import _aggregation, fem, gpu_board

pytestmark = pytest.mark.threads

_on_card = pytest.mark.skipif(not gpu.available(), reason="no CUDA card / CuPy")


def _conduction(side=40):
    line = sparse.diags([-1., 2., -1.], [-1, 0, 1], shape=(side, side))
    matrix = sparse.kronsum(line, 0.7 * line, format="csr")
    matrix.sort_indices()
    return matrix


def _pattern():
    a = _conduction()
    return fem._Merged(a, fem._diagonal_positions(a))


def test_refresh_slots_keep_csr_order_and_remove_overlap():
    merged = _pattern()
    n = merged.k.shape[0]
    for more in (None, sparse.eye(n, format="csr"), _conduction()):
        merged.matrix(np.ones(n), more)
        slots = gpu_board._slots(merged)
        assert slots.dtype == np.int32
        expected = np.unique(np.concatenate((merged._diag, merged._at)))
        assert np.array_equal(slots, expected)
        assert not np.shares_memory(merged._diag, slots)


def test_galerkin_keeps_order_when_a_worker_runs_out_of_space():
    """Check partial rows, empty rows, repeated columns and segments of size zero."""
    rng = np.random.default_rng(720)
    a = _conduction(6)
    a.data[:] = rng.standard_normal(len(a.data))
    p = np.zeros((a.shape[0], 12))
    p[:, 1] = 1
    p[:8, 3:10] = rng.random((8, 7))
    p[20:, 8] = 0.5
    transfer = sparse.csr_matrix(p)
    r = transfer.T.tocsr()

    def entries(matrix, i):
        for k in range(matrix.indptr[i], matrix.indptr[i + 1]):
            yield matrix.indices[k], matrix.data[k]

    # A matrix product in SciPy can change the association of the sums.
    # Accumulate by hand to check both column order and rounding.
    ptr, columns, values = [0], [], []
    for i in range(r.shape[0]):
        row = {}
        for j, left in entries(r, i):
            for k, value in entries(a, j):
                for h, right in entries(transfer, k):
                    row[h] = row.get(h, 0.) + left * value * right
        columns.extend(row)
        values.extend(row.values())
        ptr.append(len(columns))
    for workers in (1, 3, 16, len(values) + 1):
        result = _aggregation._galerkin(r, a, transfer, len(values), workers)
        for actual, expected in zip((result.indptr, result.indices, result.data),
                                    (ptr, columns, values), strict=True):
            np.testing.assert_array_equal(actual, expected)
    for limit in (0, 1, len(values) - 1):
        with pytest.raises(ValueError, match="too dense"):
            _aggregation._galerkin(r, a, transfer, limit, 4)
    empty = sparse.csr_matrix(transfer.shape)
    result = _aggregation._galerkin(empty.T.tocsr(), a, empty, 1, 16)
    assert result.nnz == 0 and result.shape == (r.shape[0], r.shape[0])


def _couplings(n, value):
    # One body couples to hundreds of neighbours, including an entry
    # in the original pattern. Exercise both lengths of sparse row.
    nodes = np.arange(1, n, 4)
    root = np.zeros_like(nodes)
    rows = np.concatenate((root, nodes, nodes, root))
    cols = np.concatenate((nodes, root, nodes, root))
    data = np.repeat(np.array([-value, -value, value, value]), len(nodes))
    return sparse.csr_matrix((data, (rows, cols)), shape=(n, n))


def _rhs(n):
    return np.linspace(0.01, 0.5, n)


def _unequal_rows():
    n = 16_397
    sizes = (14 + np.arange(n) % 9).astype(np.int32)
    sizes[::997] = 0
    sizes[2::701] = 128
    ip = np.r_[np.int32(0), np.cumsum(sizes, dtype=np.int32)]
    values = np.arange(ip[-1], dtype=np.float64) * -0.2
    a = sparse.csr_matrix((values, (np.arange(ip[-1]) * 7 % n).astype(np.int32), ip),
                          shape=(n, n))
    return a, sizes


def test_column_plan_excludes_long_rows_and_handles_a_partial_warp():
    a, sizes = _unequal_rows()
    ptr, row, length = gpu_board._slices(a.indptr)
    assert len(row) % 32
    np.testing.assert_array_equal(np.sort(row), np.flatnonzero(sizes <= gpu_board._LONG_ROW))
    np.testing.assert_array_equal(length, sizes[row])
    for i in range(len(ptr) - 1):
        assert ptr[i + 1] - ptr[i] == 32 * max(length[32 * i:32 * (i + 1)])
    ptr, row, length = gpu_board._slices(np.arange(0, 1000, 100, dtype=np.int32))
    assert ptr.tolist() == [0] and not len(row) and not len(length)


@_on_card
@pytest.mark.parametrize("mixed", [False, True])
def test_card_packing_preserves_csr_order_for_short_and_long_rows(mixed):
    a, sizes = _unequal_rows()
    ip = a.indptr
    cp = gpu._cp
    options = ("--std=c++14", f"-DLONG_ROW={gpu_board._LONG_ROW}")
    dtype = np.float32 if mixed else np.float64
    if mixed:
        options += ("-DSINGLE_ROWS",)
    module = cp.RawModule(code=gpu_board._ROW_SOURCE, options=options)
    packed = gpu_board._sliced_upload(cp, a, module.get_function("pack"), dtype)
    assert isinstance(packed, gpu_board._Columns) and packed.long is not None
    ptr, row, length, col, data = (x.get() for x in packed.rows)
    assert data.dtype == dtype
    lane = np.arange(len(row))
    for k in range(max(length)):
        use = lane[length > k]
        read = ptr[use // 32] + use % 32 + k * 32
        take = ip[row[use]] + k
        np.testing.assert_array_equal(col[read], a.indices[take])
        np.testing.assert_array_equal(data[read], a.data[take].astype(dtype))
    long_ip, long_col, long_data, wide = (x.get() for x in packed.long)
    assert long_data.dtype == dtype
    np.testing.assert_array_equal(wide, np.flatnonzero(sizes > gpu_board._LONG_ROW))
    for i in wide:
        read_row = slice(long_ip[i], long_ip[i + 1])
        original = slice(ip[i], ip[i + 1])
        np.testing.assert_array_equal(long_col[read_row], a.indices[original])
        np.testing.assert_array_equal(long_data[read_row], a.data[original].astype(dtype))


def test_slicing_rejects_excess_padding():
    n = 16_384
    sizes = np.full(n, 14, np.int32)
    sizes[::128] = gpu_board._LONG_ROW
    ip = np.r_[np.int32(0), np.cumsum(sizes, dtype=np.int32)]
    a = sparse.csr_matrix((np.ones(ip[-1]), np.arange(ip[-1]) % n, ip), shape=(n, n))
    original = gpu_board._sliced_upload(np, a, None)
    assert not isinstance(original, gpu_board._Columns)
    np.testing.assert_array_equal(original[2], a.data)


def test_hierarchy_matches_scipy_products_and_preserves_constant():
    a = _conduction(82)
    a += _couplings(a.shape[0], 0.0001)
    levels, inverse = _aggregation.hierarchy(a)
    assert len(levels) >= 2
    nxt = a
    for matrix, p, r, d in levels:
        assert np.max(np.abs((nxt - matrix).data), initial=0.) < 5e-13
        np.testing.assert_allclose(p @ np.ones(p.shape[1]), 1., rtol=2e-14)
        assert (r - p.T).nnz == 0
        assert np.all(d > 0)
        nxt = r @ matrix @ p
    np.testing.assert_allclose(nxt @ inverse, np.eye(len(inverse)), atol=2e-11)


def test_reject_singular_and_uncoarsenable_inputs():
    with pytest.raises(ValueError, match="diagonal"):
        _aggregation.hierarchy(-_conduction())
    with pytest.raises(ValueError, match="did not coarsen"):
        _aggregation.hierarchy(sparse.eye(2048, format="csr"))


def test_too_little_host_or_device_memory(monkeypatch):
    a = _conduction()
    monkeypatch.setattr(gpu_board, "MIN_ROWS", 1)
    runtime = SimpleNamespace(memGetInfo=lambda: (2**30, 2**30))
    cp = SimpleNamespace(cuda=SimpleNamespace(runtime=runtime))
    monkeypatch.setattr(fem, "_free_memory_mb", lambda: 10.0)
    assert not gpu_board._fits(a, cp)
    monkeypatch.setattr(fem, "_free_memory_mb", lambda: 4096.0)
    assert gpu_board._fits(a, cp)
    runtime.memGetInfo = lambda: (128, 2**30)
    assert not gpu_board._fits(a, cp)
    assert not gpu_board._fits(a.astype(np.float32), cp)


def test_missing_device_falls_back_for_whole_run(monkeypatch):
    merge = _pattern()
    n = merge.k.shape[0]
    a = merge.matrix(np.ones(n), None)
    device = Future()
    device.set_result("cpu")
    engine = gpu_board.BoardSolver(device)
    monkeypatch.setattr(gpu, "_cp", None)
    assert engine.solve(a, _rhs(n), np.zeros(n), merge, None, None, 1e-8, 0.) is None
    assert engine.disabled and engine.system is None
    assert engine.solve(a, _rhs(n), np.zeros(n), merge, None, None, 1e-8, 0.) is None


def test_already_converged_answer_owns_its_array():
    merge = _pattern()
    n = merge.k.shape[0]
    a = merge.matrix(np.ones(n), None)
    x = np.arange(n, dtype=np.float64)
    engine = gpu_board.BoardSolver()
    result, tight = engine.solve(a, a @ x, x, merge, None, None, 1e-10, 0.)
    assert tight and engine.steps == 0 and not np.shares_memory(x, result)
    np.testing.assert_array_equal(result, x)


@pytest.mark.parametrize("bad", ["residual", "tolerance", "forcing", "pattern"])
def test_no_shortcut_on_a_nonfinite_residual_or_unknown_pattern(bad):
    merge = _pattern()
    n = merge.k.shape[0]
    a = merge.matrix(np.ones(n), None)
    x = np.zeros(n)
    b = np.zeros(n)
    if bad == "residual":
        b[0] = np.nan
    elif bad == "tolerance":
        b[0] = 1.0
    elif bad == "pattern":
        a = a.copy()
    tol = np.inf if bad == "tolerance" else 1e-8
    forcing = np.nan if bad == "forcing" else 0.
    engine = gpu_board.BoardSolver()
    assert engine.solve(a, b, x, merge, None, None, tol, forcing) is None
    assert engine.disabled


def test_already_converged_start_keeps_only_its_own_host_check(monkeypatch):
    from fyta.thermal import _exchange

    m = _pattern()
    n = m.k.shape[0]
    a = m.matrix(np.ones(n), None)
    x = np.linspace(4.0, 15.0, n)
    b = a @ x
    b[0] += 2e-9
    expected = fem._close_balance(a, b, x)
    error = float((b - a @ x).sum())
    assert error != 0.0
    scratch = np.empty(n)
    engine = gpu_board.BoardSolver()
    factor: dict = {"board_gpu": engine, "merged": m, "kernels": _exchange,
                    "product_buffer": np.empty(n), "residual_buffer": scratch}
    monkeypatch.setattr(fem, "OVERLAP_BALANCE_ROWS", 1)
    pool, _ = fem._matrix_workers()
    monkeypatch.setattr(fem, "_matrix_workers", lambda: (pool, 2))
    result = fem.ThermalModel._solve_step(a, b, x, factor, 2, 1e-8)
    assert engine.steps == 0 and engine.system is None and not engine.disabled
    assert np.array_equal(result, x) and not np.shares_memory(result, x)
    scratch.fill(np.nan)
    x.fill(np.nan)
    assert factor["checked_balance"] == error
    assert factor["checked_total"] == float(a.data.sum())
    actual = fem._close_balance(a, b, result, residual_sum=factor["checked_balance"],
                                total=factor["checked_total"])
    assert np.array_equal(actual, expected)
    mv = fem._CompiledProduct(a, _exchange, None, scratch)
    mv(result, b)
    other = mv.checked_copy(result.copy())
    assert mv.checked_balance(a, b, other) is None
    verified = mv.checked_copy(result)
    assert mv.checked_balance(a, b, result) is None
    assert mv.checked_balance(a, b, verified) == error
    assert mv.checked_balance(a, b, verified) is None


def test_verified_heat_balance_is_consumed_before_the_next_assembly(monkeypatch):
    from fyta.thermal import _exchange

    m = _pattern()
    n = m.k.shape[0]
    a = m.matrix(np.ones(n), None)
    b = _rhs(n)
    scratch = np.empty(n)

    class Card:
        def solve(self, a, b, x0, merged, mv, kernels, rtol, forcing):
            x = sparse.linalg.spsolve(a, b)
            r = fem._residual(a, b, x, mv, kernels)
            assert r is scratch
            assert np.linalg.norm(r) <= rtol * np.linalg.norm(b)
            return x, True

    factor = {"board_gpu": Card(), "merged": m, "kernels": _exchange,
              "product_buffer": np.empty(n), "residual_buffer": scratch}
    monkeypatch.setattr(fem, "OVERLAP_BALANCE_ROWS", 1)
    pool, _ = fem._matrix_workers()
    monkeypatch.setattr(fem, "_matrix_workers", lambda: (pool, 2))
    x = fem.ThermalModel._solve_step(a, b, np.zeros(n), factor, 2, 1e-9)
    scratch.fill(np.nan)
    assert factor["checked_balance"] == float((b - a @ x).sum())
    assert factor["checked_total"] == float(a.data.sum())
    assert fem._balance_sum(a.data, np.getbufsize() * 2) is None
    # A separate step, even on the same arrays, cannot reuse an earlier
    # verification. Change the matrix and both vectors in place.
    a.data *= 2
    b += 3
    x -= 1
    expected = fem._close_balance(a, b, x)
    got = fem.ThermalModel._solve_step(a, b, x, factor, 1, 1e-9, finish=True)
    assert "checked_balance" not in factor and "checked_total" not in factor
    assert np.array_equal(got, expected)


def test_checked_board_uses_only_the_latest_scalar_heat_imbalance(monkeypatch):
    from tests.test_fem_exchange import _board

    m = _board()
    monkeypatch.setattr(fem, "EXCHANGE_ROWS", 1)
    work = m.exchange_workspace(refactor=False)
    calls = []
    close = fem._close_balance

    class Card:
        disabled = False

        def solve(self, a, b, x0, merged, mv, kernels, rtol, forcing):
            x = sparse.linalg.spsolve(a, b)
            r = fem._residual(a, b, x, mv, kernels)
            assert np.linalg.norm(r) <= rtol * np.linalg.norm(b)
            return x, True

    monkeypatch.setattr(fem, "OVERLAP_BALANCE_ROWS", 1)

    def record(a, b, x, *, residual_sum, total=None):
        work.newton.fill(np.nan)
        calls.append(residual_sum)
        assert residual_sum == float((b - a @ x).sum())
        if total is not None:
            assert total == a.data.sum()
        return close(a, b, x, residual_sum=residual_sum, total=total)

    work.board_gpu = Card()
    monkeypatch.setattr(fem, "_close_balance", record)
    for film in (9.0, 21.0):
        m.top.solved_h = np.full(m.mesh.n_nodes, film)
        result = m.solve(workspace=work, start=getattr(m, "last_rise", None))
        assert result.converged and abs(result.balance_error_w) < 1e-8
    assert len(calls) >= 2


def test_rejected_candidate_returns_to_original_solver(monkeypatch):
    merge = _pattern()
    n = merge.k.shape[0]
    a = merge.matrix(np.ones(n), None)
    b = _rhs(n)
    x = np.zeros(n)
    engine = gpu_board.BoardSolver()
    monkeypatch.setattr(gpu, "_cp", None)
    events = []

    class Worker:
        def submit(self, fn, data, size):
            assert np.shares_memory(data, a.data)
            events.append("submit")
            return self

        def result(self):
            assert engine.disabled
            events.append("join")
            return -1.0

    monkeypatch.setattr(fem, "OVERLAP_BALANCE_ROWS", 1)
    monkeypatch.setattr(fem, "_matrix_workers", lambda: (Worker(), 2))
    factor: dict = {"board_gpu": engine, "merged": merge, "pattern": merge.pattern}
    try:
        ans = fem.ThermalModel._solve_step(a, b, x, factor, 2, rtol=1e-9)
        assert events == ["submit", "join"] and "checked_total" not in factor
        assert engine.disabled and "board_gpu" not in factor
        assert factor["method"] in ("superlu", "pardiso")
        np.testing.assert_allclose(a @ ans, b, atol=1e-11)
    finally:
        if factor.get("release"):
            factor["release"]()


@_on_card
@pytest.mark.parametrize("prefix", [False, True])
@pytest.mark.parametrize("mixed", [False, True])
def test_refresh_changes_only_the_current_system_and_passes_host_residual(
        monkeypatch, prefix, mixed):
    if prefix:
        from fyta.cfd import gpu_loop
        monkeypatch.setattr(gpu_loop, "board_loop", lambda *args: None)
    monkeypatch.setattr(gpu_board, "MIN_ROWS", 1024)
    merge = _pattern()
    n = merge.k.shape[0]
    active = n * 2 // 5 if prefix else n
    if prefix:
        merge = fem._Merged(merge.k, merge.k_diag, film_rows=active)
    b = _rhs(n)
    engine = gpu_board.BoardSolver(mixed=mixed)
    x = np.zeros(n)
    system = original = None
    for scale in (0.1, 0.15, 0.07):
        a = merge.matrix(np.full(active, scale), _couplings(n, scale / 50))
        factor: dict = {"board_gpu": engine, "merged": merge}
        trial = fem.ThermalModel._solve_step(a, b, x, factor, 1, 1e-9, forcing=0.01)
        assert factor["method"] == "gpu-pcg"
        assert np.linalg.norm(b - a @ trial) <= 0.01 * np.linalg.norm(b - a @ x)
        x = fem.ThermalModel._solve_step(a, b, trial, factor, 1, 1e-9, finish=True)
        assert not factor["loose"] and engine.steps > 0
        assert np.linalg.norm(b - a @ x) <= 1.01e-9 * np.linalg.norm(b)
        assert abs((b - a @ x).sum()) < 1e-10
        assert engine.system is not None
        if system is None:
            system = engine.system
            original = system.levels[0][0][2].get()
            assert original.dtype == (np.float32 if mixed else np.float64)
            assert system.matrix[2].dtype == np.float64
            assert system.x.dtype == system.r.dtype == system.p.dtype == system.q.dtype == np.float64
            assert system.inverse.dtype == original.dtype
            if mixed:
                assert system.single_rhs is not None
                assert system.single_rhs.data.ptr == system.q.data.ptr
        assert engine.system is system and original is not None
        np.testing.assert_array_equal(system.matrix[2].get(), a.data)
        np.testing.assert_array_equal(system.levels[0][0][2].get(), original)
    # A new graph would have to name different arrays. This run can
    # instead continue on the CPU, with the last valid iterate.
    a = merge.matrix(np.ones(active), None)
    assert engine.solve(a, b, x, merge, None, None, 1e-9, 0.) is None
    assert engine.disabled and engine.system is None


def test_pinned_answers_own_their_storage_and_bound_outstanding_allocations():
    import gc

    data = np.arange(19, dtype=np.float64)

    def get(out=None):
        if out is None:
            return data.copy()
        out[:] = data
        return out

    sizes = []

    def pin(size):
        sizes.append(size)
        # A pool may supply a larger block than requested.
        return bytearray(size + 256)

    system = gpu_board._System.__new__(gpu_board._System)
    system.x = SimpleNamespace(get=get, nbytes=data.nbytes)
    system.n = len(data)
    system._pin, system._answers = pin, []
    first = system._answer()
    data += 1
    second = system._answer()
    data += 1
    third = system._answer()
    assert sizes == [data.nbytes, data.nbytes]
    np.testing.assert_array_equal(first, data - 2)
    np.testing.assert_array_equal(second, data - 1)
    np.testing.assert_array_equal(third, data)
    del first
    gc.collect()
    fourth = system._answer()
    assert sizes == [data.nbytes] * 3
    fourth[:] = np.nan
    np.testing.assert_array_equal(second, data - 1)
    np.testing.assert_array_equal(third, data)

    def unavailable(size):
        raise MemoryError

    del fourth
    gc.collect()
    system._pin = unavailable
    np.testing.assert_array_equal(system._answer(), data)
    assert system._pin is None


def _tree_dot(x, y):
    """Sum as 32 lanes, then eight warps, then one block of partials."""
    def blocks(values):
        row = np.pad(values, (0, -len(values) % 256)).reshape(-1, 8, 32)
        for stride in (16, 8, 4, 2, 1):
            row[:, :, :stride] += row[:, :, stride:2 * stride]
        warp = row[:, :, 0]
        for stride in (4, 2, 1):
            warp[:, :stride] += warp[:, stride:2 * stride]
        return warp[:, 0]

    sums = blocks(x * y)
    assert len(sums) <= 256
    return float(blocks(sums)[0])


@_on_card
@pytest.mark.parametrize("mixed", [False, True])
def test_fused_dots_keep_wide_and_partial_rows_in_their_original_lanes(mixed):
    merge = _pattern()
    n = merge.k.shape[0]
    a = merge.matrix(np.full(n, 0.1), _couplings(n, 0.003))
    assert n % 256 and np.diff(a.indptr).max() > gpu_board._LONG_ROW
    cp = gpu._cp
    stream = cp.cuda.Stream(non_blocking=True)
    with stream:
        system = gpu_board._System(cp, a, np.arange(1, dtype=np.int32), mixed=mixed)
        initial = np.random.default_rng(417).normal(size=n)
        # Freeze after one step. The first search direction is exactly z.
        _, steps = system.solve(initial, np.zeros(n), 1e10)
        assert steps == 1
        state = system.state.get()
        p, q, r = system.p.get(), system.q.get(), system.r.get()
    np.testing.assert_allclose(q, a @ p, rtol=1e-12, atol=1e-12)
    assert state[0] == _tree_dot(initial, p)
    assert state[2] == state[0] / _tree_dot(p, q)
    assert state[3] == _tree_dot(r, r)


@_on_card
def test_false_card_convergence_never_reaches_caller(monkeypatch):
    monkeypatch.setattr(gpu_board, "MIN_ROWS", 1024)
    merge = _pattern()
    n = merge.k.shape[0]
    a = merge.matrix(np.ones(n), None)
    x = np.zeros(n)
    b = _rhs(n)
    monkeypatch.setattr(gpu_board._System, "solve", lambda self, r, start, stop: (start, 1))
    engine = gpu_board.BoardSolver()
    assert engine.solve(a, b, x, merge, None, None, 1e-7, 0.) is None
    assert engine.steps == 2 and engine.disabled
    np.testing.assert_array_equal(x, 0.)
