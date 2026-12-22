"""The optional correlations hierarchy belongs to one live model and one worker."""
from __future__ import annotations

import gc
import pickle
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import sparse

from fyta.cfd import gpu, warmup
from fyta.thermal import _board_cache, fem, gpu_board


class _Model(fem.ThermalModel):
    def __init__(self, matrix=None):
        self._k = sparse.eye(5, format="csr") if matrix is None else matrix


@pytest.fixture
def desktop(monkeypatch):
    _board_cache.release()
    state = SimpleNamespace(device=0, free=4 * 2**30, total=8 * 2**30, sync=[])

    @contextmanager
    def device(ordinal):
        old, state.device = state.device, ordinal
        try:
            yield
        finally:
            state.device = old

    runtime = SimpleNamespace(getDevice=lambda: state.device,
                              memGetInfo=lambda: (state.free, state.total))
    cuda = SimpleNamespace(Device=device, runtime=runtime)
    monkeypatch.setattr(gpu, "_cp", SimpleNamespace(cuda=cuda))
    monkeypatch.setattr(fem, "KEEP_FACTOR", True)
    monkeypatch.setattr(fem, "_free_memory_mb", lambda: 4096.)
    yield state
    _board_cache.release()


def _card(state):
    solver = gpu_board.BoardSolver()
    solver.steps = 12
    solver.stream = SimpleNamespace(device_id=state.device,
                                    synchronize=lambda: state.sync.append(state.device))
    solver.pool = SimpleNamespace(total_bytes=lambda: 512 * 2**20)
    system = gpu_board._System.__new__(gpu_board._System)
    system.n, system.slots, system.packed = 100_000, np.zeros(5), np.zeros(5)
    solver.system = system
    return solver


def test_one_checkout_only_and_no_card_in_the_model(desktop):
    first = _Model()
    model = _Model(first._k)
    solver = _card(desktop)
    before = pickle.dumps(first)
    _board_cache.keep(first, solver)
    assert pickle.dumps(first) == before and desktop.sync == [0]
    barrier = threading.Barrier(2)

    def worker(current, previous):
        barrier.wait(timeout=5)
        return _board_cache.take(current, previous)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(worker, [model] * 2, [first] * 2))
    assert results.count(solver) == results.count(None) == 1
    assert solver._resume and solver.steps == 0 and not solver.disabled
    _board_cache.keep(model, solver)
    del first
    gc.collect()
    assert not solver.disabled
    del model
    gc.collect()
    assert solver.disabled and _board_cache._held is None


def test_replacing_or_closing_the_design_releases_on_the_right_device(desktop):
    one, two = _Model(), _Model()
    a, b = _card(desktop), _card(desktop)
    _board_cache.keep(one, a)
    _board_cache.keep(two, b)
    assert a.disabled and not b.disabled
    desktop.device = 1
    fem.release_kept()
    assert b.disabled and desktop.sync == [0, 0, 0, 0]
    assert desktop.device == 1 and _board_cache._held is None


def test_a_solved_air_rerun_takes_levels_kept_for_the_same_conduction(desktop):
    first = _Model()
    solver = _card(desktop)
    _board_cache.keep(first, solver)
    rebuilt = _Model(first._k)
    assert _board_cache.take_same(rebuilt, False) is solver
    assert solver._resume and not solver.disabled and _board_cache._held is None
    _board_cache.keep(rebuilt, solver)
    other = _Model()
    assert _board_cache.take_same(other, False) is None
    assert solver.disabled and _board_cache._held is None
    # A single precision preconditioner goes only to a run that wants one.
    single = _card(desktop)
    single.mixed = True
    assert _board_cache.keep(first, single)
    assert _board_cache.take_same(rebuilt, True) is single
    _board_cache.keep(first, single)
    assert _board_cache.take_same(rebuilt, False) is None and single.disabled
    assert _board_cache.take(rebuilt, first) is None


@pytest.mark.parametrize("change", [
    "reopen", "model", "replaced", "device", "low_vram", "low_ram", "disabled", "different_mode",
])
def test_reset_on_mismatch_or_resource_pressure(desktop, monkeypatch, change):
    previous = _Model()
    current = _Model(previous._k)
    solver = _card(desktop)
    _board_cache.keep(previous, solver)
    assert _board_cache._held is not None
    if change == "reopen":
        previous = _Model(previous._k)
    elif change == "model":
        current = _Model()
    elif change == "replaced":
        assert current._k is not None
        previous._k = current._k = current._k.copy()
    elif change == "device":
        desktop.device = 1
    elif change == "low_vram":
        desktop.free = 1024 * 2**20
    elif change == "low_ram":
        monkeypatch.setattr(fem, "_free_memory_mb", lambda: 1.)
    elif change == "disabled":
        monkeypatch.setattr(fem, "KEEP_FACTOR", False)
    elif change == "different_mode":
        solver.mixed = True
    assert _board_cache.take(current, previous) is None
    assert solver.disabled and _board_cache._held is None


def test_do_not_keep_oversize_or_unfinished_solve(desktop):
    model = _Model()
    solver = _card(desktop)
    desktop.free = 0
    _board_cache.keep(model, solver)
    assert _board_cache._held is None
    desktop.free = desktop.total = 16 * 2**30
    solver.pool.total_bytes = lambda: 2**30 + 1
    _board_cache.keep(model, solver)
    assert _board_cache._held is None
    solver = _card(desktop)
    assert solver.system is not None
    solver.system.n = 5_000_000
    _board_cache.keep(model, solver)
    assert _board_cache._held is None
    solver.disable()
    _board_cache.keep(model, solver)
    assert _board_cache._held is None


def test_unsupported_boundary_clears_card(desktop):
    model = _Model()
    solver = _card(desktop)
    _board_cache.keep(model, solver)
    ready = Future()
    ready.set_result(True)
    assert warmup.correlation_solver(SimpleNamespace(extras=[object()]), ready) is None
    assert solver.disabled and _board_cache._held is None


@pytest.mark.skipif(not gpu.available(), reason="no CUDA card / CuPy")
def test_rebind_loads_current_coefficients_then_checks_the_host_residual(monkeypatch):
    monkeypatch.setattr(gpu_board, "MIN_ROWS", 1024)
    line = sparse.diags([-1., 2., -1.], [-1, 0, 1], shape=(40, 40))
    k = sparse.kronsum(line, line, format="csr")
    k.sort_indices()
    n = k.shape[0]
    b = np.linspace(0.01, 0.5, n)
    solver = gpu_board.BoardSolver()

    def step(more=None):
        merged = fem._Merged(k, fem._diagonal_positions(k))
        a = merged.matrix(np.full(n, 0.2), more)
        return a, solver.solve(a, b, np.zeros(n), merged, None, None, 1e-9, 0.)

    a, first = step()
    assert first is not None
    original = a.data.copy()
    system = solver.system
    # Change entries outside the normal diagonal refresh. The true matrix
    # must receive them all, even when its shape and index arrays match.
    k.data *= 1.01
    solver.resume()
    a, second = step()
    assert second is not None and solver.system is system and system is not None
    assert np.linalg.norm(b - a @ second[0]) <= 1e-9 * np.linalg.norm(b)
    np.testing.assert_array_equal(system.matrix[2].get(), a.data)
    np.testing.assert_array_equal(system.levels[0][0][2].get(), original)
    # A different pattern builds its own levels and stays on the card.
    solver.resume()
    more = sparse.csr_matrix(([0.1], ([0], [n - 1])), shape=k.shape)
    a, rebuilt = step(more)
    assert rebuilt is not None and not solver.disabled and solver.system is not system
    assert np.linalg.norm(b - a @ rebuilt[0]) <= 1e-9 * np.linalg.norm(b)
