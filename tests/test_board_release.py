"""GPU board blocks are private to a solver and released on failure as well as success."""
from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from types import SimpleNamespace
from typing import cast

import pytest

from fyta.cfd import coupling, gpu
from fyta.thermal import gpu_board


@pytest.mark.parametrize("fail", [False, True])
def test_release_order_and_failure_traceback(monkeypatch, fail):
    events = []

    @contextmanager
    def device(index):
        events.append(("enter", index))
        yield
        events.append(("exit", index))

    class Arrays:
        def __del__(self):
            events.append("arrays")

    monkeypatch.setattr(gpu, "_cp", SimpleNamespace(cuda=SimpleNamespace(Device=device)))
    solver = gpu_board.BoardSolver()
    solver.stream = SimpleNamespace(device_id=3, synchronize=lambda: events.append("sync"))
    solver.system = cast(gpu_board._System, Arrays())
    solver.pool = SimpleNamespace(free_all_blocks=lambda: events.append("private pool"))

    if fail:
        def launch(*args):
            # A traceback retaining this local would keep the pool in use.
            arrays = solver.system
            assert arrays is not None
            raise RuntimeError("failed launch")

        monkeypatch.setattr(solver, "_solve", launch)
        assert solver.solve(None, None, None, None, None, None, None, None) is None
    solver.disable()
    solver.disable()
    assert solver.disabled
    assert solver.system is solver.pool is solver.stream is None
    assert events == [("enter", 3), "sync", "arrays", "private pool", ("exit", 3)]


def test_air_cancellation_closes_resources_before_exception_returns(monkeypatch):
    done = []

    def cancel(*args, cleanup, **kwargs):
        cleanup.callback(done.append, "released")
        raise RuntimeError("stop")

    monkeypatch.setattr(coupling, "_solve_coupled", cancel)
    with pytest.raises(RuntimeError, match="stop"):
        coupling.solve_coupled(None, None, None, None, {}, ambient_c=25.)
    assert done == ["released"]


@pytest.mark.skipif(not gpu.available(), reason="no CUDA card / CuPy")
def test_close_private_pool_on_another_worker():
    cp = gpu._cp
    solver = gpu_board.BoardSolver()
    solver.pool = pool = cp.cuda.MemoryPool()
    solver.stream = stream = cp.cuda.Stream(non_blocking=True)
    with stream, cp.cuda.using_allocator(pool.malloc):
        solver.system = gpu_board._System.__new__(gpu_board._System)
        solver.system.x = cp.zeros(4096, cp.float64)
    assert pool.used_bytes() > 0
    origin = threading.get_ident()

    def close():
        assert threading.get_ident() != origin
        solver.disable()

    with ThreadPoolExecutor(max_workers=1) as worker:
        worker.submit(close).result()
    assert not pool.total_bytes()
