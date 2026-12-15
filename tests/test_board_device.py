"""A GPU correlation solve is opt-in and must pass the same board tests."""
from __future__ import annotations

from concurrent.futures import Future
from types import SimpleNamespace

import numpy as np
import pytest

from fyta.cfd import gpu, warmup
from fyta.thermal import fem, gpu_board


def _model(n):
    return SimpleNamespace(n_unknowns=n, top=SimpleNamespace(stream=None),
                           bottom=SimpleNamespace(stream=None), extras={}, fixed={},
                           sinks={}, contacts={})


def test_suppress_cpu_preparation_only_after_card_detection(monkeypatch):
    small = _model(gpu_board.MIN_ROWS - 1)
    large = _model(gpu_board.MIN_ROWS)
    monkeypatch.setattr(gpu, "_cp", None)
    assert not warmup.preparing_correlation_card(large)
    monkeypatch.setattr(gpu, "_cp", object())
    assert warmup.preparing_correlation_card(large)
    assert not warmup.preparing_correlation_card(small)
    ready = Future()
    ready.set_result(True)
    assert warmup.correlation_solver(small, ready) is None
    picked = warmup.correlation_solver(large, ready)
    assert isinstance(picked, gpu_board.BoardSolver) and not picked.mixed
    large.contacts = {"U1": object()}
    assert not warmup.preparing_correlation_card(large)
    assert warmup.correlation_solver(large, ready) is None
    large.contacts = {}
    large.bottom.stream = object()
    assert warmup.correlation_solver(large, ready) is None


def test_correlation_prepare_failure(monkeypatch):
    def fail():
        raise RuntimeError("device unavailable")

    monkeypatch.setattr(gpu, "available", fail)
    ready = warmup.prepare_board()
    assert not ready.result(timeout=30)
    assert warmup.correlation_solver(_model(900_000), ready) is None


def test_coupled_workspace_owns_the_board_solver():
    from tests.test_fem_exchange import _board

    board = _board()
    with pytest.raises(ValueError, match="coupled workspace"):
        board.solve(workspace=board.exchange_workspace(), board_gpu=object())


@pytest.mark.parametrize("disabled", [True, False])
def test_correlation_result_and_failed_device_fallback(monkeypatch, disabled):
    from tests.test_fem_exchange import _board

    if not disabled and not gpu.available():
        pytest.skip("No CUDA device")
    monkeypatch.setattr(fem, "KEEP_FACTOR", False)
    monkeypatch.setattr(gpu_board, "MIN_ROWS", 1)
    model = _board()
    device = gpu_board.BoardSolver()
    if disabled:
        def abort(*args):
            raise MemoryError("simulated card capacity")
        monkeypatch.setattr(device, "_solve", abort)
    result = model.solve(board_gpu=device)
    expected = _board().solve()
    assert device.disabled == disabled
    assert (result.method == "gpu-pcg") == (not disabled)
    assert result.converged and abs(result.balance_error_w) < 1e-8
    np.testing.assert_allclose(result.t_nodes, expected.t_nodes, rtol=0, atol=0.001)
