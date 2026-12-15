"""The CUDA graph code must stay optional even for explicitly selected GPU runs."""
from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from fyta.cfd import fv3d, gpu, gpu_loop


def _no_driver():
    raise RuntimeError("no CUDA driver")


@pytest.mark.parametrize("get_count", [None, lambda: 0, _no_driver])
def test_unavailable_card_selects_the_processor(monkeypatch, get_count):
    """Exercise missing CuPy, no visible device and a driver error."""
    cp = None if get_count is None else SimpleNamespace(
        cuda=SimpleNamespace(runtime=SimpleNamespace(getDeviceCount=get_count)))
    monkeypatch.setitem(sys.modules, "cupy", cp)
    monkeypatch.setattr(gpu, "_cp", None)
    monkeypatch.setattr(gpu, "_why_not", None)
    assert not gpu.available()
    assert gpu.device_name() == ""

    grid = np.linspace(0, 0.1, 4)
    sides = [fv3d.Side3D.uniform((3, 3), fv3d.OPENING, t=25.0) for _ in range(6)]
    case = fv3d.Case3D(grid, grid, grid, fv3d.Fluid.air(25.0), sides)
    # This checks dispatch and setup without requiring CPU kernel compilation.
    out = fv3d.solve(case, max_iter=0, device="gpu")
    assert "card" not in out.stage_s
    np.testing.assert_array_equal(out.T, np.full((3, 3, 3), 25.0))


def test_optional_graph_import_and_memory_query(monkeypatch):
    def missing(_):
        raise ImportError("CUDA graph loader not installed")

    runtime = SimpleNamespace(runtimeGetVersion=lambda: 12080, driverGetVersion=lambda: 12080,
                              memGetInfo=lambda: (400, 1024))
    cp = SimpleNamespace(cuda=SimpleNamespace(runtime=runtime))
    monkeypatch.setattr(gpu, "_cp", cp)
    monkeypatch.setattr(gpu_loop, "_runtime", gpu_loop._runtime.__wrapped__)
    monkeypatch.setattr(gpu_loop, "import_module", missing)
    assert not gpu_loop.can_overlap(1)
    monkeypatch.setattr(gpu_loop, "_runtime", lambda: object())
    assert gpu_loop.can_overlap(100)
    assert not gpu_loop.can_overlap(101)
    runtime.memGetInfo = lambda: (2**32, 2**32)
    assert not gpu_loop.can_overlap(128 * 1024**2)
    runtime.memGetInfo = _no_driver
    assert not gpu_loop.can_overlap(1)
    monkeypatch.setattr(gpu, "_cp", None)
    assert not gpu_loop.can_overlap(1)
