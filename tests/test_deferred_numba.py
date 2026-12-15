"""A complete board extension can leave CPU compilation until a fallback."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import fyta


def test_imports_before_and_after_the_first_cpu_call():
    # Collection already imports the CPU solver in the large test suite.
    # Start with a fresh interpreter, also on machines without the extension.
    code = """
import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
import numpy as np
from fyta import _jit

_jit.board_setup = lambda: object()
from fyta.cfd import coupling, fv2d, fv3d, radiation, turbulence, warmup
from fyta.thermal import _aggregation, gpu_board
from fyta.cfd.radiation import _region_side
warmup._prepare_gpu = lambda _precision: None
warmup._load("double")
assert "numba" not in sys.modules
original = _region_side.__wrapped__
lo, hi = np.full(3, -10.), np.full(3, 100.)
gate = Barrier(3)

def call(k):
    gate.wait()
    return _region_side(10., 0., 0., .2, 0., .98, lo, hi)

with ThreadPoolExecutor(max_workers=3) as pool:
    assert list(pool.map(call, range(3))) == [5, 5, 5]
assert "numba" in sys.modules
compiled = radiation._region_side
assert getattr(compiled, "py_func", compiled) is original
for fn in (compiled, _region_side):
    assert fn(10., 0., 0., 1., 0., .01, lo, hi) == 1
assert radiation._region_side is compiled
assert fv2d.Fluid is fv3d.Fluid is coupling.Fluid
assert "fyta.cfd.linsolve" not in sys.modules
warmup._load("cpu")
assert "fyta.cfd.linsolve" in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], cwd=Path(fyta.__file__).resolve().parents[1],
                   check=True, timeout=60)
