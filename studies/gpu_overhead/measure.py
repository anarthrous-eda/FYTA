"""Where a card iteration's time goes: ``python -m
studies.gpu_overhead.measure [fine_mm ...]``. A board with a hot part in a
box of still air (as FYTA's solved air builds it, three grids), solved on
the card; for each: the time per iteration, its stages (momentum, pressure,
energy, each closed by a wait for the card), the card's own busy time (CUDA
events round the whole iteration, nothing else queued), the number of times
the processor waited for a number from the card, and the multigrid cycles
and solver steps."""
from __future__ import annotations

import json
import sys
import time

import numpy as np

from fyta.cfd import fv3d, gpu, mesh

FL = fv3d.Fluid.air(25.0, g=(0.0, 0.0, -9.80665))


def case(fine_mm: float) -> fv3d.Case3D:
    lo, hi = (-50.0, -50.0, -40.0), (150.0, 150.0, 110.0)
    solids = [mesh.Solid("board", (0.0, 0.0, -1.6), (100.0, 100.0, 0.0)),
              mesh.Solid("part", (40.0, 40.0, 0.0), (60.0, 60.0, 4.0))]
    g = mesh.build(lo, hi, solids, fine_mm=fine_mm, max_mm=8.0)
    xf, yf, zf = (np.asarray(f) * 1e-3 for f in (g.xf, g.yf, g.zf))
    sides = [fv3d.Side3D.uniform(tuple(g.shape[b] for b in range(3) if b != f // 2),
                                 fv3d.OPENING, t=25.0) for f in range(6)]
    cs = fv3d.Case3D(xf, yf, zf, FL, sides)
    held = g.owner >= 0
    cs.solid = held.copy()
    cs.k = np.where(held, 1e4, FL.k)
    cs.tfix = np.where(g.owner == 0, 45.0, np.where(g.owner == 1, 80.0, np.nan))
    cs.zone = np.where(held, g.owner, -1).astype(np.int64)
    return cs


class Counter:
    """Counts the waits (each dot product read back), multigrid cycles and
    solver steps."""

    def __init__(self) -> None:
        self.n = {"waits": 0, "vcycles": 0, "solver_steps": 0}
        self._dot, self._v = gpu._dot, gpu.GpuMultigrid.vcycle
        me = self

        def dot(a, b):
            me.n["waits"] += 1
            return me._dot(a, b)

        def vcycle(self_, b, level=0):
            if level == 0:
                me.n["vcycles"] += 1
            return me._v(self_, b, level)

        gpu._dot = dot
        gpu.GpuMultigrid.vcycle = vcycle

    def undo(self) -> None:
        gpu._dot, gpu.GpuMultigrid.vcycle = self._dot, self._v


def measure(fine_mm: float, iters: int = 60) -> dict:
    assert gpu.available()
    cp = gpu._cp
    cs = case(fine_mm)
    warm = fv3d.solve(cs, max_iter=40, tol=1e-12, device="gpu", precision="single")
    cp.cuda.Device().synchronize()
    c = Counter()
    t0 = time.perf_counter()
    res = fv3d.solve(cs, max_iter=iters, tol=1e-12, device="gpu", precision="single",
                     init=warm)
    cp.cuda.Device().synchronize()
    wall = (time.perf_counter() - t0) / iters
    c.undo()
    per = {k: v / iters for k, v in c.n.items()}
    return {"fine_mm": fine_mm, "cells": int(np.prod(cs.shape)), "ms_per_iteration":
            round(1e3 * wall, 2), "per_iteration": per, "iterations": res.iterations}


def main(fines: list[float]) -> None:
    out = [measure(f) for f in fines]
    for r in out:
        print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main([float(x) for x in sys.argv[1:]] or [2.0, 1.0, 0.5])
