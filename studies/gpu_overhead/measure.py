"""Where a card iteration's time goes: ``python -m
studies.gpu_overhead.measure [fine_mm ...]``. A board with a hot part in a
box of still air. Measure wall time first, then repeat with counters for
linear-solver status checks, the actual stopping iterations and the work
queued on the graphics card. A queued V-cycle can finish early when a
previous step already passed its residual test. Use --retained to model
repeated exchanges and check the fields against a fresh solve. With a
conditional device loop, solver_checks counts only host checks in the
solver itself. The separate diagnostic reads are excluded.
"""
from __future__ import annotations

import argparse
import json
import time
from unittest.mock import patch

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


def _count_work(run) -> dict:
    counts = {"solver_checks": 0, "solver_steps": 0, "queued_steps": 0,
              "queued_vcycles": 0, "pressure_steps": 0}
    plan = gpu.LinearPlan
    status, solve, submit = plan._status, plan.solve, plan._submit

    def count_status(eq):
        counts["solver_checks"] += 1
        return status(eq)

    def count_steps(eq):
        steps = solve(eq)
        if eq.symmetric:
            counts["pressure_steps"] += steps
        counts["solver_steps"] += steps
        return steps

    def count_queue(eq, first):
        counts["queued_steps"] += 1
        if eq.mg is not None:
            counts["queued_vcycles"] += 1 if eq.symmetric else 2
        submit(eq, first)

    with (patch.object(plan, "_status", count_status),
          patch.object(plan, "solve", count_steps),
          patch.object(plan, "_submit", count_queue)):
        res = run()
    return {k: round(v / res.iterations, 3) for k, v in counts.items()}


def _count_loop_work(solve, iters: int):
    """Count work inside conditional graph branches during the untimed run."""
    from fyta.cfd import gpu_loop
    from studies.solve_times.device import _instrument

    records = []
    timed = _instrument(records)
    cp = gpu._cp
    cycles = cp.zeros(1, dtype=cp.float64)
    cycle = gpu.GpuMultigrid._cycle

    def counted(mg, b, x, level=0, *args, **kwargs):
        # A successful first half step in energy skips the second
        # V-cycle. Count actual branch entries instead of estimating.
        if level == 0:
            cp.add(cycles, 1.0, out=cycles)
        cycle(mg, b, x, level, *args, **kwargs)

    def record(equations, finish, *, changes=None):
        with patch.object(gpu.GpuMultigrid, "_cycle", counted):
            return timed(equations, finish)

    # Consecutive event intervals cannot time overlapping equations.
    with (patch.object(gpu_loop, "can_overlap", return_value=False),
          patch.object(gpu_loop, "prepare", record)):
        warm = solve(40)
        records.clear()
        cycles.fill(0)
        result = solve(iters, warm)
    if len(records) != result.iterations:
        raise RuntimeError("Missing device loop iterations in work counters")
    # Only pressure checks the initial residual before entering its loop.
    steps = np.asarray([row[1] for row in records])
    queued = np.maximum(1, steps)
    queued[:, 3] = steps[:, 3]
    counts = {"solver_checks": 0, "solver_steps": steps.sum(),
              "queued_steps": queued.sum(), "queued_vcycles": cycles.get()[0],
              "pressure_steps": steps[:, 3].sum()}
    return result, {k: round(float(v) / result.iterations, 3) for k, v in counts.items()}


def measure(fine_mm: float, iters: int = 60, *, precision: str = "single",
            lvel: bool = False, retained: bool = False) -> dict:
    from fyta.cfd import gpu_fv3d, gpu_loop, turbulence

    if not gpu.available():
        raise RuntimeError("This study requires CuPy and a working CUDA card")
    cp = gpu._cp
    cs = case(fine_mm)
    session = gpu_fv3d.CoupledSession() if retained else None
    options = turbulence.FixedWalls() if lvel else None
    model = "lvel" if lvel else "laminar"

    def solve(n, init=None):
        return fv3d.solve(cs, max_iter=n, tol=1e-12, device="gpu", precision=precision,
                          turbulence=model, lvel=options, init=init, _card=session)

    device_loop = False
    window = False
    parallel = False
    prepare = gpu_loop.prepare

    def observe(*args, **kwargs):
        nonlocal device_loop, window, parallel
        loop = prepare(*args, **kwargs)
        device_loop = loop is not None
        window = loop is not None and loop.window is not None
        parallel = device_loop and kwargs.get("momentum") is not None
        return loop

    with patch.object(gpu_loop, "prepare", observe):
        warm = solve(40)
    cp.cuda.Device().synchronize()
    t0 = time.perf_counter()
    result = solve(iters, warm)
    cp.cuda.Device().synchronize()
    wall = (time.perf_counter() - t0) / result.iterations
    if session is not None:
        session.clear()

    def check(reference):
        for key in ("u", "v", "w", "T", "p", "history", "k_eff", "mu_t"):
            x, y = getattr(result, key), getattr(reference, key)
            if x is not None or y is not None:
                np.testing.assert_array_equal(x, y, err_msg=key)
        return reference

    if session is not None:
        # Verify the retained result against a fresh plan. Then repeat the
        # warm-up so status counts include the same pressure prediction.
        check(solve(iters, warm))
        session.clear()
    if device_loop:
        repeated, work = _count_loop_work(solve, iters)
        check(repeated)
    else:
        if session is not None:
            with patch.object(gpu_loop, "prepare", return_value=None):
                warm = solve(40)
        work = _count_work(lambda: check(solve(iters, warm)))
    return {"fine_mm": fine_mm, "cells": int(np.prod(cs.shape)), "precision": precision,
            "turbulence": model, "retained": retained, "device_loop": device_loop,
            "iteration_window": window, "overlap": parallel,
            "ms_per_iteration": round(1e3 * wall, 2), "per_iteration": work,
            "iterations": result.iterations}


def main(fines: list[float], *, precision: str = "single", lvel: bool = False,
         retained: bool = False) -> None:
    for fine in fines:
        result = measure(fine, precision=precision, lvel=lvel, retained=retained)
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--double", action="store_true", help="Use double-precision matrices")
    parser.add_argument("--lvel", action="store_true", help="Enable LVEL turbulence")
    parser.add_argument("--retained", action="store_true",
                        help="Reuse the same GPU plan after the 40 warm-up steps")
    parser.add_argument("fine_mm", nargs="*", type=float, default=[2.0, 1.0, 0.5])
    args = parser.parse_args()
    main(args.fine_mm, precision="double" if args.double else "single", lvel=args.lvel,
         retained=args.retained)
