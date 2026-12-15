"""Time the equations inside a CUDA graph. Run via matrix --device-timings.

These are instrumented solves. They synchronise for every group of events
and also read each equation's iteration count. Use separate uninstrumented
processes for wall time comparisons.
"""
from __future__ import annotations

import argparse
import csv
import ctypes as ct
import json
import math
import sys
from pathlib import Path

STAGES = ("x_velocity", "y_velocity", "z_velocity", "pressure", "energy", "temperature")


def _instrument(records):
    from fyta.cfd import gpu, gpu_loop

    class TimedStep(gpu_loop.DeviceLoop):
        """Add device event nodes to the parent graph around whole equations."""

        def __init__(self, equations, finish, *, changes=None):
            # One step per launch keeps all five counters observable.
            cp = gpu._cp
            self.points = []
            self.states = cp.empty((len(equations), 8), cp.float64)

            def complete():
                finish()
                for i, (eq, _) in enumerate(equations):
                    cp.copyto(self.states[i], eq._state)

            super().__init__(equations, complete)

        def _mark(self):
            first = not self._last.value
            ptr = ct.c_void_p
            active = ptr()
            event = gpu._cp.cuda.Event()
            fn = self._rt.cudaGraphAddEventRecordNode
            fn.argtypes = [ct.POINTER(ptr), ptr, ct.POINTER(ptr), ct.c_size_t, ptr]
            fn.restype = ct.c_int
            parent = None if first else ct.byref(self._last)
            self._call("GraphAddEventRecordNode", ct.byref(active), self._graph, parent,
                       int(not first), event.ptr)
            self._last = active
            self.points.append(event)

        def _record(self, eq, assemble):
            if not self.points:
                self._mark()
            super()._record(eq, assemble)
            self._mark()

        def __exit__(self, kind, error, trace):
            if kind is None:
                try:
                    self._mark()
                except BaseException:
                    super().__exit__(*sys.exc_info())
                    raise
            return super().__exit__(kind, error, trace)

        def launch(self):
            super().launch()
            # Reading the counters also waits for all six device intervals.
            status = self.states.get()
            duration = [gpu._cp.cuda.get_elapsed_time(a, b)
                        for a, b in zip(self.points[:-1], self.points[1:], strict=True)]
            records.append((duration, status[:, 2].tolist(), status[:, 0].tolist()))

    return TimedStep


def rows(records):
    """Time includes assembly, solution and transfer to the next equation."""
    if not records:
        raise ValueError("No CUDA graph launches were recorded")
    for index, (times, steps, results) in enumerate(records, 1):
        if not len(steps) == len(results) == len(STAGES) - 1:
            raise ValueError("Missing linear iteration counters")
        for i, (name, ms) in enumerate(zip(STAGES, times, strict=True)):
            if not math.isfinite(ms) or ms < 0:
                raise ValueError(f"Bad time for {name} in iteration {index}")
            yield (index, name, ms, int(steps[i]) if i < len(steps) else None,
                   int(results[i] < 0) if i < len(results) else None)


def main() -> int:
    from unittest.mock import patch

    from tools import profile_solve

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--app-start", action="store_true")
    args, _ = parser.parse_known_args()
    if not args.app_start:
        import numpy  # noqa: F401 - match the uninstrumented process
    from fyta.cfd import gpu, gpu_loop
    if not gpu.available():
        parser.error("The device timing study needs a CUDA graphics card")
    records = []
    # Consecutive event intervals cannot time overlapping equations.
    with (patch.object(gpu_loop, "can_overlap", return_value=False),
          patch.object(gpu_loop, "prepare", _instrument(records))):
        status = profile_solve.main()
    if status:
        return status
    path = args.out / f"{args.label}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["device_timings"] = True
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    if len(records) != data["model"]["air_iterations"]:
        raise RuntimeError("The CUDA graph did not cover every air iteration")
    out = args.out / f"{args.label}.device.csv"
    with out.open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("air_iteration", "stage", "milliseconds", "linear_steps", "hit_limit"))
        writer.writerows(rows(records))
    print(f"Recorded {len(records)} GPU iterations in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
