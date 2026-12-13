"""Run Meinders' cube: ``python -m studies.meinders_cube.run``. Writes
``studies/meinders_cube/results.json`` (the figures quoted in
docs/meinders-cube-check.md).

The cube's wake sheds (the thesis measures its frequency): a steady solve
never settles, so each run solves SETTLE iterations, then goes on in
stretches of STRETCH, taking each face's coefficient after every one, and
reports their mean and spread, as the measurement is a time average."""
from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np

from fyta.cfd import fv3d
from studies.meinders_cube import case as c

OUT = Path(__file__).with_name("results.json")
SETTLE = 2500
STRETCH = 50
STRETCHES = 30

#: (Re_H, turbulence, smallest cell mm)
RUNS = ((4440, "lvel", 0.5), (4440, "laminar", 0.5), (2750, "lvel", 0.5),
        (4970, "lvel", 0.5), (4440, "lvel", 0.3))
KEYS = ("front", "back", "top", "side", "cube", "T_front", "T_back", "T_top", "T_side")


def main() -> None:
    out: dict = {"machine": platform.processor() or platform.machine(),
                 "measured": {str(k): v for k, v in c.MEASURED.items()},
                 "settle": SETTLE, "stretch": STRETCH, "stretches": STRETCHES, "runs": []}
    for re_h, turb, fine in RUNS:
        cc = c.build(re_h, fine_mm=fine)
        t0 = time.perf_counter()
        res = fv3d.solve(cc.case, max_iter=SETTLE, tol=1e-6, turbulence=turb)
        samples = []
        its = res.iterations
        for _ in range(STRETCHES):
            res = fv3d.solve(cc.case, max_iter=STRETCH, tol=1e-6, turbulence=turb, init=res)
            its += res.iterations
            samples.append(c.face_coefficients(cc, res))
        mean = {k: float(np.mean([s[k] for s in samples])) for k in KEYS}
        spread = {k: float(np.std([s[k] for s in samples])) for k in KEYS}
        meas = c.MEASURED[re_h]
        row = {"re_h": re_h, "turbulence": turb, "fine_mm": fine, "cells": cc.grid.n_cells,
               "iterations": its, "seconds": round(time.perf_counter() - t0, 1),
               "residuals": [float(x) for x in res.history[-1]], "mean": mean,
               "spread": spread,
               "error": {f: mean[f] / meas[f] - 1.0 for f in ("front", "back", "top", "side",
                                                             "cube")}}
        out["runs"].append(row)
        print(json.dumps({k: row[k] for k in ("re_h", "turbulence", "fine_mm", "seconds",
                                              "error")}), flush=True)
        OUT.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
