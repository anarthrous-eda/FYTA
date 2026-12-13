"""Run the vented multi-board module: ``python -m studies.vented_chassis.run
[power_w ...] [--fine mm]``. Adds to ``results.json`` beside this file (the
figures in docs/vented-chassis-check.md)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from studies.vented_chassis import case as c

OUT = Path(__file__).with_name("results.json")


def run(power_w: float, fine_mm: float) -> dict:
    from fyta.analysis import run_analysis
    from fyta.copper import build_copper
    b = c.board()
    t0 = time.perf_counter()
    a = run_analysis(b, build_copper(b).shapes, None, settings=c.settings(fine_mm=fine_mm),
                     part_setups=c.part_setups(power_w), detail=lambda _t: None)
    xy = a.model.mesh.xy
    top = np.asarray(a.result.t_nodes[0])
    bot = np.asarray(a.result.t_nodes[-1])
    tcs = []
    for y in c.thermocouple_y():
        k = int(np.argmin(np.hypot(xy[:, 0] - c.COLS_X[2], xy[:, 1] - y)))
        tcs.append(float(top[k]))
    rise = float(np.mean(tcs)) - c.AMBIENT_C
    meas = c.MEASURED[power_w]
    return {"power_w": power_w, "fine_mm": fine_mm, "seconds": round(time.perf_counter() - t0, 1),
            "tc_c": tcs, "mean_rise_k": rise, "measured_k": meas,
            "error_k": rise - meas, "error_share": (rise - meas) / meas,
            "paper_model_k": c.PAPER_MODEL[power_w],
            "board_top_mean_c": float(top.mean()), "board_back_mean_c": float(bot.mean()),
            "tj_max_c": max(float(p.t_junction_c) for p in a.result.parts.values()),
            "air": a.air.describe() if a.air is not None else None}


def main(argv: list[str]) -> None:
    fine = 0.5
    if "--fine" in argv:
        i = argv.index("--fine")
        fine = float(argv[i + 1])
        argv = argv[:i] + argv[i + 2:]
    powers = [float(x) for x in argv] or sorted(c.MEASURED, reverse=True)
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    for p in powers:
        r = run(p, fine)
        res[f"{p:g}W-{fine:g}mm"] = r
        print(f"{p:g} W/resistor, {fine:g} mm: mean rise {r['mean_rise_k']:.1f} K, measured "
              f"{r['measured_k']:.1f} ({r['error_k']:+.1f} K, {100 * r['error_share']:+.0f} %); "
              f"{r['seconds']} s; {r['air']}", flush=True)
        OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
