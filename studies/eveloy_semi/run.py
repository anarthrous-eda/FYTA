"""Run Eveloy's single-part board: ``python -m studies.eveloy_semi.run
[name ...]`` (see RUNS; none: all). Adds to ``studies/eveloy_semi/results.json``
(the figures in docs/eveloy-board-check.md)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from studies.eveloy_semi import case as c

OUT = Path(__file__).with_name("results.json")

#: name: (air speed m/s, air model, theta_JB, smallest cell mm, turbulence,
#: the board's emissivity or None for FYTA's default)
RUNS: dict[str, tuple[float, str, float, float, str, float | None]] = {}
for v in (0.0, 1.0, 2.0, 4.0):
    RUNS[f"corr-{v:g}"] = (v, "correlations", c.THETA_JB, 2.0, "laminar", None)
    RUNS[f"solved-{v:g}"] = (v, "solved", c.THETA_JB, 2.0, "laminar", None)
for v in (0.0, 2.0):
    RUNS[f"solved-{v:g}-1mm"] = (v, "solved", c.THETA_JB, 1.0, "laminar", None)
    for jb in (4.0, 9.0):
        RUNS[f"solved-{v:g}-jb{jb:g}"] = (v, "solved", jb, 2.0, "laminar", None)
    RUNS[f"corr-{v:g}-e0.3"] = (v, "correlations", c.THETA_JB, 2.0, "laminar", 0.3)
    RUNS[f"solved-{v:g}-e0.3"] = (v, "solved", c.THETA_JB, 2.0, "laminar", 0.3)
RUNS["solved-4-lvel"] = (4.0, "solved", c.THETA_JB, 2.0, "lvel", None)
for v in (0.0, 1.0, 2.0, 4.0):
    RUNS[f"corr-{v:g}-jb10.5"] = (v, "correlations", 10.5, 2.0, "laminar", None)
    RUNS[f"solved-{v:g}-jb10.5"] = (v, "solved", 10.5, 2.0, "laminar", None)
RUNS["solved-4-1mm"] = (4.0, "solved", c.THETA_JB, 1.0, "laminar", None)
# the grid study: 0.5 mm, and 1 mm where it was missing
for v in (0.0, 1.0, 2.0, 4.0):
    RUNS[f"solved-{v:g}-0.5mm"] = (v, "solved", c.THETA_JB, 0.5, "laminar", None)
RUNS["solved-1-1mm"] = (1.0, "solved", c.THETA_JB, 1.0, "laminar", None)
# with theta_JB as the still-air measurement sets it (studies/eveloy_populated
# calibrate: 13.23 K/W): correlations match in still air by construction
JB_CAL = 13.23
for v in (0.0, 1.0, 2.0, 4.0):
    RUNS[f"corr-{v:g}-jbcal"] = (v, "correlations", JB_CAL, 2.0, "laminar", None)
    RUNS[f"solved-{v:g}-0.5mm-jbcal"] = (v, "solved", JB_CAL, 0.5, "laminar", None)
    # the same after the air's properties follow its temperature and a body
    # radiates to what it sees (FYTA's solved air since then)
    RUNS[f"solved-{v:g}-0.5mm-jbcal-v2"] = (v, "solved", JB_CAL, 0.5, "laminar", None)


def run(name: str) -> dict:
    from fyta.analysis import run_analysis
    from fyta.copper import build_copper
    v, model, jb, fine, turb, eps = RUNS[name]
    b = c.board()
    shapes = build_copper(b).shapes
    st = c.settings(v, model, fine_mm=fine, turbulence=turb, emissivity=eps)
    t0 = time.perf_counter()
    a = run_analysis(b, shapes, None, settings=st, part_setups={"U1": c.part_setup(jb)},
                     detail=lambda _t: None)
    (row,) = a.part_rows
    tj = float(row.t_junction_c)
    meas = c.MEASURED[v]
    rise_m = meas - c.AMBIENT_C
    out = {"speed_m_s": v, "model": model, "theta_jb": jb, "fine_mm": fine,
           "turbulence": turb, "emissivity": st.emissivity, "seconds": round(time.perf_counter() - t0, 1),
           "tj_c": tj, "measured_c": meas, "error_k": tj - meas,
           "error_of_rise": (tj - meas) / rise_m, "level": row.level,
           "air": a.air.describe() if a.air is not None else None,
           "to_board_w": float(a.result.parts["U1"].to_board_w),
           "to_case_w": float(a.result.parts["U1"].to_case_w),
           "t_case_c": a.result.parts["U1"].t_case_c}
    return out


def main(names: list[str]) -> None:
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    for n in names or list(RUNS):
        r = run(n)
        res[n] = r
        print(n, f"Tj {r['tj_c']:.1f} C, measured {r['measured_c']:.1f}, "
              f"{r['error_k']:+.1f} K ({100 * r['error_of_rise']:+.0f} % of the rise), "
              f"{r['seconds']} s", flush=True)
        OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
