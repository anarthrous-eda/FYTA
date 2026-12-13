"""Which theta_JB would match: ``python -m studies.eveloy_semi.sweep``. A
diagnostic, not a fit: the correlations at each speed for theta_JB from 6 to
30 K/W (the thesis's energy balance, 76 % into the board in still air, is
printed beside each for a check)."""
from __future__ import annotations

import json
from pathlib import Path

from fyta.analysis import run_analysis
from fyta.copper import build_copper
from studies.eveloy_semi import case as c

OUT = Path(__file__).with_name("sweep.json")


def main() -> None:
    b = c.board()
    shapes = build_copper(b).shapes
    rows = []
    for jb in (6.0, 12.0, 18.0, 24.0, 30.0):
        for v in (0.0, 1.0, 2.0, 4.0):
            a = run_analysis(b, shapes, None, settings=c.settings(v, "correlations"),
                             part_setups={"U1": c.part_setup(jb)}, detail=lambda _t: None)
            p = a.result.parts["U1"]
            row = {"theta_jb": jb, "speed_m_s": v, "tj_c": float(p.t_junction_c),
                   "error_k": float(p.t_junction_c) - c.MEASURED[v],
                   "to_board_share": float(p.to_board_w) / c.POWER_W,
                   "t_case_c": p.t_case_c, "t_board_c": float(p.t_board_c)}
            rows.append(row)
            print(f"jb {jb:4.0f}  {v:g} m/s  Tj {row['tj_c']:5.1f}  err {row['error_k']:+5.1f} K  "
                  f"to board {100 * row['to_board_share']:3.0f} %  case {row['t_case_c']:.1f}  "
                  f"board {row['t_board_c']:.1f}", flush=True)
    OUT.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
