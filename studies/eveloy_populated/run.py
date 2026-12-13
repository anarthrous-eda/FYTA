"""Run Eveloy's populated board: ``python -m studies.eveloy_populated.run
[step ...]`` (calibrate, all-corr, all-solved, all-solved-1mm, alone-corr,
alone-solved; none: all). Adds to ``results.json`` beside this file (the
figures in docs/eveloy-board-check.md, *The populated board*)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from studies.eveloy_populated import case as c
from studies.eveloy_semi import case as semi

OUT = Path(__file__).with_name("results.json")
#: The SEMI board in still air, measured (Table 3.13, ambient 17 C).
SEMI_MEASURED = {"II": 80.6, "III": 74.4}


def _tj_semi(theta_jb: float) -> float:
    from fyta.analysis import run_analysis
    from fyta.copper import build_copper
    b = semi.board()
    a = run_analysis(b, build_copper(b).shapes, None,
                     settings=semi.settings(0.0, "correlations"),
                     part_setups={"U1": semi.part_setup(theta_jb)}, detail=lambda _t: None)
    return float(a.result.parts["U1"].t_junction_c)


def calibrate() -> dict[str, float]:
    """Each design's theta_JB that gives its SEMI board measurement in still
    air (bisection; design I as II, the thesis: the same theta_JA)."""
    out = {}
    for design, want in SEMI_MEASURED.items():
        lo, hi = 1.0, 40.0
        for _ in range(12):
            mid = 0.5 * (lo + hi)
            if _tj_semi(mid) < want:
                lo = mid
            else:
                hi = mid
        out[design] = round(0.5 * (lo + hi), 2)
        print(f"design {design}: theta_JB {out[design]} K/W", flush=True)
    out["I"] = out["II"]
    return out


def run_board(theta_jb: dict[str, float], model: str, powered: set[str], ambient: float,
              fine_mm: float = 2.0) -> dict:
    from fyta.analysis import run_analysis
    from fyta.copper import build_copper
    b = c.board()
    t0 = time.perf_counter()
    a = run_analysis(b, build_copper(b).shapes, None,
                     settings=c.settings(model, ambient, fine_mm=fine_mm),
                     part_setups=c.part_setups(theta_jb, powered), detail=lambda _t: None)
    tj = {d: float(a.result.parts[d].t_junction_c) for d in powered}
    return {"tj": tj, "seconds": round(time.perf_counter() - t0, 1),
            "air": a.air.describe() if a.air is not None else None}


def summarise(name: str, tj: dict[str, float], measured: dict[str, float], ambient: float
              ) -> dict:
    err = {d: tj[d] - measured[d] for d in measured}
    rise = {d: measured[d] - ambient for d in measured}
    mean_abs = sum(abs(e) for e in err.values()) / len(err)
    worst = max(err, key=lambda d: abs(err[d]))
    share = {d: err[d] / rise[d] for d in err}
    print(f"{name}: mean |error| {mean_abs:.1f} K, worst {worst} {err[worst]:+.1f} K; "
          + ", ".join(f"{d} {err[d]:+.1f}" for d in sorted(err)), flush=True)
    return {"error_k": err, "error_of_rise": share, "mean_abs_k": mean_abs}


def main(steps: list[str]) -> None:
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    steps = steps or ["calibrate", "all-corr", "all-solved", "all-solved-1mm", "alone-corr",
                      "alone-solved"]
    if "calibrate" in steps or "theta_jb" not in res:
        res["theta_jb"] = calibrate()
        OUT.write_text(json.dumps(res, indent=1))
    jb = res["theta_jb"]
    allp = set(c.DESIGN)
    for step in steps:
        if step.startswith("all-"):
            model = "correlations" if step.startswith("all-corr") else "solved"
            base = step.removesuffix("-v2")
            fine = 1.0 if base.endswith("-1mm") else 0.5 if base.endswith("0.5mm") else 2.0
            r = run_board(jb, model, allp, c.AMBIENT_ALL, fine)
            r.update(summarise(step, r["tj"], c.MEASURED_ALL, c.AMBIENT_ALL))
            res[step] = r
        elif step.startswith("alone-"):
            model = "correlations" if step == "alone-corr" else "solved"
            tj = {}
            secs = 0.0
            for d in c.MEASURED_ALONE:
                r = run_board(jb, model, {d}, c.AMBIENT_ALONE)
                tj[d] = r["tj"][d]
                secs += r["seconds"]
            out = {"tj": tj, "seconds": round(secs, 1)}
            out.update(summarise(step, tj, c.MEASURED_ALONE, c.AMBIENT_ALONE))
            res[step] = out
        OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
