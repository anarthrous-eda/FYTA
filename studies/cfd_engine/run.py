"""Run the phase-0 study: ``python -m studies.cfd_engine.run [--openfoam]``.

Writes ``studies/cfd_engine/results.json`` (the figures quoted in
docs/cfd-engine-study.md). OpenFOAM runs go under
``C:\\CTD\\Anarthrous\\FYTA-CFD-engines\\runs`` (outside the repository).
"""
from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import numpy as np

from fyta.cfd import fv2d
from studies.cfd_engine import cases

OUT = Path(__file__).with_name("results.json")
RUNS = Path(r"C:\CTD\Anarthrous\FYTA-CFD-engines\runs")

#: (Ra, cells per side, stretching) of the prototype's cavity runs.
CAVITY_RUNS = ((1e3, 32, 1.6), (1e3, 64, 1.6), (1e4, 48, 1.6), (1e4, 96, 1.6),
               (1e5, 64, 1.6), (1e5, 128, 1.6), (1e6, 64, 2.0), (1e6, 96, 2.0),
               (1e6, 128, 2.0))


def _cav(r) -> dict:
    return {k: (float(v) if isinstance(v, (float, np.floating)) else v)
            for k, v in r.__dict__.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--openfoam", action="store_true", help="also run the OpenFOAM cases")
    args = ap.parse_args()
    out: dict = {"machine": platform.processor() or platform.machine(), "cavity": [],
                 "cavity_openfoam": [], "plate_forced": [], "plate_natural": {},
                 "board_box": {}}
    for ra, n, s in CAVITY_RUNS:
        res = fv2d.solve(cases.cavity(ra, n, s), max_iter=8000)
        m = cases.cavity_metrics(res, ra)
        out["cavity"].append(_cav(m))
        print(f"cavity Ra {ra:.0e} n {n}: Nu {m.nu_flux:.4f} umax {m.u_max:.3f} "
              f"vmax {m.v_max:.2f} it {m.iterations} {m.seconds:.1f}s", flush=True)

    for nx, ny in ((120, 60), (240, 120)):
        cs, _ = cases.flat_plate(nx=nx, ny=ny)
        res = fv2d.solve(cs, max_iter=6000)
        x, nus, nur = cases.plate_local_nu(res, 1.0, 45.0, 25.0)
        ratio = nus / nur
        mid = (x > 0.01) & (x < 0.095)
        out["plate_forced"].append({"grid": [nx, ny], "iterations": res.iterations,
                                    "seconds": res.seconds,
                                    "ratio_min": float(ratio[mid].min()),
                                    "ratio_max": float(ratio[mid].max()),
                                    "x_mm": (x * 1e3).tolist(), "nu": nus.tolist(),
                                    "nu_ref": nur.tolist()})
        print(f"plate forced {nx}x{ny}: ratio {ratio[mid].min():.3f}-{ratio[mid].max():.3f}",
              flush=True)

    cs = cases.vertical_plate()
    res = fv2d.solve(cs, max_iter=6000)
    x, nus, nur, nl, nlr = cases.vertical_plate_nu(res, 45.0, 25.0)
    ratio = nus / nur
    mid = (x > 0.01) & (x < 0.09)
    out["plate_natural"] = {"iterations": res.iterations, "seconds": res.seconds,
                            "nu_l": float(nl), "nu_l_ref": float(nlr),
                            "ratio_min": float(ratio[mid].min()),
                            "ratio_max": float(ratio[mid].max())}
    print(f"plate natural: NuL {nl:.3f} ref {nlr:.3f}", flush=True)

    cs, board, part = cases.board_in_box()
    res = fv2d.solve(cs, max_iter=8000)
    q = res.boundary_heat()
    out["board_box"]["fyta"] = {
        "iterations": res.iterations, "seconds": res.seconds,
        "part_max": float(res.T[part].max()), "part_mean": float(res.T[part].mean()),
        "board_max": float(res.T[board].max()), "board_mean": float(res.T[board].mean()),
        "air_mean": float(res.T[~(board | part)].mean()),
        "walls_w_per_m": {k: float(v.sum()) for k, v in q.items()}}
    print("board box (FYTA):", out["board_box"]["fyta"], flush=True)

    if args.openfoam:
        from studies.cfd_engine import openfoam as of
        for ra in (1e3, 1e4, 1e5, 1e6):
            r = of.cavity(RUNS / f"of_cavity_{ra:.0e}_128", ra, n=128)
            m = of.cavity_metrics(r, ra)
            out["cavity_openfoam"].append(_cav(m))
            print(f"OpenFOAM cavity Ra {ra:.0e}: Nu {m.nu_flux:.4f} umax {m.u_max:.3f} "
                  f"vmax {m.v_max:.2f} it {m.iterations} {m.seconds:.1f}s", flush=True)
        r = of.board_in_box(RUNS / "of_board_box", iterations=16000)
        out["board_box"]["openfoam"] = {
            "iterations": int(r["run"]["iterations"]), "seconds": float(r["run"]["seconds"]),
            **{f"{k}_{s}": float(getattr(r[k]["T"], s)()) for k in ("part", "board")
               for s in ("max", "mean")},
            "air_mean": float(r["air"]["T"].mean()),
            "change_last_1000": float(max(np.abs(r[k]["T"] - r[k]["T_prev"]).max()
                                          for k in ("part", "board", "air")))}
        print("board box (OpenFOAM):", out["board_box"]["openfoam"], flush=True)
    OUT.write_text(json.dumps(out, indent=1))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
