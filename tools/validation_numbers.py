"""Print the numbers of docs/validation.md: HETA's finite-element model
against closed-form solutions, FYPA's grid solver and data-sheet theta_JA on
a JEDEC board, using the very cases the tests check
(tests/test_fem_closed_form.py, tests/test_fypa_crosscheck.py,
tests/test_jedec.py).

    uv run python tools/validation_numbers.py [--no-jedec]
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import shapely  # noqa: E402

from heta.thermal import closed_form as cf  # noqa: E402
from heta.thermal.fem import FACE_VERTICAL, H_NATURAL, FixedRegion  # noqa: E402
from tests.test_fem_closed_form import (  # noqa: E402
    FIN_XS,
    K_CU,
    _disc_source_model,
    _fin_case,
    _sheet_model,
    _source_mean,
    _uniform_heat,
    slab_case,
)
from tests.test_fypa_crosscheck import _fypa, _heta  # noqa: E402


def row(name: str, heta: float, ref: float, unit: str) -> None:
    err = 100.0 * (heta / ref - 1.0) if ref else float("nan")
    print(f"| {name} | {heta:.6g} | {ref:.6g} | {unit} | {err:+.3f} % |")


def main() -> None:
    print("| Case | HETA | Reference | Unit | Error |")
    print("|---|---|---|---|---|")
    plate = shapely.box(0, 0, 50, 50)
    m = _sheet_model(plate, h_top=7.0, h_bot=4.0, max_area=4.0)
    _uniform_heat(m, 0, 1.0)
    r = m.solve(25.0)
    row("Slab, uniform heat, h 7 / 4", float((r.t_nodes - 25.0).max()),
        cf.slab_rise(1.0, 2.5e-3, 7.0, 4.0), "K")

    plate = shapely.box(0, 0, 40, 40)
    r_lam = 1.5e-3 / 0.3 + 0.2e-3 / 0.8
    m = _sheet_model(plate, layers=2, h_top=0.0, h_bot=10.0, r_between=[r_lam], max_area=4.0)
    _uniform_heat(m, 0, 2.0)
    r = m.solve(25.0)
    row("Two plies in series, top - bottom", float((r.t_nodes[0] - r.t_nodes[1]).mean()),
        cf.series_rise(2.0 / 1.6e-3, [(1.5e-3, 0.3), (0.2e-3, 0.8)]), "K")

    for area in (0.5, 0.1, 0.02):
        m, r = _fin_case(area)
        if area == 0.02:
            for i, x in enumerate(FIN_XS):
                row(f"Fin, rise at x = {x:g} mm (mesh {area} mm²)",
                    float(r.t_nodes[0][m.mesh.points[i]] - 25.0),
                    cf.fin_rise(x * 1e-3, 10.0, 10.0, K_CU, 35e-6, 0.1), "K")
        row(f"Fin, base heat (mesh {area} mm²)", -r.routes_w["fixed regions"],
            cf.fin_heat(10.0, 10.0, K_CU, 35e-6, 2e-3, 0.1), "W")

    disc = shapely.Point(0, 0).buffer(40.0, 256).difference(
        shapely.Point(0, 0).buffer(5.0, 256))
    m = _sheet_model(disc, max_area=0.5, h_top=8.0, h_bot=8.0)
    rad = np.hypot(m.mesh.xy[:, 0], m.mesh.xy[:, 1])
    m.fixed = [FixedRegion("hub", 0, np.nonzero(rad < 5.0 + 1e-3)[0], 35.0)]
    r = m.solve(25.0)
    row("Annular fin r 5-40 mm, hub heat", -r.routes_w["fixed regions"],
        cf.annular_fin_heat(10.0, 8.0, K_CU, 35e-6, 5e-3, 40e-3), "W")

    plate = shapely.box(0, 0, 100, 100)
    m = _sheet_model(plate, t_cu=3.0, max_area=25.0)
    for f in (m.top, m.bottom):
        f.h_mode, f.kind, f.length_m = H_NATURAL, FACE_VERTICAL, 0.1
        f.radiation, f.emissivity = True, 0.9
    _uniform_heat(m, 0, 2.0)
    r = m.solve(25.0, tol_k=1e-6)
    row("Vertical plate 2 W, Churchill-Chu + radiation", float(r.t_nodes.mean()) - 25.0,
        cf.isothermal_plate_rise(2.0, 0.01, FACE_VERTICAL, FACE_VERTICAL, 0.1, 25.0, 0.9), "K")

    print()
    print("| Spreading | HETA | Reference | Unit | Error |")
    print("|---|---|---|---|---|")
    m, src = _disc_source_model(40.0, 2.0, 1, K_CU * 35e-6, 0.0, 10.0, 10.0, 0.1, 1.0)
    r = m.solve(25.0)
    centre, mean_src, _ = cf.plate_disc_source(1.0, 2e-3, 40e-3, K_CU, 35e-6, 20.0)
    row("Thin plate, mean rise over the 2 mm source", _source_mean(m, r, src) - 25.0,
        mean_src, "K")
    row("Thin plate, centre rise", float(r.t_nodes[0][m.mesh.points[0]]) - 25.0, centre, "K")
    for n, area in ((1, 0.05), (2, 0.05), (4, 0.05), (8, 0.05), (8, 0.02), (16, 0.02)):
        got, exact = slab_case(n, area)
        row(f"Thick disc, {n} sheet(s), mesh {area} mm², mean source rise", got, exact, "K")

    print()
    print("| FYPA cross-check (60 mm, 2 layers, 5 mm 1 W patch) | HETA | FYPA 1 mm | "
          "FYPA 0.5 mm | FYPA 0.25 mm |")
    print("|---|---|---|---|---|")
    patch = shapely.box(27.5, 27.5, 32.5, 32.5)
    t0 = time.perf_counter()
    h = _heta(patch)
    fy = {c: _fypa(c) for c in (1.0, 0.5, 0.25)}
    names = ("Top peak rise, K", "Top mean rise, K", "Bottom peak rise, K")
    for i, n in enumerate(names):
        print(f"| {n} | {h[i]:.4f} | {fy[1.0][i]:.4f} | {fy[0.5][i]:.4f} | "
              f"{fy[0.25][i]:.4f} |")
    print(f"\n({time.perf_counter() - t0:.1f} s)")
    if "--no-jedec" not in sys.argv:
        jedec()


def jedec() -> None:
    from tests.jedec_board import LANDS, theta_ja
    print()
    print("| Package (JESD51-7, still air) | Data sheet θJA | HETA θJA | Error | Model | "
          "All-pads θJB path |")
    print("|---|---|---|---|---|---|")
    for pkg, (_lands, vias) in LANDS.items():
        ja, ds, lvl = theta_ja(pkg)
        alt = ""
        if "exposed" in lvl:
            ja2, _, _ = theta_ja(pkg, exposed_pad_path=False)
            alt = f"{ja2:.1f} ({100 * (ja2 / ds - 1):+.0f} %)"
        print(f"| {pkg}{' + vias' if vias else ''} | {ds:.1f} | {ja:.1f} | "
              f"{100 * (ja / ds - 1):+.1f} % | {lvl} | {alt} |")
    for pkg in ("TO-252 (DPAK)", "TO-263 (D2PAK)"):
        for ep in (True, False):
            ja, ds, lvl = theta_ja(pkg, exposed_pad_path=ep, vias=False)
            print(f"| {pkg}, no vias | {ds:.1f} | {ja:.1f} | {100 * (ja / ds - 1):+.1f} % | "
                  f"{lvl} | |")


if __name__ == "__main__":
    main()
