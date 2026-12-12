"""Solved air coupled to the board model (fyta.cfd.coupling), on the chassis
fixture board with a coarse air grid so the test stays short."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from fyta.cfd import mesh
from fyta.cfd.coupling import forced_faces, inlet_speed
from fyta.cfd.region import AirRegion
from fyta.settings import ThermalSettings

DATA = Path(__file__).resolve().parent / "data" / "chassis"


def test_forced_faces_follow_the_flow():
    open_air = AirRegion((5,) * 6, ("opening",) * 6)
    still = ThermalSettings()
    assert forced_faces(open_air, still) == (None, None)
    for angle, inlet in ((0, "left"), (180, "right"), (90, "front"), (270, "back"),
                         (30, "left"), (100, "front")):
        s = ThermalSettings(h_mode="forced", flow_angle_deg=angle)
        got = forced_faces(open_air, s)
        assert got[0] == inlet
    # a side marked air in wins
    marked = open_air.with_face("above", "inlet")
    assert forced_faces(marked, still) == ("above", "below")


def test_inlet_speed_from_a_volume():
    g = mesh.Grid3D(np.array([0.0, 100.0]), np.array([0.0, 50.0]), np.array([0.0, 20.0]),
                    np.zeros((1, 1, 1), np.int32), [])
    s = ThermalSettings(h_mode="forced", air_input="volume", air_volume_m3_h=3.6)
    # 3.6 m^3/h = 1e-3 m^3/s through 50 x 20 mm = 1e-3 m^2: 1 m/s
    assert inlet_speed(g, "left", s) == pytest.approx(1.0)
    assert inlet_speed(g, "left", ThermalSettings(air_speed_m_s=2.5)) == 2.5


@pytest.fixture(scope="module")
def runs():
    from fyta.analysis import run_analysis
    from fyta.board import load_board
    from fyta.copper import build_copper
    from fyta.project_file import ProjectFile
    board = load_board(DATA / "carrier_board.kicad_pcb", use_cache=False)
    shapes = build_copper(board).shapes
    pf = ProjectFile.load(DATA / "carrier_board.fyta")
    # U1 with a plate-fin heatsink, so the air flows between its fins.
    from fyta.heatsinks import KIND_PLATE, Heatsink
    pf.parts["U1"] = {**pf.parts.get("U1", {}), "heatsink": Heatsink(
        kind=KIND_PLATE, length_mm=20, width_mm=20, height_mm=12, base_mm=2, fin_count=6,
        fin_thickness_mm=1.2).to_dict()}
    out = {}
    for model in ("correlations", "solved"):
        st = ThermalSettings.from_dict({"mesh_max_area_mm2": 60.0, "air_model": model,
                                        "air_fine_mm": 5.0, "air_max_mm": 15.0,
                                        "air_max_iterations": 400})
        out[model] = run_analysis(board, shapes, pf, settings=st)
    return out


def test_solved_air_runs_and_balances(runs):
    a = runs["solved"]
    assert a.air is not None and a.air.grid.n_air > 0
    assert abs(a.result.balance_error_w) < 1e-6
    # the air between the room and the board: within 2 K below the room on
    # this coarse grid, where the plume never quite settles and the bounded
    # scheme's lagged correction leaves a little undershoot
    t_air = a.air.result.T[a.air.grid.owner < 0]
    assert t_air.min() > a.settings.ambient_c - 2.0
    hottest = max([float(a.result.t_nodes.max()), *a.result.bodies_c.values(),
                   *(r.t_c for r in a.result.sinks.values())])
    assert t_air.max() < hottest + 0.5             # no hotter than the hottest solid
    # the views get the local air and a coefficient to the room
    assert set(a.result.air_c) == {"top", "bottom"}
    assert 0 < a.result.face_h["top"].h < 50
    assert "Solved air" in " ".join(a.info.notes)


def test_solved_and_correlations_are_the_same_board(runs):
    """Not a check of either: the same powers, so the parts come out within
    a few tens of kelvin of each other on any grid."""
    tj = {m: {r.designator: r.t_junction_c for r in a.part_rows if r.t_junction_c}
          for m, a in runs.items()}
    for d, t in tj["correlations"].items():
        assert abs(tj["solved"][d] - t) < 0.5 * (t - 25.0)


def test_the_heatsink_conducts_in_the_air(runs):
    """A plate-fin sink (not a rated one) is conducting cells of the grid:
    the board model's sink node is its base, the field hottest at the base
    over the part and coolest at the fin tips."""
    from fyta.cfd.coupling import sink_field
    a = runs["solved"]
    names = [x.name for x in a.air.grid.solids]
    assert "sink:U1" in names
    k = names.index("sink:U1")
    assert (a.air.grid.owner == k).any()
    sink = next(s for s in a.model.sinks if s.designator == "U1")
    assert sink.solved_conducting and sink.solved_g is not None and sink.solved_g > 0
    sp = a.info.sink_places["U1"]
    tri = np.asarray(sp.triangles, float).reshape(-1, 3, 3)
    cen = tri.mean(axis=1)
    t = sink_field(a.air, "U1", cen)
    assert t is not None and np.isfinite(t).sum() > len(t) // 2
    z = cen[:, 2]
    base = np.isfinite(t) & (z < z.min() + 1.0)
    tips = np.isfinite(t) & (z > z.max() - 1.0)
    assert t[base].mean() > t[tips].mean()
    # the base's temperature is the board model's sink node's
    assert t[base].max() == pytest.approx(a.result.sinks["U1"].t_c, abs=3.0)
