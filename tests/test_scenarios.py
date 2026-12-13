"""Scenarios (PLAN phase 3) on the KiCad internal test design: what they change, and
that the comparison and the per-part heat routes add up."""
from __future__ import annotations

import json
import shutil

import pytest

from fyta.analysis import ROUTE_KEYS
from fyta.scenarios import Scenario, ViaArray, run_scenario, scenario_part_setups
from tests.conftest import KICAD_INTERNAL_TEST_DESIGN

MESH = 4.0


@pytest.fixture(scope="module")
def internal_test_design():
    from fyta.board import load_board
    from fyta.copper import build_copper
    from fyta.project_file import ProjectFile
    board = load_board(KICAD_INTERNAL_TEST_DESIGN, use_cache=False)
    copper = build_copper(board)
    pf = ProjectFile(design_path=str(KICAD_INTERNAL_TEST_DESIGN))
    pf.parts = {"U1": {"power_w": 1.0, "package": "SOT-223"}}
    pf.thermal_settings = {"mesh_max_area_mm2": MESH}
    return board, copper.shapes, pf


@pytest.fixture(scope="module")
def base(internal_test_design):
    from fyta.analysis import run_analysis
    board, shapes, pf = internal_test_design
    return run_analysis(board, shapes, pf)


def test_round_trip():
    s = Scenario(name="x", conditions={"ambient_c": 40.0, "bogus": 1}, power_scale=1.2,
                 parts={"U1": {"power_w": 2.0}}, ply_materials={"F.Cu gap": "FR-4"},
                 stackup={"F.Cu": {"thickness_mm": 0.07}}, filled_layers=["B.Cu"],
                 via_arrays=[ViaArray("U1", 2, 3, 1.1, 0.25)])
    d = json.loads(json.dumps(s.to_dict()))
    t = Scenario.from_dict(d)
    assert t.to_dict() == {**s.to_dict(), "conditions": {"ambient_c": 40.0}}
    assert "6 vias under U1" in t.describe()


def test_part_setups_merge_over_the_project():
    merged = scenario_part_setups({"U1": {"power_w": 1.0, "package": "SOT-223"}},
                                  Scenario(parts={"U1": {"power_w": 2.0}, "U2": {"power_w": 0.1}}))
    assert merged == {"U1": {"power_w": 2.0, "package": "SOT-223"}, "U2": {"power_w": 0.1}}


def test_routes_add_up_to_the_power(base):
    (row,) = [r for r in base.part_rows if r.designator == "U1"]
    assert set(row.routes) == set(ROUTE_KEYS)
    assert sum(row.routes.values()) == pytest.approx(row.power_w, rel=1e-9)
    assert row.routes["case to air"] > 0 and row.routes["sideways"] > 0


def test_ambient_and_power(internal_test_design, base):
    board, shapes, pf = internal_test_design
    r = run_scenario(board, shapes, pf, Scenario(conditions={"ambient_c": 45.0}), base=base)
    (u1,) = r.rows
    # Hotter air: the junction rises by about the ambient change (a little
    # less: convection improves as the board warms).
    assert 15.0 < u1.delta_k < 20.5
    r2 = run_scenario(board, shapes, pf, Scenario(power_scale=2.0), base=base)
    base_rise = base.part_rows[0].t_junction_c - 25.0
    assert r2.rows[0].t_c - 25.0 == pytest.approx(2 * base_rise, rel=0.15)


def test_thermal_vias_help_and_carry_heat(internal_test_design, base):
    board, shapes, pf = internal_test_design
    sc = Scenario(name="vias", via_arrays=[ViaArray("U1", 3, 3, 1.0, 0.3)])
    r = run_scenario(board, shapes, pf, sc, base=base)
    (u1,) = r.rows
    assert u1.delta_k < -5.0
    assert u1.via_share > (u1.base_via_share or 0.0)
    assert r.analysis.info.n_scenario_vias == 9
    per = r.via_effect()
    assert per is not None and per < 0
    assert "per via" in r.summary()
    # Only the scenario's model has them.
    assert sum(b.label == "scenario via" for b in r.analysis.model.barrels) == 9
    assert not any(b.label == "scenario via" for b in r.base.model.barrels)


def test_thicker_copper_and_filled_layer(internal_test_design, base):
    board, shapes, pf = internal_test_design
    top = board.stackup.copper[0]
    r = run_scenario(board, shapes, pf, Scenario(stackup={top.name: {"thickness_mm": 0.105}}),
                     base=base)
    assert r.rows[0].delta_k < 0
    assert board.stackup.copper[0].thickness_mm == top.thickness_mm   # not changed
    bottom = board.stackup.copper[-1].name
    r = run_scenario(board, shapes, pf, Scenario(filled_layers=[bottom]), base=base)
    assert r.rows[0].delta_k < 0
    assert any("solid copper" in n for n in r.analysis.info.notes)


def test_cli_scenarios_and_report(tmp_path, capsys):
    from fyta.cli import main
    from fyta.project_file import load_beside, save_beside
    for f in KICAD_INTERNAL_TEST_DESIGN.parent.iterdir():
        if f.suffix in (".kicad_pcb", ".kicad_pro", ".kicad_sch"):
            shutil.copy(f, tmp_path / f.name)
    design = tmp_path / KICAD_INTERNAL_TEST_DESIGN.name
    pf = load_beside(design)
    pf.parts["U1"] = {"power_w": 1.0, "package": "SOT-223"}
    pf.thermal_settings = {"mesh_max_area_mm2": MESH}
    pf.what_ifs = [Scenario(name="Vias", via_arrays=[ViaArray("U1")]).to_dict(),
                   Scenario(name="Hot day", conditions={"ambient_c": 50.0}).to_dict()]
    save_beside(pf, design)
    assert main(["scenarios", str(design), "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert [s["scenario"]["name"] for s in doc["scenarios"]] == ["Vias", "Hot day"]
    assert doc["scenarios"][1]["parts"][0]["delta_k"] > 15
    assert main(["scenarios", str(design), "--name", "nope"]) == 2
    capsys.readouterr()
    out = tmp_path / "r.html"
    assert main(["report", str(design), "-o", str(out), "--scenarios", "--json"]) == 0
    html = out.read_text(encoding="utf-8")
    assert "Scenarios" in html and "Hot day" in html and "heat routes" in html
    rep = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert len(rep["scenarios"]) == 2


def test_change_field_across_meshes():
    """A scenario mesh with extra nodes: the design's field is interpolated
    linearly at them (exact for a linear field), and a node off the design's
    mesh takes the nearest design node's value."""
    from types import SimpleNamespace as NS

    import numpy as np

    from fyta.viewer.board_view import change_field

    def analysis(xy, tris, t):
        mesh = NS(xy=np.asarray(xy, float), tris=np.asarray(tris), n_nodes=len(xy))
        return NS(model=NS(mesh=mesh), result=NS(t_nodes=np.asarray(t, float)))

    sq = [(0, 0), (1, 0), (1, 1), (0, 1)]
    base = analysis(sq, [(0, 1, 2), (0, 2, 3)], [[20 + 10 * x for x, _y in sq]])
    same = analysis(sq, [(0, 1, 2), (0, 2, 3)], [[25 + 10 * x for x, _y in sq]])
    assert np.allclose(change_field(same, base), 5.0)
    xy = [*sq, (0.5, 0.5), (1.2, 0.5)]
    t = [[30 + 10 * x for x, _y in xy]]
    tris = [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4), (1, 5, 2)]
    d = change_field(analysis(xy, tris, t), base)
    assert np.allclose(d[0, :5], 10.0)
    assert d[0, 5] == pytest.approx(42.0 - 30.0)     # nearest design node: x = 1
    two = analysis(sq, [(0, 1, 2), (0, 2, 3)], np.zeros((2, 4)))
    assert change_field(two, base) is None
