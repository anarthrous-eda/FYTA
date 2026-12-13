"""The spread power (the "peanut butter"): the low-power parts' heat as one
figure, spread over the board (:func:`fyta.thermal.build.spread_heat`), on
the KiCad internal test design; with the settings, the Checklist, scenarios and the
command line."""
from __future__ import annotations

import json

import numpy as np
import pytest

from fyta.settings import ThermalSettings
from fyta.thermal.build import spread_shares
from tests.conftest import KICAD_INTERNAL_TEST_DESIGN

MESH = 4.0


@pytest.fixture(scope="module")
def internal_test_design():
    from fyta.board import load_board
    from fyta.copper import build_copper
    board = load_board(KICAD_INTERNAL_TEST_DESIGN, use_cache=False)
    return board, build_copper(board).shapes


def _project(**ts):
    from fyta.project_file import ProjectFile
    pf = ProjectFile(design_path=str(KICAD_INTERNAL_TEST_DESIGN))
    pf.parts = {"U1": {"power_w": 1.0, "package": "SOT-223"}}
    pf.thermal_settings = {"mesh_max_area_mm2": MESH, **ts}
    return pf


def _run(internal_test_design, **ts):
    from fyta.analysis import run_analysis
    board, shapes = internal_test_design
    return run_analysis(board, shapes, _project(**ts))


@pytest.fixture(scope="module")
def base(internal_test_design):
    return _run(internal_test_design)


def test_settings_round_trip_and_cleaning():
    s = ThermalSettings.from_dict({"spread_power_w": 2.5, "spread_region": "unpowered",
                                   "spread_sides": "bottom"})
    assert (s.spread_power_w, s.spread_region, s.spread_sides) == (2.5, "unpowered", "bottom")
    assert ThermalSettings.from_dict(s.to_dict()) == s
    bad = ThermalSettings.from_dict({"spread_power_w": -1, "spread_region": "moon",
                                     "spread_sides": "inside"})
    assert (bad.spread_power_w, bad.spread_region, bad.spread_sides) == (0.0, "board", "by_area")
    assert ThermalSettings.from_dict({"spread_power_w": float("nan")}).spread_power_w == 0.0
    assert ThermalSettings().describe_spread() == ""
    assert "2.5 W spread" in s.describe_spread()
    assert any(a.startswith("Spread power") for a in s.assumptions())
    assert not any(a.startswith("Spread power") for a in ThermalSettings().assumptions())


def test_shares():
    import shapely
    sq = shapely.box(0, 0, 1, 1)
    by = {0: [sq], 3: [sq, sq, sq]}
    shares, _why = spread_shares(ThermalSettings(), by, 4)
    assert shares == {0: pytest.approx(0.25), 3: pytest.approx(0.75)}
    shares, why = spread_shares(ThermalSettings(), {0: [], 3: []}, 4)
    assert shares == {0: 0.5, 3: 0.5} and "no parts" in why
    assert spread_shares(ThermalSettings(spread_sides="top"), by, 4)[0] == {0: 1.0}
    assert spread_shares(ThermalSettings(spread_sides="bottom"), by, 4)[0] == {3: 1.0}
    assert spread_shares(ThermalSettings(spread_sides="half"), by, 4)[0] == {0: 0.5, 3: 0.5}
    assert spread_shares(ThermalSettings(spread_sides="half"), {0: [sq]}, 1)[0] == {0: 1.0}


def test_spread_over_the_board_adds_its_power(internal_test_design, base):
    a = _run(internal_test_design, spread_power_w=2.0, spread_sides="half")
    r = a.result
    assert r.power_in_w == pytest.approx(3.0)
    assert abs(r.balance_error_w) < 1e-6
    assert sum(r.routes_w.values()) == pytest.approx(3.0, rel=1e-4)
    q = a.model.node_heat_w
    assert q.shape == (a.model.n_layers, a.model.mesh.n_nodes)
    assert q[0].sum() == pytest.approx(1.0) and q[-1].sum() == pytest.approx(1.0)
    assert np.allclose(q[1:-1], 0.0)
    # Evenly: each node's heat goes as its area.
    area = a.model.mesh.node_area()
    assert np.allclose(q[0] / q[0].sum(), area / area.sum())
    assert a.info.spread_w == {"top": pytest.approx(1.0), "bottom": pytest.approx(1.0)}
    assert any(n.startswith("Spread power: 2 W evenly") for n in a.info.notes)
    # The board, and the part on it, run warmer.
    (u1,) = [p for p in a.part_rows if p.designator == "U1"]
    (u1_base,) = [p for p in base.part_rows if p.designator == "U1"]
    assert u1.t_board_c > u1_base.t_board_c + 1.0
    assert a.to_dict()["spread_power_w"] == a.info.spread_w


def test_spread_by_part_area_and_over_the_unpowered_parts(internal_test_design):
    from fyta.thermal.build import unpowered_bodies
    a = _run(internal_test_design, spread_power_w=2.0, spread_region="unpowered", spread_sides="bottom")
    q = a.model.node_heat_w
    assert q[-1].sum() == pytest.approx(2.0) and q[0].sum() == pytest.approx(0.0)
    board, _shapes = internal_test_design
    ids = [lay.layer_id for lay in a.model.layers]
    bodies = unpowered_bodies(board, a.parts, ids)
    assert "U1" not in {p.designator for p in a.parts if not p.dissipates}
    if not bodies[len(ids) - 1]:
        # No part without power on the bottom: evenly over the board instead.
        assert any("spread evenly over the board" in n for n in a.info.notes)
    a = _run(internal_test_design, spread_power_w=2.0, spread_region="unpowered")
    top = shapely_union(bodies[0])
    hot = np.nonzero(a.model.node_heat_w[0])[0]
    xy = a.model.mesh.xy[hot]
    # Every heated node belongs to a triangle touching a body: within a
    # triangle's size of one.
    import shapely
    reach = 2.0 * np.sqrt(2 * MESH)
    assert shapely.contains_xy(top.buffer(reach), xy[:, 0], xy[:, 1]).all()
    by_area = sum(b.area for b in bodies[0]) / (sum(b.area for b in bodies[0])
                                                 + sum(b.area for b in bodies[len(ids) - 1]))
    assert a.info.spread_w["top"] == pytest.approx(2.0 * by_area)


def shapely_union(geoms):
    import shapely
    return shapely.union_all(geoms)


def test_scenarios_scale_and_change_the_spread(internal_test_design, base):
    from fyta.scenarios import Scenario, run_scenario
    board, shapes = internal_test_design
    pf = _project(spread_power_w=1.0)
    r = run_scenario(board, shapes, pf, Scenario(power_scale=2.0))
    assert r.analysis.result.power_in_w == pytest.approx(4.0)       # (1 + 1) x 2
    sc = Scenario(conditions={"spread_power_w": 3.0, "spread_region": "unpowered"})
    assert "spread power 3" in sc.describe()
    assert "spread over: over the parts with no power" in sc.describe()
    r = run_scenario(board, shapes, pf, sc)
    assert r.analysis.result.power_in_w == pytest.approx(4.0)
    assert Scenario.from_dict(sc.to_dict()).conditions == sc.conditions


def test_checklist(internal_test_design):
    from fyta.checklist import find_gaps
    from fyta.project_file import ProjectFile
    board, _shapes = internal_test_design
    pf = ProjectFile(design_path=str(KICAD_INTERNAL_TEST_DESIGN))
    ids = {g.id for g in find_gaps(board, pf)}
    assert {"no-power", "conditions-default"} <= ids
    pf.thermal_settings = {"spread_power_w": 2.0}
    ids = {g.id for g in find_gaps(board, pf)}
    # Power on the board now, but the conditions are still FYTA's defaults.
    assert "no-power" not in ids and "conditions-default" in ids
    assert "spread-large" in ids                                     # all of it spread
    pf.parts = {"U1": {"power_w": 9.0}}
    assert "spread-large" not in {g.id for g in find_gaps(board, pf)}  # 2 of 11 W


def test_cli_spread(capsys):
    from fyta.cli import main
    code = main(["run", str(KICAD_INTERNAL_TEST_DESIGN), "--json", "--power", "U1=500mW", "--spread",
                 "1.5", "--spread-side", "top", "--mesh-area", "4"])
    doc = json.loads(capsys.readouterr().out)
    assert code == 0
    assert doc["power_w"] == pytest.approx(2.0)
    assert doc["spread_power_w"] == {"top": pytest.approx(1.5)}
    assert any("Spread power" in a for a in doc["assumptions"])
    with pytest.raises(SystemExit, match="--spread wants watts"):
        main(["run", str(KICAD_INTERNAL_TEST_DESIGN), "--spread", "lots"])
