"""The design as submitted is the only permitted starting point for a scenario."""
from __future__ import annotations

import copy
from dataclasses import replace

import numpy as np
import pytest

from fyta import analysis
from fyta.board import load_board
from fyta.copper import build_copper
from fyta.project_file import ProjectFile
from fyta.scenarios import Scenario, ViaArray, _scenario_start, run_scenario
from fyta.thermal import build, fem
from tests.conftest import KICAD_INTERNAL_TEST_DESIGN


@pytest.fixture
def design(monkeypatch):
    fem.release_kept()
    monkeypatch.setattr(build, "_REUSE", {})
    monkeypatch.setattr(fem, "REUSE_CONDUCTION", True)
    board = load_board(KICAD_INTERNAL_TEST_DESIGN, use_cache=False)
    project = ProjectFile(design_path=str(board.path), source_kind="kicad",
                          parts={"U1": {"power_w": 0.5}, "U2": {"power_w": 0.5}},
                          thermal_settings={"mesh_max_area_mm2": 4.0})
    args = (board, build_copper(board).shapes, project)
    base = analysis.run_analysis(*args)
    assert base.result.converged
    yield args, base
    fem.release_kept()


def test_reverse_order_still_starts_from_the_design(design, monkeypatch):
    (board, shapes, project), base = design
    before = base.model.last_rise.copy()
    selectors = []
    ordinary = analysis._board_start

    def observe(prev, model, settings):
        guess = ordinary(prev, model, settings)
        if guess is not None:
            selectors.append(prev)
        return guess

    monkeypatch.setattr(analysis, "_board_start", observe)
    cases = [Scenario(conditions={"ambient_c": 30.0}), Scenario(power_scale=1.2),
             Scenario(parts={"U1": {"power_w": 0.6}, "U2": {"power_w": 0.4}})]
    forward = [run_scenario(board, shapes, project, sc, base=base) for sc in cases]
    for i in reversed(range(len(cases))):
        result = run_scenario(board, shapes, project, cases[i], base=base)
        assert result.base is base and result.analysis.result.converged
        assert abs(result.analysis.result.balance_error_w) < 1e-8
        np.testing.assert_allclose(result.analysis.model.last_rise,
                                   forward[i].analysis.model.last_rise, atol=0.001, rtol=0)
    assert len(selectors) == 2 * len(cases)
    assert all(item is base for item in selectors)
    np.testing.assert_array_equal(before, base.model.last_rise)


def test_stale_base_and_changes_beyond_power_or_room_do_not_supply_a_start(design):
    (board, _, project), base = design
    room = Scenario(conditions={"ambient_c": 30.0})
    assert _scenario_start(board, project, room, base) is base
    for other in (replace(room, conditions={"emissivity": 0.55}),
                  replace(room, parts={"U1": {"theta_jc": 1.0}}),
                  replace(room, ply_materials={"core": "FR-4"}),
                  replace(room, stackup={"top": {"thickness_mm": 0.1}}),
                  replace(room, filled_layers=["bottom"]),
                  replace(room, via_arrays=[ViaArray(designator="U1")]), Scenario()):
        assert _scenario_start(board, project, other, base) is None
    for other in (replace(base, result=replace(base.result, converged=False)),
                  replace(base, air=object()),
                  replace(base, settings=replace(base.settings, ambient_c=20)),
                  replace(base, model=replace(base.model, _k=None))):
        assert _scenario_start(board, project, room, other) is None
    edited = copy.deepcopy(project)
    edited.parts["U1"]["power_w"] = 0.65
    assert _scenario_start(board, edited, room, base) is None
    assert _scenario_start(board, None, room, base) is None


def test_return_to_the_design_after_an_intervening_via_edit(design):
    (board, shapes, project), base = design
    room = Scenario(conditions={"ambient_c": 30.0})
    before = run_scenario(board, shapes, project, room, base=base)
    via = run_scenario(board, shapes, project, Scenario(via_arrays=[ViaArray("U1")]), base=base)
    assert via.analysis.model.mesh is not base.model.mesh
    assert via.analysis.info.n_scenario_vias == 9
    after = run_scenario(board, shapes, project, room, base=base)
    assert after.analysis.model.mesh is base.model.mesh
    assert after.analysis.info.n_scenario_vias == 0
    assert analysis._board_start(base, after.analysis.model, after.analysis.settings) is not None
    np.testing.assert_allclose(before.analysis.model.last_rise, after.analysis.model.last_rise,
                               atol=0.001, rtol=0)


def test_cold_base_and_retry_after_unsuccessful_start(design, monkeypatch):
    (board, shapes, project), _ = design
    calls = []
    solve = fem.ThermalModel.solve

    def stall(model, *a, **kw):
        started = kw.get("start") is not None
        calls.append(started)
        result = solve(model, *a, **kw)
        if started:
            result.converged = False
        return result

    monkeypatch.setattr(fem.ThermalModel, "solve", stall)
    result = run_scenario(board, shapes, project, Scenario(power_scale=1.05))
    assert result.base.result.converged and result.analysis.result.converged
    assert calls == [False, True, False]
    calls.clear()
    run_scenario(board, shapes, project, Scenario(power_scale=3.0), base=result.base)
    assert calls == [False]
    with pytest.raises(analysis.Cancelled):
        run_scenario(board, shapes, project, Scenario(power_scale=1.05),
                     base=result.base, cancelled=lambda: True)
    assert calls == [False]


def test_desktop_scenario_worker_uses_only_the_base(design, monkeypatch):
    from fyta.viewer import scenarios_tab

    (board, shapes, project), base = design
    starts = []
    select = analysis._board_start

    def observe(prev, model, settings):
        guess = select(prev, model, settings)
        if guess is not None:
            starts.append(prev)
        return guess

    monkeypatch.setattr(analysis, "_board_start", observe)
    monkeypatch.setattr(scenarios_tab, "prepare_view", lambda *args: None)
    worker = scenarios_tab._Worker(board, shapes, project, Scenario(power_scale=1.05), base)
    done, failed = [], []
    worker.done.connect(done.append)
    worker.failed.connect(failed.append)
    worker.run()
    assert not failed and len(done) == 1
    assert len(starts) == 1 and starts[0] is base
    assert done[0].base is base and done[0].analysis.result.converged
