"""Which air model a run used, stated: the run's own record, the Checklist
when a 3D model makes solved air the correlations, and the report."""
from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

PACKAGE = "TO-263 (D2PAK)"
CHASSIS_STEP = Path(__file__).parent / "data" / "chassis" / "enclosure_cast_aluminium.step"
IDENTITY = [[1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, 0], [0, 0, 0, 1.0]]


@pytest.fixture(scope="module")
def jedec():
    from fyta.copper import build_copper
    from fyta.project_file import ProjectFile
    from tests.jedec_board import jedec_board
    board = jedec_board(PACKAGE)
    pf = ProjectFile()
    pf.parts = {"U1": {"power_w": 2.0, "package": PACKAGE}}
    pf.thermal_settings = {"ambient_c": 25.0}
    return board, build_copper(board).shapes, pf


@pytest.fixture(scope="module")
def run(jedec):
    from fyta.analysis import run_analysis
    board, shapes, pf = jedec
    return run_analysis(board, shapes, pf)


def test_the_run_records_its_air_model(run):
    a = run
    assert a.air_model == "correlations" and a.air_model_label == "Correlations"
    assert not a.air_fell_back and a.to_dict()["air_model"] == "correlations"
    solved = dataclasses.replace(a, air=object(), settings=dataclasses.replace(
        a.settings, air_model="solved"))
    assert solved.air_model == "solved" and solved.air_model_label == "Solved air (CFD)"
    assert not solved.air_fell_back
    # Solved air set, the air not solved (a 3D model took over): correlations.
    fell = dataclasses.replace(a, settings=dataclasses.replace(a.settings,
                                                               air_model="solved"))
    assert fell.air_model == "correlations" and fell.air_fell_back


def _chassis(**kw) -> dict:
    return {"file": str(CHASSIS_STEP), "to_assembly": IDENTITY, **kw}


@pytest.mark.parametrize("air_model, chassis, expect", [
    ("solved", _chassis(), True),
    ("correlations", _chassis(), False),
    ("solved", _chassis(active=False), False),         # the model kept but off
    ("solved", {"file": str(CHASSIS_STEP)}, False),    # not placed: left out
    ("solved", {}, False),
])
def test_checklist_says_a_3d_model_makes_solved_air_the_correlations(
        jedec, air_model, chassis, expect):
    from fyta.checklist import MEDIUM, TAB_CHASSIS, find_gaps, solved_air_overridden
    from fyta.project_file import ProjectFile
    from fyta.settings import ThermalSettings
    board, _shapes, _pf = jedec
    pf = ProjectFile()
    pf.parts = {"U1": {"power_w": 2.0, "package": PACKAGE}}
    pf.thermal_settings = {"ambient_c": 25.0, "air_model": air_model, "chassis": chassis}
    found = [g for g in find_gaps(board, pf) if g.id == "air-solved-chassis"]
    assert bool(found) == expect
    if found:
        assert found[0].priority == MEDIUM and found[0].tab == TAB_CHASSIS
    settings = ThermalSettings.from_dict(pf.thermal_settings)
    assert solved_air_overridden(settings, pf) == expect


def test_report_states_the_air_model(jedec, run):
    from fyta.report import ReportSettings, build_report
    from fyta.report.collect import _AIR_ACCURACY, _FELL_BACK_ACCURACY
    board, shapes, pf = jedec
    plain = ReportSettings(figures=False)
    rep = build_report(board, pf, analysis=run, shapes=shapes, settings=plain)
    assert rep.conditions[0] == ("Air model", "Correlations")
    assert _AIR_ACCURACY["correlations"] in rep.accuracy
    assert _AIR_ACCURACY["solved"] not in rep.accuracy
    solved = dataclasses.replace(run, air=object(), settings=dataclasses.replace(
        run.settings, air_model="solved", air_turbulence="lvel"))
    rep = build_report(board, pf, analysis=solved, shapes=shapes, settings=plain)
    name, text = rep.conditions[0]
    assert name == "Air model" and text.startswith("Solved air (CFD): cells ")
    assert "LVEL" in text
    assert rep.accuracy[1] == _AIR_ACCURACY["solved"] and "LVEL" in rep.accuracy[2]
    fell = dataclasses.replace(run, settings=dataclasses.replace(run.settings,
                                                                 air_model="solved"))
    rep = build_report(board, pf, analysis=fell, shapes=shapes, settings=plain)
    assert rep.conditions[0][1].startswith("Correlations (solved air was set")
    assert _FELL_BACK_ACCURACY in rep.accuracy
