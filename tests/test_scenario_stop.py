"""A stopped scenario must not replace the results on the current board."""
from __future__ import annotations

import copy
import os
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from fyta import analysis, scenarios
from fyta.board import load_board
from fyta.copper import build_copper
from fyta.project_file import ProjectFile
from fyta.thermal import build, fem
from tests.conftest import KICAD_INTERNAL_TEST_DESIGN

#: How long a step may take before the test calls it a hang. Generous:
#: a shared CI runner can stall for seconds where a desktop takes 0.1 s.
WAIT_S = 30.0


@pytest.fixture(scope="module")
def design(tmp_path_factory):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope,
                      str(tmp_path_factory.mktemp("scenario-settings")))
    app = QApplication.instance() or QApplication([])
    board = load_board(KICAD_INTERNAL_TEST_DESIGN, use_cache=False)
    scenario = scenarios.Scenario(name="Warmer", conditions={"ambient_c": 32.0})
    project = ProjectFile(design_path=str(board.path), source_kind="kicad",
                          parts={"U1": {"power_w": 0.5}, "U2": {"power_w": 0.5}},
                          thermal_settings={"mesh_max_area_mm2": 4.0},
                          what_ifs=[scenario.to_dict()])
    copper = build_copper(board)
    base = analysis.run_analysis(board, copper.shapes, project)
    assert base.result.converged
    yield app, board, copper, project, base
    fem.release_kept()


def _owner(design):
    _, board, copper, project, base = design
    return SimpleNamespace(board=board, copper=copper, project=copy.deepcopy(project),
                           analysis=base, _stale=False, parts=base.parts,
                           _save_project=lambda: None)


def test_stopped_before_scenario_keeps_the_current_mesh(design, monkeypatch):
    w = _owner(design)
    project = w.project
    sentinel = object()
    monkeypatch.setattr(build, "_REUSE", {"mesh": sentinel})
    sc = scenarios.Scenario.from_dict(project.what_ifs[0])
    assert scenarios._scenario_start(w.board, project, sc, w.analysis) is w.analysis
    with pytest.raises(analysis.Cancelled):
        scenarios.run_scenario(w.board, w.copper.shapes, project, sc,
                               base=w.analysis, cancelled=lambda: True)
    assert build._REUSE["mesh"] is sentinel


@pytest.mark.parametrize("change", ["stop", "setup", "project", "scenario", "delete", "select"])
def test_a_change_during_view_preparation(design, monkeypatch, change):
    from fyta.viewer import scenarios_tab as tab_ui
    w = _owner(design)
    before = w.analysis.model.last_rise.copy()
    ready, release = threading.Event(), threading.Event()
    completed = []

    def prepare(result, base):
        assert base is w.analysis and result.model.mesh is base.model.mesh
        ready.set()
        assert release.wait(WAIT_S)

    monkeypatch.setattr(tab_ui, "prepare_view", prepare)
    tab = tab_ui.ScenariosTab(w, lambda _: None)
    tab.set_design()
    tab.computed.connect(lambda: completed.append(True))
    sc = tab.current()
    assert sc is not None
    try:
        tab.run()
        assert ready.wait(WAIT_S)
        if change == "stop":
            tab.stop()
        elif change == "setup":
            w.project.parts["U1"]["power_w"] = 0.6
            tab.clear_results()
        elif change == "project":
            # The next setup can contain the same scenario ID.
            tab.set_design()
        elif change == "scenario":
            sc.power_scale = 1.25
            tab._save(sc)
        elif change == "delete":
            tab._delete()
        else:
            tab.new_scenario("Another")
    finally:
        release.set()
        assert tab.wait(WAIT_S)
        tab.close()
    if change == "select":
        assert sc.id in tab.results and completed == [True]
    else:
        assert not tab.results and not completed
    np.testing.assert_array_equal(before, w.analysis.model.last_rise)


def test_stop_overtakes_a_queued_scenario(design):
    from fyta.viewer import scenarios_tab as tab_ui
    w = _owner(design)
    tab = tab_ui.ScenariosTab(w, lambda _: None)
    tab.set_design()
    sc = tab.current()
    assert sc is not None
    tab._worker = tab_ui._Worker(w.board, w.copper.shapes, w.project, sc, w.analysis)
    res = scenarios.compare(copy.deepcopy(sc), w.analysis, w.analysis)
    tab.stop()
    tab._on_progress("Reading the parts…")
    assert tab.status.text() == "Stopping…"
    tab._on_done(res)
    assert not tab.results
    tab.close()


def test_closing_stops_the_scenario_before_releasing_the_solver(design, monkeypatch):
    from fyta.viewer import scenarios_tab as tab_ui
    from fyta.viewer.window import FytaWindow
    entered = threading.Event()
    order = []

    def solve(*args, cancelled, **kwargs):
        entered.set()
        end = time.monotonic() + WAIT_S
        while not cancelled() and time.monotonic() < end:
            time.sleep(0.005)
        if cancelled():
            order.append("stopped")
        raise analysis.Cancelled()

    window = FytaWindow()
    tab = window.scenarios_tab
    tab.main = _owner(design)
    tab.set_design()
    monkeypatch.setattr(tab_ui, "run_scenario", solve)
    monkeypatch.setattr(fem, "release_kept", lambda: order.append("released"))
    try:
        tab.run()
        assert entered.wait(WAIT_S)
        assert window.close()
        assert tab._thread is None and order == ["stopped", "released"]
    finally:
        tab.stop()
        assert tab.wait(WAIT_S)
        window.close()


@pytest.mark.parametrize("with_base", [True, False])
def test_progress_counts_every_stage_of_both_solves(design, with_base):
    w = _owner(design)
    sc = scenarios.Scenario.from_dict(w.project.what_ifs[0])
    said, details, totals = [], [], []
    scenarios.run_scenario(w.board, w.copper.shapes, w.project, sc,
                           base=w.analysis if with_base else None, progress=said.append,
                           detail=details.append, stages=totals.append)
    assert totals == [len(said)]
    assert any("iteration" in d for d in details)
    first = [m for m in said if m.startswith("Base design: ")]
    assert bool(first) is not with_base


@pytest.mark.parametrize("ending", ["stopped", "failed"])
def test_the_dialog_follows_a_scenario_run(design, monkeypatch, ending):
    from PySide6.QtWidgets import QApplication, QMessageBox, QPushButton

    from fyta.viewer import scenarios_tab as tab_ui
    from fyta.viewer.window import FytaWindow
    release = threading.Event()

    def solve(*args, progress, detail, stages, cancelled, **kwargs):
        stages(4)
        progress("Reading the parts…")
        progress("Meshing the board…")
        detail("iteration 3")
        assert release.wait(WAIT_S)
        if cancelled():
            raise analysis.Cancelled()
        raise ValueError("no mesh")

    monkeypatch.setattr(tab_ui, "run_scenario", solve)
    window = FytaWindow()
    tab = window.scenarios_tab
    tab.main = _owner(design)
    tab.set_design()
    try:
        tab.run()
        dlg = window._solve_dialog
        assert dlg is not None and "Warmer" in dlg.windowTitle()
        end = time.monotonic() + WAIT_S
        while "iteration 3" not in dlg.labelText() and time.monotonic() < end:
            QApplication.processEvents()
        assert dlg.labelText().startswith("Meshing the board…")
        assert dlg.maximum() == 4 and dlg.value() == 1
        if ending == "stopped":
            btn = dlg.findChild(QPushButton)
            btn.click()
            assert tab._worker.cancel and not btn.isEnabled()
            assert dlg.isVisible() and dlg.labelText().startswith("Stopping…")
        release.set()
        assert tab.wait(WAIT_S)
        assert window._solve_dialog is None and not tab.results
        boxes = window.findChildren(QMessageBox)
        assert [("no mesh" in b.text()) for b in boxes] == ([True] if ending == "failed" else [])
        for b in boxes:
            b.close()
    finally:
        release.set()
        tab.stop()
        assert tab.wait(WAIT_S)
        window.close()
