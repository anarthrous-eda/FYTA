"""A previous rise is a starting iterate for the same board equations."""
from __future__ import annotations

import copy
from dataclasses import replace

import numpy as np

from fyta import analysis
from fyta.board import load_board
from fyta.copper import build_copper
from fyta.settings import ThermalSettings
from fyta.thermal import build, fem
from tests.conftest import KICAD_INTERNAL_TEST_DESIGN


def test_board_restart_needs_a_converged_matching_model(monkeypatch):
    monkeypatch.setattr(build, "_REUSE", {})
    monkeypatch.setattr(fem, "KEEP_FACTOR", False)
    monkeypatch.setattr(fem, "REUSE_CONDUCTION", True)
    fem.release_kept()
    board = load_board(KICAD_INTERNAL_TEST_DESIGN, use_cache=False)
    shapes = build_copper(board).shapes
    settings = ThermalSettings(mesh_max_area_mm2=2.0)
    parts = {"U1": {"power_w": 0.5}, "U2": {"power_w": 0.5}}

    def run(options, **kw):
        return analysis.run_analysis(board, shapes, settings=options, part_setups=parts, **kw)

    first = run(settings)
    assert first.result.converged
    initial = first.model.last_rise.copy()
    changed = replace(settings, ambient_c=settings.ambient_c + 5)
    warm = run(changed, board_start=first)
    cold = run(changed)
    assert warm.result.converged and cold.result.converged
    hint = analysis._board_start(first, warm.model, changed)
    assert hint is not None and not np.shares_memory(hint, first.model.last_rise)
    assert not np.array_equal(hint, initial)
    np.testing.assert_array_equal(first.model.last_rise, initial)
    np.testing.assert_allclose(warm.model.last_rise, cold.model.last_rise, atol=0.005, rtol=0)
    # An edit at each end of the board leaves the total power unchanged.
    parts["U1"]["power_w"], parts["U2"]["power_w"] = 0.55, 0.45
    edited = run(changed, board_start=warm)
    assert analysis._board_start(warm, edited.model, changed) is not None
    np.testing.assert_allclose(edited.model.last_rise, run(changed).model.last_rise,
                               atol=0.005, rtol=0)
    parts["U1"]["power_w"], parts["U2"]["power_w"] = 0.5, 0.5
    assert analysis._board_start(first, warm.model, settings) is None
    assert analysis._board_start(first, warm.model, replace(changed, air_model="solved")) is None
    assert analysis._board_start(first, warm.model, replace(changed, radiation=False)) is None
    first.result.converged = False
    assert analysis._board_start(first, warm.model, changed) is None
    first.result.converged = True
    watts = first.result.power_in_w
    first.result.power_in_w = 0.0
    assert analysis._board_start(first, warm.model, changed) is None
    first.result.power_in_w = watts
    other = copy.copy(warm.model)
    other.parts = [replace(p, power_w=w)
                   for p, w in zip(warm.model.parts, [0.9, 0.1], strict=True)]
    assert analysis._board_start(first, other, changed) is None
    other = copy.copy(first)
    other.model = copy.copy(first.model)
    other.model._k = None
    assert analysis._board_start(other, warm.model, changed) is None
    other = copy.copy(first)
    other.model = copy.copy(first.model)
    other.model.last_rise = np.full_like(initial, np.nan)
    assert analysis._board_start(other, warm.model, changed) is None
    other = copy.copy(warm.model)
    other.mesh = copy.copy(warm.model.mesh)
    assert analysis._board_start(first, other, changed) is None
    other = copy.copy(warm.model)
    other.parts = list(reversed(other.parts))
    assert analysis._board_start(first, other, changed) is None
    other = copy.copy(warm.model)
    assert warm.model._k is not None
    other._k = warm.model._k.copy()
    assert analysis._board_start(first, other, changed) is None

    calls = []
    solve = fem.ThermalModel.solve

    def stall_once(model, *args, **kw):
        supplied = kw.get("start") is not None
        calls.append(supplied)
        result = solve(model, *args, **kw)
        if supplied:
            result.converged = False
        return result

    monkeypatch.setattr(fem.ThermalModel, "solve", stall_once)
    retried = run(changed, board_start=first, power_scale=1.05)
    assert calls == [True, False]
    assert retried.result.converged
    np.testing.assert_array_equal(first.model.last_rise, initial)


def test_worker_keeps_comparisons_cold_and_releases_the_previous_board(monkeypatch):
    from fyta import solve_cache
    from fyta.project_file import ProjectFile
    from fyta.viewer.window import _SolveWorker

    seen = []

    def stop(*args, **kw):
        seen.append((kw["air_start"], kw["board_start"]))
        raise analysis.Cancelled()

    monkeypatch.setattr(analysis, "run_analysis", stop)
    monkeypatch.setattr(solve_cache, "setup_key", lambda *args, **kwargs: None)
    board = load_board(KICAD_INTERNAL_TEST_DESIGN, use_cache=False)
    previous, air = object(), object()
    for start, compare in ((None, False), (air, False), (air, True), (None, True)):
        worker = _SolveWorker(board, {}, ProjectFile(), air_start=start, board_start=previous,
                              compare_air=compare)
        worker.run()
        assert worker.board_start is None
    assert seen == [(None, previous), (air, None), (None, None), (None, None)]
