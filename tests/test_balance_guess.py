"""An early correction may only change the next coefficient estimate."""
from __future__ import annotations

from dataclasses import replace
from functools import partial

import numpy as np
import pytest
import shapely

from fyta import analysis, solve_cache
from fyta.board import load_board
from fyta.copper import build_copper
from fyta.settings import ThermalSettings
from fyta.thermal import build, fem, mesh
from fyta.thermal.convection import FACE_DOWN, FACE_UP, FACE_VERTICAL, KELVIN, rayleigh
from tests.conftest import KICAD_INTERNAL_TEST_DESIGN


@pytest.fixture
def natural(monkeypatch):
    monkeypatch.setattr(build, "_REUSE", {})
    monkeypatch.setattr(fem, "REUSE_CONDUCTION", True)
    fem.release_kept()
    board = load_board(KICAD_INTERNAL_TEST_DESIGN, use_cache=False)
    shapes = build_copper(board).shapes
    parts = {"U1": {"power_w": 0.5}, "U2": {"power_w": 0.5}}
    settings = ThermalSettings(mesh_max_area_mm2=2.0)
    original = fem.ThermalModel._balance_guess
    shifts = []

    def observe(model, rise, change, *args):
        got = original(model, rise, change, *args)
        offset = got - rise
        np.testing.assert_allclose(offset, offset[0], atol=1e-12)
        assert abs(offset[0]) < change
        shifts.append(float(offset[0]))
        return got

    monkeypatch.setattr(fem.ThermalModel, "_balance_guess", observe)
    run = partial(analysis.run_analysis, board, shapes, part_setups=parts)
    yield board, settings, run, shifts
    fem.release_kept()


def test_initial_correction_and_tighter_comparison(natural, tmp_path):
    board, settings, run, shifts = natural
    first = run(settings=settings)
    assert first.result.converged and 0 < len(shifts) <= 2
    assert abs(first.result.balance_error_w) < 1e-8
    shifts.clear()
    tight = run(settings=replace(settings, tolerance_k=1e-5))
    assert tight.result.converged and not shifts
    np.testing.assert_allclose(first.model.last_rise, tight.model.last_rise, atol=0.001, rtol=0)
    changed = replace(settings, ambient_c=settings.ambient_c + 5)
    warm = run(settings=changed, board_start=first)
    assert warm.result.converged and not shifts
    assert solve_cache.save(first, board, "natural", tmp_path)
    restored = solve_cache.load(tmp_path, board)
    assert restored is not None
    np.testing.assert_array_equal(first.result.t_nodes, restored.analysis.result.t_nodes)
    assert restored.analysis.model._k is None
    repeat = run(settings=changed, board_start=restored.analysis)
    assert repeat.result.converged and 0 < len(shifts) <= 2
    np.testing.assert_allclose(repeat.result.t_nodes, warm.result.t_nodes, atol=0.001, rtol=0)


def test_solved_air_seed_and_other_boundaries_keep_their_ordinary_start(natural):
    _, settings, run, shifts = natural
    ordinary = run(settings=settings)
    shifts.clear()
    model = ordinary.model
    result = model.solve(settings.ambient_c, workspace=model.exchange_workspace(),
                         balance_guess=True)
    assert result.converged and not shifts
    result = model.solve(settings.ambient_c, tol_k=1e-5, balance_guess=True)
    assert result.converged and not shifts
    model.top.solved_t_sur = np.full(model.mesh.n_nodes, settings.ambient_c + 2)
    result = model.solve(settings.ambient_c, balance_guess=True)
    assert result.converged and not shifts
    model.top.solved_t_sur = None
    model.bottom.solved_air_rise = np.ones(model.mesh.n_nodes)
    result = model.solve(settings.ambient_c, balance_guess=True)
    assert result.converged and not shifts
    model.bottom.solved_air_rise = None
    for options in (replace(settings, h_mode="fixed"), replace(settings, h_mode="forced"),
                    replace(settings, surround_same=False), replace(settings, sun=True),
                    replace(settings, mesh_quality="fine")):
        run(settings=options)
        assert not shifts


def test_upward_plate_can_cross_the_change_of_correlation(natural):
    _, settings, run, shifts = natural
    first = run(settings=settings)
    changed = replace(settings, ambient_c=settings.ambient_c + 5)
    model = run(settings=changed, board_start=first).model
    assert analysis._board_start(first, model, changed) is not None
    ambient = changed.ambient_c
    shifts.clear()
    face = model.top
    face.kind = FACE_UP
    # Choose the plate length to give Ra = 10⁷ at a rise of 40 K.
    face.length_m = (1e7 / rayleigh(40, 1.0, ambient + KELVIN + 20)) ** (1 / 3)
    lower = face.h_conv(ambient + 39.99, ambient)
    upper = face.h_conv(ambient + 40.01, ambient)
    assert lower.correlation != upper.correlation
    assert not model.can_balance_guess(ambient, 0.001)
    assert analysis._board_start(first, model, changed) is None
    result = model.solve(ambient, balance_guess=True)
    assert result.converged and not shifts
    face.kind = FACE_VERTICAL
    assert model.can_balance_guess(ambient, 0.001)
    face.kind = FACE_UP
    face.length_m /= 4
    assert model.can_balance_guess(ambient, 0.001)


def test_switching_to_solved_air_keeps_its_seed(natural):
    _, settings, run, shifts = natural
    model = run(settings=settings).model
    for refactor in (True, False):
        seeds = []
        for guess in (False, True):
            fem.release_kept()
            shifts.clear()
            first = model.solve(settings.ambient_c, balance_guess=guess)
            assert first.converged and bool(shifts) == guess
            shifts.clear()
            workspace = model.exchange_workspace(refactor=refactor)
            result = model.solve(settings.ambient_c, workspace=workspace, balance_guess=True)
            assert result.converged and not shifts
            seeds.append(model.last_rise.copy())
        np.testing.assert_array_equal(*seeds)


def test_failed_correction_retries_without_it(monkeypatch, natural):
    _, settings, run, _ = natural
    solve = fem.ThermalModel.solve
    calls = []

    def stall(model, *args, **kw):
        active = kw.get("balance_guess", False)
        calls.append(active)
        result = solve(model, *args, **kw)
        if active:
            result.converged = False
        return result

    monkeypatch.setattr(fem.ThermalModel, "solve", stall)
    result = run(settings=settings)
    assert calls == [True, False]
    assert result.result.converged


def test_large_load_shifts_retain_the_tighter_solution(natural):
    _, settings, run, shifts = natural
    previous = None
    for p in (0.99, 0.01, 1.0, 0.0):
        rows = {"U1": {"power_w": p}, "U2": {"power_w": 1.0 - p}}
        shifts.clear()
        current = run(settings=settings, part_setups=rows, board_start=previous)
        tight = run(settings=replace(settings, tolerance_k=1e-5), part_setups=rows)
        assert current.result.converged and tight.result.converged
        assert 0 < len(shifts) <= 2
        assert abs(current.result.balance_error_w) < 1e-8
        np.testing.assert_allclose(current.model.last_rise, tight.model.last_rise,
                                   atol=0.001, rtol=0)
        previous = current


def test_desktop_worker_saves_the_final_solution(monkeypatch, natural, tmp_path):
    from fyta.project_file import ProjectFile
    from fyta.viewer import window

    board, settings, run, shifts = natural
    project = ProjectFile(design_path=str(board.path), source_kind="kicad",
                          thermal_settings=settings.to_dict(),
                          parts={"U1": {"power_w": 0.5}, "U2": {"power_w": 0.5}})
    monkeypatch.setattr(window, "project_cache_dir", lambda path: tmp_path)
    monkeypatch.setattr(window, "prepare_view", lambda result: None)
    done, failed = [], []
    worker = window._SolveWorker(board, run.args[1], project)
    worker.done.connect(done.append)
    worker.failed.connect(failed.append)
    worker.run()
    assert not failed and len(done) == 1
    assert 0 < len(shifts) <= 2 and done[0].result.converged
    restored = solve_cache.load(tmp_path, board)
    assert restored is not None
    np.testing.assert_array_equal(done[0].result.t_nodes, restored.analysis.result.t_nodes)


def test_plate_with_optional_solver_absent(monkeypatch):
    def unavailable(*args):
        raise ImportError("no MKL")

    fem.release_kept()
    monkeypatch.setattr(fem, "_new_pardiso", unavailable)
    plate = shapely.box(0, 0, 80, 50)
    m = mesh.build_mesh(plate, [plate, plate], [1, 2], max_area_mm2=20.0)
    corner = np.flatnonzero((m.xy[:, 0] < 15.0) & (m.xy[:, 1] < 15.0))
    load = fem.PartThermal("U1", 1.0, 0, corner, np.full(len(corner), 1.0 / len(corner)))
    layers = [fem.SheetLayer(f"L{i}", i, 0.035, 390, 0.0) for i in (1, 2)]
    for kind in (FACE_UP, FACE_VERTICAL):
        back = FACE_DOWN if kind == FACE_UP else FACE_VERTICAL
        length = 0.015 if kind == FACE_UP else 0.05
        for radiation in (True, False):
            model = fem.ThermalModel(
                mesh=m, layers=layers, r_between=[0.005], parts=[load],
                top=fem.Face(kind=kind, length_m=length, radiation=radiation),
                bottom=fem.Face(kind=back, length_m=length, radiation=radiation))
            for watts in (0.1, 1.0, 10.0):
                load.power_w = watts
                for ambient in (-20.0, 65.0):
                    standard = model.solve(ambient, balance_guess=True)
                    reference = model.solve(ambient, tol_k=1e-6)
                    assert standard.converged and reference.converged
                    assert abs(standard.balance_error_w) < 1e-8
                    np.testing.assert_allclose(standard.t_nodes, reference.t_nodes,
                                               atol=0.001, rtol=0)
