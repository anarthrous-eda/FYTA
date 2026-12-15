"""Saved solved-air levels, actual device results and Draft disclosure."""
from __future__ import annotations

import dataclasses
import json
from types import SimpleNamespace

import pytest

from fyta.cfd.quality import AIR_QUALITIES, DRAFT, FINE, STANDARD, quality_for
from fyta.settings import ThermalSettings


def test_old_projects_and_independent_mesh_settings():
    for settings in ({}, {"mesh_quality": "draft"}, {"air_quality": "unknown"}):
        assert quality_for(ThermalSettings.from_dict(settings)) is STANDARD
    for name, quality in AIR_QUALITIES.items():
        s = ThermalSettings(air_quality=name, air_model="solved", air_fine_mm=1.25)
        saved = ThermalSettings.from_dict(s.to_dict())
        assert quality_for(saved) is quality
        assert saved.mesh_quality == "standard" and saved.air_fine_mm == 1.25
        assert quality.label in " ".join(saved.assumptions())
    assert STANDARD.grid(1.25, 10.0) == DRAFT.grid(1.25, 10.0) == (1.25, 10.0)
    assert FINE.grid(1.25, 10.0) == (1.0, 8.0)
    assert FINE.air_tol < STANDARD.air_tol
    assert FINE.board_tol_scale < STANDARD.board_tol_scale
    assert FINE.settle_share < STANDARD.settle_share < DRAFT.settle_share


def test_draft_allows_turns_between_nested_grids_in_forced_flow():
    for spec in (DRAFT, STANDARD, FINE):
        assert spec.for_flow(nested=False, forced=True) is spec
        assert spec.for_flow(nested=True, forced=False) is spec
    for spec in (STANDARD, FINE):
        assert spec.for_flow(nested=True, forced=True) is spec
    wind = DRAFT.for_flow(nested=True, forced=True)
    assert wind.approximate and wind.single_board_pass
    assert wind.every == STANDARD.every and wind.relax == STANDARD.relax
    assert wind.settle_iters == 4 * wind.every and wind.min_window == 4
    assert "nested grids" in DRAFT.describe(1e-3)


def test_only_a_matching_live_air_result_can_identify_a_previous_board_factor():
    from fyta.cfd.coupling import AirSolution, _live_factor
    from fyta.solve_cache import _lean

    token = object()
    flow = ("vertical", "left", "right", "laminar")
    air = AirSolution(SimpleNamespace(), SimpleNamespace(), SimpleNamespace(),
                      SimpleNamespace(), 20, flow=flow, quality="standard", device="gpu",
                      stopped="settled", _factor_token=("single", token))
    assert _live_factor(air, flow, "single", "gpu") is token
    assert _live_factor(air, flow, "double", "gpu") is None
    assert _live_factor(air, flow, "single", "cpu") is None
    assert _live_factor(air, ("other",), "single", "gpu") is None
    for name in ("fine", "draft"):
        assert _live_factor(dataclasses.replace(air, quality=name), flow, "single", "gpu") is None
    mesh = SimpleNamespace(sparse_weights=dict)
    saved = _lean(SimpleNamespace(model=SimpleNamespace(mesh=mesh), air=air))
    assert saved.air._factor_token is None and saved.air.result is air.result
    assert _live_factor(air, flow, "single", "gpu") is token


@pytest.fixture(scope="module")
def board_case():
    from fyta.copper import build_copper
    from fyta.project_file import ProjectFile
    from tests.jedec_board import jedec_board

    package = "TO-263 (D2PAK)"
    board = jedec_board(package)
    project = ProjectFile()
    project.parts = {"U1": {"power_w": 2.0, "package": package}}
    return board, build_copper(board).shapes, project


@pytest.mark.parametrize("quality", ["standard", "draft", "fine"])
def test_real_run_records_quality_and_finishes_board(board_case, quality):
    from fyta.analysis import run_analysis
    from fyta.cfd.coupling import flow_key
    from fyta.checklist import find_gaps
    from fyta.report import ReportSettings, build_report
    from fyta.report.model import report_to_json

    board, shapes, project = board_case
    settings = ThermalSettings(air_model="solved", air_quality=quality, air_device="cpu",
                               mesh_max_area_mm2=40, air_fine_mm=6, air_max_mm=12,
                               air_max_iterations=50, air_nest=False)
    pf = dataclasses.replace(project, thermal_settings=settings.to_dict())
    a = run_analysis(board, shapes, pf)
    assert a.air is not None and a.air.quality == quality
    assert a.result.converged and abs(a.result.balance_error_w) < 1e-6
    assert a.air.air_iterations <= settings.air_max_iterations
    assert a.to_dict()["air_quality"] == quality
    assert a.to_dict()["air_device"] == "cpu"
    assert a.air_unsettled == (a.air.stopped == "limit")
    assert a.to_dict()["air_board_cells"] == a.air.board_cells
    assert a.air_unresolved == (a.air.board_cells == 0)
    if quality == "fine":
        assert not a.air_unresolved
    assert a.to_dict()["air_reduced_accuracy"] == (quality == "draft")
    assert quality.title() in a.air_result_label and quality.title() in a.air.describe()
    assert (a.air.flow == flow_key(a.air.region, dataclasses.replace(settings, air_quality="draft"))
            ) == (quality == "draft")
    assert any(g.id == "air-draft" for g in find_gaps(board, pf)) == (quality == "draft")
    report = build_report(board, pf, analysis=a, shapes=shapes, settings=ReportSettings(figures=False))
    assert AIR_QUALITIES[quality].label in report.conditions[0][1]
    assert ("reduced accuracy" in report.verdict()[1]) == (quality == "draft")
    assert ("reduced accuracy" in report_to_json(report)) == (quality == "draft")
    if a.air_unsettled:
        assert "iteration limit" in report.verdict()[1]
    if a.air_unresolved:
        assert "missed the board" in report.verdict()[1]
        assert "missed the board" in a.air.describe()
    # A result keeps its own quality, even when a new run is set up.
    other = dataclasses.replace(a, settings=dataclasses.replace(settings, air_quality="fine"))
    assert other.air_quality == quality


def test_correlations_do_not_use_air_presets(board_case):
    from fyta.analysis import run_analysis

    board, shapes, pf = board_case
    s = ThermalSettings(air_model="correlations", air_quality="draft", mesh_max_area_mm2=40)
    a = run_analysis(board, shapes, pf, settings=s)
    assert a.air_quality is None
    assert a.to_dict()["air_reduced_accuracy"] is False
    assert "Draft" not in " ".join(s.assumptions())
    assert not a.air_unresolved


@pytest.mark.parametrize("nested", [False, True])
def test_thin_board_fine_check_resolves_both_faces(nested):
    import numpy as np

    from fyta.cfd import mesh

    # Internal Altium's stack is thinner than the snap distance even
    # with a 20% smaller cell. Keep the ordinary x and y cell positions.
    solid = mesh.Solid("board", (0, 0, -0.62368), (240, 130, 0))
    args = ((-120, -120, -180.62368), (360, 250, 180), [solid])
    build = mesh.build_nested if nested else mesh.build

    def grid(refine):
        g = build(*args, fine_mm=1.6, max_mm=6.4, resolve_board=refine)
        assert g is not None
        return g.inner if isinstance(g, mesh.Nested) else g

    old, fine = grid(False), grid(True)
    assert old.n_air == old.n_cells
    np.testing.assert_array_equal(old.xf, fine.xf)
    np.testing.assert_array_equal(old.yf, fine.yf)
    columns = (fine.owner == 0).sum(axis=2)
    assert columns.max() == 2 and columns.min() == 0


def test_repeated_solve_reuses_only_matching_interpolation_and_air(board_case, monkeypatch):
    from fyta.analysis import run_analysis
    from fyta.cfd import coupling
    from fyta.thermal.fem import ThermalModel

    board, shapes, project = board_case
    settings = ThermalSettings(air_model="solved", air_device="cpu", air_nest=False,
                               mesh_max_area_mm2=40, air_fine_mm=3, air_max_mm=12,
                               air_max_iterations=50)
    solves = []
    triangulations = []
    solve, triangulate = ThermalModel.solve, coupling._triangulate_nodes

    def record(model, *args, **kwargs):
        result = solve(model, *args, **kwargs)
        solves.append((model.top.solved_h is not None, result))
        return result

    def count(points):
        triangulations.append(len(points))
        return triangulate(points)

    monkeypatch.setattr(ThermalModel, "solve", record)
    monkeypatch.setattr(coupling, "_triangulate_nodes", count)

    def run(previous=None, **changes):
        solves.clear()
        return run_analysis(board, shapes, project, settings=dataclasses.replace(settings, **changes),
                            air_start=previous)

    cold = run()
    assert not solves[0][0] and len(triangulations) == 1
    maps = cold.air._weights
    assert len(maps.top.idx) + len(maps.bottom.idx) > 0
    independent = run()
    assert not solves[0][0] and independent.air._weights is maps
    assert len(triangulations) == 1
    assert independent.air.result is not cold.air.result
    warm = run(cold.air, ambient_c=29.0)
    assert solves[0][0] and len(solves) == warm.air.exchanges + 1
    assert warm.air._weights is cold.air._weights and len(triangulations) == 1
    # Draft uses the actual elements. Its map and its first board solve
    # must be independent of the previous Standard solution.
    draft = run(warm.air, air_quality="draft")
    assert not solves[0][0] and draft.air._weights.key != warm.air._weights.key
    assert any(r.info.get("preview") for _, r in solves)
    assert all(not r.converged for _, r in solves if r.info.get("preview"))
    assert draft.result is solves[-1][1] and not draft.result.info.get("preview")
    assert draft.result.converged and abs(draft.result.balance_error_w) < 1e-6
    again = run(draft.air, air_quality="draft")
    assert solves[0][0] and again.air._weights is draft.air._weights
    assert len(triangulations) == 1
    standard = run(draft.air)
    assert not solves[0][0] and standard.air._weights.key == maps.key
    assert len(triangulations) == 2
    # A grid change or a legacy result with no saved maps must rebuild.
    finer = run(draft.air, air_fine_mm=2)
    assert not solves[0][0] and finer.air._weights is not draft.air._weights
    assert len(triangulations) == 3
    cold.air._weights = None
    legacy = run(cold.air)
    assert solves[0][0] and legacy.air._weights is not None
    assert len(triangulations) == 4


def test_draft_weights_use_mesh_connectivity_and_nearest_node_beyond_a_cutout():
    import numpy as np

    from fyta.cfd.coupling import NodeWeights, _map_key
    from fyta.viewer.mesh_locator import MeshLocator

    xy = np.array([[0., 0.], [1., 0.], [0., 1.], [1., 1.]])
    px, py = np.array([0.3, 0.9]), np.array([0.2, 0.7])
    values = np.array([11., 21., 31., 51.])
    full = np.array([[0, 1, 3], [0, 3, 2]])
    cut = np.array([[0, 1, 2]])
    assert _map_key(xy, px, py, full) != _map_key(xy, px, py, cut)
    for elements, expected in ((full, [20., 41.]), (cut, [18., 51.])):
        weights = NodeWeights(xy, px, py, tri=MeshLocator(xy, elements), elements=elements)
        np.testing.assert_allclose(weights(values), expected)
        np.testing.assert_allclose(weights.w.sum(axis=1), 1.)


def test_numerical_board_changes_exclude_forced_and_interacting_plumes():
    from fyta.cfd.coupling import _stable_boundary
    from fyta.thermal.fem import Face

    m = SimpleNamespace(parts=[SimpleNamespace(power_w=1.0)], extras=[], fixed=[], contacts=[],
                        sinks=[], top=Face(), bottom=Face(), node_heat_w=None)
    assert _stable_boundary(m, forced=False, stack=False)
    assert not _stable_boundary(m, forced=True, stack=False)
    m.top.sun_w_m2 = 200
    assert not _stable_boundary(m, forced=False, stack=False)
    m.top.sun_w_m2 = 0
    m.bottom.body_sun_w_m2 = 200
    assert not _stable_boundary(m, forced=False, stack=False)
    m.bottom.body_sun_w_m2 = 0
    m.parts.append(SimpleNamespace(power_w=1.0))
    assert not _stable_boundary(m, forced=False, stack=False)
    assert _stable_boundary(m, forced=False, stack=True)
    assert not _stable_boundary(m, forced=True, stack=True)
    m.top.stream = object()
    assert not _stable_boundary(m, forced=False, stack=True)
    m.top.stream = None
    m.node_heat_w = [0.1]
    assert not _stable_boundary(m, forced=False, stack=True)


def test_changing_fan_inlet_uses_a_fresh_card_plan(board_case, monkeypatch):
    from fyta.analysis import run_analysis
    from fyta.cfd import coupling, fv3d, gpu

    board, shapes, project = board_case
    settings = ThermalSettings(air_model="solved", air_device="gpu", air_nest=False,
                               mesh_max_area_mm2=40, air_fine_mm=6, air_max_mm=12,
                               air_max_iterations=50, h_mode="forced", air_input="fan",
                               fan_curve=[[0.0, 80.0], [40.0, 0.0]])
    original = fv3d.solve
    calls = []

    def on_card(*args, device, _card, **kwargs):
        calls.append((device, _card))
        return original(*args, device="cpu", **kwargs)

    monkeypatch.setattr(coupling, "air_device", lambda settings: "gpu")
    monkeypatch.setattr(gpu, "device_name", lambda: "Test card")
    monkeypatch.setattr(fv3d, "solve", on_card)
    air = run_analysis(board, shapes, project, settings=settings).air
    assert calls == [("gpu", None)] * air.exchanges and len(calls) > 1


@pytest.mark.parametrize("command", ["run", "scenarios", "report"])
def test_air_options_in_cli(command):
    from fyta.cli import build_parser

    args = build_parser().parse_args([command, "board.fyta", "--air-quality", "draft",
                                      "--air-device", "gpu"])
    assert args.air_quality == "draft" and args.air_device == "gpu"
    args = build_parser().parse_args([command, "board.fyta", "--board-device", "gpu"])
    assert args.board_device == "gpu" and args.air_device is None


def test_correlation_request_does_not_change_the_project_or_claim_a_card(board_case, monkeypatch):
    from concurrent.futures import Future

    from fyta import cli, copper
    from fyta.cfd import warmup

    board, shapes, project = board_case
    settings = ThermalSettings(air_model="solved", air_device="cpu", mesh_max_area_mm2=20)
    pf = dataclasses.replace(project, thermal_settings=settings.to_dict())
    unavailable = Future()
    unavailable.set_result(False)
    monkeypatch.setattr(warmup, "prepare_board", lambda: unavailable)
    monkeypatch.setattr(copper, "load_or_build_copper",
                        lambda *a, **kw: SimpleNamespace(shapes=shapes))
    args = cli.build_parser().parse_args(["run", "case.fyta", "--board-device", "gpu", "--json"])
    raw, code = cli.cmd_run(board, pf, args)
    doc = json.loads(raw)
    assert code == 0 and doc["air_model"] == "correlations"
    assert doc["air_device"] is None and doc["board_device"] == "cpu"
    args.json = False
    assert "board on CPU (GPU requested)" in cli.cmd_run(board, pf, args)[0]
    assert pf.thermal_settings == settings.to_dict()


def test_correlation_device_is_separate_from_air():
    for old in (None, {}, {"air_device": "gpu"}, {"board_device": "unknown"}):
        assert ThermalSettings.from_dict(old).board_device == "cpu"
    options = ThermalSettings(board_device="gpu", air_device="cpu")
    assert ThermalSettings.from_dict(options.to_dict()) == options


def test_settled_means_can_hide_a_wandering_junction():
    import numpy as np

    from fyta.cfd.coupling import _settling_range, settled, watched
    from fyta.cfd.quality import settling_note

    part = SimpleNamespace(t_junction_c=65.0)
    result = SimpleNamespace(t_nodes=np.array([53., 52.]), sinks={}, parts={
        "U9": part, "U3": SimpleNamespace(t_junction_c=60.),
    })
    samples = []
    for t in (50., 64., 66., 64., 66., 66.25, 63.75, 66.25, 63.75):
        part.t_junction_c = t
        samples.append(watched(result))
    assert settled(samples, 20., window=4)
    span = _settling_range(result, samples, 4)
    assert span == {"at": "U9 junction", "window": 4, "range_k": 2.5,
                    "minimum_c": 63.75, "maximum_c": 66.25, "mean_change_k": 0.}
    assert "2.5 K at U9 junction" in settling_note(span)
    assert _settling_range(result, samples[-7:], 4) is None
    assert settling_note(None) == ""
    result.sinks = {"HS1": SimpleNamespace(t_c=45.)}
    assert _settling_range(result, samples, 4) is None


def test_air_check_compares_each_temperature_to_its_own_rise():
    from fyta.cfd.check import difference, summary

    def run(t1, t2):
        return SimpleNamespace(
            air=SimpleNamespace(stopped="settled", device="gpu"),
            result=SimpleNamespace(t_max_c=t1, ambient_c=20, converged=True),
            part_rows=[SimpleNamespace(designator="U1", t_board_c=t2, t_case_c=20,
                                       t_junction_c=None)],
            layer_rows=[], elapsed_s=1.0, counts={}, air_quality="standard")

    diff = difference(run(121.0, 24.5), run(120.0, 25.0))
    assert diff["max_delta_at"] == "board peak" and diff["max_delta_k"] == 1.0
    assert diff["max_rise_at"] == "U1 board" and diff["max_rise_percent"] == 10.0
    assert diff["readings"][1]["rise_percent"] is None
    json.dumps(diff, allow_nan=False)
    previous = run(121, 24.5)
    previous.air.board_cells = 0
    assert "missed the board" in summary(difference(previous, run(120, 25)))


def test_draft_target_uses_only_paired_part_readings_and_settled_runs():
    from fyta.cfd.check import difference, summary
    from fyta.cfd.quality import DRAFT_GUIDANCE, DRAFT_TARGET_PERCENT

    def run(quality, peak, junction):
        return SimpleNamespace(
            air=SimpleNamespace(stopped="settled", device="gpu", board_cells=50),
            result=SimpleNamespace(t_max_c=peak, ambient_c=20, converged=True),
            part_rows=[SimpleNamespace(designator="R4", t_board_c=32., t_case_c=20.,
                                       t_junction_c=junction)],
            layer_rows=[], elapsed_s=1., counts={}, air_quality=quality)

    draft, standard = run("draft", 114, 70.5), run("standard", 120, 70.)
    same = difference(draft, standard)
    assert same["max_rise_percent"] == 6 and same["max_part_rise_percent"] == 1
    assert same["max_part_rise_at"] == "R4 junction"
    assert same["draft_within_target"] is True
    assert same["draft_target_percent"] == DRAFT_TARGET_PERCENT == 3
    assert "3%" in DRAFT_GUIDANCE
    assert "within target" in summary(same) and "1% at R4 junction" in summary(same)
    draft.part_rows[0].t_junction_c = 72.
    changed = difference(draft, standard)
    assert changed["draft_within_target"] is False and "target exceeded" in summary(changed)
    draft.part_rows[0].t_junction_c = 71.5
    assert difference(draft, standard)["draft_within_target"] is True

    for item, key, value in (
            (draft.air, "stopped", "limit"), (standard.result, "converged", False),
            (standard.air, "board_cells", 0), (draft.air, "device", "cpu"),
            (draft.part_rows[0], "t_case_c", 20.01), (draft.part_rows[0], "t_case_c", None),
            (draft.part_rows[0], "designator", "R8")):
        original = getattr(item, key)
        setattr(item, key, value)
        incomplete = difference(draft, standard)
        assert incomplete["draft_within_target"] is None and "inconclusive" in summary(incomplete)
        setattr(item, key, original)
    check = difference(standard, run("fine", 120., 69.))
    assert check["draft_target_percent"] is None and "Draft" not in summary(check)


def test_check_distinguishes_an_unmoved_peak_from_a_changed_cooler_node():
    import numpy as np

    from fyta.cfd.check import difference, summary

    def run(t):
        return SimpleNamespace(
            air=SimpleNamespace(stopped="settled", device="cpu"), air_quality="standard",
            result=SimpleNamespace(t_max_c=80., ambient_c=20., converged=True,
                                   t_nodes=np.array([[79., 66.], [80., t]])),
            model=SimpleNamespace(mesh=SimpleNamespace(xy=np.array([[1., 5.], [4., 9.]]))),
            part_rows=[], elapsed_s=1.0, counts={},
            layer_rows=[SimpleNamespace(name="Top", t_max_c=79.),
                        SimpleNamespace(name="Bottom", t_max_c=80.)])

    before, after = run(65.), run(62.)
    diff = difference(before, after)
    assert diff["max_delta_k"] == 0.
    assert diff["largest_node_change"] == {
        "layer": "Bottom", "xy_mm": [4., 9.], "delta_k": -3., "checked_c": 62.}
    assert "Largest node change 3 K on Bottom" in summary(diff)
    after.model.mesh.xy[1, 0] += 0.1
    assert difference(before, after)["largest_node_change"] is None


def test_air_check_reruns_the_same_project_without_changing_it(board_case, monkeypatch):
    from fyta import cli, copper

    board, shapes, project = board_case
    settings = ThermalSettings(air_model="solved", air_quality="draft", air_device="cpu",
                               mesh_max_area_mm2=40, air_fine_mm=6, air_max_mm=12,
                               air_max_iterations=50, air_nest=False)
    pf = dataclasses.replace(project, thermal_settings=settings.to_dict())
    monkeypatch.setattr(copper, "load_or_build_copper",
                        lambda *a, **kw: SimpleNamespace(shapes=shapes))
    args = cli.build_parser().parse_args(["run", "board.fyta", "--check-air", "--json"])
    raw, status = cli.cmd_run(board, pf, args)
    data = json.loads(raw)
    assert status == 0 and data["air_quality"] == "draft"
    assert data["air_draft_target_percent"] == data["air_check"]["draft_target_percent"] == 3
    assert data["air_check"]["quality"] == "standard"
    assert data["air_check"]["device"] == "cpu"
    assert any("reduced accuracy" in line for line in data["air_warnings"])
    assert any(d["at"] == "U1 board" for d in data["air_check"]["readings"])
    assert pf.thermal_settings == settings.to_dict()
    pf.thermal_settings["air_quality"] = "fine"
    assert cli.cmd_run(board, pf, args)[1] == 2


def test_air_override_and_warning_exit_use_actual_run(board_case, monkeypatch):
    from fyta import cli, copper

    board, shapes, project = board_case
    settings = ThermalSettings(air_model="correlations", mesh_max_area_mm2=40,
                               air_max_iterations=50, air_nest=False)
    pf = dataclasses.replace(project, thermal_settings=settings.to_dict())
    monkeypatch.setattr(copper, "load_or_build_copper",
                        lambda *a, **kw: SimpleNamespace(shapes=shapes))
    args = cli.build_parser().parse_args(
        ["run", "case.fyta", "--air-quality", "draft", "--air-device", "cpu",
         "--fail-exit", "--fail-on-warn", "--json"])
    raw, code = cli.cmd_run(board, pf, args)
    doc = json.loads(raw)
    assert code == 1 and doc["verdict"] == "WARN"
    assert doc["air_quality"] == "draft" and doc["air_device"] == "cpu"
    assert "air-draft" in json.dumps(doc["checklist"])
    assert pf.thermal_settings == settings.to_dict()
