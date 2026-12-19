"""A fast result must describe the same board, power and execution device."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from tools.compare_solve import compare


def test_velocity_change_uses_cell_centres_and_excludes_nested_overlap():
    from fyta.cfd.check import _air_change, samples

    def solution():
        grid = SimpleNamespace(xf=np.arange(4.), yf=np.arange(2.), zf=np.arange(2.),
                               owner=np.array([-1, -1, 0]).reshape(3, 1, 1))

        def flow(temp):
            return SimpleNamespace(T=np.array([temp, temp + 1, np.nan]).reshape(3, 1, 1),
                                   u=np.arange(4.).reshape(4, 1, 1),
                                   v=np.zeros((3, 2, 1)), w=np.zeros((3, 1, 2)))
        nested = SimpleNamespace(outer=grid, box=((0, 1), (0, 1), (0, 1)))
        return SimpleNamespace(grid=grid, result=flow(31.), nested=nested, outer_result=flow(35.))

    a, b = solution(), solution()
    np.testing.assert_array_equal(samples(a), [[31., 0.5, 0, 0], [32., 1.5, 0, 0],
                                               [36., 1.5, 0, 0]])
    b.result.u *= -1
    b.result.v[1] = 4
    b.outer_result.T[0] += 100  # masked by the inner grid
    b.outer_result.T[1] -= 3
    changes = _air_change(a, b)
    assert changes and changes["cells"] == 3
    assert changes["max_k"] == 3 and changes["rms_k"] == pytest.approx(3**0.5)
    assert changes["max_velocity_m_s"] == 5
    b.grid.xf[0] -= 0.1
    assert _air_change(a, b) == {"different_grids": True}
    b.grid.xf[0] = 0
    b.grid.owner[2] = -1
    assert _air_change(a, b) == {"different_grids": True}


def test_air_changes_across_unequal_blocks(monkeypatch):
    from fyta.cfd import check

    rng = np.random.default_rng(15)
    grid = SimpleNamespace(xf=np.arange(10.), yf=np.arange(4.), zf=np.arange(5.),
                           owner=rng.integers(-1, 1, (9, 3, 4)))
    grid.owner[3:6] = 0

    def solution():
        result = SimpleNamespace(T=rng.normal(size=(9, 3, 4)), u=rng.normal(size=(10, 3, 4)),
                                 v=rng.normal(size=(9, 4, 4)), w=rng.normal(size=(9, 3, 5)))
        return SimpleNamespace(grid=grid, result=result, nested=None)

    a, b = solution(), solution()
    first, second = check.samples(a), check.samples(b)
    expected = check.field_changes(first, second)
    monkeypatch.setattr(check, "_BLOCK", 36)
    np.testing.assert_array_equal(first, check.samples(a))
    assert check._air_change(a, b) == pytest.approx(expected)
    assert check.field_changes(first, second) == pytest.approx(expected)
    a.result.T[:] = np.nan
    assert check._air_change(a, b) == {"invalid_fields": True}
    grid.owner.fill(0)
    assert check._air_change(a, b) == {"cells": 0}


def test_saved_fields_require_matching_coordinates_and_finite_air(tmp_path):
    ref, new = _write(tmp_path / "ref"), _write(tmp_path / "new")

    def add(folder, key=0, value=0.0):
        path = folder / "board.npz"
        with np.load(path) as a:
            board = {k: a[k] for k in ("xy", "points", "t_nodes")}
        np.savez(path, **board, air_key=np.full(32, key, np.uint8),
                 air=np.array([[20 + value, 1., value, 0.]]))

    add(ref)
    assert compare(ref, new, "board")["same_air_grid"] is None
    add(new, key=1)
    assert compare(ref, new, "board")["same_air_grid"] is False
    add(new, value=0.5)
    row = compare(ref, new, "board")
    assert row["same_air_grid"] and row["air_cells_compared"] == 1
    assert row["max_air_K"] == row["max_velocity_m_s"] == 0.5
    add(new, value=np.nan)
    with pytest.raises(ValueError, match="Non-finite"):
        compare(ref, new, "board")


def _write(folder, *, peak=120.0, part=25.0, node=65.0, **overrides):
    folder.mkdir(exist_ok=True)
    data = {
        "label": "board", "design": "boards/test.fyta",
        "air": "solved", "device": "auto", "powers": ["U1=1"],
        "events": [[0, "detail", "Solving on the graphics card"]],
        "seconds": {"run_analysis": 2.0},
        "model": {"air": "the board settled", "air_cells": 120, "air_exchanges": 12,
                  "air_iterations": 300, "unknowns": 5, "triangles": 4, "mesh_mode": "auto",
                  "converged": True, "method": "gpu-pcg"},
        "results": {"ambient_c": 20.0, "t_max_c": peak, "power_in_w": 1.0,
                    "balance_error_w": 0.0, "layers": [{"name": "top", "t_max_c": peak}],
                    "parts": {"U1": {"t_board_c": part, "t_case_c": None, "t_junction_c": None,
                                     "power_w": 1.0}}},
        **overrides,
    }
    (folder / "board.json").write_text(json.dumps(data), encoding="utf-8")
    np.savez(folder / "board.npz", xy=np.array([[1, 2]]), points=np.array([[3, 4]]),
             t_nodes=np.array([node]))
    return folder


def test_a_wind_tunnel_has_the_same_board_and_power_as_still_air(tmp_path):
    ref = _write(tmp_path / "ref", physics={"h_mode": "natural"})
    run = _write(tmp_path / "run", physics={"h_mode": "forced"})
    with pytest.raises(ValueError, match="changed flow"):
        compare(ref, run, "board")


def test_vented_readings_follow_the_nine_physical_positions():
    from studies.solve_times.references import module, thermocouples

    middle = [[module.COLS_X[2], y] for y in module.thermocouple_y()]
    xy = np.array([[0., 0.], *middle, [module.DEPTH_MM, module.HEIGHT_MM]])
    top = np.arange(len(xy)) + 10.
    order = np.random.default_rng(27).permutation(len(xy))
    actual = thermocouples(xy[order] + [101.5, -123.4], top[order])
    np.testing.assert_array_equal(actual, np.arange(11., 20.))
    with pytest.raises(ValueError, match="public vented"):
        thermocouples(xy * 2, top)
    with pytest.raises(ValueError, match="field"):
        thermocouples(xy, top[:-1])


def test_validation_uses_junction_rise_per_watt_and_marks_incomplete_air(tmp_path):
    from studies.solve_times.references import readings

    path = _write(tmp_path / "jedec") / "board.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["results"].update(ambient_c=25., power_in_w=.988)
    data["results"]["parts"]["U1"].update(power_w=.988, t_junction_c=25. + .988 * 40.)
    data["physics"] = {"h_mode": "natural", "radiation": True, "orientation": "horizontal"}
    data["model"]["air_stopped"] = "limit"
    path.write_text(json.dumps(data), encoding="utf-8")
    actual, target, note = readings(path, "jedec")
    assert actual[0] == pytest.approx(40.) and target[0] == 40.5 and note == "provisional"
    data["physics"]["h_mode"] = "fixed"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="flow"):
        readings(path, "jedec")
    data["results"]["ambient_c"] += 1
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="ambient"):
        readings(path, "jedec")


def test_error_is_the_worst_at_each_reading(tmp_path):
    result = compare(_write(tmp_path / "ref"), _write(tmp_path / "new", peak=121.0, part=24.5,
                                                      node=67.0, device="gpu"), "board")
    assert result["max_K"] == 1.0 and result["max_node_K"] == 2.0
    assert result["max_rise_pct"] == 10.0 and result["worst_pct_at"] == "U1 t_board_c"
    assert result["max_part_K"] == 0.5 and not result["within_solver_tol"]
    assert result["device"] == "gpu" and result["stop_after"] == "settled"


def test_comparisons_need_the_same_blas_startup_order(tmp_path):
    ref = _write(tmp_path / "ref", app_start=True)
    with pytest.raises(ValueError, match="BLAS startup order"):
        compare(ref, _write(tmp_path / "new", app_start=False), "board")


def test_board_comparison_requires_two_actual_devices(tmp_path):
    from studies.solve_times.matrix import command

    def trial(mode, method):
        label, cmd = command("semi", mode, tmp_path, quality="standard", profile=False, trial=None)
        device = cmd[cmd.index("--device") + 1]
        assert cmd[cmd.index("--air") + 1] == "correlations"
        folder = _write(tmp_path / method, air="correlations", device=device, events=[])
        data = json.loads((folder / "board.json").read_text(encoding="utf-8"))
        data["label"] = label
        data["model"].update(air=None, board_device=device, method=method)
        (folder / f"{label}.json").write_text(json.dumps(data), encoding="utf-8")
        (folder / "board.npz").rename(folder / f"{label}.npz")
        return folder, label

    cpu, original = trial("correlations", "pardiso")
    card, label = trial("board-gpu", "gpu-pcg")
    fallback, _ = trial("board-gpu", "superlu")
    assert compare(cpu, card, label, board_gpu=True)["max_node_K"] == 0.0
    with pytest.raises(ValueError, match="board device"):
        compare(cpu, fallback, label, board_gpu=True)
    with pytest.raises(ValueError, match="GPU correlations"):
        compare(cpu, card, original, board_gpu=True)


def test_sensitivity_cases_and_edits_reuse_a_design_under_their_own_label(tmp_path):
    from studies.solve_times.matrix import CASES, command

    def run(name, **kw):
        options = {"quality": "standard", "profile": False, "trial": None, **kw}
        return command(name, "gpu", tmp_path, **options)

    label, cmd = run("vented_flat_half")
    assert label == "vented_flat_half_solved_gpu" and str(CASES["vented"]) in cmd
    assert cmd[cmd.index("--power-scale") + 1] == "0.5" and "orientation=horizontal" in cmd
    label, cmd = run("semi_wind_4")
    assert "air_speed_m_s=4" in cmd and cmd[cmd.index("--project") + 1].endswith("tunnel.fyta")
    # An edit is a second solve in one process. Its reference starts from rest.
    label, cmd = run("semi", edit="power")
    assert label == "semi-power_solved_gpu" and cmd[cmd.index("--then-power-scale") + 1] == "1.2"
    label, cmd = run("semi", edit="ambient", trial="reference")
    assert label == "semi-ambient_solved_gpu" and cmd[cmd.index("--ambient-rise") + 1] == "10"
    assert "--then-ambient-rise" not in cmd


def test_device_timings_describe_every_equation_and_cannot_rank_solves(tmp_path):
    from studies.solve_times.device import rows
    from studies.solve_times.results import _times

    sample = ([1, 1, 2, 5, 2, .1], [2, 3, 2, 6, 1], [1, 1, 1, -1, 1])
    intervals = list(rows([sample, sample]))
    assert len(intervals) == 12
    assert intervals[3] == (1, "pressure", 5, 6, 1)
    assert intervals[4] == (1, "energy", 2, 1, 0)
    assert intervals[-1] == (2, "temperature", .1, None, None)
    with pytest.raises(ValueError, match="No CUDA"):
        list(rows([]))
    with pytest.raises(ValueError, match="Bad time"):
        list(rows([([1, 2, 3, np.nan, 4, 5], *sample[1:])]))
    with pytest.raises(ValueError, match="unprofiled"):
        _times([_write(tmp_path, device_timings=True)], "board")


@pytest.mark.parametrize("changes", [
    {"events": [[0, "detail", "Solving on the processor"]]},
    {"events": [[0, "detail", "Solving on the graphics card"],
                [1, "detail", "The graphics card failed"]]},
    {"powers": ["U1=2"]}, {"seconds": {"run_analysis": 0.0}},
    {"node": np.nan}, {"part": np.inf}, {"air": "correlations"}, {"design": "other.fyta"},
])
def test_invalid_comparisons_cannot_be_reported_as_speedups(tmp_path, changes):
    with pytest.raises(ValueError):
        compare(_write(tmp_path / "ref"), _write(tmp_path / "new", **changes), "board")


def test_zero_rise_and_numeric_tolerances(tmp_path):
    ref = _write(tmp_path / "ref", part=20.0)
    result = compare(ref, _write(tmp_path / "new", part=20.04, peak=120.09), "board")
    assert result["within_solver_tol"] and np.isinf(result["max_rise_pct"])
    assert compare(ref, ref, "board")["max_rise_pct"] == 0.0


def test_offline_study_keeps_extended_and_standard_references_separate(tmp_path):
    from studies.solve_times.results import row, save

    def result(name, quality, time_s, temp, stopped="settled"):
        folder = _write(tmp_path / name, part=temp, seconds={"run_analysis": time_s})
        file = folder / "board.json"
        doc = json.loads(file.read_text(encoding="utf-8"))
        doc["model"].update(air_quality=quality, air_stopped=stopped)
        file.write_text(json.dumps(doc), encoding="utf-8")
        return folder

    original = _write(tmp_path / "original", design=r"C:\cases\test.fyta")
    std = result("standard", "standard", 1.0, 25.0)
    preview = result("draft", "draft", 0.4, 25.1)
    repeat = result("repeat", "draft", 0.6, 25.25)
    extended = result("long", "trial-long-run", 2.0, 24.5, "limit")
    fine = result("fine", "fine", 1.6, 24.75)
    refined = result("refined", "trial-extra-fine", 2.2, 24.875)
    standard = row("standard", "board", [original], [std], [extended])
    draft = row("draft", "board", [std], [preview, repeat], [extended],
                fine=[fine], refinement=[refined])
    assert standard["long_max_K"] == 0.5 and standard["max_K"] == 0
    assert draft["seconds"] == 0.5 and draft["speedup"] == 2.0
    assert standard["board_method"] == draft["board_method"] == "gpu-pcg"
    assert draft["max_K"] == 0.25 and draft["long_max_K"] == 0.75
    assert draft["fine_max_K"] == 0.5 and draft["refined_max_K"] == 0.375
    assert draft["fine_max_rise_pct"] == pytest.approx(50 / 4.75)
    with pytest.raises(ValueError, match="Invalid fine reference"):
        row("draft", "board", [std], [preview], fine=[extended])
    assert draft["long_stop"] == "limit"
    save([standard, draft], tmp_path / "report")
    page = (tmp_path / "report/index.html").read_text(encoding="utf-8")
    assert "/* SOLVE_DATA */" not in page and '"long_max_K":0.75' in page
    with pytest.raises(ValueError, match="without early settling"):
        row("draft", "board", [std], [preview], [std])
    with pytest.raises(ValueError, match="reference repeat"):
        row("draft", "board", [std, extended], [preview])
    with pytest.raises(ValueError, match="candidate repeat"):
        row("draft", "board", [std], [preview, std])


def test_trials_do_not_redefine_project_quality_levels(monkeypatch):
    from fyta.cfd import quality
    from studies.solve_times.trial import VARIANTS, configure

    presets = dict(quality.AIR_QUALITIES)
    monkeypatch.setattr(quality, "AIR_QUALITIES", dict(presets))
    for trial in VARIANTS:
        changes = dict(s.split("=", 1) for s in configure(trial))
        assert changes["air_quality"] in quality.AIR_QUALITIES
    for name, original in presets.items():
        assert quality.AIR_QUALITIES[name] == original
    assert quality.AIR_QUALITIES["trial-extra-fine"].grid_scale == pytest.approx(0.64)
    assert "air_precision=double" in configure("fine-double")
    assert quality.AIR_QUALITIES["trial-fine-double"].grid_scale == quality.FINE.grid_scale
    assert "air_max_iterations=3000" in configure("long-run")
    assert "air_max_iterations=300" in configure("iteration-budget")


def test_trial_schedules_follow_the_previous_exchange_and_respect_the_budget(monkeypatch):
    from fyta.cfd import quality
    from studies.solve_times.trial import configure

    monkeypatch.setattr(quality, "AIR_QUALITIES", dict(quality.AIR_QUALITIES))
    for name in ("early-tolerance", "growing-interval"):
        configure(name)
    early = quality.AIR_QUALITIES["trial-early-tolerance"]
    longer = quality.AIR_QUALITIES["trial-growing-interval"]
    assert early.exchange(25, 50, 0.001, None) == (25, 0.02)
    assert early.exchange(25, 50, 0.001, 0.02) == (25, 0.001)
    assert longer.exchange(25, 60, 0.001, 1.5) == (25, 0.001)
    assert longer.exchange(25, 60, 0.001, 0.1) == (50, 0.001)
    assert longer.exchange(25, 26, 0.001, 0.1) == (26, 0.001)


def test_geometric_tail_has_to_be_small_for_every_reading():
    from studies.solve_times.trial import estimated_settle

    def stops(values):
        series = [np.array([50.0, x]) for x in values]
        return estimated_settle(series, 25.0, window=10, share=0.005, floor_k=0.2)

    assert stops([30, 32, 33, 33.5, 33.75, 33.875])
    assert not stops([30, 34, 36, 37, 37.5, 37.75])
    assert not stops([30, 32, 33, 33.5, 33.75, 33.7])
    assert not stops([30, 30, 30, 30, 30, 30.01])
