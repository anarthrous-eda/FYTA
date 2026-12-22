"""The error budget a faster solved-air run is judged against."""
from __future__ import annotations

import json

import numpy as np
import pytest

from studies.solve_times import budget


def _write(folder, label, readings, change, *, stopped="limit", converged=False):
    folder.mkdir(exist_ok=True)
    n = len(readings)
    doc = {"label": label, "results": {"ambient_c": 25.0},
           "model": {"air_stopped": stopped, "air_exchanges": n},
           "seconds": {"run_analysis": 2.0 + 0.1 * n},
           "events": [[1.0, "stage", "Solving the air round the board…"],
                      *([1.5 + 0.1 * e, "detail", f"exchange {e + 1}: largest change"]
                        for e in range(n))],
           "air_trace": {"names": ["peak", "U1 junction", "U1 board"],
                         "seconds": [0.5 + 0.1 * e for e in range(n)],
                         "air_iterations": [25 * (e + 1) for e in range(n)],
                         "air_converged": [converged] * n, "change_k": list(change),
                         "readings": [list(r) for r in readings]}}
    (folder / f"{label}.json").write_text(json.dumps(doc), encoding="utf-8")
    return folder / f"{label}.json"


def _falling(n, ratio, rise=80.0):
    left = rise * ratio ** np.arange(1, n + 1)
    readings = 25.0 + (rise - left)[:, None] * np.array([1.0, 1.0, 0.6])
    return readings, left * (1 - ratio) / ratio


def test_a_stopped_reference_reports_the_change_still_to_come(tmp_path):
    readings, change = _falling(60, 0.8)
    s = budget.settle(budget.load(_write(tmp_path, "a_solved_gpu", readings, change,
                                         stopped="converged", converged=True)))
    assert s.kind == "stopped"
    np.testing.assert_allclose(s.values, readings[-1])
    # The geometric tail of the last step: step x r / (1 - r).
    left = 80.0 * 0.8 ** 60
    assert s.doubt[0] == pytest.approx(left, rel=0.05)


def test_a_wandering_reference_is_the_mean_after_the_fall(tmp_path):
    rng = np.random.default_rng(3)
    readings, change = _falling(30, 0.6)
    wander = rng.normal(0, 0.3, (150, 3))
    readings = np.vstack([readings, readings[-1] + wander])
    change = np.concatenate([change, np.abs(np.diff(wander[:, 0], prepend=0.0)) + 0.05])
    t = budget.load(_write(tmp_path, "a_solved_gpu", readings, change))
    s = budget.settle(t)
    assert s.kind == "mean" and s.exchanges >= budget.MEAN_EXCHANGES
    assert abs(s.values[0] - 105.0) < 0.1 and s.doubt[0] < 0.2 and s.spread[0] > 1.0
    assert budget.fall_end(change) < 40


def test_a_run_still_falling_at_its_limit_is_no_reference(tmp_path):
    readings, change = _falling(40, 0.97)
    s = budget.settle(budget.load(_write(tmp_path, "a_solved_gpu", readings, change)))
    assert s.kind == "unsettled" or float(s.doubt.max()) > budget.BUDGET_K


def test_the_budget_is_a_step_or_a_share_of_the_rise():
    np.testing.assert_allclose(budget.allowed(np.array([35.0, 105.0, 225.0]), 25.0),
                               [0.2, 0.2, 0.5])


def test_check_compares_final_readings_and_tolerates_no_regression(tmp_path, capsys):
    readings, change = _falling(60, 0.8)
    ref = tmp_path / "ref"
    _write(ref, "a_solved_gpu", readings, change, stopped="converged", converged=True)
    near, far, today = tmp_path / "near", tmp_path / "far", tmp_path / "today"
    _write(near, "a_solved_gpu", readings[:40] + 0.15, change[:40], stopped="settled")
    _write(far, "a_solved_gpu", readings[:40] - 0.5, change[:40], stopped="settled")
    _write(today, "a_solved_gpu", readings[:40] - 0.6, change[:40], stopped="settled")

    def check(*argv):
        import sys
        from unittest.mock import patch
        with patch.object(sys, "argv", ["budget", "check", str(ref), *map(str, argv)]):
            return budget.main()

    assert check(near) == 0
    assert check(far) == 1
    # Over the budget, and nearer the reference than the present version.
    assert check(far, "--today", today) == 0
    assert "no worse" in capsys.readouterr().out


def test_replay_finds_where_standard_stops(tmp_path):
    readings, change = _falling(60, 0.8)
    t = budget.load(_write(tmp_path, "a_solved_gpu", readings, change))
    stop = next(e for e in range(60) if budget.standard_stop(t, e))
    assert budget.standard_stop(t, stop) == "settled" and 19 <= stop < 60


def test_phases_split_a_run_at_its_first_exchange(tmp_path):
    readings, change = _falling(10, 0.8)
    run = json.loads(_write(tmp_path, "a_solved_gpu", readings, change).read_text("utf-8"))
    build, start, rest = budget.phases(run)
    assert (build, start) == (1.0, 0.5) and rest == pytest.approx(3.0 - 1.5)
