"""The stack predictor only supplies intermediate boundary values."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from fyta.cfd.preview import StackPreview


def _case(value):
    top = SimpleNamespace(t=np.array([value, 19.0]), t_fixed=np.array([True, False]))
    return SimpleNamespace(tfix=np.array([np.nan, value]), sides=[None] * 5 + [top])


@pytest.mark.parametrize(("change", "cap"), [(0.2, 1.2), (5.0, 14.0)])
def test_prediction_is_limited_and_the_last_three_steps_are_plain(change, cap, monkeypatch):
    preview = StackPreview()
    monkeypatch.setattr(preview._mix, "next", lambda prev, wall: wall + np.array([90.0, -90.0]))
    assert preview.apply(_case(30.0), 1, 5)
    assert preview.apply(_case(32.0), 2, 4)
    actual = 32 + change
    case = _case(actual)
    assert not preview.apply(case, 3, 3)
    assert case.tfix[1] == pytest.approx(actual + cap)
    assert case.sides[5].t[0] == pytest.approx(actual - cap)
    assert np.isnan(case.tfix[0]) and case.sides[5].t[1] == 19.0
    for left in (2, 1, 0):
        case = _case(33.0)
        assert preview.apply(case, 6 - left, left) == (left == 0)
        assert case.tfix[1] == 33 and case.sides[5].t[0] == 33


def test_failed_prediction_restores_both_faces_and_stays_off(monkeypatch):
    preview = StackPreview()
    monkeypatch.setattr(preview._mix, "next", lambda prev, wall: wall - 1)
    for step in (1, 2):
        preview.apply(_case(40.0), step, 10)
    case = _case(41.0)
    preview.apply(case, 3, 10)
    assert case.tfix[1] == 40 and case.sides[5].t[0] == 40
    assert preview.restore(case)
    assert case.tfix[1] == 41 and case.sides[5].t[0] == 41
    assert not preview.restore(case)
    for step in range(4, 9):
        case = _case(8.0 * step)
        preview.apply(case, step, 10)
        assert case.tfix[1] == 8.0 * step and case.sides[5].t[0] == 8.0 * step


def test_fine_finishes_with_twenty_plain_exchanges():
    from fyta.cfd.quality import FINE, STANDARD

    assert FINE.for_flow(forced=True, nested=False, stack=True) is FINE
    assert STANDARD.for_flow(forced=False, nested=False, stack=True) is STANDARD
    quality = FINE.for_flow(forced=False, nested=False, stack=True)
    assert quality.count_air_steps and quality.accelerate_stack
    assert quality.couple_tol_k == 0.001 and quality.settle_floor_k == 0.01
    assert not quality.settle_share
    predictor = StackPreview(fine=True)
    for step, t in enumerate([30., 36., 40., 42., 43.], start=1):
        current = _case(t)
        assert predictor.apply(current, step, 25)
        assert current.tfix[1] == t
    predicted = _case(43.5)
    assert not predictor.apply(predicted, 6, 20)
    assert predicted.tfix[1] == predicted.sides[5].t[0] == 44.
    for step in range(7, 27):
        case = _case(31.0 + step)
        assert predictor.apply(case, step, 26 - step) == (step == 26)
        assert case.tfix[1] == case.sides[5].t[0] == 31.0 + step


@pytest.mark.parametrize(("last", "top", "left", "expected"),
                         [(47.9, 47.9, 100, 71.9),  # 24 K cap
                          (47.9, 47.9, 19, 47.9),   # no time to verify
                          (48.1, 48.1, 100, 48.1),  # warming faster
                          (47.5, 45., 100, 47.5),   # different trends
                          (41., 41., 100, 41.)])    # cooling
def test_fine_extrapolates_only_consistent_decaying_trends(last, top, left, expected):
    predictor = StackPreview(fine=True)
    for step, t in enumerate([22., 28., 34., 40., 44.], start=1):
        predictor.apply(_case(t), step, 100)
    current = _case(last)
    current.sides[5].t[0] = top
    assert predictor.apply(current, 6, left) == (expected == last)
    assert current.tfix[1] == pytest.approx(expected)
    if expected != last:
        assert predictor.restore(current)
        assert current.tfix[1] == last and current.sides[5].t[0] == top


def test_fine_counts_steps_left_after_early_air_convergence(monkeypatch):
    from fyta.analysis import run_analysis
    from fyta.cfd import fv3d
    from tests.test_cfd_gpu_fallback import _vented

    actual = fv3d.solve
    allowances = []

    def six_steps(*args, max_iter, **kwargs):
        allowances.append(max_iter)
        return actual(*args, max_iter=min(6, max_iter), **kwargs)

    board, shapes, settings, parts = _vented(max_its=53)
    settings.air_device = "cpu"
    settings.air_quality = "fine"
    monkeypatch.setattr(fv3d, "solve", six_steps)
    a = run_analysis(board, shapes, None, settings=settings, part_setups=parts)
    assert allowances == [25, 25, 25, 25, 25, 23, 17, 11, 5]
    assert a.air.air_iterations == 53 and a.air.stopped == "limit"
    assert a.result.converged and a.air_unsettled


def test_stack_cold_and_warm_finish_with_full_board_solves():
    from fyta.analysis import run_analysis
    from tests.test_cfd_gpu_fallback import _vented

    board, shapes, settings, parts = _vented(max_its=96)
    settings.air_device = "cpu"
    settings.air_quality = "draft"
    settings.air_fine_mm = 2.0
    start = None
    for warm in (False, True):
        said = []
        a = run_analysis(board, shapes, None, settings=settings, part_setups=parts,
                         detail=said.append, air_start=start)
        assert a.air is not None and a.air.board_cells > 0
        assert a.air.quality == "draft" and a.air.air_iterations <= 96
        assert any("estimating intermediate" in s for s in said) == (not warm)
        assert a.result.converged and a.result.routes_w
        assert not a.result.info.get("preview") and abs(a.result.balance_error_w) < 1e-6
        start = a.air
