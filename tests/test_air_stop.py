"""Where a solved-air run may stop, and the trend it may follow to get there."""
from __future__ import annotations

import numpy as np
import pytest

from fyta.cfd.coupling import (
    MEAN_WINDOWS,
    SLOW_RATIO,
    WANDER_STRETCH,
    Trend,
    mean_doubt,
    remaining_change,
    room_for_mean,
    slowest_ratio,
    slowest_seen,
    stop_test,
    wandering,
)


def _fall(n, ratio, start=10.0, level=100.0):
    """Readings rising to *level*, the distance left falling by *ratio*."""
    return [np.array([level - start * ratio ** e, 60.0]) for e in range(n)]


def test_a_steady_fall_gives_the_change_still_to_come():
    for ratio in (0.6, 0.8, 0.95):
        track = _fall(12, ratio)
        left = 10.0 * ratio ** 11
        assert remaining_change(track)[0] == pytest.approx(left, rel=0.02)
        assert remaining_change(track)[1] == 0.0      # a reading that never moved
    # Eight exchanges to judge a fall, five where the run is known to be steady.
    assert np.isinf(remaining_change(_fall(7, 0.8))[0])
    assert np.isfinite(remaining_change(_fall(5, 0.8), least=5)[0])
    assert np.isinf(remaining_change(_fall(4, 0.8), least=5)).all()


def test_a_little_noise_does_not_upset_the_estimate():
    rng = np.random.default_rng(4)
    track = [row + rng.normal(0, 2e-3, 2) for row in _fall(12, 0.8)]
    assert remaining_change(track)[0] == pytest.approx(10.0 * 0.8 ** 11, rel=0.25)


def test_steps_that_do_not_shrink_are_only_small_when_they_are_rounding():
    drifting = [np.array([50.0 + 0.05 * e]) for e in range(8)]
    assert remaining_change(drifting)[0] > 0.2
    assert remaining_change(drifting, 0.97)[0] > remaining_change(drifting)[0]
    rounding = [np.array([50.0 + 1e-5 * e]) for e in range(8)]
    assert remaining_change(rounding)[0] < 1e-3


def test_a_wandering_reading_is_as_far_out_as_it_ranges():
    wander = [np.array([50.0 + 0.01 * (-1) ** e + (0.04 if e == 4 else 0.0)]) for e in range(12)]
    assert remaining_change(wander)[0] == pytest.approx(2 * np.std(wander[-8:], ddof=1))
    assert remaining_change(wander)[0] > np.ptp(np.asarray(wander[-5:]))
    # Too few exchanges to tell a wander from a slow fall or an excursion.
    assert np.isinf(remaining_change(wander[:11])[0])


def test_a_quiet_excursion_is_not_taken_for_a_settled_reading():
    """A plume leaves its level by 0.3 K, sits there quietly, and will come
    back. Eight quiet exchanges are not enough to tell."""
    level = [0.0, 0.0, 0.0, -0.1, -0.2, -0.3, -0.31, -0.3, -0.31, -0.3, -0.31, -0.3]
    track = [np.array([60.0 + v + 0.002 * (-1) ** e]) for e, v in enumerate(level)]
    assert 2 * np.std(np.asarray(track[-8:])[:, 0], ddof=1) < 0.15
    assert remaining_change(track)[0] > 0.2
    assert stop_test(track, [], 25.0, 0.0, 0.1) is None


def test_a_slow_fall_hidden_under_the_wander_is_still_counted():
    ratio = 0.97
    track = [np.array([50.0 - 0.6 * ratio ** e + 0.02 * (-1) ** e]) for e in range(40)]
    left = 0.6 * ratio ** 39
    assert np.ptp(np.asarray(track[-5:])) < 0.1 < left
    assert remaining_change(track, ratio)[0] > 0.8 * left
    assert stop_test(track, [0.5 * ratio ** e for e in range(40)], 25.0, 0.0, 0.1) is None


def test_a_known_slow_fall_outlasts_the_quick_steps_after_an_extrapolation():
    """The air catches up in a few exchanges. The fall under it goes on."""
    slow = 0.99
    track = [np.array([120.0 - 0.5 * slow ** e - 0.3 * 0.5 ** e]) for e in range(9)]
    left = 0.5 * slow ** 8
    assert remaining_change(track)[0] < 0.2 * left
    assert remaining_change(track, slow=slow)[0] > 0.9 * left
    assert stop_test(track, [], 25.0, 0.0, 0.1) == 0
    assert stop_test(track, [], 25.0, 0.0, 0.1, slow=slow) is None


def test_a_wander_is_a_turn_back_over_more_than_the_allowance():
    rng = np.random.default_rng(5)
    long = [np.array([52.0 + rng.normal(0, 0.15), 60.0]) for _ in range(40)]
    seen = [wandering(long[e:e + 8], 25.0, 0.0, 0.1) for e in range(32)]
    # Not every eight exchanges of a wake turn three times. Most do.
    assert sum(seen) > 16
    assert not any(wandering(long[e:e + 8], 25.0, 0.0, 0.25) for e in range(32))
    wake = long[seen.index(True):][:8]
    assert not wandering(wake[:7], 25.0, 0.0, 0.1)
    assert not wandering(wake, 25.0, 0.0, 1.0)
    assert not wandering([np.array([52.0 + 0.01 * (-1) ** e]) for e in range(8)], 25.0, 0.0, 0.1)
    assert not wandering(_fall(8, 0.8), 25.0, 0.0, 0.1)
    # A fall that turns back once is still a fall, however far it has to go.
    blip = _fall(8, 0.8)
    blip[4] = blip[4] + np.array([-0.5, 0.0])
    assert not wandering(blip, 25.0, 0.0, 0.1)
    # A wake on top of a slow fall is a wake.
    assert wandering([row + w - 52.0 for row, w in zip(_fall(8, 0.9, start=0.3), wake,
                                                         strict=True)], 25.0, 0.0, 0.1)


def test_small_late_moves_cannot_show_a_slower_ratio_than_the_large_ones():
    trend = Trend(0.1)
    rise = np.zeros(3)
    for exchange in range(1, 4):
        rise = 40.0 + 0.9 * (rise - 40.0)
        ahead = trend.next(exchange, _boundary(rise))
    assert ahead is not None and trend.slow == pytest.approx(0.9)
    # Long after: the air beside the board creeps by nearly equal small steps.
    trend._last = 0
    rise = ahead[1]
    for exchange in range(10, 14):
        rise = rise + 0.01 * 0.995 ** exchange
        ahead = trend.next(exchange, _boundary(rise))
        if ahead is not None:
            # Nine moves at the ratio first seen, not the 199 these suggest.
            assert np.max(np.abs(ahead[1] - rise)) == pytest.approx(9 * 0.01 * 0.995 ** exchange,
                                                                    rel=0.05)
    assert trend.slow == pytest.approx(0.9)


def test_exchanges_are_only_stretched_with_room_left_for_a_mean():
    """A run near its iteration limit keeps its short exchanges: stretched,
    it would stop with the board behind its air and still have no mean
    (tests/test_cfd_coupling.py, test_solved_air_runs_and_balances)."""
    need = MEAN_WINDOWS[0] * WANDER_STRETCH * 25
    assert room_for_mean(need, 25)
    assert not room_for_mean(need - 1, 25)
    assert not room_for_mean(400 - 8 * 25, 25)      # that test's run, after 8 exchanges
    assert room_for_mean(3000 - 8 * 25, 25)         # the same at the default limit


def test_the_slowest_ratio_comes_from_the_changes_that_fell():
    assert slowest_ratio([2.0 * 0.95 ** e for e in range(20)]) == pytest.approx(0.95)
    assert slowest_ratio([1.0, 0.5, 0.25, 0.12, 0.06]) == SLOW_RATIO
    assert slowest_ratio([0.5, 0.7, 0.4, 0.6, 0.5, 0.8]) == SLOW_RATIO
    assert slowest_ratio([1.0 - 1e-6 * e for e in range(8)]) == 0.999
    assert slowest_seen([0.008 * 0.99 ** e for e in range(8)]) == 0.0
    assert slowest_ratio([]) == SLOW_RATIO
    assert slowest_seen([]) == 0.0 and slowest_seen([1.0, 0.5, 0.25, 0.125]) == pytest.approx(0.5)


def test_a_fall_is_no_quicker_than_the_run_has_shown():
    """Quick modes die first. The last steps can look quicker than what is left."""
    track = [np.array([100.0 - 2.0 * 0.9 ** e - 3.0 * 0.5 ** e]) for e in range(12)]
    history = [0.4 * 0.9 ** e for e in range(12)]
    left = 2.0 * 0.9 ** 11
    assert remaining_change(track)[0] < left
    plain = next(e for e in range(8, 60) if stop_test(
        [np.array([100.0 - 2.0 * 0.9 ** k - 3.0 * 0.5 ** k]) for k in range(e)], [], 25.0, 0.0,
        0.1) == 0)
    known = next(e for e in range(8, 60) if stop_test(
        [np.array([100.0 - 2.0 * 0.9 ** k - 3.0 * 0.5 ** k]) for k in range(e)],
        [0.4 * 0.9 ** k for k in range(e)], 25.0, 0.0, 0.1) == 0)
    assert known >= plain and 2.0 * 0.9 ** (known - 1) <= 0.1
    assert stop_test(track, history, 25.0, 0.0, 0.1) is None


def test_the_doubt_of_a_mean_sees_drift_a_shift_and_scatter():
    rng = np.random.default_rng(7)
    noise = rng.normal(0, 0.2, (16, 1))
    steady = mean_doubt(50.0 + noise)[0]
    # Four batches agreed by chance here. Every exchange still counts.
    assert 2 * 0.2 / 4 * 0.6 < steady < 0.3
    assert mean_doubt(50.0 + 0.01 * noise)[0] < 0.01
    assert np.isinf(mean_doubt(50.0 + 0.1 * np.arange(16.0)[:, None])[0])
    shifted = 50.0 + 0.02 * noise + np.where(np.arange(16) < 8, 0.0, 0.4)[:, None]
    assert mean_doubt(shifted)[0] >= 0.35


def test_a_fall_stops_once_what_is_left_is_inside_the_allowance():
    for ratio in (0.7, 0.8, 0.9):
        track = _fall(80, ratio)
        history = [10.0 * ratio ** e for e in range(80)]
        stop = next(e for e in range(1, 81) if stop_test(track[:e], history[:e], 25.0, 0.0, 0.1)
                    is not None)
        assert stop_test(track[:stop], history[:stop], 25.0, 0.0, 0.1) == 0
        left = 10.0 * ratio ** (stop - 1)
        assert 0.04 < left <= 0.1
    # A share of the rise allows more on a hot reading.
    hot = next(e for e in range(1, 81) if stop_test(_fall(e, 0.8), [], 25.0, 0.01, 0.1) == 0)
    cold = next(e for e in range(1, 81) if stop_test(_fall(e, 0.8), [], 25.0, 0.0, 0.1) == 0)
    assert 8 <= hot < cold
    quick = _fall(12, 0.3)
    assert stop_test(quick[:7], [], 25.0, 0.0, 0.1) is None
    assert stop_test(quick[:7], [], 25.0, 0.0, 0.1, least=5) == 0


def test_a_slow_fall_does_not_stop_on_a_small_step():
    """The step is under 0.05 K long before the answer is within 0.2 K."""
    ratio = 0.95
    track = _fall(200, ratio, start=40.0)
    history = [2.0 * ratio ** e for e in range(200)]
    stops = [e for e in range(1, 201) if stop_test(track[:e], history[:e], 25.0, 0.0, 0.1)
             is not None]
    first = stops[0]
    assert 40.0 * ratio ** (first - 1) <= 0.1
    small_step = next(e for e in range(200) if 40.0 * ratio ** e * (1 - ratio) < 0.05)
    assert small_step < first - 20


def test_a_wake_that_never_settles_stops_on_a_trustworthy_mean():
    for seed in range(20):
        rng = np.random.default_rng(seed)
        level = 52.0 - 4.0 * 0.5 ** np.arange(130)
        track = [np.array([t + rng.normal(0, 0.15), 60.0]) for t in level]
        history = [max(4.0 * 0.5 ** e, 0.6) for e in range(130)]
        found = ((e, stop_test(track[max(0, e - MEAN_WINDOWS[-1]):e], history[:e], 25.0, 0.0,
                               0.1)) for e in range(1, len(track) + 1))
        stop, window = next((e, w) for e, w in found if w is not None)
        # Never on one exchange of a wake that ranges over half a kelvin.
        assert window in MEAN_WINDOWS and stop >= MEAN_WINDOWS[0]
        assert abs(np.mean(track[stop - window:stop], axis=0)[0] - 52.0) < 0.15
    # A run not judged a wake never stops on a mean.
    assert all(stop_test(track[max(0, e - MEAN_WINDOWS[-1]):e], history[:e], 25.0, 0.0, 0.1,
                         means=False) in (None, 0) for e in range(1, len(track) + 1))
    # A quiet plume needs no mean.
    quiet = _fall(8, 0.5, start=4.0, level=52.0) + [np.array([52.0 + 0.01 * (-1) ** e, 60.0])
                                                    for e in range(20)]
    assert stop_test(quiet, [], 25.0, 0.0, 0.1) == 0


def _boundary(rise, h=10.0):
    """Both faces' coefficient and air rise, then the bodies' own."""
    return [np.full(3, h), np.array(rise, float), np.full(3, h), np.array(rise, float) * 0.5,
            np.array([2.0, rise[0], np.nan, np.nan])]


def test_the_trend_jumps_along_one_slow_mode():
    ratio, target = 0.95, np.array([40.0, 30.0, 20.0])
    trend = Trend(0.1)
    rise = np.zeros(3)
    jumped = []
    for exchange in range(1, 60):
        rise = target + ratio * (rise - target)          # a plain exchange
        ahead = trend.next(exchange, _boundary(rise))
        if ahead is not None:
            jumped.append(exchange)
            rise = ahead[1]
            assert np.all(ahead[0] >= 0) and np.isnan(ahead[4][2:]).all()
            np.testing.assert_allclose(ahead[3], 0.5 * ahead[1])
        if np.max(np.abs(rise - target)) < 0.1:
            break
    plain = int(np.ceil(np.log(0.1 / 40.0) / np.log(ratio)))
    assert jumped and jumped[0] >= 3 and exchange < plain // 4
    assert all(b - a >= Trend.GAP for a, b in zip(jumped, jumped[1:], strict=False))


def test_the_trend_leaves_a_wandering_or_settled_boundary_alone():
    rng = np.random.default_rng(2)
    trend = Trend(0.1)
    for exchange in range(1, 30):
        assert trend.next(exchange, _boundary(20.0 + rng.normal(0, 0.5, 3))) is None
    trend = Trend(0.1)
    for exchange in range(1, 30):
        # Still falling, by less than is worth an extrapolation.
        assert trend.next(exchange, _boundary(20.0 - 0.01 * 0.9 ** exchange * np.ones(3))) is None
    trend = Trend(0.1)
    trend.off = True
    for exchange in range(1, 30):
        assert trend.next(exchange, _boundary(40.0 - 40.0 * 0.95 ** exchange * np.ones(3))) is None


def test_the_trend_never_asks_for_more_than_its_caps_and_says_when_one_held():
    trend = Trend(0.1)
    target = 400.0
    rise = np.zeros(3)
    for exchange in range(1, 8):
        rise = target + 0.99 * (rise - target)
        ahead = trend.next(exchange, _boundary(rise))
        if ahead is not None:
            assert np.max(np.abs(ahead[1] - rise)) <= Trend.JUMP_K + 1e-9
            assert trend.slow == pytest.approx(0.99, abs=1e-6)
            rise = ahead[1]
    assert trend.slow > 0
    # A whole extrapolation lands on the answer and remembers the ratio.
    trend = Trend(0.1)
    rise = np.zeros(3)
    for exchange in range(1, 5):
        rise = 10.0 + 0.8 * (rise - 10.0)
        if (ahead := trend.next(exchange, _boundary(rise))) is not None:
            np.testing.assert_allclose(ahead[1], 10.0, atol=1e-9)
            assert trend.slow == pytest.approx(0.8)
            break
    else:
        raise AssertionError("no extrapolation")


def test_standard_stops_on_what_remains_and_other_levels_keep_their_tests():
    from fyta.cfd.quality import DRAFT, FINE, STANDARD
    assert STANDARD.estimates and STANDARD.follow_trend and STANDARD.thin_pressure
    assert STANDARD.remaining_floor_k == 0.1 and STANDARD.remaining_share == 0.00125
    for level in (DRAFT, FINE, FINE.for_flow(nested=False, forced=False, stack=True)):
        assert not level.estimates and not level.follow_trend
