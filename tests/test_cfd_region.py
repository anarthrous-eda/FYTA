"""The air region (fyta.cfd.region): clearances, the box it makes, old projects."""
from __future__ import annotations

import pytest

from fyta.cfd.region import (
    INLET,
    OPENING,
    WALL,
    AirRegion,
    Envelope,
    gravity,
    region_for,
    sync_box,
)
from fyta.settings import ThermalSettings

ENV = Envelope(10.0, 20.0, 110.0, 80.0, 1.6)   # a 100 x 60 mm board, 1.6 mm thick


def test_bounds_and_size_from_clearances():
    r = AirRegion((5, 6, 7, 8, 20, 10))
    lo, hi = r.bounds(ENV)
    assert lo == pytest.approx((5.0, 13.0, -11.6))
    assert hi == pytest.approx((116.0, 88.0, 20.0))
    assert r.size(ENV) == pytest.approx((111.0, 75.0, 31.6))


def test_box_outside_flat_and_vertical():
    r = AirRegion((5, 5, 5, 5, 20, 10))
    # flat: length along x, width along y, height along the normal; 2 mm walls
    assert r.box_outside_mm(ENV, 2.0, "horizontal") == pytest.approx((114.0, 74.0, 35.6))
    # vertical: the board's y is up
    assert r.box_outside_mm(ENV, 2.0, "vertical") == pytest.approx((114.0, 35.6, 74.0))


def test_from_box_centres_the_board_and_uses_the_standoff():
    s = ThermalSettings(enclosure=True, box_l_mm=124.0, box_w_mm=84.0, box_h_mm=34.0,
                        box_wall_mm=2.0, box_standoff_mm=6.0)
    r = AirRegion.from_box(s, ENV)
    assert r.clear_mm == pytest.approx((10.0, 10.0, 10.0, 10.0, 30.0 - 1.6 - 6.0, 6.0))
    assert r.faces == (WALL,) * 6
    # and back again: the same box
    assert r.box_outside_mm(ENV, 2.0, "horizontal") == pytest.approx((124.0, 84.0, 34.0))


def test_from_box_without_standoff_puts_the_board_halfway_up():
    s = ThermalSettings(enclosure=True, box_l_mm=104.0, box_w_mm=64.0, box_h_mm=34.0,
                        box_wall_mm=2.0)
    r = AirRegion.from_box(s, ENV)
    assert r.clear("above") == pytest.approx((30.0 - 1.6) / 2)
    assert r.clear("below") == pytest.approx((30.0 - 1.6) / 2)


def test_from_box_vertical_board_stands_along_the_height():
    s = ThermalSettings(enclosure=True, orientation="vertical", box_l_mm=124.0,
                        box_w_mm=34.0, box_h_mm=84.0, box_wall_mm=2.0, box_standoff_mm=6.0)
    r = AirRegion.from_box(s, ENV)
    assert r.clear_mm == pytest.approx((10.0, 10.0, 10.0, 10.0, 30.0 - 1.6 - 6.0, 6.0))
    assert r.box_outside_mm(ENV, 2.0, "vertical") == pytest.approx((124.0, 34.0, 84.0))


def test_from_box_too_small_gives_no_negative_gap():
    s = ThermalSettings(enclosure=True, box_l_mm=50.0, box_w_mm=50.0, box_h_mm=5.0)
    r = AirRegion.from_box(s, ENV)
    assert min(r.clear_mm) >= 0.0


def test_region_for_prefers_the_saved_region_and_reads_bad_values_safely():
    s = ThermalSettings()
    assert region_for(s, ENV).faces == (OPENING,) * 6          # open air by default
    s.enclosure = True
    assert region_for(s, ENV).faces == (WALL,) * 6
    s.air_region = {"clear_mm": {"left": 3.0, "right": "bad", "above": -4},
                    "faces": {"left": INLET, "back": "nonsense"}}
    r = region_for(s, ENV)
    assert r.clear("left") == 3.0
    assert r.clear("right") == AirRegion.from_box(s, ENV).clear("right")
    assert r.clear("above") == AirRegion.from_box(s, ENV).clear("above")
    assert r.face("left") == INLET and r.face("back") == WALL


def test_sync_box_writes_the_box_the_correlations_read():
    s = ThermalSettings(enclosure=True, box_wall_mm=1.5)
    r = AirRegion((5, 5, 5, 5, 20, 4))
    sync_box(s, r, ENV)
    assert (s.box_l_mm, s.box_w_mm, s.box_h_mm) == pytest.approx((113.0, 73.0, 28.6))
    assert s.box_standoff_mm == 4.0
    # the saved region survives a save and load
    s2 = ThermalSettings.from_dict(s.to_dict())
    assert region_for(s2, ENV) == r


def test_with_size_keeps_the_clearances_ratio():
    r = AirRegion((10, 30, 5, 5, 20, 10))
    r2 = r.with_size(ENV, 0, 180.0)            # 80 mm free along x, 1:3
    assert r2.clear("left") == pytest.approx(20.0)
    assert r2.clear("right") == pytest.approx(60.0)
    assert r2.size(ENV)[0] == pytest.approx(180.0)


def test_open_air_defaults_scale_with_the_board():
    r = AirRegion.open_air(ENV)
    assert r.clear("left") == pytest.approx(50.0)                 # half the 100 mm side
    assert r.clear("above") == pytest.approx(100.0)               # the plume rises
    assert r.clear("below") == pytest.approx(50.0)
    tiny = AirRegion.open_air(Envelope(0, 0, 4, 4, 0.8))
    assert min(tiny.clear_mm) >= 5.0


def test_gravity():
    assert gravity("horizontal") == (0.0, 0.0, -1.0)
    assert gravity("vertical") == (0.0, -1.0, 0.0)
