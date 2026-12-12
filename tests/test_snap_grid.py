"""The editor's snap grid (fyta.viewer.snap_grid): grid points from the board
origin, whole-step moves, the spacings offered, and the drawn grid's
coarser multiples (fyta.viewer.fypa_copies.gl_mesh_viewer.grid_multiple)."""
from __future__ import annotations

import math

import pytest

from fyta import display_units as du
from fyta.viewer import snap_grid as sg
from fyta.viewer.fypa_copies.gl_mesh_viewer import grid_multiple


def test_snap_to_points_from_the_origin():
    g = sg.SnapGrid(1.0)
    assert g.snap(12.4, -3.6) == (12.0, -4.0)
    assert g.snap(-0.4, 0.4) == (0.0, 0.0)
    assert math.copysign(1.0, g.snap(-0.4, 0.0)[0]) == 1.0          # no -0.0
    g = sg.SnapGrid(0.1)
    assert g.snap(0.29, 0.31) == (0.3, 0.3)                         # no float noise
    g = sg.SnapGrid(1.27)                                           # 50 mil
    assert g.snap(2.6, -1.3) == pytest.approx((2.54, -1.27))
    g = sg.SnapGrid(2.0, origin=(0.5, 0.0))
    assert g.snap(1.4, 1.2) == (0.5, 2.0)


def test_moves_in_whole_steps():
    g = sg.SnapGrid(0.5)
    assert g.snap_step(0.74, -0.76) == (0.5, -1.0)
    assert g.snap_step(0.2, 0.2) == (0.0, 0.0)


def test_spacings_taken_and_offered():
    assert sg.valid_pitch(sg.MIN_PITCH_MM) and sg.valid_pitch(sg.MAX_PITCH_MM)
    assert not sg.valid_pitch(0.0) and not sg.valid_pitch(-1.0)
    assert not sg.valid_pitch(sg.MAX_PITCH_MM * 2) and not sg.valid_pitch(float("nan"))
    with du.using(distance=du.METRIC):
        assert sg.presets_mm() == list(sg.METRIC_PRESETS_MM)
        assert 1.0 in sg.presets_mm()
        assert sg.describe_pitch(0.25) == "0.25 mm"
    with du.using(distance=du.IMPERIAL):
        assert sg.presets_mm() == pytest.approx([0.127, 0.254, 0.635, 1.27, 2.54])
        assert sg.describe_pitch(1.27) == "50 mil"


def test_drawn_grid_is_a_multiple_of_the_spacing():
    assert grid_multiple(1.0, 0.5) == 1.0
    assert grid_multiple(1.0, 3.0) == 5.0
    assert grid_multiple(1.0, 7.0) == 10.0
    assert grid_multiple(1.0, 11.0) == 50.0
    assert grid_multiple(0.25, 1.0) == 1.25
    assert grid_multiple(1.27, 20.0) == pytest.approx(63.5)          # 2500 mil


def test_settings_file_checks_the_spacing():
    from fyta.viewer.settings_file import _grid_pitch
    assert _grid_pitch(0.5) == 0.5 and _grid_pitch(2) == 2.0
    for bad in (0, -1.0, 1000.0, "1", True, None):
        with pytest.raises(ValueError):
            _grid_pitch(bad)
