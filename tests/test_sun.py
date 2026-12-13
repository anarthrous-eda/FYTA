"""Heat coming in: the sun on the board or its box, a face's own surroundings
(sky over the top, ground under the bottom) and a hot object in view."""
from __future__ import annotations

import numpy as np
import pytest
import shapely

from fyta.enclosure import box_air
from fyta.settings import ThermalSettings
from fyta.thermal import materials as mt
from fyta.thermal.convection import KELVIN, SIGMA_SB
from tests.test_fem_closed_form import _sheet_model, _uniform_heat
from tests.test_gui import _no_real_dialogs, design, qapp, window  # noqa: F401, F811 - fixtures

# --- settings -----------------------------------------------------------------------


def test_face_surroundings_and_hot_object():
    st = ThermalSettings(ambient_c=25.0)
    assert st.face_surround_c("top") == st.face_surround_c("bottom") == 25.0
    st = ThermalSettings(ambient_c=25.0, surround_same=False, surround_c=5.0,
                         surround_split=True, surround_bottom_c=40.0)
    assert st.face_surround_c("top") == 5.0
    assert st.face_surround_c("bottom") == 40.0
    # Split only counts with surroundings of their own.
    st.surround_same = True
    assert st.face_surround_c("bottom") == 25.0
    # A hot object over half the top's view: the fourth-power mean.
    st = ThermalSettings(ambient_c=25.0, hot_object=True, hot_object_c=200.0,
                         hot_view_top=0.5, hot_view_bottom=0.0)
    t4 = 0.5 * (200 + KELVIN) ** 4 + 0.5 * (25 + KELVIN) ** 4
    assert st.face_surround_c("top") == pytest.approx(t4 ** 0.25 - KELVIN)
    assert st.face_surround_c("bottom") == 25.0
    st.hot_view_top = 1.0
    assert st.face_surround_c("top") == pytest.approx(200.0)


def test_sun_settings_round_trip_and_cleaning():
    st = ThermalSettings(sun=True, sun_top_w_m2=800.0, hot_object=True, hot_view_top=0.3)
    back = ThermalSettings.from_dict(st.to_dict())
    assert back == st
    bad = ThermalSettings.from_dict({"hot_view_top": 3.0, "solar_absorptivity": -1,
                                     "sun_top_w_m2": -5.0, "box_sun_side_w_m2": float("nan")})
    assert bad.hot_view_top == 1.0 and bad.solar_absorptivity == 0.0
    assert bad.sun_top_w_m2 == 0.0 and bad.box_sun_side_w_m2 == 0.0
    # Defaults: the sun off, peak MIL-STD-810 sun when it is on.
    d = ThermalSettings()
    assert not d.sun and d.sun_top_w_m2 == mt.SUN_PEAK_W_M2
    assert d.sun_w_m2("top") == 0.0
    # In a box the board is shaded.
    assert ThermalSettings(sun=True, enclosure=True).sun_w_m2("top") == 0.0
    assert ThermalSettings(sun=True).sun_w_m2("top") == mt.SUN_PEAK_W_M2
    lines = " ".join(ThermalSettings(sun=True, hot_object=True).assumptions())
    assert "Sun on the board" in lines and "fills" in lines


def test_solar_absorptivities_are_sourced():
    table = mt.solar_absorptivities()
    for name in (mt.DEFAULT_SOLAR_BOARD, mt.DEFAULT_SOLAR_PACKAGE, mt.DEFAULT_SOLAR_BOX):
        assert name in table
    for e in table.values():
        assert 0 < e.value <= 1 and e.source and e.assumption


# --- the board model -----------------------------------------------------------------


def test_sun_on_a_plate_at_fixed_h():
    """No power, sun on the top only, both faces at fixed h, no radiation:
    the thin copper plate rises by alpha G / (h_top + h_bot), exactly."""
    plate = shapely.box(0, 0, 50, 50)
    m = _sheet_model(plate, h_top=7.0, h_bot=4.0, max_area=4.0)
    m.top.sun_w_m2 = 0.85 * 1000.0
    r = m.solve(25.0)
    assert np.allclose(r.t_nodes - 25.0, 850.0 / 11.0, rtol=1e-9)
    assert r.sun_w == pytest.approx(850.0 * 2.5e-3, rel=1e-9)
    assert r.routes_w["sun absorbed"] == pytest.approx(-r.sun_w)
    assert r.power_in_w == 0.0
    assert abs(r.balance_error_w) < 1e-9


def test_sun_adds_to_the_power():
    plate = shapely.box(0, 0, 50, 50)
    m = _sheet_model(plate, h_top=10.0, h_bot=10.0, max_area=4.0)
    _uniform_heat(m, 0, 1.0)
    m.top.sun_w_m2 = 400.0
    r = m.solve(25.0)
    expect = (1.0 + 400.0 * 2.5e-3) / (20.0 * 2.5e-3)
    assert np.allclose(r.t_nodes - 25.0, expect, rtol=1e-9)
    assert abs(r.balance_error_w) < 1e-9


def test_each_face_radiates_to_its_own_surroundings():
    """A near-isothermal plate, no power, fixed h and radiation: top to a
    cold sky, bottom to warm ground. At the answer the net heat is zero:
    sum over faces of h (T - T_amb) + eps sigma (T^4 - T_sur^4) = 0."""
    plate = shapely.box(0, 0, 60, 60)
    m = _sheet_model(plate, t_cu=2.0, h_top=5.0, h_bot=3.0, max_area=25.0,
                     radiation=True)
    m.top.emissivity = m.bottom.emissivity = 0.9
    m.top.t_surround_c, m.bottom.t_surround_c = -10.0, 45.0
    r = m.solve(25.0, tol_k=1e-7)
    assert r.converged
    t = float(r.t_nodes.mean())
    tk = t + KELVIN

    def net(face_h, t_sur):
        return face_h * (t - 25.0) + 0.9 * SIGMA_SB * (tk ** 4 - (t_sur + KELVIN) ** 4)
    assert abs(net(5.0, -10.0) + net(3.0, 45.0)) < 1e-4
    assert r.surround_faces_c == {"top": -10.0, "bottom": 45.0}
    # The sky is further below the air than the ground is above it: the
    # plate ends up below the air, warmed by the ground and the air.
    assert 0.0 < t < 25.0
    assert r.routes_w["bottom radiation"] < 0 < r.routes_w["top radiation"]
    assert abs(r.balance_error_w) < 1e-6


# --- the box -------------------------------------------------------------------------


def test_sun_heats_a_box_with_nothing_inside():
    st = ThermalSettings(enclosure=True, ambient_c=25.0, sun=True,
                         box_sun_lid_w_m2=1000.0, box_absorptivity=0.9)
    assert st.box_sun_w() == pytest.approx(0.9 * 1000.0 * 0.2 * 0.15)
    b = box_air(st, 0.0)
    assert b.sun_w == pytest.approx(27.0)
    # Sealed, nothing inside: the air settles at the walls' temperature.
    assert abs(b.walls_w) < 1e-6
    assert b.t_air_c == pytest.approx(b.t_wall_in_c, abs=1e-3)
    assert b.t_wall_out_c == pytest.approx(b.t_wall_in_c, abs=1e-3)
    # About 9 W/(m^2 K) outside over 0.102 m^2: some 25 K for 27 W.
    assert 15.0 < b.t_air_c - 25.0 < 40.0
    # With 5 W inside as well, hotter still; a lighter finish, cooler.
    assert box_air(st, 5.0).t_air_c > b.t_air_c
    st.box_absorptivity = 0.14
    assert box_air(st, 0.0).t_air_c < b.t_air_c


def test_box_radiates_to_its_own_surroundings():
    """The old model drove the walls' radiation to the surroundings by the
    room's temperature: warm surroundings now heat the box, a cold sky cools
    it below the room."""
    warm = ThermalSettings(enclosure=True, ambient_c=25.0, surround_same=False,
                           surround_c=60.0)
    b = box_air(warm, 0.0)
    assert b.t_air_c > 30.0
    sky = ThermalSettings(enclosure=True, ambient_c=25.0, surround_same=False,
                          surround_c=-20.0, surround_split=True, surround_bottom_c=25.0)
    assert box_air(sky, 0.0).t_air_c < 25.0
    # A balance at 5 W: what the walls and vents carry is the power.
    hot = box_air(warm, 5.0, vent_m3_h=10.0)
    assert hot.walls_w + hot.vents_w == pytest.approx(5.0, rel=1e-4)


# --- the whole analysis, on the KiCad internal test design ----------------------------------


@pytest.fixture(scope="module")
def internal_test_design():
    from fyta.board import load_board
    from fyta.copper import build_copper
    from tests.conftest import KICAD_INTERNAL_TEST_DESIGN
    board = load_board(KICAD_INTERNAL_TEST_DESIGN, use_cache=False)
    return board, build_copper(board).shapes


def _run(internal_test_design, **ts):
    from fyta.analysis import run_analysis
    board, shapes = internal_test_design
    settings = ThermalSettings.from_dict({"mesh_max_area_mm2": 4.0, **ts})
    return run_analysis(board, shapes, None, settings=settings,
                        part_setups={"U1": {"power_w": 1.0, "package": "SOT-223"}})


def test_sun_on_the_board_and_on_its_box(internal_test_design):
    base = _run(internal_test_design)
    sun = _run(internal_test_design, sun=True, sun_top_w_m2=1000.0)
    r = sun.result
    assert r.sun_w > 0
    assert r.power_in_w == pytest.approx(base.result.power_in_w)
    # The routes add up to the power dissipated, the sun counted as coming in.
    assert sum(r.routes_w.values()) == pytest.approx(r.power_in_w, abs=1e-3)
    assert r.routes_w["sun absorbed"] == pytest.approx(-r.sun_w)
    assert r.t_max_c > base.result.t_max_c + 5.0
    assert sun.to_dict()["sun_absorbed_w"] == pytest.approx(r.sun_w)
    # Board area plus part tops: no more than the board's whole top face takes.
    a_top = float(sun.model.face_areas()[0].sum()) * 1e-6
    assert r.sun_w > 0.8 * 1000.0 * a_top
    # In a box: the board is shaded, the box's walls take the sun.
    boxed = _run(internal_test_design, sun=True, enclosure=True, box_sun_lid_w_m2=1000.0)
    plain_box = _run(internal_test_design, enclosure=True)
    assert boxed.result.sun_w == 0.0
    assert boxed.box.sun_w > 0
    assert boxed.box.t_air_c > plain_box.box.t_air_c + 3.0
    assert boxed.result.t_max_c > plain_box.result.t_max_c + 3.0


def test_hot_object_and_split_surroundings_in_the_analysis(internal_test_design):
    base = _run(internal_test_design)
    hot = _run(internal_test_design, hot_object=True, hot_object_c=150.0, hot_view_top=0.5)
    assert hot.result.surround_faces_c["top"] > 100.0
    assert hot.result.surround_faces_c["bottom"] == pytest.approx(25.0)
    assert hot.result.t_max_c > base.result.t_max_c + 5.0
    night = _run(internal_test_design, surround_same=False, surround_c=-15.0, surround_split=True,
                 surround_bottom_c=20.0)
    assert night.result.surround_faces_c == {"top": -15.0, "bottom": 20.0}
    assert night.result.t_max_c < base.result.t_max_c


# --- the view factor, the command line, the Checklist --------------------------------


def test_view_factor_of_coaxial_discs():
    from fyta.thermal.view_factor import facing, parallel_discs
    # Equal discs a radius apart: (3 - sqrt 5) / 2 = 0.382 (Incropera Table 13.2).
    assert parallel_discs(1.0, 1.0, 1.0) == pytest.approx((3 - 5 ** 0.5) / 2)
    assert parallel_discs(1.0, 1.0, 1e-9) == pytest.approx(1.0, abs=1e-6)
    assert parallel_discs(1.0, 1.0, 1e6) < 1e-9
    assert facing(100.0, 100.0, 0.0) == 1.0
    # Further away, or smaller, it fills less.
    assert facing(1e4, 1e4, 100) < facing(1e4, 1e4, 50) < 1.0
    assert facing(1e4, 2500, 50) < facing(1e4, 1e4, 50)


def test_cli_sun_and_hot_object():
    from fyta.cli import build_parser
    p = build_parser()
    args = p.parse_args(["run", "x.kicad_pcb", "--sun", "peak", "--ground", "40",
                         "--hot-object", "150:0.3:0.1", "--solar-absorptivity", "0.5"])
    from fyta.cli import _apply_overrides
    from fyta.project_file import ProjectFile
    st, _setups = _apply_overrides(args, ProjectFile())
    assert st.sun and st.sun_top_w_m2 == st.box_sun_lid_w_m2 == mt.SUN_PEAK_W_M2
    assert not st.surround_same and st.surround_split
    assert st.surround_bottom_c == 40.0 and st.surround_c == st.ambient_c
    assert st.hot_object and st.hot_object_c == 150.0
    assert (st.hot_view_top, st.hot_view_bottom) == (0.3, 0.1)
    assert st.solar_absorptivity == st.box_absorptivity == 0.5
    with pytest.raises(SystemExit):
        _apply_overrides(p.parse_args(["run", "x", "--hot-object", "150:2"]), ProjectFile())
    with pytest.raises(SystemExit):
        _apply_overrides(p.parse_args(["run", "x", "--sun", "bright"]), ProjectFile())


def test_checklist_sun_gaps():
    from fyta.checklist import _sun_gaps
    assert _sun_gaps(ThermalSettings()) == []
    ids = [g.id for g in _sun_gaps(ThermalSettings(sun=True, solar_absorptivity=0.2))]
    assert ids == ["sun-steady", "sun-light-finish"]
    boxed = [g.id for g in _sun_gaps(ThermalSettings(sun=True, enclosure=True))]
    assert "sun-light-finish" in boxed            # anodised aluminium, 0.14


def test_conditions_tab_sun_and_hot_object(window):  # noqa: F811 - the fixture
    """The Conditions tab's sun, ground and hot object saved and read back,
    and the view factor worked out from the board's size."""
    from PySide6.QtCore import Qt
    w = window
    c = w.conditions_tab
    c.surround_same.setChecked(False)
    c.surround_split.setChecked(True)
    c.surround_bottom.setValue(40.0)
    c.sun.setChecked(True)
    assert c.sun_top.isEnabled() and not c.box_sun_lid.isEnabled()
    c.sun_top.setValue(900.0)
    c.solar_pick.activated.emit(c.solar_pick.findText("White paint",
                                                      Qt.MatchFlag.MatchStartsWith))
    assert c.solar_abs.value() == pytest.approx(0.3)
    c.hot_object.setChecked(True)
    c.hot_c.setValue(120.0)
    c.hot_area.setValue(1e4)
    c.hot_dist.setValue(0.0)
    c._work_out_view(c.hot_bottom)
    assert c.hot_bottom.value() == pytest.approx(1.0)
    st = ThermalSettings.from_dict(w.project.thermal_settings)
    assert st.sun and st.sun_top_w_m2 == 900.0 and st.solar_absorptivity == 0.3
    assert st.surround_split and st.surround_bottom_c == 40.0
    assert st.hot_object and st.hot_object_c == 120.0 and st.hot_view_bottom == 1.0
    c.fill()
    assert c.sun.isChecked() and c.sun_top.value() == 900.0
    c.enclosure.setChecked(True)
    assert c.box_sun_lid.isEnabled() and not c.sun_top.isEnabled()
