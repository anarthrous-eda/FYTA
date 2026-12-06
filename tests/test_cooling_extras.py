"""Enclosures, fans, mixing and wakes in the air, shared heatsinks, the sink
and interface libraries, and sinks read from STEP models."""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest
import shapely

from fyta import heatsinks as hsm
from fyta.enclosure import box_air, box_fit
from fyta.fans import fan_pressure, operating_point, system_pressure
from fyta.heatsinks import Heatsink
from fyta.settings import ThermalSettings
from fyta.thermal.build import WAKE_DECAY_H, WAKE_RECIRC_H, wake_factors
from fyta.thermal.fem import H_FIXED, AirStream, Face, SinkLink, SinkNode
from tests.test_heatsinks import _heat_patch, _plate

# --- fans ---------------------------------------------------------------------------


def test_operating_point_matches_the_algebra():
    """A straight curve P = 100 (1 - Q / 50) against dP = 25 (Q / 25)^2:
    100 - 2 Q = 0.04 Q^2, Q = (-2 + sqrt(20)) / 0.08 = 30.90 m^3/h."""
    curve = [[0.0, 100.0], [50.0, 0.0]]
    op = operating_point(curve, 25.0, 25.0)
    assert op is not None
    assert op.flow_m3_h == pytest.approx((-2 + math.sqrt(20)) / 0.08, rel=1e-6)
    assert op.pressure_pa == pytest.approx(fan_pressure(curve, op.flow_m3_h), rel=1e-6)
    assert system_pressure(50.0, 25.0, 25.0) == pytest.approx(100.0)
    assert operating_point([[0, 10]], 1, 1) is None
    # A tighter system moves the point down the curve.
    assert operating_point(curve, 100.0, 25.0).flow_m3_h < op.flow_m3_h


def test_fan_sets_the_air_speed():
    st = ThermalSettings(h_mode="forced", air_input="fan", fan_curve=[[0, 100], [50, 0]],
                         system_dp_pa=25.0, system_flow_m3_h=25.0, duct_width_mm=100,
                         duct_height_mm=20)
    q = (-2 + math.sqrt(20)) / 0.08
    assert st.flow_m3_h == pytest.approx(q, rel=1e-6)
    assert st.top_speed_m_s == pytest.approx(q / 3600 / (0.1 * 0.02), rel=1e-6)
    back = ThermalSettings.from_dict({**st.to_dict(), "fan_curve": [[50, 0], [0, 100], "x"]})
    assert back.fan_curve == [[0.0, 100.0], [50.0, 0.0]]


# --- the enclosure ------------------------------------------------------------------


def test_box_carries_the_power_out():
    st = ThermalSettings(enclosure=True, ambient_c=25.0)
    b = box_air(st, 5.0)
    assert b.walls_w == pytest.approx(5.0, rel=1e-4)
    assert 25.0 < b.t_wall_out_c < b.t_wall_in_c < b.t_air_c
    # Roughly 9 W/(m^2 K) each side over 0.102 m^2: about 11 K for 5 W.
    assert 5.0 < b.t_air_c - 25.0 < 25.0
    vented = box_air(st, 5.0, vent_m3_h=20.0)
    assert vented.t_air_c < b.t_air_c
    assert vented.walls_w + vented.vents_w == pytest.approx(5.0, rel=1e-4)
    assert box_air(st, 0.0).t_air_c == 25.0


def test_box_fit():
    """The default box is 196 x 146 x 56 mm inside its 2 mm walls."""
    st = ThermalSettings(enclosure=True)
    fit = box_fit(st, (80.0, 100.0), 1.6)
    assert fit.fits and not fit.tight
    assert fit.inside_mm == pytest.approx((196.0, 146.0, 56.0))
    assert fit.needs_mm == pytest.approx((100.0, 80.0, 1.6))
    assert fit.free_mm == pytest.approx(54.4)
    assert box_fit(st, (196.0, 146.0), 1.6).fits                # to the walls
    assert not box_fit(st, (240.0, 130.0), 1.6).fits            # longer than its diagonal
    # A long thin board goes in cornerwise (the diagonal is 244 mm), a wide one does not.
    assert box_fit(st, (230.0, 10.0), 1.6).fits
    assert not box_fit(st, (230.0, 60.0), 1.6).fits
    # Its parts count: 1.6 + 50 + 5 mm is more than 56.
    assert box_fit(st, (100.0, 80.0), 1.6, top_mm=50.0, bottom_mm=4.0).fits
    assert not box_fit(st, (100.0, 80.0), 1.6, top_mm=50.0, bottom_mm=5.0).fits
    # A shallow box: 16 mm inside, 14.4 mm of air for the two faces.
    shallow = box_fit(ThermalSettings(enclosure=True, box_h_mm=20.0), (100.0, 80.0), 1.6)
    assert shallow.fits and shallow.tight and shallow.free_mm == pytest.approx(14.4)
    # Standing up, neither side goes under a 56 mm lid; under 116 mm it stands
    # along the short walls, the long way between its faces and the others.
    up = ThermalSettings(enclosure=True, orientation="vertical")
    assert not box_fit(up, (100.0, 80.0), 1.6).fits
    tall = box_fit(ThermalSettings(enclosure=True, orientation="vertical", box_h_mm=120.0),
                   (100.0, 80.0), 1.6)
    assert tall.fits and tall.free_mm == pytest.approx(196.0 - 1.6)
    # Cornerwise on its edge: it fits, with no wall square to its faces.
    slim = box_fit(ThermalSettings(enclosure=True, orientation="vertical", box_l_mm=104.0,
                                   box_w_mm=104.0, box_h_mm=120.0), (130.0, 80.0), 1.6)
    assert slim.fits and slim.free_mm is None and not slim.tight


def test_box_fit_on_a_standoff():
    """The same 56 mm deep box, the 1.6 mm board's bottom face a standoff
    from the floor: each face has its own gap."""
    def fit(standoff, **kw):
        return box_fit(ThermalSettings(enclosure=True, box_standoff_mm=standoff),
                       (100.0, 80.0), 1.6, **kw)

    assert box_fit(ThermalSettings(enclosure=True), (100.0, 80.0), 1.6).gaps_mm is None
    low = fit(5.0)                               # roomy in all, but 5 mm under it
    assert low.fits and low.tight and low.free_mm == pytest.approx(54.4)
    assert low.gaps_mm == pytest.approx((49.4, 5.0))
    assert not fit(12.0).tight
    high = fit(50.0)                             # now the lid is close
    assert high.fits and high.tight and high.gaps_mm == pytest.approx((4.4, 50.0))
    assert not fit(55.0).fits                    # 55 + 1.6 mm is over 56
    assert fit(55.0).needs_mm[2] == pytest.approx(56.6)
    # The parts under the board go in the standoff, the rest over it.
    assert fit(5.0, bottom_mm=4.0).fits and not fit(5.0, bottom_mm=6.0).fits
    assert fit(5.0, top_mm=49.0).fits and not fit(5.0, top_mm=50.0).fits
    # Standing: the standoff is from the wall behind the board.
    up = box_fit(ThermalSettings(enclosure=True, orientation="vertical", box_h_mm=120.0,
                                 box_standoff_mm=8.0), (100.0, 80.0), 1.6)
    assert up.fits and up.tight and up.gaps_mm == pytest.approx((196.0 - 1.6 - 8.0, 8.0))
    # Not given, or nonsense: none.
    for bad in (-3.0, float("nan"), float("inf")):
        assert ThermalSettings.from_dict({"box_standoff_mm": bad}).box_standoff_mm == 0.0
    st = ThermalSettings.from_dict({"enclosure": True, "box_standoff_mm": 6.0})
    assert st.box_standoff_mm == 6.0 and ThermalSettings.from_dict(st.to_dict()) == st
    assert any("6 mm off its wall" in a for a in st.assumptions())


# --- the air: mixing and wakes ------------------------------------------------------


def _stream(mix: float) -> tuple[AirStream, np.ndarray]:
    xs, ys = np.meshgrid(np.linspace(0, 100, 101), np.arange(10) + 0.5)
    s, n = xs.ravel(), ys.ravel()
    tube = n.astype(np.int64)
    return AirStream(s_mm=s, tube=tube, cap_w_k=np.full(10, 0.01), mix_mm=mix,
                     tube_w_mm=1.0), s


def test_mixing_spreads_a_plume_and_keeps_its_heat():
    st0, s = _stream(0.0)
    st1, _ = _stream(0.5)
    g = np.zeros(len(s))
    gt = np.zeros(len(s))
    hot = (st0.tube == 5) & (s < 5)            # heat goes in near the inlet, strip 5
    g[hot] = 0.01
    gt[hot] = 0.01 * 10.0
    _i0, out0 = st0.march(g, gt)
    _i1, out1 = st1.march(g, gt)
    outlet = s == 100
    a0, a1 = out0[outlet], out1[outlet]
    assert np.count_nonzero(a0 > 1e-9) == 1            # no mixing: one strip
    assert np.count_nonzero(a1 > 1e-6) > 3             # mixing: it spreads
    # The heat the air carries out is the same either way (the heat the strip
    # took in changes slightly, as it mixes away near the inlet: compare the
    # outlet with what the nodes gave).
    for out in (out0, out1):
        gave = float((g * (gt / np.maximum(g, 1e-30) - out))[hot].sum())
        assert 0.01 * out[outlet].sum() == pytest.approx(gave, rel=1e-6)


def test_wake_factors():
    outline = shapely.box(0, 0, 100, 20)
    xs, ys = np.meshgrid(np.linspace(0, 100, 201), np.linspace(0, 20, 41))
    s, n = xs.ravel(), ys.ravel()
    obstacle = shapely.box(10, 8, 12, 12)            # 2 x 4 mm, 3 mm tall
    f = wake_factors(s, n, [(obstacle, 3.0)], outline, 0.0, 0.7, 1.3)
    behind = (n == 10) & (s > 12) & (s <= 12 + WAKE_RECIRC_H * 3)
    assert np.allclose(f[behind], 0.7)
    just_after = (n == 10) & (np.isclose(s, 12 + WAKE_RECIRC_H * 3 + 0.5))
    assert f[just_after][0] == pytest.approx(1.3 - 0.3 * 0.5 / (WAKE_DECAY_H * 3), rel=1e-9)
    far = (n == 10) & (s > 12 + (WAKE_RECIRC_H + WAKE_DECAY_H) * 3)
    assert np.allclose(f[far], 1.0)
    assert np.allclose(f[(n == 2)], 1.0)                # beside the wake
    assert np.allclose(f[s < 12], 1.0)                  # upstream
    # A short part casts none.
    assert np.allclose(wake_factors(s, n, [(obstacle, 0.5)], outline, 0.0, 0.7, 1.3), 1.0)


def test_face_wake_factor_changes_the_coefficient():
    m = _plate()
    m.top = Face(h_mode="forced", air_speed=2.0, length_m=0.1, radiation=False)
    m.top.h_factor = np.full(m.mesh.n_nodes, 0.5)
    m.bottom = Face(h_mode=H_FIXED, h_fixed=1e-6, radiation=False)
    _heat_patch(m, 45, 20, 55, 30, 1.0)
    r = m.solve(25.0)
    plain = m.top.h_conv(float(r.t_nodes.mean()), 25.0).h
    assert r.face_h["top"].h == pytest.approx(0.5 * plain, rel=0.05)
    assert np.allclose(r.h_nodes["top"][r.h_nodes["top"] > 0], r.face_h["top"].h, rtol=1e-6)


# --- heatsinks: shared, library, interface, base, correction, STEP -------------------


def test_shared_sink_takes_heat_from_both_parts():
    m = _plate()
    xy = m.mesh.xy
    a = m.mesh.node_area()
    q = np.zeros((1, m.mesh.n_nodes))
    left = (xy[:, 0] < 20) & (xy[:, 1] > 20) & (xy[:, 1] < 30)
    right = (xy[:, 0] > 80) & (xy[:, 1] > 20) & (xy[:, 1] < 30)
    q[0, left] = 1.0 * a[left] / a[left].sum()
    q[0, right] = 2.0 * a[right] / a[right].sum()
    m.node_heat_w = q

    def patch(sel):
        nodes = np.nonzero(sel)[0]
        return nodes, a[nodes] / a[nodes].sum()

    ln, lw = patch(left)
    rn, rw = patch(right)
    m.sinks = [SinkNode("Q1", 0, air=lambda ts, ta, tsur: (1 / 3.0, 0.0, 0.0, "rated"),
                        link=lambda g: 0.5, attach="board", board_nodes=ln, board_weights=lw,
                        extra_links=[SinkLink("Q2", lambda g: 0.5, "board", rn, rw)])]
    r = m.solve(25.0, tol_k=1e-6)
    assert abs(r.balance_error_w) < 1e-6
    s = r.sinks["Q1"]
    assert set(s.per_part) == {"Q1", "Q2"}
    assert sum(s.per_part.values()) == pytest.approx(s.heat_w, rel=1e-6)
    assert s.per_part["Q2"] > s.per_part["Q1"] > 0        # the hotter part gives more
    assert r.sink_parts["Q2"][0] == "Q1"


def test_libraries_are_sourced():
    lib = hsm.library()
    assert len(lib) >= 9
    for name, e in lib.items():
        assert e["source"].strip(), name
        hs = hsm.from_library(name)
        assert hs is not None and not hs.problems(), name
        assert hs.library == name and hs.kind == hsm.KIND_RATED
    hs = hsm.from_library("MyHeatSinks S819-220-18-100")
    assert hs.theta_sa == 2.98 and hs.curve[0] == [1.0, 0.43] and hs.fin_count == 30
    # Drawn with its fins: more than the base and one block.
    assert len(hsm.local_triangles(hs)) > 2 * 36
    for name, e in hsm.interfaces().items():
        assert e["source"].strip() and e["r_k_cm2_w"] > 0, name


def test_interface_area_resistance_and_base_k():
    # 1 K cm^2/W over 1 cm^2: 1 C/W.
    assert hsm.interface_resistance(Heatsink(tim_r_k_cm2_w=1.0), 100.0) == pytest.approx(1.0)
    assert not Heatsink(tim_r_k_cm2_w=1.0).tim_assumed
    plain = Heatsink(kind=hsm.KIND_PLATE, fin_count=6)
    chamber = Heatsink(kind=hsm.KIND_PLATE, fin_count=6, base_k=5000.0)
    assert chamber.k_base() == 5000.0 and plain.k_base() == plain.k()
    assert (hsm.spreading_resistance(25, 400, 2, chamber.k_base(), 1.0)
            < hsm.spreading_resistance(25, 400, 2, plain.k_base(), 1.0))


def test_natural_factor_and_round_trip():
    base = Heatsink(kind=hsm.KIND_PLATE, length_mm=50, width_mm=40, height_mm=20, fin_count=8)
    worse = Heatsink(kind=hsm.KIND_PLATE, length_mm=50, width_mm=40, height_mm=20, fin_count=8,
                     natural_factor=0.5)
    off = hsm.AirState(radiation=False)
    assert hsm.theta_sa(worse, air=off) > 1.5 * hsm.theta_sa(base, air=off)
    hs = Heatsink(also_on=["Q2", " ", "Q3"], tim_r_k_cm2_w=0.5, base_k=800.0,
                  natural_factor=0.8, library="X")
    back = Heatsink.from_dict(hs.to_dict())
    assert back is not None and back.also_on == ["Q2", "Q3"] and back.base_k == 800.0
    assert "also on Q2, Q3" in back.describe()


def _gen():
    path = Path(__file__).parent / "data" / "step" / "generate.py"
    spec = importlib.util.spec_from_file_location("step_generate_x", path)
    assert spec and spec.loader
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    return gen


def test_sink_shape_from_step(tmp_path):
    """A 30 x 20 mm base 3 mm thick with 5 fins 1.5 mm thick, 15 mm overall,
    the fins along x: read back as a 5-fin plate sink."""
    gen = _gen()
    solids = [gen._box(-15, -10, 0, 15, 10, 3)]
    for k in range(5):
        y0 = -10 + k * (20 - 1.5) / 4
        solids.append(gen._box(-15, y0, 3, 15, y0 + 1.5, 15))
    f = tmp_path / "sink.step"
    f.write_text(gen._part_file("sink", solids), encoding="ascii", newline="\n")
    got = hsm.from_step(f)
    hs = got.heatsink
    assert hs.kind == hsm.KIND_PLATE
    assert hs.fin_count == 5
    assert hs.fin_thickness_mm == pytest.approx(1.5, abs=0.05)
    assert (hs.length_mm, hs.width_mm, hs.height_mm) == (pytest.approx(30), pytest.approx(20),
                                                         pytest.approx(15))
    assert hs.base_mm == pytest.approx(3.0, abs=15 / 60)
    # Pins: a 3 x 2 grid of square posts.
    solids = [gen._box(-15, -10, 0, 15, 10, 2)]
    for i in range(3):
        for j in range(2):
            cx, cy = -10 + 10 * i, -5 + 10 * j
            solids.append(gen._box(cx - 1, cy - 1, 2, cx + 1, cy + 1, 12))
    f2 = tmp_path / "pins.step"
    f2.write_text(gen._part_file("pins", solids), encoding="ascii", newline="\n")
    pins = hsm.from_step(f2).heatsink
    assert pins.kind == hsm.KIND_PIN and (pins.pins_x, pins.pins_y) == (3, 2)


# --- end to end ---------------------------------------------------------------------


@pytest.fixture(scope="module")
def d2pak():
    from fyta.copper import build_copper
    from tests.jedec_board import jedec_board
    board = jedec_board("TO-263 (D2PAK)")
    return board, build_copper(board).shapes


def _run(d2pak, **settings):
    from fyta.analysis import run_analysis
    board, shapes = d2pak
    st = ThermalSettings(ambient_c=25.0, mesh_max_area_mm2=4.0, **settings)
    return run_analysis(board, shapes, None, settings=st,
                        part_setups={"U1": {"power_w": 3.0, "package": "TO-263 (D2PAK)"}})


def test_end_to_end_box_fan_wakes(d2pak):
    room = _run(d2pak)
    boxed = _run(d2pak, enclosure=True)
    assert boxed.box is not None and boxed.box.t_air_c > 25.0
    assert boxed.result.ambient_c == pytest.approx(boxed.box.t_air_c)
    assert boxed.part_rows[0].t_junction_c > room.part_rows[0].t_junction_c
    # Margins against the room, not the box's air.
    row = boxed.part_rows[0]
    assert row.budget_used == pytest.approx((row.t_junction_c - 25.0) / (row.tj_max_c - 25.0))
    assert abs(boxed.result.balance_error_w) < 1e-3
    fan = _run(d2pak, h_mode="forced", air_input="fan", fan_curve=[[0, 60], [40, 0]],
               system_dp_pa=20, system_flow_m3_h=20, duct_width_mm=100, duct_height_mm=20)
    assert fan.part_rows[0].t_junction_c < room.part_rows[0].t_junction_c
    wakes = _run(d2pak, h_mode="forced", air_speed_m_s=2.0, wakes=True, local_h=True,
                 air_heating=True, air_mixing_mm=1.0, channel_top_mm=10.0)
    assert abs(wakes.result.balance_error_w) < 1e-3
    assert "top" in wakes.result.h_nodes


def test_checklist_box_against_the_board(d2pak):
    """The JEDEC board is 114.3 x 76.2 x 1.6 mm, one part on its top."""
    from fyta.checklist import HIGH, LOW, find_gaps
    from fyta.project_file import ProjectFile
    board, _shapes = d2pak

    def gaps(parts=None, **ts):
        pf = ProjectFile(thermal_settings={"enclosure": True, **ts}, parts=parts or {})
        return {g.id: g for g in find_gaps(board, pf)}

    roomy = gaps()                               # the default 200 x 150 x 60 mm box
    assert "enclosure-mixed" in roomy
    assert not {"box-too-small", "box-tight"} & set(roomy)
    small = gaps(box_l_mm=100.0, box_w_mm=80.0)
    assert small["box-too-small"].priority == HIGH and "box-tight" not in small
    assert "96 x 76 x 56 mm" in small["box-too-small"].detail
    # A part taller than the box is deep, and a board standing under a low lid.
    assert "box-too-small" in gaps(parts={"U1": {"body_height_mm": 60.0}})
    assert "box-too-small" not in gaps(parts={"U1": {"body_height_mm": 50.0}})
    assert "box-too-small" in gaps(orientation="vertical")
    assert "box-too-small" not in gaps(orientation="vertical", box_h_mm=100.0)
    # 16 mm inside: a face is within 10 mm of a wall wherever the board sits.
    tight = gaps(box_h_mm=20.0)
    assert tight["box-tight"].priority == LOW and "box-too-small" not in tight
    assert "14.4 mm" in tight["box-tight"].detail and "7.2 mm" in tight["box-tight"].detail
    assert "no standoff is given" in tight["box-tight"].detail
    # On a 5 mm standoff the default box is tight under the board, not over it.
    low = gaps(box_standoff_mm=5.0)
    assert "box-too-small" not in low
    assert "5 mm" in low["box-tight"].detail and "49.4 mm" in low["box-tight"].detail
    assert "box-tight" not in gaps(box_standoff_mm=15.0)
    # ... and a 50 mm part no longer goes under the lid.
    lifted = gaps(parts={"U1": {"body_height_mm": 50.0}}, box_standoff_mm=5.0)
    assert "on its 5 mm standoff" in lifted["box-too-small"].detail
    # Moving air and coefficients the user set are not the open-air figure.
    assert "box-tight" not in gaps(box_h_mm=20.0, h_mode="forced", air_speed_m_s=1.0)
    assert "box-tight" not in gaps(box_h_mm=20.0, h_mode="fixed")
    # No box, nothing to fit.
    assert "box-too-small" not in {g.id for g in find_gaps(board, ProjectFile(
        thermal_settings={"box_l_mm": 10.0}))}
