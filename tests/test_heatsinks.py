"""Heatsinks, chassis contacts and the air: the correlations against their
sources and a manufacturer's ratings, and the solver's new paths against
hand calculations and the energy balance."""
from __future__ import annotations

import math

import numpy as np
import pytest
import shapely

from fyta import heatsinks as hsm
from fyta.heatsinks import (
    AirState,
    Heatsink,
    fin_efficiency_plate,
    interface_resistance,
    rated_theta,
    spreading_psi,
    spreading_psi_max,
    spreading_resistance,
    theta_sa,
)
from fyta.thermal.convection import forced_h, forced_h_local, pressure_ratio
from fyta.thermal.fem import (
    H_FIXED,
    H_FORCED,
    AirStream,
    ContactNodes,
    Face,
    SheetLayer,
    SinkNode,
    ThermalModel,
)
from fyta.thermal.mesh import build_mesh

# --- spreading in the base (Lee, Song, Au and Moran 1995) ------------------------------


def test_spreading_matches_the_papers_worked_case():
    """The paper's example (eps = tau = 0.1, Bi = 1): 0.641; with an
    isothermal far face (Kennedy) 0.376. These are the centre (maximum)
    values."""
    assert spreading_psi_max(0.1, 0.1, 1.0) == pytest.approx(0.641, abs=0.002)
    assert spreading_psi_max(0.1, 0.1, math.inf) == pytest.approx(0.376, abs=0.002)


def test_spreading_matches_lees_1998_example():
    """Electronics Cooling, Jan 1998 (S. Lee, 'Calculating spreading
    resistance in heat sinks'): a 25 mm square source on a 100 mm square,
    1.3 mm, k 200 plate with R0 1.0 C/W: Rc 0.66 C/W (centred source)."""
    a = math.sqrt(625e-6 / math.pi)
    b = math.sqrt(0.01 / math.pi)
    bi = (1.0 / (1.0 * 0.01)) * b / 200.0
    rc = spreading_psi_max(a / b, 1.3e-3 / b, bi) / (200.0 * math.sqrt(math.pi) * a)
    assert rc == pytest.approx(0.66, rel=0.02)


def test_spreading_limits():
    # A small disc on a thick, well-cooled plate: the half-space value
    # 8 / (3 pi^1/2) / pi... = 0.479 (Yovanovich), less (1 - eps)^1.5.
    assert spreading_psi(0.01, 10.0, 1e6) == pytest.approx(0.479 * 0.99 ** 1.5, rel=0.01)
    # The average is below the centre's.
    assert spreading_psi(0.2, 0.1, 1.0) < spreading_psi_max(0.2, 0.1, 1.0)
    # A source covering the plate: none.
    assert spreading_resistance(100.0, 100.0, 2.0, 200.0, 1.0) == 0.0
    # Thicker bases spread better.
    assert (spreading_resistance(25.0, 2500.0, 1.0, 200.0, 1.0)
            > spreading_resistance(25.0, 2500.0, 5.0, 200.0, 1.0))


# --- the fins -------------------------------------------------------------------------


def test_fin_efficiency():
    assert fin_efficiency_plate(1e-9, 200.0, 1e-3, 0.02) == pytest.approx(1.0, abs=1e-6)
    # m Lc = 1: tanh(1).
    t, k, h = 1e-3, 200.0, 10.0
    lc = 1.0 / math.sqrt(2 * h / (k * t))
    assert fin_efficiency_plate(h, k, t, lc - t / 2) == pytest.approx(math.tanh(1.0), rel=1e-9)


def test_teertstra_limits():
    """Short wide channels are developing flow, long narrow ones fully
    developed: the composite follows each limit."""
    hs = Heatsink(kind=hsm.KIND_PLATE, length_mm=20, width_mm=50, height_mm=20, base_mm=3,
                  fin_count=6, fin_thickness_mm=1.0, ducted=True)
    s1 = hsm.sink_conductance(hs, 60, 25, 25, AirState(speed_m_s=0.05, forced=True,
                                                         radiation=False))
    s2 = hsm.sink_conductance(hs, 60, 25, 25, AirState(speed_m_s=5.0, forced=True,
                                                         radiation=False))
    assert s2.g_conv > 3 * s1.g_conv
    assert "Teertstra" in s2.how


# S819-220-18-XXX: MyHeatSinks, https://myheatsinks.com/plate-fin-heat-sink/ and the
# drawing docs/products/s819/drawings/S819-220-18-100d.png (read 4 Dec 2026): 220 mm
# wide, 18 mm high, 4.0 mm base, 30 fins 2.50 mm thick at 7.50 mm pitch. RSA, C/W,
# natural and at 1, 2, 3, 4 m/s. The page marks these "calculated data".
S819 = {100: (2.98, 0.43, 0.32, 0.28, 0.26),
        200: (2.63, 0.30, 0.21, 0.18, 0.16),
        300: (2.17, 0.23, 0.14, 0.11, 0.09)}


def _s819(length: float, **kw) -> Heatsink:
    return Heatsink(kind=hsm.KIND_PLATE, length_mm=length, width_mm=220, height_mm=18,
                    base_mm=4.0, fin_count=30, fin_thickness_mm=2.5, **kw)


@pytest.mark.parametrize("length", [100, 200])
@pytest.mark.parametrize("speed", [1, 2, 3, 4])
def test_s819_forced_against_the_ratings(length, speed):
    """Ducted (no bypass, the channel model's own assumption, and what these
    calculated ratings behave like): within 8 %. Open (unducted, the air's
    approach speed in the channels): 10 - 30 % above the rating, the
    conservative side."""
    want = S819[length][speed]
    air = AirState(speed_m_s=speed, forced=True)
    ducted = theta_sa(_s819(length, ducted=True), dt_k=50, air=air)
    open_ = theta_sa(_s819(length), dt_k=50, air=air)
    assert ducted == pytest.approx(want, rel=0.08)
    assert 1.10 < open_ / want < 1.30


def test_s819_long_sink_at_speed_is_conservative():
    """The 300 mm sink: the ducted model is 10 % above the rating at 1 m/s and
    up to about 50 % above at 4 m/s (a known limit, in docs/validation.md;
    conservative: the sink is predicted worse than rated)."""
    got = [theta_sa(_s819(300, ducted=True), dt_k=50,
                    air=AirState(speed_m_s=u, forced=True)) / S819[300][u] for u in (1, 2, 3, 4)]
    assert 1.05 < got[0] < 1.15
    assert all(1.0 < g < 1.55 for g in got)


@pytest.mark.parametrize("length", [100, 200, 300])
def test_s819_natural_against_the_ratings(length):
    """Natural convection, bare (oxidised) aluminium at a 30 K rise: within
    10 % of the rating."""
    hs = _s819(length, finish="Aluminium, oxidised")
    got = theta_sa(hs, dt_k=30, air=AirState())
    assert got == pytest.approx(S819[length][0], rel=0.10)


def test_black_anodising_helps_in_still_air():
    bare = theta_sa(_s819(100, finish="Aluminium, polished"), dt_k=40)
    black = theta_sa(_s819(100, finish="Aluminium, black anodised"), dt_k=40)
    assert black < 0.8 * bare


def test_pin_fin_conducts_more_with_air():
    hs = Heatsink(kind=hsm.KIND_PIN, length_mm=30, width_mm=30, height_mm=15, base_mm=3,
                  pins_x=6, pins_y=6, pin_diameter_mm=1.5)
    assert hs.problems() == []
    still = theta_sa(hs, dt_k=40)
    moving = theta_sa(hs, dt_k=40, air=AirState(speed_m_s=2.0, forced=True))
    assert 0 < moving < still


# --- ratings, interface, persistence ------------------------------------------------


def test_rated_curve():
    hs = Heatsink(theta_sa=12.0, curve=[[1.0, 6.0], [2.0, 4.0], [4.0, 3.0]])
    assert rated_theta(hs, AirState()) == 12.0
    assert rated_theta(hs, AirState(speed_m_s=1.5, forced=True)) == pytest.approx(5.0)
    assert rated_theta(hs, AirState(speed_m_s=9.0, forced=True)) == pytest.approx(3.0)
    s = hsm.sink_conductance(hs, 50, 25, 25, AirState(speed_m_s=9.0, forced=True))
    assert s.extrapolated and s.g_rad == 0.0


def test_interface_resistance():
    hs = Heatsink(tim_thickness_mm=0.1, tim_k=2.0)
    # 0.1 mm / (2 W/mK * 100 mm^2) = 0.5 C/W.
    assert interface_resistance(hs, 100.0) == pytest.approx(0.5)
    assert interface_resistance(Heatsink(tim_r_c_w=0.3), 100.0) == 0.3
    assert Heatsink().tim_assumed


def test_round_trip_and_problems():
    hs = Heatsink(kind=hsm.KIND_PLATE, fin_count=5, curve=[[2, 3], [1, 4]], offset_mm=[1, 2])
    back = Heatsink.from_dict(hs.to_dict())
    assert back == Heatsink.from_dict(back.to_dict())
    assert back is not None and back.curve == [[1.0, 4.0], [2.0, 3.0]]
    assert Heatsink.from_dict({"kind": "none"}) is None
    assert Heatsink(theta_sa=None).problems() == ["a rated heatsink with no θSA"]
    assert "its fins fill the whole width (no gap between them)" in Heatsink(
        kind=hsm.KIND_PLATE, width_mm=10, fin_count=10, fin_thickness_mm=1.0).problems()


def test_generated_triangles():
    for kind in hsm.KINDS:
        tri = hsm.local_triangles(Heatsink(kind=kind, theta_sa=5))
        assert len(tri) % 3 == 0 and len(tri)
        assert tri[:, 2].max() == pytest.approx(10.0)


def test_place_sink_turns_with_the_part():
    hs = Heatsink(length_mm=20, width_mm=10, theta_sa=5)
    p = hsm.place_sink(hs, "U1", 50, 40, 90.0, False, 2.0)
    x0, y0, x1, y1 = p.outline.bounds
    assert (x1 - x0, y1 - y0) == (pytest.approx(10.0), pytest.approx(20.0))
    assert p.angle_deg == pytest.approx(90.0)
    assert p.triangles[:, 2].min() == pytest.approx(2.0)
    pb = hsm.place_sink(hs, "U1", 50, 40, 0.0, True, 0.0)
    assert pb.angle_deg % 180 == pytest.approx(0.0)


# --- the solver ---------------------------------------------------------------------


def _plate(h: float = 10.0, **face):
    plate = shapely.box(0, 0, 100, 50)
    mesh = build_mesh(plate, [plate], [1], max_area_mm2=4.0)
    lay = SheetLayer("L1", 1, 0.035, 390.0, 0.81 * 1.6e-3)
    m = ThermalModel(mesh=mesh, layers=[lay], r_between=[],
                     top=Face(h_mode=H_FIXED, h_fixed=h, radiation=False, **face),
                     bottom=Face(h_mode=H_FIXED, h_fixed=h, radiation=False, **face),
                     top_open=np.ones(mesh.n_tris), bottom_open=np.ones(mesh.n_tris))
    return m


def _heat_patch(m, x0, y0, x1, y1, w: float) -> np.ndarray:
    xy = m.mesh.xy
    inside = (xy[:, 0] >= x0) & (xy[:, 0] <= x1) & (xy[:, 1] >= y0) & (xy[:, 1] <= y1)
    a = m.mesh.node_area() * inside
    q = np.zeros((1, m.mesh.n_nodes))
    q[0] = w * a / a.sum()
    m.node_heat_w = q
    return np.nonzero(inside)[0]


def test_board_sink_takes_heat_and_balances():
    """A rated sink joined to the heated patch: the board is cooler, the
    sink passes (T_sink - T_air) / θSA, and the power balances."""
    base = _plate()
    _heat_patch(base, 45, 20, 55, 30, 2.0)
    r0 = base.solve(25.0, tol_k=1e-6)

    m = _plate()
    nodes = _heat_patch(m, 45, 20, 55, 30, 2.0)
    w = m.mesh.node_area()[nodes]
    m.sinks = [SinkNode("HS1", 0, air=lambda ts, ta, tsur: (1 / 5.0, 0.0, 0.0, "rated"),
                        link=lambda g: 0.5, attach="board", board_nodes=nodes,
                        board_weights=w / w.sum(), air_node=int(nodes[0]))]
    r = m.solve(25.0, tol_k=1e-6)
    assert abs(r.balance_error_w) < 1e-6
    s = r.sinks["HS1"]
    assert s.heat_w == pytest.approx((s.t_c - 25.0) / 5.0, rel=1e-6)
    assert s.theta_sa == pytest.approx(5.0, rel=1e-6)
    assert r.routes_w["heatsink convection"] == pytest.approx(s.heat_w)
    assert r.t_nodes.max() < r0.t_nodes.max() - 1.0
    # Across the interface: the patch's mean is hotter than the sink by Q R.
    patch_t = float((r.t_nodes[0][nodes] * w).sum() / w.sum())
    assert patch_t - s.t_c == pytest.approx(0.5 * s.heat_w, rel=1e-3)


def test_contact_resistance_and_fixed_regions():
    m = _plate()
    _heat_patch(m, 45, 20, 55, 30, 2.0)
    xy = m.mesh.xy
    nodes = np.nonzero(xy[:, 0] < 10.0)[0]
    a = m.mesh.node_area()[nodes]
    m.contacts = [ContactNodes("bolt", 0, nodes, a, h=2000.0, t_c=20.0)]
    r = m.solve(25.0, tol_k=1e-6)
    assert abs(r.balance_error_w) < 1e-6
    want = float((2000.0 * a * 1e-6 * (r.t_nodes[0][nodes] - 20.0)).sum())
    assert r.routes_w["chassis contacts"] == pytest.approx(want, rel=1e-9)
    assert r.routes_w["chassis contacts"] > 0.1


def test_surroundings_temperature():
    m1, m2 = _plate(), _plate()
    for m in (m1, m2):
        m.top.radiation = m.bottom.radiation = True
        _heat_patch(m, 45, 20, 55, 30, 1.0)
    cold = m1.solve(25.0, t_surround_c=25.0)
    hot = m2.solve(25.0, t_surround_c=60.0)
    assert hot.t_nodes.mean() > cold.t_nodes.mean() + 5.0
    assert abs(hot.balance_error_w) < 1e-4


def test_air_heating_carries_the_heat_downstream():
    """Forced air along +x in a channel: the air leaves warmer by what the
    face gave it (m_dot c_p dT = convection), and the downstream half of a
    uniformly heated plate is hotter than the upstream half."""
    m = _plate()
    m.top = Face(h_mode=H_FIXED, h_fixed=20.0, radiation=False)
    m.bottom = Face(h_mode=H_FIXED, h_fixed=1e-6, radiation=False)
    a = m.mesh.node_area()
    q = np.zeros((1, m.mesh.n_nodes))
    q[0] = 2.0 * a / a.sum()
    m.node_heat_w = q
    xy = m.mesh.xy
    n_t = 10
    tube = np.clip((xy[:, 1] / 5.0).astype(np.int64), 0, n_t - 1)
    cap = 0.02    # W/K per strip
    m.top.stream = AirStream(s_mm=xy[:, 0].copy(), tube=tube, cap_w_k=np.full(n_t, cap))
    r = m.solve(25.0, tol_k=1e-7, max_iter=200)
    assert r.converged and abs(r.balance_error_w) < 1e-5
    air = r.air_c["top"] - 25.0
    up, down = xy[:, 0] < 50, xy[:, 0] >= 50
    assert air[down].mean() > air[up].mean()
    t = r.t_nodes[0]
    assert t[down].mean() > t[up].mean() + 1.0
    # The outlet: each strip's last node carries all the heat the face gave
    # it (the march is exact in energy).
    # (the air only warms here, so a strip's warmest air is its outlet's).
    gained = sum(cap * air[tube == k].max() for k in range(n_t))
    assert gained == pytest.approx(r.routes_w["top convection"], rel=1e-3)


def test_air_heating_is_stable_in_a_starved_channel():
    """A strip carrying far less than its face exchanges (g / C >> 2, where
    an explicit update oscillates): the air approaches the board's
    temperature and the solve still converges and balances."""
    m = _plate()
    m.top = Face(h_mode=H_FIXED, h_fixed=50.0, radiation=False)
    m.bottom = Face(h_mode=H_FIXED, h_fixed=1e-6, radiation=False)
    a = m.mesh.node_area()
    q = np.zeros((1, m.mesh.n_nodes))
    q[0] = 2.0 * a / a.sum()
    m.node_heat_w = q
    xy = m.mesh.xy
    tube = np.clip((xy[:, 1] / 5.0).astype(np.int64), 0, 9)
    m.top.stream = AirStream(s_mm=xy[:, 0].copy(), tube=tube, cap_w_k=np.full(10, 1e-3))
    r = m.solve(25.0, tol_k=1e-6, max_iter=200)
    assert r.converged and abs(r.balance_error_w) < 1e-4
    air = r.air_c["top"]
    assert air.max() <= r.t_nodes.max() + 1e-9 and air.max() > 25.0 + 1.0


def test_local_coefficient_averages_to_the_plate():
    """The laminar local coefficient integrates to the average one, less
    what the 0.5 mm leading-edge hold trims (about 3.5 % over 100 mm)."""
    x = np.linspace(0.0, 100.0, 20001)
    h = forced_h_local(2.0, x, 50.0, 25.0)
    mean = np.trapezoid(h, x) / 100.0
    avg = forced_h(2.0, 50.0, 25.0, 0.1).h
    assert 0.95 * avg < mean < avg
    # Without the hold (x from 0.5 mm, plus the exact integral of the first
    # 0.5 mm) they agree.
    head = 2 * forced_h_local(2.0, np.array([0.5]), 50.0, 25.0)[0] * 0.5
    tail = np.trapezoid(h[x >= 0.5], x[x >= 0.5])
    assert (head + tail) / 100.0 == pytest.approx(avg, rel=0.005)


def test_altitude_weakens_convection():
    assert pressure_ratio(0) == pytest.approx(1.0)
    assert pressure_ratio(3000) == pytest.approx(0.692, abs=0.005)
    sea = forced_h(2.0, 50.0, 25.0, 0.1)
    high = forced_h(2.0, 50.0, 25.0, 0.1, p_ratio=pressure_ratio(3000))
    assert high.h == pytest.approx(sea.h * math.sqrt(pressure_ratio(3000)), rel=1e-6)


def test_forced_face_with_local_coefficient_solves():
    m = _plate()
    xy = m.mesh.xy
    for f in (m.top, m.bottom):
        f.h_mode, f.air_speed, f.length_m = H_FORCED, 2.0, 0.1
    m.top.local_x_mm = xy[:, 0].copy()
    _heat_patch(m, 5, 20, 15, 30, 1.0)       # near the leading edge
    r_local = m.solve(25.0)
    m2 = _plate()
    for f in (m2.top, m2.bottom):
        f.h_mode, f.air_speed, f.length_m = H_FORCED, 2.0, 0.1
    _heat_patch(m2, 5, 20, 15, 30, 1.0)
    r_mean = m2.solve(25.0)
    assert abs(r_local.balance_error_w) < 1e-6
    # The leading edge cools better than the average says.
    assert r_local.t_nodes.max() < r_mean.t_nodes.max()


# --- end to end ---------------------------------------------------------------------


@pytest.fixture(scope="module")
def d2pak():
    from fyta.copper import build_copper
    from tests.jedec_board import jedec_board
    board = jedec_board("TO-263 (D2PAK)")
    return board, build_copper(board).shapes


def _run(d2pak, setup: dict, **settings):
    from fyta.analysis import run_analysis
    from fyta.settings import ThermalSettings
    board, shapes = d2pak
    st = ThermalSettings(ambient_c=25.0, mesh_max_area_mm2=4.0, **settings)
    return run_analysis(board, shapes, None, settings=st,
                        part_setups={"U1": {"power_w": 3.0, "package": "TO-263 (D2PAK)",
                                            **setup}})


def test_end_to_end_case_sink(d2pak):
    bare = _run(d2pak, {})
    sunk = _run(d2pak, {"heatsink": Heatsink(theta_sa=4.0, length_mm=20, width_mm=20,
                                             tim_r_c_w=0.2).to_dict()})
    (rb,), (rs,) = bare.part_rows, sunk.part_rows
    assert rs.t_junction_c < rb.t_junction_c - 5.0
    assert abs(sunk.result.balance_error_w) < 1e-3
    assert rs.t_sink_c is not None and rs.routes["heatsink"] > 0.3
    (row,) = sunk.sink_rows
    assert row.attached == "case" and row.heat_w == pytest.approx(rs.routes["heatsink"])
    assert "U1" in sunk.info.sink_places


def test_solve_with_a_sink_pickles(d2pak):
    """A solve with a heatsink saves for next time (its sink functions were
    closures once, which pickle can't write)."""
    import pickle

    from fyta.solve_cache import _lean
    sunk = _run(d2pak, {"heatsink": Heatsink(theta_sa=4.0, length_mm=20, width_mm=20,
                                             tim_r_c_w=0.2).to_dict()},
                h_mode="forced", air_speed_m_s=1.0)
    back = pickle.loads(pickle.dumps(_lean(sunk), protocol=pickle.HIGHEST_PROTOCOL))
    (sn,), (sb,) = sunk.model.sinks, back.model.sinks
    assert sb.air(60.0, 25.0, 25.0) == sn.air(60.0, 25.0, 25.0)
    assert sb.link(0.5) == pytest.approx(sn.link(0.5))
    assert back.part_rows[0].t_junction_c == pytest.approx(sunk.part_rows[0].t_junction_c)


def test_end_to_end_conditions(d2pak):
    base = _run(d2pak, {})
    hot_room = _run(d2pak, {}, surround_same=False, surround_c=45.0)
    high = _run(d2pak, {}, altitude_m=3000.0)
    assert hot_room.part_rows[0].t_junction_c > base.part_rows[0].t_junction_c
    assert high.part_rows[0].t_junction_c > base.part_rows[0].t_junction_c
    fast = _run(d2pak, {}, h_mode="forced", air_speed_m_s=2.0)
    heated = _run(d2pak, {}, h_mode="forced", air_speed_m_s=2.0, air_heating=True,
                  channel_top_mm=5.0, channel_bottom_mm=5.0, local_h=True)
    assert heated.result.air_c["top"].max() > 25.5
    assert abs(heated.result.balance_error_w) < 1e-3
    assert fast.part_rows[0].t_junction_c < base.part_rows[0].t_junction_c
    contact = _run(d2pak, {}, contacts=[{"name": "plate", "side": "bottom",
                                         "rect": [20, 20, 60, 60], "mode": "fixed",
                                         "t_c": 25.0}])
    assert contact.result.routes_w["fixed regions"] > 0.5
    assert contact.part_rows[0].t_junction_c < base.part_rows[0].t_junction_c


def test_scenario_adds_and_removes_a_sink():
    from fyta.scenarios import Scenario, scenario_part_setups
    hs = Heatsink(theta_sa=3.0).to_dict()
    base = {"U1": {"power_w": 1.0, "heatsink": hs}}
    off = Scenario(parts={"U1": {"heatsink": {"kind": "none"}}})
    on = Scenario(parts={"U2": {"heatsink": hs}})
    from fyta.parts import PartSetup
    assert Heatsink.from_dict(PartSetup.from_dict(
        scenario_part_setups(base, off)["U1"]).heatsink) is None
    assert scenario_part_setups(base, on)["U2"]["heatsink"]["theta_sa"] == 3.0
    assert "heatsink" in off.describe()
