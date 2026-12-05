"""The board model against closed-form solutions (docs/validation.md).

Each case is a geometry the finite-element model represents exactly - sheets
with convection on their faces and no edge losses - so the only error is the
discretisation's. The tolerances are what the numbers recorded in
docs/validation.md support, with a little room.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import shapely

from fyta.thermal import closed_form as cf
from fyta.thermal.convection import FACE_VERTICAL, SIGMA_SB, radiation_h
from fyta.thermal.fem import H_FIXED, H_NATURAL, Face, FixedRegion, SheetLayer, ThermalModel
from fyta.thermal.mesh import build_mesh

K_CU = 390.0


def _sheet_model(outline, *, layers=1, t_cu=0.035, lam_kt=0.0, h_top=10.0, h_bot=10.0,
                 max_area=1.0, r_between=None, radiation=False, points=None,
                 copper=None) -> ThermalModel:
    copper = copper if copper is not None else [outline] * layers
    mesh = build_mesh(outline, copper, list(range(1, layers + 1)), points,
                      max_area_mm2=max_area)
    lays = [SheetLayer(f"L{i + 1}", i + 1, t_cu, K_CU, lam_kt) for i in range(layers)]
    return ThermalModel(
        mesh=mesh, layers=lays, r_between=r_between or [0.0] * (layers - 1),
        top=Face(h_mode=H_FIXED, h_fixed=h_top, radiation=radiation),
        bottom=Face(h_mode=H_FIXED, h_fixed=h_bot, radiation=radiation))


def _uniform_heat(model: ThermalModel, layer: int, power_w: float) -> None:
    a = model.mesh.node_area()
    q = np.zeros((model.n_layers, model.mesh.n_nodes))
    q[layer] = power_w * a / a.sum()
    model.node_heat_w = q


def test_slab_uniform_heating():
    """Uniform heat, both faces at fixed h: dT = P / ((h1 + h2) A), exactly."""
    plate = shapely.box(0, 0, 50, 50)
    m = _sheet_model(plate, h_top=7.0, h_bot=4.0, max_area=4.0)
    _uniform_heat(m, 0, 1.0)
    r = m.solve(25.0)
    expect = cf.slab_rise(1.0, 2.5e-3, 7.0, 4.0)
    assert np.allclose(r.t_nodes - 25.0, expect, rtol=1e-9)
    assert abs(r.balance_error_w) < 1e-9


def test_series_layers():
    """Heat into the top sheet, out only through the bottom face: the
    top-bottom difference is q'' R'' of the laminate between."""
    plate = shapely.box(0, 0, 40, 40)
    r_lam = 1.5e-3 / 0.3 + 0.2e-3 / 0.8      # two plies, m^2K/W
    m = _sheet_model(plate, layers=2, h_top=0.0, h_bot=10.0, r_between=[r_lam], max_area=4.0)
    _uniform_heat(m, 0, 2.0)
    r = m.solve(25.0)
    flux = 2.0 / 1.6e-3
    expect = cf.series_rise(flux, [(1.5e-3, 0.3), (0.2e-3, 0.8)])
    d = r.t_nodes[0] - r.t_nodes[1]
    assert np.allclose(d, expect, rtol=1e-9)
    assert np.allclose(r.t_nodes[1] - 25.0, cf.slab_rise(2.0, 1.6e-3, 0.0, 10.0), rtol=1e-9)


FIN_XS = (10.0, 25.0, 50.0, 100.0)


def _fin_case(max_area: float):
    """A 100 x 2 mm copper strip, 35 um, h = 10 on both faces, its x = 0 end
    held 10 K over ambient."""
    length, width = 100.0, 2.0
    strip = shapely.box(0, 0, length, width)
    m = _sheet_model(strip, max_area=max_area, points=[(x, 1.0) for x in FIN_XS])
    base = np.nonzero(m.mesh.xy[:, 0] < 1e-9)[0]
    m.fixed = [FixedRegion("base", 0, base, 35.0)]
    return m, m.solve(25.0)


def test_fin_against_closed_form():
    m, r = _fin_case(0.02)
    t = r.t_nodes[0] - 25.0
    for i, x in enumerate(FIN_XS):
        assert m.mesh.points[i] >= 0
        got = float(t[m.mesh.points[i]])
        expect = cf.fin_rise(x * 1e-3, 10.0, 10.0, K_CU, 35e-6, 0.1)
        assert got == pytest.approx(expect, rel=2e-3), x
    q_expect = cf.fin_heat(10.0, 10.0, K_CU, 35e-6, 2e-3, 0.1)
    # The base puts heat in: the "fixed regions" route (heat out) is negative.
    assert -r.routes_w["fixed regions"] == pytest.approx(q_expect, rel=5e-3)
    # Everything the base puts in leaves by the faces.
    assert abs(r.balance_error_w) < 1e-6


def test_annular_fin_against_closed_form():
    """A copper disc, r 5..40 mm, inner edge held 10 K up, outer edge
    adiabatic: radial spreading, Bessel-function solution."""
    disc = shapely.Point(0, 0).buffer(40.0, 256).difference(shapely.Point(0, 0).buffer(5.0, 256))
    m = _sheet_model(disc, max_area=0.5, h_top=8.0, h_bot=8.0)
    rad = np.hypot(m.mesh.xy[:, 0], m.mesh.xy[:, 1])
    inner = np.nonzero(rad < 5.0 + 1e-3)[0]
    m.fixed = [FixedRegion("hub", 0, inner, 35.0)]
    r = m.solve(25.0)
    # The 256-gon's inner radius differs from 5 mm by ~1e-4 relative.
    q_expect = cf.annular_fin_heat(10.0, 8.0, K_CU, 35e-6, 5e-3, 40e-3)
    assert -r.routes_w["fixed regions"] == pytest.approx(q_expect, rel=1e-2)


def test_natural_convection_and_radiation_iteration():
    """A near-isothermal vertical copper plate: the iterated coefficients
    give the temperature at which Churchill-Chu convection plus exact
    eps sigma (T^4 - Tinf^4) radiation carry the power away."""
    plate = shapely.box(0, 0, 100, 100)
    m = _sheet_model(plate, t_cu=3.0, max_area=25.0)   # 3 mm copper: ~isothermal
    for f in (m.top, m.bottom):
        f.h_mode, f.kind, f.length_m = H_NATURAL, FACE_VERTICAL, 0.1
        f.radiation, f.emissivity = True, 0.9
    _uniform_heat(m, 0, 2.0)
    r = m.solve(25.0, tol_k=1e-6)
    assert r.converged
    expect = cf.isothermal_plate_rise(2.0, 0.01, FACE_VERTICAL, FACE_VERTICAL, 0.1, 25.0, 0.9)
    got = float(r.t_nodes.mean()) - 25.0
    assert got == pytest.approx(expect, rel=1e-3)
    assert abs(r.balance_error_w) < 1e-4
    # Radiation carries a share comparable to convection at these h.
    rad = r.routes_w["top radiation"] + r.routes_w["bottom radiation"]
    conv = r.routes_w["top convection"] + r.routes_w["bottom convection"]
    assert 0.5 < rad / conv < 2.0


def test_radiation_linearisation_is_exact():
    for ts in (30.0, 60.0, 120.0):
        h = radiation_h(0.9, ts, 25.0)
        exact = 0.9 * SIGMA_SB * ((ts + 273.15) ** 4 - (25 + 273.15) ** 4)
        assert h * (ts - 25.0) == pytest.approx(exact, rel=1e-12)


def test_copper_only_where_drawn():
    """A copper strip on a laminate-only board: the triangles over the strip
    are copper, the rest are not, and the mesh follows the strip's edges."""
    board = shapely.box(0, 0, 30, 20)
    strip = shapely.box(5, 9.9, 25, 10.1)     # a 0.2 mm trace
    mesh = build_mesh(board, [strip], [1], max_area_mm2=2.0)
    cu_area = float((mesh.copper[0] * mesh.tri_area).sum())
    assert cu_area == pytest.approx(strip.area, rel=1e-6)
    assert mesh.tri_area.sum() == pytest.approx(board.area, rel=1e-9)


def test_via_points_become_nodes():
    board = shapely.box(0, 0, 10, 10)
    mesh = build_mesh(board, [board], [1], [(3.3, 4.4), (20, 20)], max_area_mm2=1.0)
    assert mesh.points[1] == -1
    assert np.allclose(mesh.xy[mesh.points[0]], (3.3, 4.4), atol=1e-4)


def test_mesh_convergence_of_fin():
    """The fin's base heat converges as the mesh is refined (error shrinks)."""
    q_expect = cf.fin_heat(10.0, 10.0, K_CU, 35e-6, 2e-3, 0.1)
    errs = []
    for a in (0.5, 0.1, 0.02):
        _m, r = _fin_case(a)
        errs.append(abs(-r.routes_w["fixed regions"] / q_expect - 1.0))
    assert errs[2] < errs[0]
    assert math.isfinite(errs[2])


# --- spreading resistance ----------------------------------------------------------

def _disc_source_model(b_mm: float, a_mm: float, layers: int, kt_per_layer: float,
                       r_between: float, h_top: float, h_bot: float, max_area: float,
                       power: float) -> tuple[ThermalModel, np.ndarray]:
    """A disc of radius b, *layers* sheets of in-plane conductance
    *kt_per_layer* (W/K) each, heated uniformly over a central disc of
    radius a on the top sheet. Returns the model and the source triangles."""
    disc = shapely.Point(0, 0).buffer(b_mm, 512)
    src = shapely.Point(0, 0).buffer(a_mm, 128)
    mesh = build_mesh(disc, [src] + [disc] * (layers - 1), list(range(1, layers + 1)),
                      [(0.0, 0.0)], max_area_mm2=max_area)
    lays = [SheetLayer(f"L{i + 1}", i + 1, 0.0, 0.0, kt_per_layer) for i in range(layers)]
    m = ThermalModel(mesh=mesh, layers=lays, r_between=[r_between] * (layers - 1),
                     top=Face(h_mode=H_FIXED, h_fixed=h_top, radiation=False),
                     bottom=Face(h_mode=H_FIXED, h_fixed=h_bot, radiation=False))
    in_src = mesh.tris_in(src)
    w = mesh.node_area(in_src.astype(float))
    q = np.zeros((layers, mesh.n_nodes))
    q[0] = power * w / w.sum()
    m.node_heat_w = q
    return m, in_src


def _source_mean(m: ThermalModel, r, in_src: np.ndarray) -> float:
    t_tri = r.t_nodes[0][m.mesh.tris].mean(axis=1)
    a = m.mesh.tri_area
    return float((t_tri * a)[in_src].sum() / a[in_src].sum())


def test_spreading_in_a_thin_plate():
    """A 35 um copper disc, r 40 mm, both faces h = 10, 1 W into a central
    2 mm disc: the source's mean rise and the centre's against the Bessel
    solution (spreading resistance in the sheet)."""
    t, k = 35e-6, K_CU
    m, src = _disc_source_model(40.0, 2.0, 1, k * t, 0.0, 10.0, 10.0, 0.1, 1.0)
    r = m.solve(25.0)
    centre, mean_src, mean_plate = cf.plate_disc_source(1.0, 2e-3, 40e-3, k, t, 20.0)
    got_mean = _source_mean(m, r, src) - 25.0
    got_centre = float(r.t_nodes[0][m.mesh.points[0]]) - 25.0
    assert got_mean == pytest.approx(mean_src, rel=2e-3)
    assert got_centre == pytest.approx(centre, rel=2e-3)
    a = m.mesh.node_area()
    assert float((r.t_nodes[0] * a).sum() / a.sum()) - 25.0 == pytest.approx(mean_plate,
                                                                            rel=1e-5)


def slab_case(n_layers: int, max_area: float = 0.05) -> tuple[float, float]:
    """``(FYTA's mean source rise, the exact series')`` for a 1.6 mm thick
    disc of k = 1 W/mK, r 20 mm, a 1 mm source on top, h = 10 below: the
    disc cut into *n_layers* sheets (the layered model's representation of
    through-thickness spreading). Each sheet's node stands for its
    mid-depth, so the exact answer is taken half a sheet below the top."""
    t, k, h = 1.6e-3, 1.0, 10.0
    dz = t / n_layers
    # The bottom sheet's node sits half a sheet above the face.
    h_eff = 1.0 / (1.0 / h + 0.5 * dz / k)
    m, src = _disc_source_model(20.0, 1.0, n_layers, k * dz, dz / k, 0.0, h_eff,
                                max_area, 1.0)
    r = m.solve(25.0)
    _c, exact = cf.slab_disc_source(1.0, 1e-3, 20e-3, k, t, h, z_m=0.5 * dz)
    return _source_mean(m, r, src) - 25.0, exact


def test_spreading_through_a_thick_disc():
    """Through-thickness spreading: one sheet misses it (~5 %); cut into
    eight, with the in-plane mesh fine enough for the 1 mm source, the
    layered model matches the exact 3D series to 0.1 %."""
    one, exact1 = slab_case(1)
    eight, exact8 = slab_case(8, max_area=0.02)
    assert abs(one / exact1 - 1.0) > 0.03
    assert eight == pytest.approx(exact8, rel=5e-3)


def test_board_edges_lose_heat():
    """A near-isothermal plate (3 mm copper), uniform heat, fixed h on its
    faces: with edges as tall as the board, the edge strip (perimeter x
    thickness) takes its share at the same h, exactly, and the heat routes
    say so."""
    plate = shapely.box(0, 0, 40, 30)
    m = _sheet_model(plate, layers=2, t_cu=1.5, h_top=10.0, h_bot=10.0, max_area=4.0,
                     r_between=[1e-9])
    _uniform_heat(m, 0, 1.0)
    m.edge_height_mm = [0.8, 0.8]               # 1.6 mm board, half per layer
    r = m.solve(25.0)
    a_face = 40e-3 * 30e-3
    a_edge = 2 * (40e-3 + 30e-3) * 1.6e-3
    expect = 1.0 / (10.0 * (2 * a_face + a_edge))
    assert float((r.t_nodes - 25.0).mean()) == pytest.approx(expect, rel=2e-3)
    edge_w = r.routes_w["board edge convection"]
    assert edge_w == pytest.approx(a_edge / (2 * a_face + a_edge), rel=5e-3)
    assert abs(r.balance_error_w) < 1e-9
    m.edge_height_mm, m._k = [], None              # adiabatic edges, as before
    r0 = m.solve(25.0)
    assert "board edge convection" not in r0.routes_w
    assert float((r0.t_nodes - 25.0).mean()) == pytest.approx(1.0 / (20.0 * a_face), rel=2e-3)


def test_hidden_sheets_spread_heat_through_thick_laminate():
    """Copper sheets on both faces of a 1.6 mm, k 1 disc, 1 mm source on top,
    h 10 below: one step across the laminate misses the spreading through it
    by ~15 %; three hidden sheets bring it within 4 % of the exact series,
    and the energy balances."""
    t, k, h = 1.6e-3, 1.0, 10.0
    _c, exact = cf.slab_disc_source(1.0, 1e-3, 20e-3, k, t, h, z_m=0.0)
    got = {}
    for n in (0, 3):
        slab = k * t / (n + 1)
        m, src = _disc_source_model(20.0, 1.0, 2, 0.5 * slab, t / k, 0.0, h, 0.05, 1.0)
        m.inner_sheets, m.inner_kt = [n], [slab]
        r = m.solve(25.0)
        assert abs(r.balance_error_w) < 1e-9
        assert r.t_nodes.shape == (2, m.mesh.n_nodes)       # hidden: not layers
        got[n] = _source_mean(m, r, src) - 25.0
    assert got[0] / exact - 1.0 < -0.10
    assert got[3] == pytest.approx(exact, rel=0.04)


def test_laminate_sheet_rule_and_stack_shares():
    """Hidden sheets cut a gap into slabs of at most 0.4 mm, at most three;
    the laminate's in-plane conductance and the edge heights add up to the
    board's own with them or without."""
    from fyta.settings import ThermalSettings
    from fyta.thermal.build import BuildInfo, _stack, laminate_sheets
    from tests.jedec_board import jedec_board
    assert [laminate_sheets(t) for t in (0.1, 0.4, 0.41, 0.8, 0.81, 1.5, 3.0)] == \
        [0, 0, 1, 1, 2, 3, 3]
    board = jedec_board("SOIC-8")
    on = _stack(board, ThermalSettings(), {}, BuildInfo())
    off = _stack(board, ThermalSettings(laminate_sheets=False), {}, BuildInfo())
    assert any(on.inner_sheets) and not any(off.inner_sheets)
    total = [sum(lay.laminate_kt for lay in s.layers)
             + sum(n * kt for n, kt in zip(s.inner_sheets, s.inner_kt, strict=True))
             for s in (on, off)]
    assert total[0] == pytest.approx(total[1], rel=1e-12)
    assert on.r_between == off.r_between
    assert sum(on.edge_height_mm) == pytest.approx(on.thickness_mm)
    t_board = sum(p.thickness_mm for p in board.stackup.plies)
    assert on.thickness_mm == pytest.approx(t_board)
