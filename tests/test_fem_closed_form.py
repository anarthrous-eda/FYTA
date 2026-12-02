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

from heta.thermal import closed_form as cf
from heta.thermal.convection import FACE_VERTICAL, SIGMA_SB, radiation_h
from heta.thermal.fem import H_FIXED, H_NATURAL, Face, FixedRegion, SheetLayer, ThermalModel
from heta.thermal.mesh import build_mesh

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
