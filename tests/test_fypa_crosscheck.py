"""Cross-check against FYPA's finite-difference board grid (PLAN section 5:
"both should agree on a solid plane"). FYPA's model is not a reference -
it averages each cell - but on a solid plane with the same materials the two
must agree closely; the numbers are in docs/validation.md."""
from __future__ import annotations

import numpy as np
import pytest
import shapely

from heta.thermal.fem import H_FIXED, Face, SheetLayer, ThermalModel
from heta.thermal.fypa_grid import ThermalLayer, build_thermal_board
from heta.thermal.mesh import build_mesh

K_CU, K_XY, K_Z = 386.0, 0.81, 0.29
T_CU, T_LAM, H = 0.035, 1.5, 10.0
SIDE, PATCH = 60.0, 5.0


def _heta(patch: shapely.Polygon) -> tuple[float, float, float]:
    board = shapely.box(0, 0, SIDE, SIDE)
    # The heated patch's edge must be a mesh edge: mesh with it as an extra
    # "layer", then drop that layer.
    mesh = build_mesh(board, [patch, board, board], [0, 1, 32], max_area_mm2=0.25)
    mesh.copper, mesh.layer_ids = mesh.copper[1:], [1, 32]
    lam_half = 0.5 * K_XY * T_LAM * 1e-3
    layers = [SheetLayer("Top", 1, T_CU, K_CU, lam_half), SheetLayer("Bottom", 32, T_CU, K_CU,
                                                                      lam_half)]
    m = ThermalModel(mesh=mesh, layers=layers, r_between=[T_LAM * 1e-3 / K_Z],
                     top=Face(h_mode=H_FIXED, h_fixed=H, radiation=False),
                     bottom=Face(h_mode=H_FIXED, h_fixed=H, radiation=False))
    sel = mesh.tris_in(patch)
    w = np.zeros(mesh.n_nodes)
    for k in range(3):
        np.add.at(w, mesh.tris[sel, k], mesh.tri_area[sel] / 3.0)
    q = np.zeros((2, mesh.n_nodes))
    q[0] = w / w.sum()
    m.node_heat_w = q
    r = m.solve(0.0)
    a = mesh.node_area()
    top = r.t_nodes[0]
    return float(top.max()), float((top * a).sum() / a.sum()), float(r.t_nodes[1].max())


def _fypa(cell: float) -> tuple[float, float, float]:
    board = shapely.box(0, 0, SIDE, SIDE)
    tb = build_thermal_board(board, [ThermalLayer(T_CU, board, T_LAM),
                                     ThermalLayer(T_CU, board, 0.0)], [],
                             heat_transfer_w_per_m2k=2 * H, cell_mm=cell, k_copper=K_CU,
                             k_laminate_xy=K_XY, k_laminate_z=K_Z)
    cx = tb.x0 + (np.arange(tb.nx) + 0.5) * tb.dx
    cy = tb.y0 + (np.arange(tb.ny) + 0.5) * tb.dx
    gx, gy = np.meshgrid(cx, cy)
    lo, hi = (SIDE - PATCH) / 2, (SIDE + PATCH) / 2
    inside = (gx > lo) & (gx < hi) & (gy > lo) & (gy < hi)
    heat = np.zeros(tb.n_unknowns)
    heat[tb.unknown_of[0][inside]] = 1.0 / inside.sum()
    t = tb.solve(heat)
    top = t[tb.unknown_of[0][tb.unknown_of[0] >= 0]]
    bot = t[tb.unknown_of[1][tb.unknown_of[1] >= 0]]
    tb.close()
    return float(top.max()), float(top.mean()), float(bot.max())


def test_solid_plane_agrees_with_fypa_grid():
    lo, hi = (SIDE - PATCH) / 2, (SIDE + PATCH) / 2
    patch = shapely.box(lo, lo, hi, hi)
    h_peak, h_mean, h_bot = _heta(patch)
    f_peak, f_mean, f_bot = _fypa(0.5)
    # Energy balance fixes the mean in both (P / (2 h A) over both faces).
    assert h_mean == pytest.approx(f_mean, rel=0.01)
    assert h_peak == pytest.approx(f_peak, rel=0.03)
    assert h_bot == pytest.approx(f_bot, rel=0.03)
