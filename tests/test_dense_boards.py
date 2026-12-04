"""Dense boards and run time: the coverage mesh, refinement near the heat,
barrels joined over their holes, the STEP mesh disk cache and the stage
timer (fyta.thermal.mesh "Dense boards").
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pytest
import shapely

from fyta.thermal import mesh as M
from fyta.thermal.build import disc_weights
from fyta.thermal.fem import H_FIXED, Barrel, Face, FixedRegion, SheetLayer, ThermalModel

K_CU = 390.0


def _copper() -> shapely.Geometry:
    """A plane with antipads, a thin trace and an island: edges of every kind."""
    plane = shapely.box(0, 0, 30, 20)
    holes = [shapely.Point(x, y).buffer(0.4) for x in range(3, 28, 4) for y in range(3, 18, 4)]
    trace = shapely.LineString([(2, 10), (28, 11)]).buffer(0.1)
    island = shapely.box(12, 4, 14, 6)
    return shapely.union_all([shapely.difference(plane, shapely.union_all(holes)),
                              trace, island])


def test_coverage_is_each_triangles_exact_copper_share():
    outline = shapely.box(0, 0, 30, 20)
    cu = _copper()
    m = M.build_mesh(outline, [cu], [1], mode=M.MODE_COVERAGE, max_area_mm2=0.5)
    assert m.info["mode"] == M.MODE_COVERAGE
    ref = shapely.set_precision(M._clean(cu, shapely.set_precision(outline, M.GRID_MM), 0.01),
                                0.0)
    exact = shapely.area(shapely.intersection(m.tri_polygons(), ref)) / m.tri_area
    assert np.allclose(m.copper[0], exact, atol=1e-9)
    assert ((m.copper[0] > 0) & (m.copper[0] < 1)).any()      # edges really are cut
    assert (m.copper[0] * m.tri_area).sum() == pytest.approx(ref.area, rel=1e-9)


def test_auto_mode_meshes_a_dense_board_by_coverage(monkeypatch):
    outline = shapely.box(0, 0, 30, 20)
    m = M.build_mesh(outline, [_copper()], [1])
    assert m.info["mode"] == M.MODE_CONFORMING
    assert set(np.unique(m.copper[0])) <= {0.0, 1.0}
    monkeypatch.setattr(M, "MAX_CONFORMING_VERTICES", 10)
    m = M.build_mesh(outline, [_copper()], [1])
    assert m.info["mode"] == M.MODE_COVERAGE and "over 10" in m.info["why"]
    monkeypatch.setattr(M, "MAX_CONFORMING_VERTICES", 10**9)
    monkeypatch.setattr(M, "MAX_CONFORMING_TRIANGLES", 100)
    m = M.build_mesh(outline, [_copper()], [1])
    assert m.info["mode"] == M.MODE_COVERAGE and "triangles" in m.info["why"]


def _fin_base_heat(mode: str, max_area: float) -> float:
    """A 100 x 4 mm board with a 2 mm copper strip down its middle, h 10 on
    both faces, the strip's x = 0 end held 10 K up: the heat it takes."""
    board = shapely.box(0, 0, 100, 4)
    strip = shapely.box(0, 1.0, 100, 3.0)
    mesh = M.build_mesh(board, [strip], [1], mode=mode, max_area_mm2=max_area)
    m = ThermalModel(mesh=mesh, layers=[SheetLayer("L1", 1, 0.035, K_CU, 0.0)],
                     r_between=[], top=Face(h_mode=H_FIXED, h_fixed=10.0, radiation=False),
                     bottom=Face(h_mode=H_FIXED, h_fixed=10.0, radiation=False))
    base = np.nonzero((mesh.xy[:, 0] < 1e-9) & (mesh.xy[:, 1] >= 1.0 - 1e-9)
                      & (mesh.xy[:, 1] <= 3.0 + 1e-9))[0]
    m.fixed = [FixedRegion("base", 0, base, 35.0)]
    r = m.solve(25.0)
    return float(sum(r.routes_w.values()))


def test_coverage_agrees_with_conforming():
    """Copper whose edges a coarse coverage mesh does not follow: the heat a
    fin carries is the conforming mesh's to within a percent."""
    conf = _fin_base_heat(M.MODE_CONFORMING, 0.2)
    cov = _fin_base_heat(M.MODE_COVERAGE, 0.2)
    assert conf > 0
    assert cov == pytest.approx(conf, rel=0.01)


def test_refinement_seeds_make_small_triangles_near_the_heat():
    outline = shapely.box(0, 0, 40, 40)
    zone = shapely.box(15, 15, 25, 25)
    m = M.build_mesh(outline, [outline], [1], max_area_mm2=2.0, refine=zone,
                     refine_area_mm2=0.05)
    c = m.centroids
    inside = shapely.contains_xy(zone.buffer(-0.5), c[:, 0], c[:, 1])
    assert inside.any()
    assert m.tri_area[inside].max() < 2.5 * 0.05
    assert m.tri_area[~inside].max() > 1.0                   # coarse elsewhere


def _via_model(max_area: float, spread: bool) -> float:
    """Two copper sheets joined only by one via (no laminate between): heat
    into the top sheet, out of the bottom face. The top's mean rise."""
    plate = shapely.box(0, 0, 20, 20)
    mesh = M.build_mesh(plate, [plate, plate], [1, 2], [(10.0, 10.0)], max_area_mm2=max_area)
    node = int(mesh.points[0])
    nodes = weights = None
    if spread:
        ((nodes, weights),) = disc_weights(mesh, [(10.0, 10.0, 0.15)])
    lays = [SheetLayer("L1", 1, 0.035, K_CU, 0.0), SheetLayer("L2", 2, 0.035, K_CU, 0.0)]
    m = ThermalModel(mesh=mesh, layers=lays, r_between=[1e9],
                     top=Face(h_mode=H_FIXED, h_fixed=0.0, radiation=False),
                     bottom=Face(h_mode=H_FIXED, h_fixed=20.0, radiation=False),
                     barrels=[Barrel(node, 0, 1, 0.02, "via", nodes, weights)],
                     k_copper_barrel=K_CU, pitch_mm=[1.0])
    a = mesh.node_area()
    q = np.zeros((2, mesh.n_nodes))
    q[0] = 0.2 * a / a.sum()
    m.node_heat_w = q
    r = m.solve(25.0)
    return float((r.t_nodes[0] * a).sum() / a.sum() - 25.0)


def test_a_barrel_joined_over_its_hole_converges():
    """At one node a barrel is a point contact: each refinement adds about
    the same to the sheet's spreading resistance into it, without end.
    Joined over its drilled hole the answer settles."""
    point = [_via_model(a, False) for a in (0.1, 0.01, 0.001)]
    hole = [_via_model(a, True) for a in (0.1, 0.01, 0.001)]
    step_point = point[2] - point[1]
    step_hole = hole[2] - hole[1]
    assert step_point > 0.02 * point[1]                      # still climbing
    assert abs(step_hole) < 0.25 * step_point                # settling


def test_disc_weights_cover_the_hole():
    plate = shapely.box(0, 0, 10, 10)
    mesh = M.build_mesh(plate, [plate], [1], [(5.0, 5.0)], max_area_mm2=0.01)
    ((nodes, w), (n2, w2)) = disc_weights(mesh, [(5.0, 5.0, 0.3), (5.0, 5.0, 0.0)])
    assert w.sum() == pytest.approx(1.0)
    assert np.hypot(*(mesh.xy[nodes] - 5.0).T).max() < 0.3 + 0.2
    assert len(nodes) > 3
    assert n2 is None and w2 is None                         # no radius: the centre node


def test_step_meshes_are_cached_on_disk(monkeypatch, tmp_path):
    from fyta.geometry import step_model as sm
    monkeypatch.setattr("fyta.board.CACHE_ROOT", tmp_path / "cache")
    box = Path(__file__).parent / "data" / "step" / "box_10x6x2.step"
    sm.cache_clear()
    a = sm.read_step(box)
    assert list((tmp_path / "cache" / "step-meshes").glob("*.npz"))
    sm.cache_clear()

    def no_convert(*_a, **_k):
        raise AssertionError("converted again")
    monkeypatch.setattr(sm, "_convert", no_convert)
    b = sm.read_step(box)
    assert np.array_equal(a.vertices, b.vertices) and np.array_equal(a.triangles, b.triangles)
    assert a.vertices.dtype == b.vertices.dtype and a.triangles.dtype == b.triangles.dtype
    assert not b.vertices.flags.writeable


def test_stage_timer_logs_each_stage(caplog):
    from fyta.analysis import StageTimer
    heard: list[str] = []
    t = StageTimer(heard.append)
    with caplog.at_level(logging.INFO, logger="fyta.analysis"):
        t.stage("Meshing the board…")
        t.stage("Solving…")
        t.finish("1 unknown")
    assert heard == ["Meshing the board…", "Solving…"]
    assert [n for n, _ in t.times] == ["Meshing the board…", "Solving…"]
    text = caplog.text
    assert "Meshing the board done in" in text and "Run finished in" in text
