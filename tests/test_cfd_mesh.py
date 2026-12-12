"""The solved air's Cartesian grid (fyta.cfd.mesh)."""
from __future__ import annotations

import numpy as np
import pytest

from fyta.cfd import mesh
from fyta.cfd.mesh import Solid


def test_lines_on_every_solid_face_and_the_region_ends():
    f = mesh.axis_faces(0.0, 100.0, [(20.0, 21.6), (45.0, 55.0)])
    for x in (0.0, 20.0, 21.6, 45.0, 55.0, 100.0):
        assert np.min(np.abs(f - x)) < 1e-9
    assert np.all(np.diff(f) > 0)


def test_grading_stays_within_the_growth_ratio_and_the_largest_cell():
    f = mesh.axis_faces(0.0, 200.0, [(90.0, 110.0)], fine_mm=0.25, max_mm=6.0, growth=1.2)
    s = np.diff(f)
    ratio = np.maximum(s[1:] / s[:-1], s[:-1] / s[1:])
    # The scaling to fit each interval may stretch a little past the ratio.
    assert ratio.max() < 1.2 * 1.15
    assert s.max() <= 6.0 * 1.15
    # fine at the solid's faces
    k = int(np.argmin(np.abs(f - 90.0)))
    assert s[k - 1] < 0.4 and s[k] < 0.4


def test_an_air_gap_between_solids_gets_cells_across():
    # A part 0.1 mm off the board, on a grid fine enough to see the gap:
    # three cells in it at least.
    f = mesh.axis_faces(-10.0, 10.0, [(-1.6, 0.0), (0.1, 2.0)], fine_mm=0.05, min_cells_gap=3)
    inside = f[(f > 0.0 + 1e-9) & (f < 0.1 - 1e-9)]
    assert len(inside) >= 2


def test_a_gap_under_the_merging_distance_closes():
    # The same gap on the default grid (0.5 mm cells): the part sits on the board.
    f = mesh.axis_faces(-10.0, 10.0, [(-1.6, 0.0), (0.1, 2.0)])
    assert not np.any((f > 1e-9) & (f < 0.1 - 1e-9))
    assert np.diff(f).min() >= 0.25 - 1e-9


def test_close_faces_snap_together():
    f = mesh.axis_faces(0.0, 10.0, [(2.0, 4.0), (4.004, 6.0)], snap_mm=0.01)
    assert np.sum(np.abs(f - 4.0) < 0.01) == 1


def test_cells_are_marked_by_the_solid_holding_their_centre():
    board = Solid("board", (0.0, 0.0, -1.6), (100.0, 60.0, 0.0), "board")
    part = Solid("U1", (40.0, 20.0, 0.0), (50.0, 30.0, 2.0), "body")
    g = mesh.build((-20.0, -20.0, -15.0), (120.0, 80.0, 30.0), [board, part])
    xc = 0.5 * (g.xf[1:] + g.xf[:-1])
    yc = 0.5 * (g.yf[1:] + g.yf[:-1])
    zc = 0.5 * (g.zf[1:] + g.zf[:-1])
    i, j, k = (int(np.argmin(np.abs(c - v))) for c, v in ((xc, 45), (yc, 25), (zc, 1.0)))
    assert g.owner[i, j, k] == 1
    k2 = int(np.argmin(np.abs(zc + 0.8)))
    assert g.owner[i, j, k2] == 0
    assert g.owner[0, 0, 0] == -1
    # the volumes add up
    vol = np.einsum("i,j,k->ijk", np.diff(g.xf), np.diff(g.yf), np.diff(g.zf))
    assert vol[g.owner == 1].sum() == pytest.approx(10 * 10 * 2)
    assert vol[g.owner == 0].sum() == pytest.approx(100 * 60 * 1.6 - 0.0)
    q = g.quality()
    assert q["min_mm"] > 0 and q["growth"] < 1.5


def test_a_footprint_marks_only_the_cells_inside_it():
    import shapely
    # An L-shaped board: its notch stays air, its straight edges are lines.
    ell = shapely.Polygon([(0, 0), (100, 0), (100, 40), (40, 40), (40, 60), (0, 60)])
    board = Solid("board", (0.0, 0.0, -1.6), (100.0, 60.0, 0.0), "board", ell)
    g = mesh.build((-10.0, -10.0, -10.0), (110.0, 70.0, 10.0), [board])
    for x, edge in ((40.0, g.xf), (40.0, g.yf)):
        assert np.min(np.abs(edge - x)) < 1e-9
    xc = 0.5 * (g.xf[1:] + g.xf[:-1])
    yc = 0.5 * (g.yf[1:] + g.yf[:-1])
    zc = 0.5 * (g.zf[1:] + g.zf[:-1])
    k = int(np.argmin(np.abs(zc + 0.8)))
    i, j = int(np.argmin(np.abs(xc - 70))), int(np.argmin(np.abs(yc - 50)))
    assert g.owner[i, j, k] == -1                      # in the notch
    j2 = int(np.argmin(np.abs(yc - 20)))
    assert g.owner[i, j2, k] == 0
    vol = np.einsum("i,j,k->ijk", np.diff(g.xf), np.diff(g.yf), np.diff(g.zf))
    assert vol[g.owner == 0].sum() == pytest.approx(ell.area * 1.6)


def test_board_solids_from_bodies_and_sinks():
    import shapely

    from fyta.bodies import BodyShape
    from fyta.cfd.geometry import board_solids
    from fyta.heatsinks import SinkPlacement
    outline = shapely.box(0, 0, 80, 50)
    top = BodyShape("U1", shapely.box(10, 10, 20, 20), 0.1, 2.0, 100, 80, 100, "test")
    bot = BodyShape("U2", shapely.box(30, 10, 40, 20), 0.0, 1.0, 100, 40, 100, "test",
                    bottom=True)
    tri = np.array([[10, 10, 2.0], [20, 10, 2.0], [20, 20, 12.0]], float)
    sink = SinkPlacement("U1", 15, 15, 0, False, 2.0, shapely.box(9, 9, 21, 21), tri)
    s = board_solids(outline, 1.6, {"U1": top, "U2": bot}, {"U1": sink})
    assert [x.name for x in s] == ["board", "body:U1", "body:U2", "sink:U1"]
    assert s[0].lo[2] == -1.6 and s[0].hi[2] == 0.0
    # U1's 0.1 mm standoff is the board model's (it shades the board under
    # it): the body sits on the board in the air too.
    assert (s[1].lo[2], s[1].hi[2]) == (0.0, 2.0)
    assert (s[2].lo[2], s[2].hi[2]) == pytest.approx((-2.6, -1.6))
    assert (s[3].lo[2], s[3].hi[2]) == (2.0, 12.0)
    g = mesh.build((-10, -10, -10), (90, 60, 20), s)
    assert set(np.unique(g.owner)) == {-1, 0, 1, 2, 3}


def test_a_shaded_gap_is_closed_at_every_grid_an_open_one_kept():
    """A standoff the board model carries (1 mm or less, or assumed) has no
    air under the body at any grid, however fine; one it leaves open (over
    1 mm) keeps its air where the grid resolves it."""
    import shapely

    from fyta.bodies import BodyShape
    from fyta.cfd.geometry import board_solids, shaded_underside
    outline = shapely.box(0, 0, 40, 40)
    near = BodyShape("U1", shapely.box(5, 5, 15, 15), 0.35, 2.75, 100, 80, 100, "test")
    assumed = BodyShape("U2", shapely.box(20, 5, 30, 15), 0.35, 2.0, 100, 80, 100, "test",
                        gap_assumed=True)
    clear = BodyShape("U3", shapely.box(5, 20, 15, 30), 2.0, 6.0, 100, 80, 100, "test")
    flipped = BodyShape("U4", shapely.box(20, 20, 30, 30), 0.5, 1.5, 100, 40, 100, "test",
                        bottom=True)
    assert shaded_underside(near) and shaded_underside(assumed) and shaded_underside(flipped)
    assert not shaded_underside(clear)
    s = {x.name: x for x in board_solids(outline, 1.6, {"U1": near, "U2": assumed,
                                                          "U3": clear, "U4": flipped})}
    assert s["body:U1"].lo[2] == 0.0 and s["body:U2"].lo[2] == 0.0
    assert s["body:U3"].lo[2] == 2.0
    assert s["body:U4"].hi[2] == pytest.approx(-1.6)
    for fine in (2.0, 0.5, 0.1):
        g = mesh.build((-5, -5, -5), (45, 45, 10), list(s.values()), fine_mm=fine, max_mm=4.0)
        names = [x.name for x in g.solids]
        zc = 0.5 * (g.zf[1:] + g.zf[:-1])
        xc = 0.5 * (g.xf[1:] + g.xf[:-1])
        yc = 0.5 * (g.yf[1:] + g.yf[:-1])
        i, j = np.searchsorted(xc, 10.0), np.searchsorted(yc, 10.0)
        k = int(np.searchsorted(zc, 0.0))          # the first cell above the board
        assert g.owner[i, j, k] == names.index("body:U1"), fine
        if fine <= 0.5:
            j3 = np.searchsorted(yc, 25.0)
            k3 = int(np.searchsorted(zc, 1.0))     # inside U3's 2 mm standoff
            assert g.owner[i, j3, k3] == -1, fine


def test_solids_outside_the_region_are_left_out():
    far = Solid("far", (500.0, 0.0, 0.0), (510.0, 10.0, 10.0))
    g = mesh.build((0.0, 0.0, 0.0), (100.0, 100.0, 100.0), [far])
    assert g.solids == [] and g.n_air == g.n_cells


def test_a_heatsinks_fins_are_resolved():
    import shapely

    from fyta.cfd.geometry import board_solids, capped, closed
    from fyta.heatsinks import KIND_PIN, KIND_PLATE, Heatsink, place_sink
    for kind, rel in ((KIND_PLATE, 1e-9), (KIND_PIN, 0.03)):
        hs = Heatsink(kind=kind, length_mm=20, width_mm=20, height_mm=10, base_mm=2,
                      fin_count=6, fin_thickness_mm=1.0, pins_x=4, pins_y=4)
        sp = place_sink(hs, "U1", 50, 30, 0.0, False, 2.0)
        # a pin stands on the base uncapped (main's sinks): capped, it closes
        tri = capped(np.asarray(sp.triangles, float).reshape(-1, 3, 3))
        assert closed(tri)
        sol = board_solids(shapely.box(0, 0, 100, 60), 1.6, {}, {"U1": sp})
        assert sol[-1].tris is not None
        g = mesh.build((-10, -10, -10), (110, 70, 30), sol, fine_mm=0.5, max_mm=5)
        vol = np.einsum("i,j,k->ijk", np.diff(g.xf), np.diff(g.yf), np.diff(g.zf))
        true = abs(np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum()) / 6
        assert vol[g.owner == 1].sum() == pytest.approx(true, rel=rel)
    # an open mesh is not closed
    assert not closed(tri[:-1])
