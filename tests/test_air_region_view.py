"""The air region's drawing geometry and drag arithmetic (no Qt)."""
from __future__ import annotations

import numpy as np
import pytest

from fyta.cfd.region import AirRegion, Envelope
from fyta.viewer import air_region_view as arv

LO, HI = (-10.0, -5.0, -12.0), (110.0, 65.0, 30.0)


def test_edges_and_faces():
    e = arv.box_edges(LO, HI)
    assert e.shape == (24, 3)
    # every edge along one axis only
    d = np.abs(e[1::2] - e[0::2])
    assert np.all((d > 0).sum(axis=1) == 1)
    f = arv.box_faces(LO, HI)
    assert f.shape == (36, 3)
    # the twelve triangles cover the six faces: total area
    tri = f.reshape(-1, 3, 3)
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    sx, sy, sz = (HI[a] - LO[a] for a in range(3))
    assert area.sum() == pytest.approx(2 * (sx * sy + sy * sz + sx * sz))
    for side in ("left", "above"):
        fe = arv.face_edges(LO, HI, side)
        assert fe.shape == (8, 3)


def test_face_centres_and_axes():
    c = arv.face_centres(LO, HI)
    assert c["right"] == pytest.approx((110.0, 30.0, 9.0))
    assert c["below"] == pytest.approx((50.0, 30.0, -12.0))
    assert arv.axis_of("front") == (1, -1.0)
    assert arv.axis_of("above") == (2, 1.0)


def test_plan_side_at():
    assert arv.plan_side_at(LO, HI, 110.3, 20.0, 0.5) == "right"
    assert arv.plan_side_at(LO, HI, 40.0, -5.2, 0.5) == "front"
    assert arv.plan_side_at(LO, HI, 40.0, 20.0, 0.5) is None
    assert arv.plan_side_at(LO, HI, 140.0, 20.0, 0.5) is None
    # near a corner: the nearer wall
    assert arv.plan_side_at(LO, HI, -10.1, -5.4, 0.5) == "left"
    assert arv.plan_side_at(LO, HI, -10.4, -5.1, 0.5) == "front"


def test_gravity_arrow_points_down():
    a = arv.gravity_arrow(LO, HI, (0.0, 0.0, -1.0))
    start, tip = a[0], a[1]
    assert tip[2] < start[2] and tip[0] > HI[0]
    assert np.allclose(tip[:2], start[:2])
    a = arv.gravity_arrow(LO, HI, (0.0, -1.0, 0.0))
    assert a[1][1] < a[0][1]
    # a small share of the box's largest extent long (120 mm along x)
    assert np.linalg.norm(a[1] - a[0]) == pytest.approx(arv.GRAVITY_ARROW_SHARE * 120.0)


def test_distance_to_segments():
    segs = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 0.0], [10.0, 10.0]])
    assert arv.distance_to_segments(segs, (5.0, 3.0)) == pytest.approx(3.0)
    assert arv.distance_to_segments(segs, (13.0, 5.0)) == pytest.approx(3.0)
    assert arv.distance_to_segments(segs, (-3.0, -4.0)) == pytest.approx(5.0)   # past an end
    assert arv.distance_to_segments(np.zeros((0, 2)), (0.0, 0.0)) == float("inf")


def test_drag_arithmetic():
    from fyta.viewer.region_editor import dragged, handle_moved, snap_clear
    env = Envelope(0.3, 0.0, 100.3, 60.0, 1.6)
    r = AirRegion((10, 10, 10, 10, 20, 10))
    # the right wall to x = 117.6 snapped to 1 mm: x 118, clearance 17.7
    assert snap_clear("right", 117.6 - 100.3, env, 1.0) == pytest.approx(118.0 - 100.3)
    assert snap_clear("left", 9.6, env, 1.0) == pytest.approx(0.3 - (-9.0))
    assert snap_clear("above", 20.4, env, 0.5) == pytest.approx(20.5)
    assert snap_clear("above", 20.4, env, 0.0) == pytest.approx(20.4)
    assert dragged(r, env, "back", 0.0, 50.0).clear("back") == 0.0     # not past the board
    assert handle_moved(r, env, "below", -25.0, 0.0).clear("below") == 0.0
    assert handle_moved(r, env, "above", 4.3, 1.0).clear("above") == pytest.approx(24.0)


def test_air_slice_quads():
    xf = np.array([0.0, 1.0, 3.0])
    yf = np.array([0.0, 2.0])
    vals = np.array([[10.0], [20.0]])
    keep = np.array([[True], [False]])
    pos, v = arv.slice_quads(xf, yf, 4.0, vals, keep)
    assert pos.shape == (6, 3) and np.all(pos[:, 2] == 4.0)
    assert np.all(v == 10.0)
    tri = pos.reshape(-1, 3, 3)
    area = 0.5 * np.abs(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])[:, 2]).sum()
    assert area == pytest.approx(2.0)                  # the one 1 x 2 cell
    assert arv.slice_layer(np.array([0.0, 1.0, 2.0, 3.0]), 1.5) == 1
    assert arv.slice_layer(np.array([0.0, 1.0, 2.0, 3.0]), 99.0) == 2


def test_velocity_arrows_on_a_plane():
    # the region is 120 x 70 x 42 mm
    pts, used = arv.plane_points(LO, HI, "level", 5.0, (10.0, 7.0, 99.0))
    assert used[:2] == (10.0, 7.0)
    assert len(pts) == 12 * 10 and np.all(pts[:, 2] == 5.0)
    xs = np.unique(pts[:, 0])
    assert np.diff(xs) == pytest.approx(10.0)          # the spacing asked for,
    assert xs[0] - LO[0] == pytest.approx(HI[0] - xs[-1])   # centred
    up, _ = arv.plane_points(LO, HI, "along_x", 30.0)
    assert np.all(up[:, 1] == 30.0) and np.ptp(up[:, 2]) > 0
    assert len(arv.plane_points(LO, HI, "level", 99.0)[0]) == 0     # out of the box
    # 3D: the whole region, 5 mm each way by default
    vol, used = arv.plane_points(LO, HI, "volume", 0.0)
    assert used == arv.ARROW_SPACING_MM and len(vol) == 24 * 14 * 8
    assert arv.arrow_axes("volume") == (0, 1, 2) and arv.arrow_axes("along_y") == (1, 2)
    # too fine: spread out evenly to the limit, and said
    vol, used = arv.plane_points(LO, HI, "volume", 0.0, (0.5, 0.5, 0.5), max_points=5000)
    assert len(vol) <= 5000 and used[0] == pytest.approx(used[2]) and used[0] > 0.5
    seg = arv.arrow_segments(np.array([[0.0, 0.0, 0.0]]), np.array([[2.0, 0.0, 0.0]]),
                             np.array([4.0]), np.array([0.0, 0.0, 1.0]))
    assert seg.shape == (6, 3)
    assert seg[1] == pytest.approx([4.0, 0.0, 0.0])    # the tip, 4 mm along the air
    wings = seg[[3, 5]]
    assert np.all(wings[:, 2] == 0.0) and wings[0, 1] == -wings[1, 1] != 0.0   # in the plane
    # an arrow along the plane's normal still gets wings
    seg = arv.arrow_segments(np.zeros((1, 3)), np.array([[0.0, 0.0, 1.0]]), np.array([1.0]),
                             np.array([0.0, 0.0, 1.0]))
    assert np.isfinite(seg).all() and np.ptp(seg[[3, 5]], axis=0).max() > 0


def test_3d_arrows_have_a_cone_for_a_head():
    pts = np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]])
    vec = np.array([[0.0, 0.0, 2.0], [1.0, 0.0, 0.0]])
    tris, nrm = arv.arrow_cones(pts, vec, np.array([10.0, 4.0]))
    n_side, per = arv.CONE_SIDES, arv.ARROW_TRIANGLES
    assert tris.shape == (2 * per * 3, 3) and nrm.shape == (2 * per, 3)
    # the first arrow points up: its tip at z 10, its head's base at 6.5
    first = tris[: per * 3]
    head = first[: 2 * n_side * 3]
    assert first[:, 2].max() == pytest.approx(10.0) and first[:, 2].min() == pytest.approx(0.0)
    r = np.hypot(head[:, 0], head[:, 1])
    assert r.max() == pytest.approx(arv.CONE_RADIUS * 10.0)
    # the side normals lean outward and up from the axis, the base's point down
    side_n = nrm[:n_side]
    assert np.all(side_n[:, 2] > 0)
    assert np.all(nrm[n_side:2 * n_side, 2] == pytest.approx(-1.0))
    # the shaft: a cylinder from the tail to the head's base, its sides
    # facing out, closed at its tail
    tube = first[2 * n_side * 3:].reshape(-1, 3, 3)
    walls = tube[: 2 * arv.SHAFT_SIDES]
    assert np.hypot(walls[..., 0], walls[..., 1]) == pytest.approx(arv.SHAFT_RADIUS * 10.0)
    assert walls[..., 2].max() == pytest.approx(10.0 * (1 - arv.CONE_LENGTH))
    wall_n = nrm[2 * n_side: 2 * n_side + 2 * arv.SHAFT_SIDES]
    mid = walls.mean(axis=1)
    assert np.all(np.einsum("ij,ij->i", wall_n[:, :2], mid[:, :2]) > 0)
    assert np.all(nrm[2 * n_side + 2 * arv.SHAFT_SIDES: per, 2] == pytest.approx(-1.0))
