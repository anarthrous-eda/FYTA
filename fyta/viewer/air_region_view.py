"""The air region (fyta.cfd.region) as drawn on the board view: its box's
edges and faces, one face's edges picked out, the gravity arrow, which
wall of the box a point in the plan view is on (for dragging it in editor
mode), and the solved air's velocity arrows on a plane through it. No Qt
here.

Positions are the board's frame (mm): x and y as the design, z up from the
top face (the bottom face at -thickness), drawn at those true heights in
3D too: the layer spacing only pulls the layers apart.
"""
from __future__ import annotations

import numpy as np

from fyta.cfd.region import SIDES

Vec3 = tuple[float, float, float]

#: The box's eight corners as (x, y, z) picks from (lo, hi): 0 lo, 1 hi.
_CORNERS = [(i, j, k) for k in (0, 1) for j in (0, 1) for i in (0, 1)]
#: Its twelve edges, as corner index pairs.
_EDGES = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7),
          (0, 4), (1, 5), (2, 6), (3, 7)]
#: Each side's face: the axis it is across and which end (0 lo, 1 hi).
_FACE = {"left": (0, 0), "right": (0, 1), "front": (1, 0), "back": (1, 1),
         "below": (2, 0), "above": (2, 1)}
#: The plan view's walls (the four that stand up from it).
PLAN_SIDES = ("left", "right", "front", "back")
#: Each plan wall's edge in :func:`plan_edges` (front, right, back, left).
PLAN_EDGE_ORDER = {"front": 0, "right": 1, "back": 2, "left": 3}


def _corners(lo: Vec3, hi: Vec3) -> np.ndarray:
    b = (lo, hi)
    return np.array([[b[i][0], b[j][1], b[k][2]] for i, j, k in _CORNERS], np.float64)


def box_edges(lo: Vec3, hi: Vec3) -> np.ndarray:
    """The box's twelve edges as GL_LINES vertex pairs (24, 3)."""
    c = _corners(lo, hi)
    return np.array([c[e] for pair in _EDGES for e in pair], np.float64)


def face_edges(lo: Vec3, hi: Vec3, side: str) -> np.ndarray:
    """The four edges of one face (8, 3)."""
    axis, end = _FACE[side]
    c = _corners(lo, hi)
    on = [n for n, ijk in enumerate(_CORNERS) if ijk[axis] == end]
    return np.array([c[e] for a, b in _EDGES if a in on and b in on for e in (a, b)],
                    np.float64)


def box_faces(lo: Vec3, hi: Vec3, sides=SIDES) -> np.ndarray:
    """Two triangles per face of *sides* (6k, 3)."""
    c = _corners(lo, hi)
    out = []
    for side in sides:
        axis, end = _FACE[side]
        on = [n for n, ijk in enumerate(_CORNERS) if ijk[axis] == end]
        # The four corners in order round the face: the two other axes'
        # (lo, lo), (hi, lo), (hi, hi), (lo, hi).
        u, v = [a for a in range(3) if a != axis]
        q = sorted(on, key=lambda n: (_CORNERS[n][v], _CORNERS[n][u]))
        a, b, d, e = q[0], q[1], q[3], q[2]
        out += [c[a], c[b], c[d], c[a], c[d], c[e]]
    return np.array(out, np.float64).reshape(-1, 3)


def face_centres(lo: Vec3, hi: Vec3) -> dict[str, Vec3]:
    """Each face's centre: where its 3D handle is drawn."""
    mid = [0.5 * (lo[a] + hi[a]) for a in range(3)]
    out: dict[str, Vec3] = {}
    for side in SIDES:
        axis, end = _FACE[side]
        p = list(mid)
        p[axis] = (lo, hi)[end][axis]
        out[side] = (p[0], p[1], p[2])
    return out


def axis_of(side: str) -> tuple[int, float]:
    """The axis a face moves along and the sign of its outward direction."""
    axis, end = _FACE[side]
    return axis, (1.0 if end else -1.0)


def slice_layer(zf: np.ndarray, z: float) -> int:
    """The grid's cell layer holding the height *z* (clamped)."""
    return int(np.clip(np.searchsorted(zf, z) - 1, 0, len(zf) - 2))


def slice_quads(xf: np.ndarray, yf: np.ndarray, z: float, values: np.ndarray,
                keep: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(positions (6k, 3), value per vertex (6k,))``: two triangles per
    cell of a plan grid at height *z*, for the cells where *keep* (nx, ny);
    each carries its cell's value (flat shading, cell by cell)."""
    ii, jj = np.nonzero(keep)
    if not len(ii):
        return np.zeros((0, 3)), np.zeros(0)
    x0, x1 = xf[ii], xf[ii + 1]
    y0, y1 = yf[jj], yf[jj + 1]
    zz = np.full(len(ii), float(z))
    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y0), (x1, y1), (x0, y1)]
    pos = np.stack([np.stack([cx, cy, zz], axis=1) for cx, cy in corners], axis=1)
    vals = np.repeat(values[ii, jj], 6)
    return pos.reshape(-1, 3), vals


def plan_edges(lo: Vec3, hi: Vec3) -> np.ndarray:
    """The box seen from above: its four plan edges (8, 2)."""
    x0, y0, x1, y1 = lo[0], lo[1], hi[0], hi[1]
    return np.array([[x0, y0], [x1, y0], [x1, y0], [x1, y1], [x1, y1], [x0, y1],
                     [x0, y1], [x0, y0]], np.float64)


def plan_side_at(lo: Vec3, hi: Vec3, x: float, y: float, tol: float) -> str | None:
    """The plan wall (left, right, front or back) within *tol* of (x, y),
    the nearest one; None when none is."""
    x0, y0, x1, y1 = lo[0], lo[1], hi[0], hi[1]
    best, side = tol, None
    if y0 - tol <= y <= y1 + tol:
        for s, d in (("left", abs(x - x0)), ("right", abs(x - x1))):
            if d <= best:
                best, side = d, s
    if x0 - tol <= x <= x1 + tol:
        for s, d in (("front", abs(y - y0)), ("back", abs(y - y1))):
            if d <= best:
                best, side = d, s
    return side


def gravity_arrow(lo: Vec3, hi: Vec3, g: Vec3) -> np.ndarray:
    """An arrow along gravity *g* (a unit vector along an axis) just outside
    the box's +x side, a quarter of the box's extent along *g* long: the
    shaft and two barbs as GL_LINES pairs (6, 3)."""
    lo_a, hi_a = np.asarray(lo, float), np.asarray(hi, float)
    size = hi_a - lo_a
    gv = np.asarray(g, float)
    axis = int(np.argmax(np.abs(gv)))
    length = 0.25 * size[axis]
    mid = 0.5 * (lo_a + hi_a)
    start = mid.copy()
    start[0] = hi_a[0] + 0.08 * max(size[0], size[1])
    start[axis] = mid[axis] + 0.5 * length * (-np.sign(gv[axis]))
    tip = start + gv * length
    # Barbs in the plane of the arrow and x (or y, for an arrow along x).
    side = np.zeros(3)
    side[1 if axis == 0 else 0] = 1.0
    back = -gv * 0.3 * length
    barbs = [tip + back + 0.15 * length * side, tip + back - 0.15 * length * side]
    return np.array([start, tip, tip, barbs[0], tip, barbs[1]], np.float64)


#: The velocity arrows' planes: level (z fixed), upright along x (y fixed),
#: upright along y (x fixed); each one's fixed axis.
ARROW_PLANES = {"level": 2, "along_x": 1, "along_y": 0}
#: Arrows along the plane's longer side.
ARROWS_ALONG = 36


def plane_points(lo: Vec3, hi: Vec3, plane: str, at: float,
                 n_long: int = ARROWS_ALONG) -> tuple[np.ndarray, float]:
    """``(points (n, 3), spacing)``: an even lattice over the region's
    section by *plane* (:data:`ARROW_PLANES`) at the fixed coordinate *at*
    (mm), *n_long* points along its longer side, half a spacing in from the
    walls. None of it when *at* is outside the region."""
    fixed = ARROW_PLANES[plane]
    if not lo[fixed] <= at <= hi[fixed]:
        return np.zeros((0, 3)), 0.0
    a, b = (ax for ax in range(3) if ax != fixed)
    la, lb = hi[a] - lo[a], hi[b] - lo[b]
    step = max(la, lb) / max(n_long, 1)
    if step <= 0:
        return np.zeros((0, 3)), 0.0
    na, nb = max(int(la / step), 1), max(int(lb / step), 1)
    ca = lo[a] + (np.arange(na) + 0.5) * la / na
    cb = lo[b] + (np.arange(nb) + 0.5) * lb / nb
    ga, gb = np.meshgrid(ca, cb, indexing="ij")
    pts = np.empty((ga.size, 3))
    pts[:, a] = ga.ravel()
    pts[:, b] = gb.ravel()
    pts[:, fixed] = at
    return pts, float(step)


def arrow_segments(pts: np.ndarray, vec: np.ndarray, length: np.ndarray,
                   normal: np.ndarray) -> np.ndarray:
    """GL_LINES vertices (6 per arrow: the shaft and two head wings) for
    arrows from *pts* (n, 3) along *vec* (n, 3), each *length* (n,) long,
    the wings in the plane through the arrow square to *normal* (or square
    to the arrow and z when the arrow runs along *normal*)."""
    n = len(pts)
    if not n:
        return np.zeros((0, 3))
    d = vec / np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-30)
    side = np.cross(d, np.broadcast_to(np.asarray(normal, float), d.shape))
    bad = np.linalg.norm(side, axis=1) < 1e-6
    if bad.any():
        side[bad] = np.cross(d[bad], np.array([0.0, 1.0, 0.0]) if abs(normal[2]) > 0.5
                             else np.array([0.0, 0.0, 1.0]))
    side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-30)
    L = np.asarray(length, float)[:, None]
    tip = pts + d * L
    back = tip - 0.35 * L * d
    w1 = back + 0.2 * L * side
    w2 = back - 0.2 * L * side
    out = np.stack([pts, tip, tip, w1, tip, w2], axis=1)
    return out.reshape(-1, 3)
