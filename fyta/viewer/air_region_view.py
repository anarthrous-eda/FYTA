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
#: The gravity arrow's length as a share of the box's largest extent.
GRAVITY_ARROW_SHARE = 0.08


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
    the box's +x side, :data:`GRAVITY_ARROW_SHARE` of the box's largest
    extent long: the shaft and two barbs as GL_LINES pairs (6, 3)."""
    lo_a, hi_a = np.asarray(lo, float), np.asarray(hi, float)
    size = hi_a - lo_a
    gv = np.asarray(g, float)
    axis = int(np.argmax(np.abs(gv)))
    length = GRAVITY_ARROW_SHARE * float(size.max())
    mid = 0.5 * (lo_a + hi_a)
    start = mid.copy()
    start[0] = hi_a[0] + 0.05 * max(size[0], size[1])
    start[axis] = mid[axis] + 0.5 * length * (-np.sign(gv[axis]))
    tip = start + gv * length
    # Barbs in the plane of the arrow and x (or y, for an arrow along x).
    side = np.zeros(3)
    side[1 if axis == 0 else 0] = 1.0
    back = -gv * 0.3 * length
    barbs = [tip + back + 0.15 * length * side, tip + back - 0.15 * length * side]
    return np.array([start, tip, tip, barbs[0], tip, barbs[1]], np.float64)


def distance_to_segments(segs: np.ndarray, p: tuple[float, float]) -> float:
    """The distance from the point *p* to the nearest of the 2D line
    segments *segs* (GL_LINES pairs, (2k, 2)); inf when there are none."""
    if len(segs) < 2:
        return float("inf")
    a, b = segs[0::2, :2], segs[1::2, :2]
    q = np.asarray(p, float)
    ab = b - a
    t = np.clip(np.einsum("ij,ij->i", q - a, ab)
                / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-30), 0.0, 1.0)
    return float(np.linalg.norm(a + t[:, None] * ab - q, axis=1).min())


#: The velocity arrows' planes: level (z fixed), upright along x (y fixed),
#: upright along y (x fixed); each one's fixed axis. "volume" fills the
#: whole region (no fixed axis).
ARROW_PLANES = {"level": 2, "along_x": 1, "along_y": 0, "volume": None}
#: The arrows' spacing along x, y and z by default (mm).
ARROW_SPACING_MM = (5.0, 5.0, 5.0)
#: At most this many arrows: a finer lattice is spread out evenly to it.
MAX_ARROWS = 150_000


def arrow_axes(plane: str) -> tuple[int, ...]:
    """The axes the arrows are spaced along on *plane*."""
    fixed = ARROW_PLANES[plane]
    return tuple(a for a in range(3) if a != fixed)


def plane_points(lo: Vec3, hi: Vec3, plane: str, at: float,
                 spacing: tuple[float, float, float] = ARROW_SPACING_MM,
                 max_points: int = MAX_ARROWS
                 ) -> tuple[np.ndarray, tuple[float, float, float]]:
    """``(points (n, 3), spacing used (x, y, z) mm)``: a lattice over the
    region's section by *plane* (:data:`ARROW_PLANES`) at the fixed
    coordinate *at* (mm), or through the whole region ("volume"), *spacing*
    apart along each of its axes and centred in the region. Past
    *max_points* every spacing grows by one factor until it fits (the
    spacing returned says so). None of it when *at* is outside the region."""
    fixed = ARROW_PLANES[plane]
    axes = arrow_axes(plane)
    if fixed is not None and not lo[fixed] <= at <= hi[fixed]:
        return np.zeros((0, 3)), tuple(spacing)
    sp = [max(float(spacing[a]), 1e-3) for a in range(3)]
    span = [hi[a] - lo[a] for a in range(3)]

    def counts() -> list[int]:
        return [max(int(span[a] // sp[a]), 1) for a in axes]

    n = counts()
    total = int(np.prod(n))
    if total > max_points:
        k = (total / max_points) ** (1.0 / len(axes))
        for a in axes:
            sp[a] *= k
        n = counts()
    lines = []
    for a, m in zip(axes, n, strict=True):
        start = lo[a] + 0.5 * (span[a] - (m - 1) * sp[a])
        lines.append(start + sp[a] * np.arange(m))
    grids = np.meshgrid(*lines, indexing="ij")
    pts = np.empty((grids[0].size, 3))
    for a, g in zip(axes, grids, strict=True):
        pts[:, a] = g.ravel()
    if fixed is not None:
        pts[:, fixed] = at
    return pts, (sp[0], sp[1], sp[2])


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


#: A 3D arrow's head: its length and its base's radius, as shares of the
#: arrow's length; the cone's sides.
CONE_LENGTH = 0.35
CONE_RADIUS = 0.13
CONE_SIDES = 8
#: A 3D arrow's shaft: a cylinder this share of the arrow's length in
#: radius, with these sides, closed at its tail.
SHAFT_RADIUS = 0.045
SHAFT_SIDES = 6
#: The triangles of one 3D arrow: the cone's sides and base, the shaft's
#: sides (two a side) and tail.
ARROW_TRIANGLES = 2 * CONE_SIDES + 3 * SHAFT_SIDES


def _rings(centre: np.ndarray, radius: np.ndarray, u: np.ndarray, v: np.ndarray,
           sides: int) -> np.ndarray:
    """A ring of *sides* points round each *centre* (n, 3), *radius* (n, 1)
    out in the plane of *u* and *v*: (n, sides, 3)."""
    ang = np.linspace(0.0, 2.0 * np.pi, sides + 1)[:-1]
    return centre[:, None, :] + radius[:, None, :] * (
        np.cos(ang)[None, :, None] * u[:, None, :] + np.sin(ang)[None, :, None] * v[:, None, :])


def arrow_cones(pts: np.ndarray, vec: np.ndarray, length: np.ndarray
                ) -> tuple[np.ndarray, np.ndarray]:
    """Solid 3D arrows: ``(triangles (n * ARROW_TRIANGLES * 3, 3), each
    triangle's unit normal (n * ARROW_TRIANGLES, 3))``, each arrow's
    :data:`ARROW_TRIANGLES` together. Each arrow runs from *pts* along
    *vec*, *length* long: its head a cone ending at the tip,
    :data:`CONE_LENGTH` of the arrow long and :data:`CONE_RADIUS` of it
    wide, closed at its base; its shaft a cylinder :data:`SHAFT_RADIUS` of
    it wide from *pts* to the head's base, closed at its tail."""
    n = len(pts)
    if not n:
        return np.zeros((0, 3)), np.zeros((0, 3))
    d = vec / np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-30)
    # two unit vectors square to each arrow
    helper = np.where(np.abs(d[:, 2:3]) < 0.9, np.array([0.0, 0.0, 1.0]),
                      np.array([1.0, 0.0, 0.0]))
    u = np.cross(d, helper)
    u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-30)
    v = np.cross(d, u)
    L = np.asarray(length, float)[:, None]
    tip = pts + d * L
    base = tip - CONE_LENGTH * L * d

    def fan(centre: np.ndarray, ring: np.ndarray, out: bool) -> np.ndarray:
        """Triangles from *centre* to each edge of *ring*, wound to face
        along the arrow (*out*) or back."""
        nxt = np.roll(ring, -1, axis=1)
        c = np.broadcast_to(centre[:, None, :], ring.shape)
        return np.stack([c, ring, nxt] if out else [c, nxt, ring], axis=2)

    cone = _rings(base, CONE_RADIUS * L, u, v, CONE_SIDES)
    head = np.concatenate([fan(tip, cone, True), fan(base, cone, False)], axis=1)
    tail = _rings(pts, SHAFT_RADIUS * L, u, v, SHAFT_SIDES)
    top = _rings(base, SHAFT_RADIUS * L, u, v, SHAFT_SIDES)
    t1, b1 = np.roll(tail, -1, axis=1), np.roll(top, -1, axis=1)
    tube = np.concatenate([np.stack([tail, t1, b1], axis=2),
                           np.stack([tail, b1, top], axis=2)], axis=1)
    tris = np.concatenate([head, tube, fan(pts, tail, False)], axis=1)
    nrm = np.cross(tris[:, :, 1] - tris[:, :, 0], tris[:, :, 2] - tris[:, :, 0])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=2, keepdims=True), 1e-30)
    return tris.reshape(-1, 3), nrm.reshape(-1, 3)
