"""Voxel grids of the model's parts: what is solid, what is air inside the
enclosure and what is outside, and conduction through a part.

**Filling** (:func:`fill`): a closed mesh is filled column by column (a
vertical line through each column's centre crosses the surface an even
number of times; between the first and second crossing is inside, and so
on). Column centres are nudged by a fraction of a voxel off the grid so a
line does not run exactly along an edge. A mesh that is not closed fills
wrongly; :func:`fill` cannot tell, but its volume against the mesh's
(:attr:`fyta.chassis.model.ModelPart.volume_mm3`) shows it.

**Walls** (:func:`mark_surface`): every voxel the surface passes through
(points on each triangle at most half a voxel apart), so a wall thinner
than a voxel still blocks the air in the flood fill.

**Inside and outside** (:class:`AirMap`): the parts (filled and their
surfaces marked) and the board in one grid with a margin; the air connected
to the margin is outside, the rest inside (6-connected flood, scipy
``ndimage.label``). A face of a part is inside when the voxel half a voxel
off it, along its outward normal, is inside air; outside when outside air;
in contact otherwise (another part or the board is there).

**Conduction** (:class:`VoxelSolid`): a part's filled voxels, each a node,
joined to its six neighbours through ``k h`` (W/K, h the voxel side), heat
in by volume, and each face of a voxel next to no voxel of its own an
exposed face of ``h^2`` (up, down or side). Staircased walls expose more
area than a sloped surface has (up to sqrt(3) times for a 45 degree slope
in two directions); the solver is told the true area and scales.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

#: Column centres are nudged by these fractions of a voxel (irrational-ish).
_JX, _JY = 0.0137, 0.0291

KIND_UP, KIND_DOWN, KIND_SIDE = 0, 1, 2
KIND_NAMES = ("up", "down", "side")


@dataclass
class Grid:
    origin: np.ndarray          # (3,) mm: the corner of voxel (0, 0, 0)
    h: float                    # mm
    shape: tuple[int, int, int]

    def centre(self, ijk: np.ndarray) -> np.ndarray:
        return self.origin + (np.asarray(ijk) + 0.5) * self.h

    def index(self, xyz: np.ndarray) -> np.ndarray:
        """Voxel indices of points (may be outside the grid)."""
        return np.floor((np.asarray(xyz) - self.origin) / self.h).astype(np.int64)

    def inside(self, ijk: np.ndarray) -> np.ndarray:
        ijk = np.atleast_2d(ijk)
        return np.all((ijk >= 0) & (ijk < np.array(self.shape)), axis=1)

    @classmethod
    def around(cls, lo, hi, h: float, margin: int = 2) -> Grid:
        lo = np.asarray(lo, float) - margin * h
        hi = np.asarray(hi, float) + margin * h
        shape = tuple(int(max(1, math.ceil((hi[k] - lo[k]) / h))) for k in range(3))
        return cls(lo, float(h), shape)  # type: ignore[arg-type]


def fill(tris: np.ndarray, grid: Grid, out: np.ndarray | None = None) -> np.ndarray:
    """The voxels of *grid* inside the closed mesh *tris* (k, 3, 3), as a
    boolean array (or-ed into *out* when given)."""
    nx, ny, nz = grid.shape
    occ = out if out is not None else np.zeros(grid.shape, dtype=bool)
    if not len(tris):
        return occ
    h, o = grid.h, grid.origin
    p = tris
    x0, y0 = p[:, 0, 0], p[:, 0, 1]
    e1 = p[:, 1, :2] - p[:, 0, :2]
    e2 = p[:, 2, :2] - p[:, 0, :2]
    det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    cols: list[np.ndarray] = []
    zs: list[np.ndarray] = []
    ix = (p[:, :, 0] - o[0]) / h
    iy = (p[:, :, 1] - o[1]) / h
    i_lo = np.clip(np.floor(ix.min(axis=1) - 0.5 - _JX).astype(np.int64), 0, nx - 1)
    i_hi = np.clip(np.ceil(ix.max(axis=1) - 0.5 - _JX).astype(np.int64), 0, nx - 1)
    j_lo = np.clip(np.floor(iy.min(axis=1) - 0.5 - _JY).astype(np.int64), 0, ny - 1)
    j_hi = np.clip(np.ceil(iy.max(axis=1) - 0.5 - _JY).astype(np.int64), 0, ny - 1)
    for t in np.nonzero(np.abs(det) > 1e-12)[0]:
        ii = np.arange(i_lo[t], i_hi[t] + 1)
        jj = np.arange(j_lo[t], j_hi[t] + 1)
        if not len(ii) or not len(jj):
            continue
        gx = o[0] + (ii + 0.5 + _JX) * h
        gy = o[1] + (jj + 0.5 + _JY) * h
        X, Y = np.meshgrid(gx, gy, indexing="ij")
        dx, dy = X - x0[t], Y - y0[t]
        a = (dx * e2[t, 1] - dy * e2[t, 0]) / det[t]
        b = (e1[t, 0] * dy - e1[t, 1] * dx) / det[t]
        m = (a >= 0) & (b >= 0) & (a + b <= 1)
        if not m.any():
            continue
        z = p[t, 0, 2] + a[m] * (p[t, 1, 2] - p[t, 0, 2]) + b[m] * (p[t, 2, 2] - p[t, 0, 2])
        I, J = np.meshgrid(ii, jj, indexing="ij")
        cols.append(I[m] * ny + J[m])
        zs.append(z)
    if not cols:
        return occ
    col = np.concatenate(cols)
    z = np.concatenate(zs)
    order = np.lexsort((z, col))
    col, z = col[order], z[order]
    # Pair the crossings in each column: rank within its column.
    start = np.r_[0, np.nonzero(np.diff(col))[0] + 1]
    counts = np.diff(np.r_[start, len(col)])
    rank = np.arange(len(col)) - np.repeat(start, counts)
    first = rank % 2 == 0
    nxt = np.r_[col[1:], -1]
    ok = first & (nxt == col)
    z0, z1, c = z[ok], z[np.nonzero(ok)[0] + 1], col[ok]
    k0 = np.ceil((z0 - o[2]) / h - 0.5).astype(np.int64)
    k1 = np.floor((z1 - o[2]) / h - 0.5).astype(np.int64)
    k0 = np.clip(k0, 0, nz)
    k1 = np.clip(k1, -1, nz - 1)
    keep = k1 >= k0
    diff = np.zeros((nx * ny, nz + 1), dtype=np.int16)
    np.add.at(diff, (c[keep], k0[keep]), 1)
    np.add.at(diff, (c[keep], k1[keep] + 1), -1)
    occ |= (np.cumsum(diff[:, :nz], axis=1) > 0).reshape(nx, ny, nz)
    return occ


def mark_surface(tris: np.ndarray, grid: Grid, out: np.ndarray) -> np.ndarray:
    """Mark every voxel the surface of *tris* passes through."""
    h = grid.h
    for t in tris:
        edge = max(np.linalg.norm(t[1] - t[0]), np.linalg.norm(t[2] - t[1]),
                   np.linalg.norm(t[0] - t[2]))
        n = max(1, int(math.ceil(edge / (0.5 * h))))
        a, b = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
        m = a + b <= n
        a, b = a[m] / n, b[m] / n
        pts = t[0] + a[:, None] * (t[1] - t[0]) + b[:, None] * (t[2] - t[0])
        ijk = grid.index(pts)
        ok = grid.inside(ijk)
        ijk = ijk[ok]
        out[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True
    return out


@dataclass
class AirMap:
    grid: Grid
    #: 0 solid, 1 outside air, 2 inside air.
    state: np.ndarray

    @property
    def enclosed(self) -> bool:
        return bool((self.state == 2).any())

    @property
    def inside_volume_mm3(self) -> float:
        return float((self.state == 2).sum()) * self.grid.h ** 3

    def classify(self, points: np.ndarray) -> np.ndarray:
        """0 solid (in contact), 1 outside, 2 inside, for each point."""
        ijk = self.grid.index(points)
        ok = self.grid.inside(ijk)
        out = np.ones(len(points), dtype=np.int8)
        ijk = ijk[ok]
        out[ok] = self.state[ijk[:, 0], ijk[:, 1], ijk[:, 2]]
        return out

    def classify_faces(self, points: np.ndarray, normals: np.ndarray,
                       steps: int = 4) -> np.ndarray:
        """The air a face looks into: stepping out from *points* along the
        outward *normals* half a voxel at a time (the voxels the surface
        passes through are solid), the first air met; solid all the way
        (two voxels' worth): in contact with something."""
        out = np.zeros(len(points), dtype=np.int8)
        todo = np.arange(len(points))
        for k in range(1, steps + 1):
            if not len(todo):
                break
            st = self.classify(points[todo] + normals[todo] * (0.5 * k * self.grid.h))
            hit = st > 0
            out[todo[hit]] = st[hit]
            todo = todo[~hit]
        return out


def air_map(solids: list[np.ndarray], h: float) -> AirMap:
    """Inside and outside air around *solids* (triangle arrays in the board
    frame; the board itself as one of them, :func:`fyta.chassis.model.
    prism_tris`)."""
    from scipy import ndimage
    allv = np.concatenate([s.reshape(-1, 3) for s in solids])
    grid = Grid.around(allv.min(axis=0), allv.max(axis=0), h, margin=2)
    occ = np.zeros(grid.shape, dtype=bool)
    for s in solids:
        fill(s, grid, occ)
        mark_surface(s, grid, occ)
    air = ~occ
    labels, _n = ndimage.label(air)
    edge = np.unique(np.concatenate([labels[0].ravel(), labels[-1].ravel(),
                                     labels[:, 0].ravel(), labels[:, -1].ravel(),
                                     labels[:, :, 0].ravel(), labels[:, :, -1].ravel()]))
    outside = np.isin(labels, edge[edge > 0])
    state = np.zeros(grid.shape, dtype=np.int8)
    state[outside] = 1
    state[air & ~outside] = 2
    return AirMap(grid, state)


@dataclass
class VoxelSolid:
    """A part as conducting voxels (see the module doc)."""
    grid: Grid
    #: (n, 3) voxel indices and (n, 3) centres (mm, board frame).
    ijk: np.ndarray
    centres: np.ndarray
    #: Neighbour pairs (m, 2), local node numbers.
    pairs: np.ndarray
    #: Exposed faces: node, kind (up / down / side), outward unit normal,
    #: the point just off the face (mm).
    face_node: np.ndarray
    face_kind: np.ndarray
    face_normal: np.ndarray
    face_point: np.ndarray
    #: The mesh's own area over the voxels' exposed area: each face's area
    #: is h^2 times this, so the solid loses heat from its true area.
    area_scale: float = 1.0
    notes: list[str] = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.ijk)

    @property
    def face_area_mm2(self) -> float:
        return self.grid.h ** 2 * self.area_scale


def voxel_solid(tris: np.ndarray, h: float, area_mm2: float | None = None,
                volume_mm3: float | None = None) -> VoxelSolid:
    """A part's conducting voxels at side *h* (mm). A part thinner than
    its voxels (its filled voxels hold under 70 % of *volume_mm3*) is
    carried by the voxels its surface passes through as well."""
    v = tris.reshape(-1, 3)
    grid = Grid.around(v.min(axis=0), v.max(axis=0), h, margin=1)
    occ = fill(tris, grid)
    notes = []
    if not occ.any() or (volume_mm3 and occ.sum() * h ** 3 < 0.7 * volume_mm3):
        mark_surface(tris, grid, occ)
        notes.append(f"thinner than two of its {h:.2g} mm voxels: carried by its surface's "
                     "voxels, their conductivity scaled to its real volume")
    return from_occupancy(grid, occ, area_mm2, notes)


def from_occupancy(grid: Grid, occ: np.ndarray, area_mm2: float | None = None,
                   notes: list[str] | None = None) -> VoxelSolid:
    """The conducting voxels of an occupancy array on *grid*."""
    h = grid.h
    ijk = np.argwhere(occ)
    n = len(ijk)
    idx = -np.ones(grid.shape, dtype=np.int64)
    idx[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = np.arange(n)
    pairs = []
    fn, fk, fnorm = [], [], []
    for axis in range(3):
        step = np.zeros(3, dtype=np.int64)
        step[axis] = 1
        for sgn in (1, -1):
            nb = ijk + sgn * step
            ok = np.all((nb >= 0) & (nb < np.array(grid.shape)), axis=1)
            j = np.full(n, -1, dtype=np.int64)
            j[ok] = idx[nb[ok, 0], nb[ok, 1], nb[ok, 2]]
            if sgn == 1:
                has = j >= 0
                pairs.append(np.stack([np.nonzero(has)[0], j[has]], axis=1))
            open_ = np.nonzero(j < 0)[0]
            fn.append(open_)
            kind = (KIND_UP if sgn == 1 else KIND_DOWN) if axis == 2 else KIND_SIDE
            fk.append(np.full(len(open_), kind, dtype=np.int8))
            nrm = np.zeros(3)
            nrm[axis] = sgn
            fnorm.append(np.tile(nrm, (len(open_), 1)))
    pairs_a = np.concatenate(pairs) if pairs else np.zeros((0, 2), np.int64)
    face_node = np.concatenate(fn)
    face_normal = np.concatenate(fnorm)
    centres = grid.centre(ijk)
    face_point = centres[face_node] + face_normal * (0.5 * h + 0.25 * h)
    exposed = len(face_node) * h * h
    scale = 1.0
    if area_mm2 is not None and exposed > 0:
        scale = float(min(max(area_mm2 / exposed, 0.2), 5.0))
    return VoxelSolid(grid, ijk, centres, pairs_a, face_node, np.concatenate(fk),
                      face_normal, face_point, scale, list(notes or []))


def auto_voxel(thickness_mm: float, extent: np.ndarray, budget: int = 150_000,
               volume_mm3: float | None = None) -> float:
    """A voxel side for a part: half its wall thickness (two voxels across
    a wall), no smaller than 0.2 mm, larger when the part would take more
    than *budget* voxels."""
    h = max(0.5 * thickness_mm, 0.2)
    vol = volume_mm3 if volume_mm3 else float(np.prod(np.maximum(extent, h)))
    while vol / h ** 3 > budget:
        h *= 1.25
    return float(h)
