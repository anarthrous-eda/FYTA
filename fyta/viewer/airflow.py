# Adapted from FYPA fypa/viewer/current_flow.py on feature/current-flow, based on
# commit b06a78f (working tree blob 6d7deb0). Use the solved air cells and 3D arc lengths.
# AGPL-3.0-or-later. See NOTICE.
"""Sample and trace the solved air in board coordinates (mm), with speed in m/s."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.spatial import KDTree

from fyta.viewer.air_region_view import ARROW_PLANES, ARROW_SPACING_MM, arrow_axes, plane_points


@dataclass(frozen=True)
class FlowStyle:
    mode: str = "Adaptive"
    density: int = 30
    size: int = 100
    length: str = "Square root"
    colour: str = "Magnitude"
    minimum: int = 0
    lines: bool = True
    animate: bool = False

    def scale(self, strength):
        if self.length == "Uniform":
            return np.ones_like(strength)
        if self.length == "Proportional":
            return strength
        return 0.20 + 0.65 * np.sqrt(strength)

    @classmethod
    def load(cls, saved):
        values = asdict(cls())
        if isinstance(saved, dict):
            for key, choices in (("mode", ("Grid", "Adaptive", "Streamlines")),
                                 ("length", ("Uniform", "Proportional", "Square root")),
                                 ("colour", ("White", "Black", "Magnitude"))):
                if saved.get(key) in choices:
                    values[key] = saved[key]
            for key, lo, hi in (("density", 5, 300), ("size", 40, 160), ("minimum", 0, 100)):
                value = saved.get(key)
                if type(value) is int:
                    values[key] = max(lo, min(value, hi))
            for key in ("lines", "animate"):
                if isinstance(saved.get(key), bool):
                    values[key] = saved[key]
        return cls(**values)


# Saved projects predating the mode selector keep their original arrows.
GRID = FlowStyle(mode="Grid", length="Proportional", minimum=2)


@dataclass
class Samples:
    """Grid and Adaptive hold starts and displacements. Paths hold line pairs."""
    xyz: np.ndarray
    delta: np.ndarray | None
    strength: np.ndarray
    fastest: float
    spacing: tuple[float, ...] = ()
    arc: np.ndarray | None = None


def _velocity(air, pts, project):
    vel = np.array(air.velocity_at(pts), dtype=float, copy=True)
    ok = np.isfinite(vel).all(axis=1)
    if project is not None:
        vel[:, project] = 0.
    vel[~ok] = 0.
    speed = np.linalg.norm(vel, axis=1)
    direction = np.divide(vel, speed[:, None], out=np.zeros_like(vel), where=speed[:, None] > 0.)
    return direction, speed


def _strength(speed, levels):
    lo, hi = levels
    return np.clip((speed - lo) / max(hi - lo, 1e-12), 0., 1.)


def _grids(air):
    grid = getattr(air, "grid", None)
    if grid is not None:
        yield grid
    nested = getattr(air, "nested", None)
    if nested is not None and getattr(air, "outer_result", None) is not None:
        yield nested.outer


def _candidates(air, low, high, axes, spacing):
    """Cover coarse cells evenly and include centres of narrow air passages."""
    count = int(np.clip(6 * np.prod((high - low)[axes] / spacing), 64, 60_000))
    # Incommensurate strides avoid a second regular lattice on the plane.
    frac = np.arange(1, count + 1)[:, None] * np.sqrt([2., 3., 5.]) % 1
    batches = [low + (high - low) * frac]
    for grid in _grids(air):
        centres = []
        for axis, edges in enumerate((grid.xf, grid.yf, grid.zf)):
            if axis in axes:
                centres.append((edges[1:] + edges[:-1]) * 0.5)
            elif edges[0] <= low[axis] <= edges[-1]:
                centres.append(np.array([low[axis]]))
            else:
                break
        if len(centres) == 3:
            shape = tuple(map(len, centres))
            total = int(np.prod(shape))
            idx = np.linspace(0, total - 1, min(total, 40_000), dtype=int)
            loc = np.unravel_index(idx, shape)
            pts = np.column_stack([c[i] for c, i in zip(centres, loc, strict=True)])
            batches.append(pts[((pts >= low) & (pts <= high)).all(axis=1)])
    return np.concatenate(batches)


def _seeds(coords, directions, strength, stream):
    """Prefer faster air and bends, leaving more room between slower arrows."""
    # Reduce dense CFD patches to a few candidates per nominal spacing first.
    bins = (coords / .45).astype(int)
    # Fine spacings can leave most of the volume's bins empty.
    flat = np.ravel_multi_index(bins.T, bins.max(axis=0) + 1)
    occupied, keys = np.unique(flat, return_inverse=True)
    score = strength * (1 - .1 * ((coords / .45 - bins - .5) ** 2).sum(axis=1))
    best = np.zeros(len(occupied))
    np.maximum.at(best, keys, score)
    win = np.flatnonzero(score == best[keys])
    ids = np.full(len(best), -1)
    ids[keys[win]] = win
    ids = ids[ids >= 0]
    tree = KDTree(coords[ids])
    rank = np.sqrt(strength[ids])
    if len(ids) > 1:
        dist, near = tree.query(coords[ids], k=min(len(ids), 5))
        dots = np.einsum("ij,ikj->ik", directions[ids], directions[ids[near]])
        rank += .35 * np.where(dist < 1., np.clip(1 - dots, 0, 1), 0.).max(axis=1)
    taken = np.zeros(len(ids), bool)
    chosen = []
    # Break ties in candidate order so the cap cannot crop a uniform field
    # to the first few rows of bins.
    for i in np.lexsort((ids, -rank)):
        if taken[i]:
            continue
        chosen.append(ids[i])
        if len(chosen) >= (1600 if stream else 12000):
            break
        radius = max(.68, 1.7 - rank[i]) * (1.6 if stream else 1.)
        taken[tree.query_ball_point(coords[ids[i]], radius)] = True
    return np.asarray(chosen)


def _faces(air, low, high):
    # Include both sets of faces so no step can skip a finer cell at a nest boundary.
    grids = list(_grids(air))
    faces = []
    for i, attr in enumerate(("xf", "yf", "zf")):
        edges = np.concatenate([[low[i], high[i]], *[getattr(g, attr) for g in grids]])
        faces.append(np.unique(edges[(edges >= low[i]) & (edges <= high[i])]))
    return faces


def _walk(air, starts, directions, strengths, project, levels, minimum, faces, pitch,
          sign, reach=None):
    """Advance all active rays to the next cell face. Finite rays clip a straight
    arrow. Streamlines pick up the next cell's velocity in either direction."""
    stream = reach is None
    n = len(starts)
    pts = starts.copy()
    rays = directions * sign
    active = np.arange(n)
    steps = 256 if stream else 64
    eps = pitch * 1.e-9
    if stream:
        path = np.empty((n, steps + 1, 4))
        path[:, 0, :3] = pts
        path[:, 0, 3] = strengths
        counts = np.ones(n, int)
    else:
        left = reach.copy()
    for k in range(1, steps + 1):
        if not len(active):
            break
        pos, vec = pts[active], rays[active]
        # Bound the step in coarse cells too, for path spacing and arrowheads.
        travel = np.full(len(pos), pitch * .34)
        for a, edges in enumerate(faces):
            if a == project:
                continue
            x, v = pos[:, a], vec[:, a]
            i = np.searchsorted(edges, x)
            boundary = edges[np.clip(i - (v < 0), 0, len(edges)-1)]
            d = np.divide(boundary - x, v, out=np.full_like(x, np.inf), where=abs(v) > 1.e-12)
            travel = np.minimum(travel, np.maximum(0., d) + eps)
        if not stream:
            travel = np.minimum(travel, left[active])
            left[active] -= travel
        dest = pos + vec * travel[:, None]
        direction, speed = _velocity(air, dest, project)
        strength = _strength(speed, levels)
        ok = (speed > 0.) & (strength > 1.e-9) & (strength >= minimum)
        for a, edges in enumerate(faces):
            ok &= (dest[:, a] >= edges[0]) & (dest[:, a] <= edges[-1])
        # Stop at the face if the cell beyond is solid or outside the scale.
        end = pos + vec * np.maximum(travel - eps, 0.)[:, None]
        pts[active] = np.where(ok[:, None], dest, end)
        if stream:
            path[active, k, :3] = pts[active]
            path[active, k, 3] = np.where(ok, strength, path[active, k-1, 3])
            counts[active] += 1
            # Discontinuous adjacent cell values can point back at a shared face.
            ok &= (travel > 2 * eps) | (k == 1)
            rays[active] = direction * sign
        else:
            ok &= left[active] > eps
        active = active[ok]
    if stream:
        return [row[:npts] for row, npts in zip(path, counts, strict=True)]
    return pts


def _separate(left, right, low, axes, spacing, pitch):
    """Trim two neighbouring paths where they merge, without joining them."""
    occupied = set()
    offsets = np.indices([3] * len(axes)).reshape(len(axes), -1).T - 1
    for before, after in zip(left, right, strict=True):
        points = np.concatenate((before[:0:-1], after))
        bins = np.floor((points[:, axes] - low[axes]) / (.44 * spacing)).astype(int)
        mid = len(before) - 1
        if tuple(bins[mid]) in occupied:
            continue
        start = mid
        while start and tuple(bins[start-1]) not in occupied:
            start -= 1
        stop = mid+1
        while stop < len(points) and tuple(bins[stop]) not in occupied:
            stop += 1
        line = points[start:stop]
        length = np.linalg.norm(np.diff(line[:, :3], axis=0), axis=1)
        if length.sum() < .35 * pitch:
            continue
        block = bins[start:stop, None, :] + offsets
        occupied.update(map(tuple, block.reshape(-1, len(axes))))
        yield line[np.r_[True, length > 1.e-10 * pitch]]


def _stream_vertices(paths, pitch):
    """One moving head at most per GL line pair. Arc coordinates advance
    together, so the GPU only needs a new phase on each animation frame."""
    lengths = np.array([len(p) for p in paths])
    points = np.concatenate(paths)
    end = np.cumsum(lengths) - 1
    start = end - lengths + 1
    dist = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points[:, :3], axis=0), axis=1))]
    spans = dist[end] - dist[start]
    counts = np.maximum(1, np.rint(spans / (1.35 * pitch)))
    arc = (dist - np.repeat(dist[start], lengths)) * np.repeat(counts / spans, lengths)
    arc[end] = counts
    inside = np.ones(len(points), bool)
    inside[end] = False
    i = np.flatnonzero(inside)
    parts = np.maximum(1, np.ceil(arc[i+1] - arc[i]).astype(int))
    j = np.repeat(i, parts)
    u = np.arange(len(j)) - np.repeat(np.cumsum(parts) - parts, parts)
    t = ((u[:, None] + [0, 1]) / np.repeat(parts, parts)[:, None]).reshape(-1, 1)
    p = np.column_stack((points, arc))
    k = np.repeat(j, 2)
    out = p[k] + (p[k+1] - p[k]) * t
    return out[:, :3], out[:, 3], out[:, 4]


def sample(air, lo, hi, plane, at, spacing_mm, style: FlowStyle, flat, levels=None):
    """Sample the plan projection, an upright or level section, or the whole volume."""
    fixed = ARROW_PLANES[plane]
    axes = list(arrow_axes(plane))
    low, high = np.array(lo, float), np.array(hi, float)
    if fixed is not None:
        if not low[fixed] <= at <= high[fixed]:
            return None
        low[fixed] = high[fixed] = at
    stream = style.mode == "Streamlines"
    grid = style.mode == "Grid"
    project = 2 if flat else fixed if stream else None
    spacing = np.asarray(spacing_mm, float)
    ratio = 30. / style.density
    used = ()
    if grid:
        pts, actual = plane_points(lo, hi, plane, at, tuple(spacing * ratio))
        used = tuple(actual[a] for a in axes)
        pitch = min(used)
    else:
        span = (high - low)[axes]
        # A fixed minimum pitch would discard all finer axis edits. In large
        # regions, halving all spacings should roughly double the sample
        # count without multiplying it eightfold in a volume.
        spacing = spacing[axes]
        relative = spacing / np.asarray(ARROW_SPACING_MM)[axes]
        base = span.max() / (48 if fixed is not None else 32)
        spacing = np.maximum(spacing, base * relative ** (1. / len(axes)))
        if fixed is None:
            spacing *= 2.
        spacing *= ratio if ratio >= 1 else ratio ** (1. / len(axes))
        pitch = float(min(spacing.min(), span.max()))
        pts = _candidates(air, low, high, axes, spacing)
    direction, speed = _velocity(air, pts, project)
    fastest = float(speed.max(initial=0.))
    if not fastest:
        return None
    levels = levels or (0., fastest)
    strength = _strength(speed, levels)
    minimum = style.minimum / 100
    ok = (speed > 0) & (strength > 1.e-9) & (strength >= minimum)
    pos, vec, f = pts[ok], direction[ok], strength[ok]
    if grid or not len(pos):
        if flat:
            pos[:, 2] = 0.
        length = .95 * pitch * style.size / 100 * style.scale(f)
        return Samples(pos, vec * length[:, None], f, fastest, used)
    indices = _seeds((pos[:, axes] - low[axes]) / spacing, vec, f, stream)
    starts, rays, f = pos[indices], vec[indices], f[indices]
    reach = None if stream else .31 * pitch * style.size / 100 * style.scale(f)
    faces = _faces(air, np.asarray(lo), np.asarray(hi))
    left, right = (_walk(air, starts, rays, f, project, levels, minimum, faces, pitch, s, reach)
                   for s in (-1, 1))
    if not stream:
        if flat:
            left[:, 2] = right[:, 2] = 0.
        return Samples(left, right-left, f, fastest)
    lines = list(_separate(left, right, low, axes, spacing, pitch))
    if not lines:
        return Samples(np.empty((0, 3)), None, np.empty(0), fastest)
    xyz, level, arc = _stream_vertices(lines, pitch)
    if flat:
        xyz[:, 2] = 0.
    return Samples(xyz, None, level, fastest, arc=arc)
