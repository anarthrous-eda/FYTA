"""A STEP assembly read part by part.

:func:`read_model` converts the file with the same converter as part bodies
(:mod:`fyta.geometry.step_model`, OpenCASCADE through ``cascadio``) and walks
the node tree itself, keeping every placed part apart, named by its path of
instance names below the root (``PCBA/U1``), with its product's name. Each
part's triangles are in the file's frame, in mm. A part used twice is two
entries (each at its own place). Converted files are cached in memory and
on disk by the file's bytes, as part bodies are.

:class:`ModelPart` gives what the rest needs from a closed mesh: outward
normals (the winding made outward per piece, as :func:`fyta.geometry.
step_model.body_metrics` does), areas, volume, bounds, and its outline seen
along an axis.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
import shapely
from shapely.geometry.base import BaseGeometry

log = logging.getLogger(__name__)

#: Bump when the conversion changes, so old cache files are not read.
_DISK_SCHEMA = 1
_CACHE_SIZE = 8
_cache: OrderedDict[str, ModelFile] = OrderedDict()
_lock = threading.Lock()


@dataclass
class ModelPart:
    """One placed part: ``tris`` (k, 3, 3) in the file's frame, mm."""
    path: str
    product: str
    tris: np.ndarray

    @property
    def name(self) -> str:
        return self.path.rsplit("/", 1)[-1]

    @cached_property
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        v = self.tris.reshape(-1, 3)
        return v.min(axis=0), v.max(axis=0)

    @cached_property
    def _cross(self) -> np.ndarray:
        t = self.tris
        return np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])

    @cached_property
    def areas(self) -> np.ndarray:
        """Each triangle's area, mm^2."""
        return 0.5 * np.linalg.norm(self._cross, axis=1)

    @cached_property
    def normals(self) -> np.ndarray:
        """Each triangle's outward unit normal (zero for a degenerate one).

        The winding is made outward per piece as for part bodies; where that
        falls back to the centroid rule (a piece that is not one closed,
        consistently wound surface: several solids sharing corners, as a
        floor and its walls), each such triangle is settled by ray parity
        instead: a ray from just off its face, along the axis its normal is
        nearest, crosses the part's surface an even number of times when
        the normal points out."""
        from fyta.geometry.step_model import _outward_normals
        t = self.tris
        v = t.reshape(-1, 3)
        tri = np.arange(len(v)).reshape(-1, 3)
        a2 = 2 * self.areas
        sign, fb = _outward_normals(v, tri, self._cross, a2)
        n = np.zeros_like(self._cross)
        ok = a2 > 0
        n[ok] = self._cross[ok] / a2[ok, None] * sign[ok, None]
        sel = np.nonzero(fb & ok)[0]
        if len(sel):
            flip = _parity_inside(t, t[sel].mean(axis=1), n[sel])
            n[sel[flip]] *= -1.0
        return n

    @cached_property
    def area_mm2(self) -> float:
        return float(self.areas.sum())

    @cached_property
    def volume_mm3(self) -> float:
        """Enclosed volume (divergence theorem with the outward normals)."""
        c = self.tris.mean(axis=1)
        return float(abs((np.einsum("ij,ij->i", c, self.normals) * self.areas).sum() / 3.0))

    @property
    def thickness_mm(self) -> float:
        """A wall's thickness from its volume and area (2 V / A): right for
        a plate or a thin-walled part, about a third of a cube's side."""
        return 2.0 * self.volume_mm3 / max(self.area_mm2, 1e-12)

    def transformed(self, m: np.ndarray) -> ModelPart:
        """This part moved by the 4x4 *m* (normals follow; a mirror is not
        expected: placements here are rotations)."""
        m = np.asarray(m, dtype=np.float64)
        t = self.tris @ m[:3, :3].T + m[:3, 3]
        return ModelPart(self.path, self.product, t)

    def outline(self, axis: int = 2) -> BaseGeometry:
        """The part seen along *axis* (0, 1, 2): the union of its triangles
        projected on the other two (in right-handed order: (y, z), (z, x),
        (x, y))."""
        from fyta.geometry.step_model import _clean_outline, _clipper_union
        u, v = PLANE_AXES[axis]
        p = np.array(self.tris[:, :, [u, v]])
        a = 0.5 * ((p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1])
                   - (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1]))
        keep = np.abs(a) > 1e-9
        p, a = p[keep], a[keep]
        if not len(p):
            return shapely.Polygon()
        p[a < 0] = p[a < 0][:, ::-1]          # all counter-clockwise
        try:
            out = _clipper_union(p)
        except Exception:  # noqa: BLE001 - the union by shapely instead
            out = shapely.union_all([shapely.Polygon(q) for q in p])
        return _clean_outline(out)


#: The plane coordinates seen along each axis, right-handed with it.
PLANE_AXES = {0: (1, 2), 1: (2, 0), 2: (0, 1)}
#: How far off a face the parity ray starts (mm).
_PROBE_MM = 1e-3


def _parity_inside(tris: np.ndarray, points: np.ndarray, normals: np.ndarray) -> np.ndarray:
    """For each point (a face's centroid) and its normal: is the point just
    off the face, along the normal, inside the closed surface *tris*? A ray
    along the normal's main axis counts the crossings beyond it."""
    out = np.zeros(len(points), dtype=bool)
    axes = np.argmax(np.abs(normals), axis=1)
    for axis in range(3):
        idx = np.nonzero(axes == axis)[0]
        if not len(idx):
            continue
        u, v = PLANE_AXES[axis]
        p2 = tris[:, :, [u, v]]
        e1, e2 = p2[:, 1] - p2[:, 0], p2[:, 2] - p2[:, 0]
        det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
        live = np.abs(det) > 1e-12
        p2, e1, e2, det = p2[live], e1[live], e2[live], det[live]
        tz = tris[live][:, :, axis]
        # Nudge the rays off the grid of edges.
        jit = np.array([1.37e-5, 2.91e-5])
        for block in np.array_split(idx, max(1, len(idx) // 256)):
            s = np.sign(normals[block, axis])
            start = points[block] + normals[block] * _PROBE_MM
            q = start[:, [u, v]] + jit
            d = q[:, None, :] - p2[None, :, 0, :]
            a = (d[..., 0] * e2[None, :, 1] - d[..., 1] * e2[None, :, 0]) / det[None]
            b = (e1[None, :, 0] * d[..., 1] - e1[None, :, 1] * d[..., 0]) / det[None]
            hit = (a >= 0) & (b >= 0) & (a + b <= 1)
            z = tz[None, :, 0] + a * (tz[None, :, 1] - tz[None, :, 0]) \
                + b * (tz[None, :, 2] - tz[None, :, 0])
            beyond = (z - start[:, axis][:, None]) * s[:, None] > 0
            count = (hit & beyond).sum(axis=1)
            out[block] = count % 2 == 1
    return out


def prism_tris(poly: BaseGeometry, z0: float, z1: float) -> np.ndarray:
    """A closed triangle mesh (k, 3, 3) of *poly* (holes kept) extruded
    from *z0* to *z1*: the board's slab, a part body's box."""
    import triangle as tr
    out: list[np.ndarray] = []
    for p in shapely.get_parts(poly):
        if not isinstance(p, shapely.Polygon) or p.is_empty:
            continue
        p = shapely.geometry.polygon.orient(p, 1.0)
        verts: list[tuple[float, float]] = []
        segs: list[tuple[int, int]] = []
        holes: list[tuple[float, float]] = []
        rings = [p.exterior, *p.interiors]
        for k, ring in enumerate(rings):
            c = list(ring.coords)[:-1]
            base = len(verts)
            verts.extend(c)
            segs.extend((base + i, base + (i + 1) % len(c)) for i in range(len(c)))
            if k > 0:
                holes.append(shapely.Polygon(ring).representative_point().coords[0])
            # Oriented: the outer ring counter-clockwise, holes clockwise,
            # so (a, b, up) faces out of the solid on every ring.
            ring_xy = np.asarray(c)
            nxt = np.roll(ring_xy, -1, axis=0)
            for a, b in zip(ring_xy, nxt, strict=True):
                quad = np.array([[a[0], a[1], z0], [b[0], b[1], z0], [b[0], b[1], z1],
                                 [a[0], a[1], z1]])
                out.append(quad[[0, 1, 2]][None])
                out.append(quad[[0, 2, 3]][None])
        d = {"vertices": np.asarray(verts), "segments": np.asarray(segs)}
        if holes:
            d["holes"] = np.asarray(holes)
        t = tr.triangulate(d, "p")
        v2, f = t["vertices"], t["triangles"]
        top = np.concatenate([v2[f], np.full((len(f), 3, 1), z1)], axis=2)
        bot = np.concatenate([v2[f][:, ::-1], np.full((len(f), 3, 1), z0)], axis=2)
        out.extend([top, bot])
    return np.concatenate(out) if out else np.zeros((0, 3, 3))


@dataclass
class ModelFile:
    path: str
    root: str
    parts: list[ModelPart] = field(default_factory=list)

    def part(self, path: str) -> ModelPart | None:
        for p in self.parts:
            if p.path == path:
                return p
        return None

    @property
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        lo = np.min([p.bounds[0] for p in self.parts], axis=0)
        hi = np.max([p.bounds[1] for p in self.parts], axis=0)
        return lo, hi


def read_model(path: str | Path, *, linear_deflection_mm: float = 0.1,
               angular_deflection_rad: float = 0.5) -> ModelFile:
    """Read a STEP file part by part (see the module doc). Raises
    :class:`fyta.geometry.step_model.StepReadError` when it cannot."""
    from fyta.geometry.step_model import StepReadError
    path = Path(path)
    try:
        data = path.read_bytes()
    except OSError as e:
        raise StepReadError(f"cannot read {path}: {e}") from e
    key = f"{hashlib.sha256(data).hexdigest()}_{linear_deflection_mm:g}_{angular_deflection_rad:g}"
    with _lock:
        hit = _cache.get(key)
        if hit is not None:
            _cache.move_to_end(key)
            return ModelFile(str(path), hit.root, hit.parts)
    out = _disk_get(key)
    if out is None:
        out = _convert(data, str(path), linear_deflection_mm, angular_deflection_rad)
        _disk_put(key, out)
    out = ModelFile(str(path), out.root, out.parts)
    with _lock:
        _cache[key] = out
        while len(_cache) > _CACHE_SIZE:
            _cache.popitem(last=False)
    return out


def _convert(data: bytes, label: str, tol_l: float, tol_a: float) -> ModelFile:
    from fyta.geometry.step_model import (
        _M_TO_MM,
        StepReadError,
        _convert_lock,
        _glb_chunks,
        _node_matrix,
        _primitive_triangles,
    )
    if not data.lstrip()[:12].upper().startswith(b"ISO-10303-21"):
        raise StepReadError(f"{label} is not a STEP file (no ISO-10303-21 header)")
    import cascadio
    with _convert_lock:
        try:
            glb = cascadio.load(data, file_type="step", tol_linear=float(tol_l),
                                tol_angular=float(tol_a), merge_primitives=True)
        except Exception as e:  # the extension's own errors
            raise StepReadError(f"cannot convert {label}: {e}") from e
    if not glb:
        raise StepReadError(f"{label} could not be read as a STEP model")
    doc, binary = _glb_chunks(glb)
    nodes, meshes = doc.get("nodes", []), doc.get("meshes", [])
    scenes = doc.get("scenes", [])
    if scenes:
        roots = list(scenes[doc.get("scene", 0)].get("nodes", []))
    else:
        children = {c for n in nodes for c in n.get("children", [])}
        roots = [i for i in range(len(nodes)) if i not in children]
    # One root with children: its name is the file's, not part of each path.
    root_name = ""
    stack: list[tuple[int, np.ndarray, str]] = []
    if len(roots) == 1 and nodes[roots[0]].get("children") and "mesh" not in nodes[roots[0]]:
        r = nodes[roots[0]]
        root_name = r.get("name", "")
        world = _node_matrix(r)
        stack = [(c, world, "") for c in reversed(r["children"])]
    else:
        stack = [(i, np.eye(4), "") for i in reversed(roots)]
    parts: list[ModelPart] = []
    seen: dict[str, int] = {}
    depth_guard = 0
    while stack:
        depth_guard += 1
        if depth_guard > 1_000_000:
            raise StepReadError(f"{label}: node tree too large")
        ni, parent, prefix = stack.pop()
        node = nodes[ni]
        world = parent @ _node_matrix(node)
        mesh_name = meshes[node["mesh"]].get("name", "") if "mesh" in node else ""
        name = (node.get("name") or mesh_name or f"part{ni}").replace("/", "_")
        path = prefix + name
        if path in seen:
            seen[path] += 1
            path = f"{path}#{seen[path]}"
        else:
            seen[path] = 1
        if "mesh" in node:
            tris = []
            for prim in meshes[node["mesh"]].get("primitives", []):
                pos, tri = _primitive_triangles(doc, binary, prim)
                if len(tri):
                    p = pos @ world[:3, :3].T + world[:3, 3]
                    t = p[tri]
                    if np.linalg.det(world[:3, :3]) < 0:
                        t = t[:, ::-1]
                    tris.append(t)
            if tris:
                t = np.round(np.concatenate(tris) * _M_TO_MM, 5)
                t.setflags(write=False)
                parts.append(ModelPart(path, mesh_name or name, t))
        stack.extend((c, world, path + "/") for c in reversed(node.get("children", [])))
    if not parts:
        raise StepReadError(f"{label} holds no solid or surface geometry")
    return ModelFile(label, root_name, parts)


def _disk_path(key: str) -> Path | None:
    try:
        from importlib.metadata import version

        from fyta.board import _writable_cache_root
        try:
            conv = version("cascadio")
        except Exception:  # noqa: BLE001
            conv = "none"
        return _writable_cache_root() / "step-assemblies" / f"{key}_{conv}_{_DISK_SCHEMA}.npz"
    except Exception:  # noqa: BLE001 - a cache, never a failure
        return None


def _disk_get(key: str) -> ModelFile | None:
    p = _disk_path(key)
    if p is None or not p.is_file():
        return None
    try:
        with np.load(p, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            parts = []
            for i, (path, product) in enumerate(meta["parts"]):
                t = np.array(z[f"t{i}"], dtype=np.float64)
                t.setflags(write=False)
                parts.append(ModelPart(path, product, t))
        return ModelFile("", meta["root"], parts)
    except Exception:  # noqa: BLE001 - converted again
        log.debug("Unreadable assembly cache %s", p, exc_info=True)
        return None


def _disk_put(key: str, mf: ModelFile) -> None:
    p = _disk_path(key)
    if p is None:
        return
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        meta = json.dumps({"root": mf.root, "parts": [[q.path, q.product] for q in mf.parts]})
        arrays: dict[str, Any] = {f"t{i}": q.tris for i, q in enumerate(mf.parts)}
        tmp = p.with_suffix(f".{threading.get_ident()}.tmp")
        with open(tmp, "wb") as fh:
            np.savez(fh, meta=np.array(meta), **arrays)
        os.replace(tmp, p)
    except OSError:
        log.debug("Could not write the assembly cache %s", p, exc_info=True)
