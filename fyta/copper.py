# Copied from FYSA (github.com/anarthrous-eda/FYSA) fysa/viewer/copper.py at commit
# 4999f4b, with names changed for FYTA. AGPL-3.0-or-later; see NOTICE.
"""Board copper as GPU-ready triangles, and a point-pick index.

No Qt here, so it runs in a worker thread and in tests.

Copper comes from FYPA's per-(layer, net) geometry
(:func:`fyta.geometry.altium_geometry.build_net_layer_shapes`, vias
included). Each layer becomes one triangle buffer with every net's triangles
contiguous, so the canvas draws a net, or a set of nets, in its own colour
from the same buffer by vertex range (as FYPA's ``CopperDraw`` passes do).
Triangulation is Shewchuk's Triangle through FYPA's copper_tris
(:mod:`fyta.geometry.copper_tris`), in worker processes on a large board.
"""
from __future__ import annotations

import logging
import os
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import shapely
from shapely import STRtree
from shapely.geometry.base import BaseGeometry

from fyta.board import Board
from fyta.importers.altium.extract import NO_NET

log = logging.getLogger(__name__)

#: Net name used for copper with no net.
NO_NET_NAME = ""


@dataclass
class LayerMesh:
    """One copper layer's triangles, and its outlines for wire mode.

    ``vertices`` is ``(3 * n_triangles, 2)`` float32, world mm. Net
    ``nets[i]`` owns vertices ``firsts[i] .. firsts[i] + counts[i]``.
    ``edges`` holds the copper outlines as line segments (pairs of
    vertices), net ``nets[i]`` owning ``edge_firsts[i] .. + edge_counts[i]``."""
    layer_id: int
    vertices: np.ndarray
    nets: list[str]
    firsts: np.ndarray
    counts: np.ndarray
    index: dict[str, int] = field(default_factory=dict)
    edges: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), np.float32))
    edge_firsts: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int32))
    edge_counts: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int32))

    def edge_ranges(self, nets: set[str] | frozenset[str]) -> tuple[np.ndarray, np.ndarray]:
        """``(firsts, counts)`` into :attr:`edges` of the given nets."""
        idx = [self.index[n] for n in nets if n in self.index]
        if not idx or not len(self.edge_firsts):
            return np.zeros(0, np.int32), np.zeros(0, np.int32)
        sel = np.array(sorted(idx), dtype=np.int64)
        return self.edge_firsts[sel], self.edge_counts[sel]

    def ranges(self, nets: set[str] | frozenset[str]) -> tuple[np.ndarray, np.ndarray]:
        """``(firsts, counts)`` of the given nets on this layer."""
        idx = [self.index[n] for n in nets if n in self.index]
        if not idx:
            return np.zeros(0, np.int32), np.zeros(0, np.int32)
        sel = np.array(sorted(idx), dtype=np.int64)
        return self.firsts[sel], self.counts[sel]


@dataclass
class BoardCopper:
    layers: dict[int, LayerMesh]
    shapes: dict[tuple[int, str], BaseGeometry]
    bounds: tuple[float, float, float, float]
    #: Share of the board's bounding box each layer's copper covers (0..1).
    fill: dict[int, float] = field(default_factory=dict)
    _trees: dict[int, tuple[STRtree, list[str]]] = field(default_factory=dict)

    def net_at(self, layer_id: int, x: float, y: float) -> str | None:
        """The net whose copper on *layer_id* covers ``(x, y)``, or None."""
        tree_names = self._trees.get(layer_id)
        if tree_names is None:
            names = [n for (lid, n) in self.shapes if lid == layer_id]
            geoms = [self.shapes[(layer_id, n)] for n in names]
            tree_names = (STRtree(geoms), names)
            self._trees[layer_id] = tree_names
        tree, names = tree_names
        hits = tree.query(shapely.Point(x, y), predicate="intersects")
        if len(hits) == 0:
            return None
        return names[int(hits[0])]


def outline_segments(geom: BaseGeometry) -> np.ndarray:
    """``(2 * n, 2)`` line-segment endpoints of every ring of *geom*."""
    if geom.is_empty:
        return np.zeros((0, 2))
    rings = shapely.get_rings(shapely.get_parts(geom))
    out = []
    for r in rings:
        c = shapely.get_coordinates(r)
        if len(c) >= 2:
            seg = np.empty((2 * (len(c) - 1), 2))
            seg[0::2] = c[:-1]
            seg[1::2] = c[1:]
            out.append(seg)
    return np.concatenate(out) if out else np.zeros((0, 2))


# --- triangulation ------------------------------------------------------------------
#
# Each polygon goes to Shewchuk's Triangle through FYPA's copper_tris
# (fyta.geometry.copper_tris), in chunks of at most CHUNK_POLYGONS polygons
# and CHUNK_COORDS vertices, so the pickling to and from a worker process is
# small next to the triangulation. The largest chunks start first. The
# chunking and the worker count follow FYPA's viewer
# (fypa/viewer/copper_triangulator.py: _chunks, _chunk_task and
# default_workers, at commit 2a038cd).

#: Fewer polygons than this are triangulated in this process: starting worker
#: processes would take longer than the work (FYPA's viewer uses the same switch).
PROCESS_MIN_POLYGONS = 3000
CHUNK_POLYGONS = 1500
CHUNK_COORDS = 60_000


def _copper_workers(n_polygons: int) -> int:
    """Worker processes for the triangulation: ``$FYTA_COPPER_WORKERS`` when
    set (0: in this process); else, in FYTA itself (``FYTA.py``, the CLI and
    the viewer, or the frozen build) and for :data:`PROCESS_MIN_POLYGONS` or
    more polygons, the cores less two, at most eight. A script using FYTA as a
    library triangulates in its own process unless it asks: spawned workers
    import its main module again (as :func:`fyta.thermal.mesh._share_workers`)."""
    import sys
    env = os.environ.get("FYTA_COPPER_WORKERS")
    if env is not None:
        try:
            return max(0, int(env))
        except ValueError:
            return 0
    if n_polygons < PROCESS_MIN_POLYGONS:
        return 0
    main = getattr(sys.modules.get("__main__"), "__file__", "") or ""
    if not (getattr(sys, "frozen", False) or os.path.basename(main).lower() == "fyta.py"):
        return 0
    return max(1, min(8, (os.cpu_count() or 4) - 2))


def _flat_polygons(geom: BaseGeometry):
    """The polygons of *geom*, at any depth of multi-part geometry."""
    if geom.geom_type == "Polygon":
        if not geom.is_empty:
            yield geom
    elif geom.geom_type in ("MultiPolygon", "GeometryCollection"):
        for part in shapely.get_parts(geom):
            yield from _flat_polygons(part)


def _polygon_rings(shapes: list[BaseGeometry]) -> tuple[list[tuple], np.ndarray]:
    """Every shape's polygons as ``(exterior, holes)`` closed float32 rings
    (the input FYPA's viewer gives copper_tris), and the index of the shape
    each polygon came from, in shape order. An invalid shape is made valid
    first, as the triangles must cover only its copper."""
    from fyta.geometry._pour_repair import is_valid

    geoms = np.empty(len(shapes), dtype=object)
    geoms[:] = shapes
    for i in np.flatnonzero(~is_valid(geoms)):
        geoms[i] = shapely.make_valid(geoms[i])
    parts, owner = shapely.get_parts(geoms, return_index=True)
    if np.any(shapely.get_type_id(parts) != shapely.GeometryType.POLYGON):
        flat = [(q, o) for p, o in zip(parts, owner, strict=True) for q in _flat_polygons(p)]
        parts = np.empty(len(flat), dtype=object)
        parts[:] = [q for q, _ in flat]
        owner = np.array([o for _, o in flat], dtype=np.int64)
    keep = ~shapely.is_empty(parts)
    parts, owner = parts[keep], owner[keep]
    if not len(parts):
        return [], np.zeros(0, np.int64)
    rings, ring_poly = shapely.get_rings(parts, return_index=True)
    coords = shapely.get_coordinates(rings).astype(np.float32)
    ends = np.cumsum(shapely.get_num_coordinates(rings))
    arrays = np.split(coords, ends[:-1])
    # A polygon's rings come together, its exterior first, polygons in order.
    polys: list[tuple] = []
    first = np.r_[True, ring_poly[1:] != ring_poly[:-1]]
    for array, is_exterior in zip(arrays, first, strict=True):
        if is_exterior:
            polys.append((array, []))
        else:
            polys[-1][1].append(array)
    return polys, owner


def _chunks(polys: list[tuple]) -> list[list[int]]:
    """Runs of consecutive polygon indices, the heaviest first."""
    runs = []
    cur: list[int] = []
    weight = 0
    for i, (exterior, holes) in enumerate(polys):
        w = len(exterior) + sum(len(h) for h in holes)
        if cur and (len(cur) >= CHUNK_POLYGONS or weight + w > CHUNK_COORDS):
            runs.append((weight, cur))
            cur, weight = [], 0
        cur.append(i)
        weight += w
    if cur:
        runs.append((weight, cur))
    runs.sort(key=lambda pair: pair[0], reverse=True)
    return [chunk for _, chunk in runs]


def _chunk_task(polys: list[tuple], chunk: list[int]):
    """The copper_tris call for one chunk. A single pour with many holes
    travels as two arrays instead of thousands of small ones."""
    from fyta.geometry import copper_tris as ct

    rings = [polys[i] for i in chunk]
    if len(rings) == 1:
        exterior, holes = rings[0]
        if len(holes) >= 512:
            return ct.build_pour, (exterior, np.concatenate(holes),
                                   np.cumsum([0, *map(len, holes)]))
    return ct.build_chunk, (ct.SOLID, rings)


def _triangulate(polys: list[tuple], workers: int) -> list[np.ndarray]:
    """Each polygon's triangles, ``(3 * n, 2)`` float32, in input order.
    Chunks a worker could not finish are done in this process."""
    from fyta.geometry import copper_tris as ct

    out: list[np.ndarray] = [ct._EMPTY_XY] * len(polys)

    def take(chunk: list[int], result) -> None:
        xy, counts = result
        ends = np.cumsum(counts)
        for i, a, b in zip(chunk, ends - counts, ends, strict=True):
            out[i] = xy[a:b]

    pending = _chunks(polys)
    if workers > 0 and len(pending) > 1:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor

        done: set[int] = set()
        try:
            with ProcessPoolExecutor(max_workers=min(workers, len(pending)),
                                     mp_context=multiprocessing.get_context("spawn"),
                                     initializer=ct._worker_init) as pool:
                jobs = [(n, pool.submit(*_task_call(polys, chunk)))
                        for n, chunk in enumerate(pending)]
                for n, job in jobs:
                    try:
                        take(pending[n], job.result())
                        done.add(n)
                    except Exception as e:  # noqa: BLE001 - redone below
                        log.info("Copper triangulation worker failed (%s); "
                                 "doing its polygons here.", e)
        except Exception as e:  # noqa: BLE001 - no worker processes: the rest here
            log.info("Copper triangulation: no worker processes (%s).", e)
        pending = [c for n, c in enumerate(pending) if n not in done]
    for chunk in pending:
        fn, *args = _task_call(polys, chunk)
        take(chunk, fn(*args))
    return out


def _task_call(polys: list[tuple], chunk: list[int]) -> tuple:
    fn, args = _chunk_task(polys, chunk)
    return (fn, *args)


def _outline_edges(shapes: list[BaseGeometry]) -> tuple[np.ndarray, np.ndarray]:
    """:func:`outline_segments` of every shape in one pass: the segment
    endpoints of all shapes in order, and each shape's number of endpoints."""
    geoms = np.empty(len(shapes), dtype=object)
    geoms[:] = shapes
    parts, owner = shapely.get_parts(geoms, return_index=True)
    rings, ring_part = shapely.get_rings(parts, return_index=True)
    coords, coord_ring = shapely.get_coordinates(rings, return_index=True)
    start = np.flatnonzero(coord_ring[1:] == coord_ring[:-1])
    seg = np.empty((2 * len(start), 2))
    seg[0::2] = coords[start]
    seg[1::2] = coords[start + 1]
    counts = 2 * np.bincount(owner[ring_part[coord_ring[start]]], minlength=len(shapes))
    return seg, counts


def build_copper(board: Board,
                 progress: Callable[[str], None] | None = None) -> BoardCopper:
    """Every copper layer's triangles and the per-net shapes for picking."""
    from fyta.geometry.altium_geometry import build_net_layer_shapes

    def say(msg: str) -> None:
        log.info(msg)
        if progress is not None:
            progress(msg)

    layer_ids = [c.layer_id for c in board.stackup.copper]
    say("Building copper shapes…")
    raw = build_net_layer_shapes(board.extract, layer_ids, include_vias=True)
    shapes: dict[tuple[int, str], BaseGeometry] = {}
    for (lid, ni), g in raw.items():
        if g is None or g.is_empty:
            continue
        name = board.net_name(ni) if ni != NO_NET else NO_NET_NAME
        key = (lid, name)
        shapes[key] = shapes[key].union(g) if key in shapes else g
    say(f"Triangulating copper ({len(shapes)} net shapes)…")
    keys = sorted(shapes, key=lambda k: (k[0], k[1]))
    ordered = [shapes[k] for k in keys]
    polys, owner = _polygon_rings(ordered)
    tris = _triangulate(polys, _copper_workers(len(polys)))
    tri_counts = np.zeros(len(keys), np.int64)
    np.add.at(tri_counts, owner, [len(t) for t in tris])
    edges_all, edge_counts = _outline_edges(ordered)
    edge_ends = np.cumsum(edge_counts)

    layers: dict[int, LayerMesh] = {}
    for lid in layer_ids:
        sel = [i for i, k in enumerate(keys) if k[0] == lid and tri_counts[i]]
        nets = [keys[i][1] for i in sel]
        on = set(sel)
        ecounts = edge_counts[sel].astype(np.int32)
        efirsts = (np.concatenate([[0], np.cumsum(ecounts)[:-1]]).astype(np.int32)
                   if len(ecounts) else np.zeros(0, np.int32))
        edges = (np.concatenate([edges_all[edge_ends[i] - edge_counts[i]:edge_ends[i]]
                                 for i in sel]).astype(np.float32)
                 if sel else np.zeros((0, 2), np.float32))
        counts = tri_counts[sel].astype(np.int32)
        firsts = (np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.int32)
                  if len(counts) else np.zeros(0, np.int32))
        # owner is in key order, so this keeps each net's triangles together.
        parts = [t for t, o in zip(tris, owner, strict=True) if o in on and len(t)]
        verts = (np.concatenate(parts).astype(np.float32, copy=False)
                 if parts else np.zeros((0, 2), np.float32))
        layers[lid] = LayerMesh(layer_id=lid, vertices=verts, nets=nets,
                                firsts=firsts, counts=counts,
                                index={n: i for i, n in enumerate(nets)},
                                edges=edges, edge_firsts=efirsts, edge_counts=ecounts)
    bounds = board_bounds(board, shapes)
    box = max((bounds[2] - bounds[0]) * (bounds[3] - bounds[1]), 1e-9)
    fill: dict[int, float] = {}
    for (lid, _), g in shapes.items():
        fill[lid] = fill.get(lid, 0.0) + g.area / box
    say("Copper ready.")
    return BoardCopper(layers=layers, shapes=shapes, bounds=bounds,
                       fill={k: min(v, 1.0) for k, v in fill.items()})


def board_bounds(board: Board, shapes: dict | None = None
                 ) -> tuple[float, float, float, float]:
    """``(xmin, ymin, xmax, ymax)`` of the board outline, else the copper."""
    pts = board.extract.board_outline
    if pts:
        xs = [p.x for p in pts]
        ys = [p.y for p in pts]
        return min(xs), min(ys), max(xs), max(ys)
    if shapes:
        b = shapely.total_bounds(list(shapes.values()))
        return float(b[0]), float(b[1]), float(b[2]), float(b[3])
    return -10.0, -10.0, 10.0, 10.0


# --- cache -----------------------------------------------------------------------
#
# Building a large board's copper takes ~13 s (geometry + triangulation). The
# result depends only on the board file and on this code, so it is pickled
# in the design's cache folder and reused while neither changes.

COPPER_CACHE_NAME = "copper.pkl"
# 3: the shape-based region vertex-count correction; 4: triangles from Triangle
# (fyta.geometry.copper_tris) instead of shapely's constrained Delaunay; 5: the
# layers of mirrored Allegro vias; 6: the end pads of Allegro microvias on planes.
_COPPER_CACHE_SCHEMA = 6


def _copper_fingerprint(board: Board) -> dict | None:
    import hashlib
    from pathlib import Path

    src = board.extract.pcbdoc_path
    try:
        st = Path(src).stat()
    except OSError:
        return None
    import sys

    from fyta import __version__
    code = hashlib.sha1(__version__.encode("utf-8"))
    if getattr(sys, "frozen", False):
        # A frozen build has no sources to hash, and a local build keeps the
        # version 0.0.0: hash the executable, which holds the bytecode.
        from fyta.importers.altium.extract import _frozen_tool_hash
        code.update(_frozen_tool_hash(sys.executable).encode("ascii"))
    here = Path(__file__).resolve()
    geometry = here.parent / "geometry"
    for f in (here, geometry / "altium_geometry.py", geometry / "_clipper_fuse.py",
              geometry / "_pour_repair.py", geometry / "copper_tris.py"):
        try:
            code.update(f.read_bytes())
        except OSError:
            pass
    names = hashlib.sha1("\0".join(board.net_names).encode("utf-8")).hexdigest()
    layers = tuple(c.layer_id for c in board.stackup.copper)
    return {"schema": _COPPER_CACHE_SCHEMA, "board": str(Path(src).resolve()),
            "stat": (st.st_mtime, st.st_size), "code": code.hexdigest(),
            "nets": names, "layers": layers}


def load_or_build_copper(board: Board, cache_dir, read_cache: bool = True,
                         progress: Callable[[str], None] | None = None) -> BoardCopper:
    """:func:`build_copper`, through a pickle cache in *cache_dir* (``None``
    disables it). ``read_cache=False`` rebuilds and rewrites the cache."""
    import pickle
    from pathlib import Path

    fp = _copper_fingerprint(board) if cache_dir is not None else None
    path = Path(cache_dir) / COPPER_CACHE_NAME if cache_dir is not None else None
    if read_cache and fp is not None and path is not None and path.is_file():
        try:
            with open(path, "rb") as f:
                if pickle.load(f) == fp:
                    if progress is not None:
                        progress("Reading copper from the cache…")
                    copper = pickle.load(f)
                    if isinstance(copper, BoardCopper):
                        log.info("Copper cache hit (%.1f MB).", path.stat().st_size / 1e6)
                        board.attach_copper(copper.shapes)
                        return copper
                else:
                    log.info("Copper cache: board or code changed - rebuilding.")
        except Exception as e:  # noqa: BLE001 - a bad cache is just rebuilt
            log.warning("Copper cache at %s couldn't be read (%s); rebuilding.", path, e)
    copper = build_copper(board, progress)
    if fp is not None and path is not None:
        tmp = path.with_name(path.name + ".tmp")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            copper._trees.clear()          # STRtrees are rebuilt on demand
            with open(tmp, "wb") as f:
                pickle.dump(fp, f, protocol=pickle.HIGHEST_PROTOCOL)
                pickle.dump(copper, f, protocol=pickle.HIGHEST_PROTOCOL)
            tmp.replace(path)
        except Exception as e:  # noqa: BLE001
            log.warning("Couldn't write the copper cache (%s); ignoring.", e)
            try:
                tmp.unlink()
            except OSError:
                pass
    board.attach_copper(copper.shapes)
    return copper
