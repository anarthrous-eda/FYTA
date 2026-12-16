# Copied from FYSA (github.com/anarthrous-eda/FYSA) fysa/viewer/copper.py at commit
# 4999f4b, with names changed for FYTA. AGPL-3.0-or-later; see NOTICE.
"""Board copper as GPU-ready triangles, and a point-pick index.

No Qt here, so it runs in a worker thread and in tests.

Copper comes from FYPA's per-(layer, net) geometry
(:func:`fyta.geometry.altium_geometry.build_net_layer_shapes`, vias
included). Each layer becomes one triangle buffer with every net's triangles
contiguous, so the canvas draws a net, or a set of nets, in its own colour
from the same buffer by vertex range (as FYPA's ``CopperDraw`` passes do).
Triangulation is shapely's constrained Delaunay, run in a thread pool
(shapely releases the GIL).
"""
from __future__ import annotations

import logging
import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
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


def _triangles(geom: BaseGeometry) -> np.ndarray:
    """``(n, 3, 2)`` triangles covering *geom* exactly."""
    if geom.is_empty:
        return np.zeros((0, 3, 2))
    if not geom.is_valid:
        geom = shapely.make_valid(geom)
    polys = [g for g in shapely.get_parts(geom)
             if g.geom_type in ("Polygon", "MultiPolygon")]
    if not polys:
        return np.zeros((0, 3, 2))
    tris = shapely.get_parts(shapely.constrained_delaunay_triangles(
        shapely.GeometryCollection(polys) if len(polys) > 1 else polys[0]))
    if len(tris) == 0:
        return np.zeros((0, 3, 2))
    coords = shapely.get_coordinates(shapely.get_exterior_ring(tris))
    return coords.reshape(-1, 4, 2)[:, :3, :]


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
    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 2)) as ex:
        tris = list(ex.map(lambda k: _triangles(shapes[k]), keys))
        lines = list(ex.map(lambda k: outline_segments(shapes[k]), keys))

    layers: dict[int, LayerMesh] = {}
    for lid in layer_ids:
        sel = [i for i, k in enumerate(keys) if k[0] == lid and len(tris[i])]
        parts = [(keys[i][1], tris[i]) for i in sel]
        nets = [n for n, _ in parts]
        ecounts = np.array([len(lines[i]) for i in sel], dtype=np.int32)
        efirsts = (np.concatenate([[0], np.cumsum(ecounts)[:-1]]).astype(np.int32)
                   if len(ecounts) else np.zeros(0, np.int32))
        edges = (np.concatenate([lines[i] for i in sel]).astype(np.float32)
                 if sel else np.zeros((0, 2), np.float32))
        counts = np.array([len(t) * 3 for _, t in parts], dtype=np.int32)
        firsts = (np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.int32)
                  if len(counts) else np.zeros(0, np.int32))
        verts = (np.concatenate([t.reshape(-1, 2) for _, t in parts]).astype(np.float32)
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
_COPPER_CACHE_SCHEMA = 3   # FYTA: 3 for the shape-based region vertex-count correction


def _copper_fingerprint(board: Board) -> dict | None:
    import hashlib
    from pathlib import Path

    src = board.extract.pcbdoc_path
    try:
        st = Path(src).stat()
    except OSError:
        return None
    from fyta import __version__
    code = hashlib.sha1(__version__.encode("utf-8"))    # a frozen build has no sources
    here = Path(__file__).resolve()
    for f in (here, here.parent / "geometry" / "altium_geometry.py",
              here.parent / "geometry" / "_clipper_fuse.py"):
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
