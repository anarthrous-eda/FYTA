"""The copper's own I²R heat from a FYPA run, placed on FYTA's mesh.

A FYPA heat file (:mod:`fyta.importers.fyheat`) gives the heat of every
triangle FYPA solved, layer by layer, and of every via. Here it becomes heat
per (layer, node), added to :attr:`ThermalModel.node_heat_w` beside the
spread power. Every watt placed is kept, so the model's power total is the
file's:

* each of the file's layers is matched to a FYTA copper layer by its id (the
  two tools read designs with the same importers), else by its name; the
  heat of a layer with no match is left out and reported;
* a FYPA triangle's watts go to the three nodes of the FYTA triangle its
  centre is in, by barycentric weight. FYPA's mesh is normally finer than
  FYTA's; a FYPA triangle more than twice the size of the FYTA triangle
  under its centre is split into four first, again until it is not, so
  a large plane triangle's heat is not put down at one point;
* a centre off FYTA's mesh (a sliver past a simplified outline) goes to the
  nearest node;
* a via's watts are shared evenly over the matched copper layers it spans,
  at its position.

No Qt here.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from fyta.importers.fyheat import CopperHeat, read

#: A FYPA triangle larger than this many times the FYTA triangle under its
#: centre is split before it is placed.
SPLIT_RATIO = 2.0
#: Splits at most this many times (4**6 pieces from one triangle).
MAX_SPLITS = 6


@dataclass
class Placement:
    """What placing the copper heat did, for the build's notes."""
    #: Heat placed (W), in all and by FYTA layer name.
    placed_w: float = 0.0
    by_layer_w: dict[str, float] = field(default_factory=dict)
    vias_w: float = 0.0
    #: File layers with heat and no FYTA layer: ``(name, W)``.
    unmatched: list[tuple[str, float]] = field(default_factory=list)
    #: Heat whose point fell off the mesh and went to the nearest node (W).
    off_mesh_w: float = 0.0


def match_layers(table: list[tuple[int, str]], layer_ids: list[int],
                 layer_names: list[str]) -> dict[int, int]:
    """File layer index -> FYTA layer index: by id where the id is one of
    FYTA's, else by name (case and spaces ignored)."""
    by_id = {lid: li for li, lid in enumerate(layer_ids)}
    by_name = {_name_key(n): li for li, n in enumerate(layer_names) if n}
    out: dict[int, int] = {}
    for k, (lid, name) in enumerate(table):
        li = by_id.get(lid)
        if li is None:
            li = by_name.get(_name_key(name))
        if li is not None:
            out[k] = li
    return out


def _name_key(name: str) -> str:
    return "".join(name.lower().split())


def place(copper: CopperHeat, mesh, layer_ids: list[int],
          layer_names: list[str]) -> tuple[np.ndarray, Placement]:
    """*copper* as heat per (layer, node), W, shape ``(len(layer_ids),
    mesh.n_nodes)``, and what was done."""
    from fyta.viewer.mesh_locator import mesh_locator

    n_l, n_n = len(layer_ids), mesh.n_nodes
    q = np.zeros((n_l, n_n))
    info = Placement()
    if n_l == 0 or n_n == 0:
        return q, info
    loc = mesh_locator(mesh)
    tri_area = np.asarray(mesh.tri_area, dtype=np.float64)
    match = match_layers(copper.layer_table, layer_ids, layer_names)
    tree = None

    def deposit(li: int, xs: np.ndarray, ys: np.ndarray, w: np.ndarray,
                tri: np.ndarray | None = None, bary: np.ndarray | None = None) -> None:
        nonlocal tree
        if tri is None or bary is None:
            tri, bary = loc.locate_many(xs, ys)
        on = tri >= 0
        if np.any(on):
            np.add.at(q[li], mesh.tris[tri[on]].ravel(), (w[on, None] * bary[on]).ravel())
        if not np.all(on):
            if tree is None:
                from scipy.spatial import KDTree
                tree = KDTree(mesh.xy)
            _d, idx = tree.query(np.column_stack([xs[~on], ys[~on]]))
            np.add.at(q[li], idx, w[~on])
            info.off_mesh_w += float(w[~on].sum())

    for la in copper.layers:
        li = match.get(la.index)
        if li is None:
            if la.total_w > 0:
                info.unmatched.append((la.name or f"layer {la.layer_id}", la.total_w))
            continue
        _place_triangles(la.tri_xy, la.tri_w, li, loc, tri_area, deposit)
        name = layer_names[li] if li < len(layer_names) else str(layer_ids[li])
        info.by_layer_w[name] = info.by_layer_w.get(name, 0.0) + la.total_w
        info.placed_w += la.total_w

    if len(copper.via_w):
        _place_vias(copper, match, n_l, deposit, info, layer_names, layer_ids)
    return q, info


def _place_triangles(xy: np.ndarray, w: np.ndarray, li: int, loc, tri_area: np.ndarray,
                     deposit) -> None:
    """Place one layer's triangles, splitting those much larger than the
    FYTA triangle under them."""
    for depth in range(MAX_SPLITS + 1):
        if not len(w):
            return
        c = xy.mean(axis=1)
        tri, bary = loc.locate_many(c[:, 0], c[:, 1])
        d1, d2 = xy[:, 1] - xy[:, 0], xy[:, 2] - xy[:, 0]
        area = 0.5 * np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
        under = np.where(tri >= 0, tri_area[np.maximum(tri, 0)], np.inf)
        big = (area > SPLIT_RATIO * under) if depth < MAX_SPLITS else np.zeros(len(w), bool)
        keep = ~big
        if np.any(keep):
            deposit(li, c[keep, 0], c[keep, 1], w[keep], tri[keep], bary[keep])
        if not np.any(big):
            return
        xy, w = _split(xy[big], w[big])


def _split(xy: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each triangle as four by its edges' midpoints, a quarter of the heat
    each (the four have equal areas)."""
    a, b, c = xy[:, 0], xy[:, 1], xy[:, 2]
    ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
    out = np.concatenate([np.stack(t, axis=1) for t in
                          ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))])
    return out, np.tile(w / 4.0, 4)


def _place_vias(copper: CopperHeat, match: dict[int, int], n_l: int, deposit,
                info: Placement, layer_names: list[str], layer_ids: list[int]) -> None:
    """Share each via's heat evenly over the matched layers it spans."""
    shares = np.zeros((n_l, len(copper.via_w)))
    lost = 0.0
    for v, (a, b) in enumerate(copper.via_layers):
        lo, hi = sorted((int(a), int(b)))
        lis = sorted({match[k] for k in range(lo, hi + 1) if k in match})
        if not lis:
            lost += float(copper.via_w[v])
            continue
        shares[lis, v] = copper.via_w[v] / len(lis)
    xs, ys = copper.via_xy[:, 0], copper.via_xy[:, 1]
    for li in range(n_l):
        w = shares[li]
        sel = w > 0
        if np.any(sel):
            deposit(li, xs[sel], ys[sel], w[sel])
            name = layer_names[li] if li < len(layer_names) else str(layer_ids[li])
            info.by_layer_w[name] = info.by_layer_w.get(name, 0.0) + float(w[sel].sum())
    placed = float(shares.sum())
    info.vias_w += placed
    info.placed_w += placed
    if lost > 0:
        info.unmatched.append(("vias on unmatched layers", lost))


# --- the copper heat a project names --------------------------------------------------

#: Files read lately, by (path, size, modified time): a rerun after an edit
#: does not read the file again.
_READ: OrderedDict[tuple[str, int, int], CopperHeat] = OrderedDict()
_READ_KEEP = 2


def load(path: str | Path) -> CopperHeat | None:
    """The copper heat in the ``.fyheat`` at *path* (read once while it is
    unchanged), None when it has none. Raises
    :class:`~fyta.importers.fyheat.HeatFileError` when it does not read."""
    p = Path(path)
    st = p.stat()
    key = (str(p.resolve()), st.st_size, st.st_mtime_ns)
    got = _READ.get(key)
    if got is not None:
        _READ.move_to_end(key)
        return got
    copper = read(p).copper
    if copper is not None:
        _READ[key] = copper
        while len(_READ) > _READ_KEEP:
            _READ.popitem(last=False)
    return copper


def describe(info: Placement, scale: float = 1.0) -> list[str]:
    """The build's notes on the copper heat placed."""
    notes = []
    if info.placed_w > 0:
        on = ", ".join(f"{n} {w * scale:.3g} W" for n, w in info.by_layer_w.items() if w > 0)
        notes.append(f"Copper heating from FYPA: {info.placed_w * scale:.4g} W ({on}).")
    for name, w in info.unmatched:
        notes.append(f"Copper heating: {w * scale:.3g} W on {name} left out: this board has "
                     "no such copper layer.")
    if info.off_mesh_w > 1e-12:
        notes.append(f"Copper heating: {info.off_mesh_w * scale:.3g} W fell outside the "
                     "board and went to its nearest point.")
    return notes


__all__ = ["MAX_SPLITS", "Placement", "SPLIT_RATIO", "describe", "load", "match_layers",
           "place"]
