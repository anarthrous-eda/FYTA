"""What the solved air flows round: the board, the parts' bodies and the
heatsinks as the grid's solids (:class:`fyta.cfd.mesh.Solid`), in the board's
frame (mm; the top face z = 0, the bottom face z = -thickness).

* **The board**: its outline standing through its thickness.
* **A part's body** (:class:`fyta.bodies.BodyShape`): its plan outline from
  the body's bottom to its top (a top part above the top face, a bottom
  part below the bottom face). A STEP model is taken as its envelope. A
  body the board model shades the board under (a standoff of
  :data:`fyta.thermal.fem.OPEN_GAP_MM` or less, or an assumed one) sits on
  the board here: the board model carries that gap (its own link across
  it, or a two-resistor part's theta_JB), so the air must not, at any
  grid. Left open, a fine grid resolved it and the case's underside lost
  heat to air the board model never took back.
* **A heatsink** (:class:`fyta.heatsinks.SinkPlacement`): its own triangles
  (base and fins, so the air flows between the fins) when they close round
  a volume; else its plan outline from its base's underside to its fins'
  tips, as one block.

Later solids win where they overlap earlier ones (a body sitting on the
board, a sink on a body).
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from fyta.cfd.mesh import Solid


def _plan_solid(name: str, kind: str, outline, z0: float, z1: float) -> Solid | None:
    if outline is None or outline.is_empty or z1 <= z0:
        return None
    x0, y0, x1, y1 = outline.bounds
    return Solid(name, (x0, y0, z0), (x1, y1, z1), kind, outline)


def shaded_underside(body) -> bool:
    """Whether the board model shades the board under *body* (no air
    between them: :func:`fyta.thermal.build._part_body`'s rule)."""
    from fyta.thermal.fem import OPEN_GAP_MM
    return bool(getattr(body, "gap_assumed", False)) or float(body.z_bottom_mm) <= OPEN_GAP_MM


def board_solids(outline, thickness_mm: float, bodies: Mapping | None = None,
                 sinks: Mapping | None = None) -> list[Solid]:
    """The solids in the board's frame: the board (*outline*, *thickness_mm*),
    then each body (designator -> BodyShape) and each heatsink
    (designator -> SinkPlacement), in designator order."""
    t = float(thickness_mm)
    out: list[Solid] = []
    b = _plan_solid("board", "board", outline, -t, 0.0)
    if b is not None:
        out.append(b)
    for des in sorted(bodies or {}):
        body = (bodies or {})[des]
        lo, hi = float(body.z_bottom_mm), float(body.z_top_mm)
        if shaded_underside(body):
            lo = 0.0
        if getattr(body, "bottom", False):
            z0, z1 = -t - hi, -t - lo
        else:
            z0, z1 = lo, hi
        s = _plan_solid(f"body:{des}", "body", body.outline, z0, z1)
        if s is not None:
            out.append(s)
    for des in sorted(sinks or {}):
        sp = (sinks or {})[des]
        tri = np.asarray(sp.triangles, float).reshape(-1, 3)
        top = float(tri[:, 2].max()) if len(tri) else float(sp.z0_mm)
        lo, hi = float(sp.z0_mm), max(top, float(sp.z0_mm))
        z0, z1 = (-t - hi, -t - lo) if sp.bottom else (lo, hi)
        tri3 = tri.reshape(-1, 3, 3)
        if len(tri) >= 12 and not closed(tri3):
            tri3 = capped(tri3)
            tri = tri3.reshape(-1, 3)
        if len(tri) >= 12 and closed(tri3):
            v = tri.copy()
            if sp.bottom:
                v[:, 2] = -t - v[:, 2]
            mn, mx = v.min(axis=0), v.max(axis=0)
            out.append(Solid(f"sink:{des}", (float(mn[0]), float(mn[1]), float(mn[2])),
                             (float(mx[0]), float(mx[1]), float(mx[2])), "sink",
                             tris=v.reshape(-1, 3, 3)))
            continue
        s = _plan_solid(f"sink:{des}", "sink", sp.outline, z0, z1)
        if s is not None:
            out.append(s)
    return out


def closed(tris: np.ndarray) -> bool:
    """Whether the triangles (k, 3, 3) close round a volume: every edge
    (its two ends, to 1e-6 mm) shared by an even number of them (two; or a
    union of closed shells touching along an edge, as a fin standing on a
    sink's base, where the vertical-line count still holds)."""
    key = np.round(np.asarray(tris, float).reshape(-1, 3) * 1e6).astype(np.int64)
    _v, vid = np.unique(key, axis=0, return_inverse=True)
    t = vid.reshape(-1, 3)
    edges = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    edges.sort(axis=1)
    _u, counts = np.unique(edges, axis=0, return_counts=True)
    return bool(len(counts)) and bool(np.all(counts % 2 == 0))


def capped(tris: np.ndarray) -> np.ndarray:
    """*tris* (k, 3, 3) with each ring of edges used an odd number of times
    closed by a fan from its centre: a pin drawn standing on a sink's base
    has no cap under it (the base's top face is there), which leaves it
    open to the inside test. The fan sits on the base's top face, so a pin
    becomes a closed shell on it."""
    t = np.asarray(tris, float)
    key = np.round(t.reshape(-1, 3) * 1e6).astype(np.int64)
    verts, vid = np.unique(key, axis=0, return_inverse=True)
    vid = vid.reshape(-1, 3)
    pts = verts / 1e6
    edges = np.concatenate([vid[:, [0, 1]], vid[:, [1, 2]], vid[:, [2, 0]]])
    srt = np.sort(edges, axis=1)
    u, inv, counts = np.unique(srt, axis=0, return_inverse=True, return_counts=True)
    odd = counts % 2 == 1
    if not odd.any():
        return t
    # the odd edges, oriented as their triangles had them
    keep = odd[inv.ravel()]
    oe = edges[keep]
    nxt: dict[int, list[int]] = {}
    for a, b in oe:
        nxt.setdefault(int(a), []).append(int(b))
    caps = []
    used: set[tuple[int, int]] = set()
    for a0, b0 in oe:
        if (int(a0), int(b0)) in used:
            continue
        loop = [int(a0)]
        a, b = int(a0), int(b0)
        while (a, b) not in used:
            used.add((a, b))
            loop.append(b)
            cands = [c for c in nxt.get(b, []) if (b, c) not in used]
            if not cands:
                break
            a, b = b, cands[0]
        if len(loop) < 4 or loop[-1] != loop[0]:
            continue
        ring = pts[loop[:-1]]
        c = ring.mean(axis=0)
        # reversed, so the cap faces the other way to the walls it closes
        for i in range(len(ring)):
            caps.append([c, ring[(i + 1) % len(ring)], ring[i]])
    if not caps:
        return t
    return np.concatenate([t, np.asarray(caps, float)])

