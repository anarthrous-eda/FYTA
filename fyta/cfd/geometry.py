"""What the solved air flows round: the board, the parts' bodies and the
heatsinks as the grid's solids (:class:`fyta.cfd.mesh.Solid`), in the board's
frame (mm; the top face z = 0, the bottom face z = -thickness).

* **The board**: its outline standing through its thickness.
* **A part's body** (:class:`fyta.bodies.BodyShape`): its plan outline from
  the body's bottom to its top (a top part above the top face, a bottom
  part below the bottom face). A STEP model is taken as its envelope.
* **A heatsink** (:class:`fyta.heatsinks.SinkPlacement`): its plan outline
  from its base's underside to its fins' tips, as one block for now; the
  fins themselves are resolved in a later phase.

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
        s = _plan_solid(f"sink:{des}", "sink", sp.outline, z0, z1)
        if s is not None:
            out.append(s)
    return out
