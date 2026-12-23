"""Temperature maps for the report: one PNG per copper layer (matplotlib,
off-screen), in FYTA's colour ramp, with the board outline, the hot parts'
bodies coloured by status and the layer's hotspot starred."""
from __future__ import annotations

import io

import numpy as np

_STATUS_RGB = {"fail": "#d9443a", "warn": "#d99a1c", "pass": "#2e9e5b",
               "unchecked": "#5f6670"}


def _text(value: object, limit: int = 60) -> str:
    """A name from the design as one short line of plain text: a very long one
    makes a very large picture, and matplotlib reads $...$ as a formula."""
    s = " ".join(str(value)[:1000].split())
    if len(s) > limit:
        s = s[:limit - 1] + "…"
    return s.replace("$", r"\$")


def _rings(geom):
    polys = getattr(geom, "geoms", [geom])
    for p in polys:
        if hasattr(p, "exterior"):
            yield np.asarray(p.exterior.coords)
            for r in p.interiors:
                yield np.asarray(r.coords)


def layer_maps(analysis, outline, bodies: dict | None = None, dpi: int = 110
               ) -> list[tuple[str, bytes]]:
    """``(caption, png)`` per copper layer. *bodies*: designator ->
    ``(layer index, polygon, status)``."""
    import matplotlib
    matplotlib.use("Agg", force=False)
    from matplotlib.figure import Figure
    from matplotlib.tri import Triangulation

    from fyta import display_units as du
    from fyta.viewer.colours import THERMAL_CMAP

    mesh = analysis.model.mesh
    # Drawn in the shown units: lengths scale, temperatures scale and shift.
    s = du.to_display(1.0, du.LENGTH)
    xy = mesh.xy * s
    tri = Triangulation(xy[:, 0], xy[:, 1], mesh.tris)
    t_all = (analysis.result.t_nodes - du.from_display(0.0, du.TEMP)) / (
        du.from_display(1.0, du.TEMP) - du.from_display(0.0, du.TEMP))
    lo, hi = float(t_all.min()), float(t_all.max())
    if hi <= lo:
        hi = lo + 1e-6
    x0, y0, x1, y1 = (v * s for v in outline.bounds)
    aspect = (y1 - y0) / max(x1 - x0, 1e-9)
    out = []
    for li, lay in enumerate(analysis.model.layers):
        t = t_all[li]
        fig = Figure(figsize=(8.0, max(2.5, min(8.0, 6.6 * aspect + 1.0))), dpi=dpi)
        ax = fig.add_subplot(111)
        pc = ax.tripcolor(tri, t, shading="gouraud", cmap=THERMAL_CMAP, vmin=lo, vmax=hi,
                          rasterized=True)
        for ring in _rings(outline):
            ax.plot(ring[:, 0] * s, ring[:, 1] * s, color="#1d1d1f", lw=0.8)
        for des, (bli, body, status) in (bodies or {}).items():
            if bli != li:
                continue
            for ring in _rings(body):
                ax.plot(ring[:, 0] * s, ring[:, 1] * s,
                        color=_STATUS_RGB.get(status, "#5f6670"), lw=1.2)
            c = body.centroid
            ax.annotate(_text(des), (c.x * s, c.y * s), fontsize=7, color="#1d1d1f", ha="center",
                        va="center", xytext=(0, 9), textcoords="offset points")
        k = int(np.argmax(t))
        ax.plot([xy[k, 0]], [xy[k, 1]], marker="*", ms=12, color="white",
                mec="black", mew=0.8)
        ax.set_aspect("equal")
        pad = 2.0 * s
        ax.set_xlim(x0 - pad, x1 + pad)
        ax.set_ylim(y0 - pad, y1 + pad)
        ax.set_xlabel(du.label("x", du.LENGTH))
        ax.set_ylabel(du.label("y", du.LENGTH))
        cb = fig.colorbar(pc, ax=ax, shrink=0.85)
        cb.set_label(du.label("Temperature", du.TEMP))
        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png")
        tu = du.unit(du.TEMP)
        out.append((f"{lay.name}: max {t[k]:.1f} {tu} at "
                    f"{du.fmt_xy(mesh.xy[k, 0], mesh.xy[k, 1])}; one colour scale for every "
                    f"layer ({lo:.1f} - {hi:.1f} {tu}). The star marks the layer's hottest "
                    "point.",
                    buf.getvalue()))
    return out
