"""The Board tab's picture: the thermal mesh drawn by FYPA's GL viewer.

Before a run it shows the board outline and the chosen layer's copper
edges over a plain board; after a run it colours the mesh by the chosen
quantity on the chosen layer (2D), or every layer stacked and pulled apart
(3D, "exploded": the spacing is for legibility, not to scale).

Display modes (PLAN section 6):

* **Temperature** (°C) - the nodal solution, drawn linearly across each
  triangle as the P1 elements assume.
* **Heat flow** (W/m) - in-plane heat flow per unit width, ``s |grad T|``.
* **Power density** (W/m²) - where heat enters the layer.
* **Copper** - the copper of the layer as meshed (1 = copper).
* **Change from design** (K) - only while a scenario is shown: the
  scenario's temperature less the design's at the same point.
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QLabel, QSizePolicy, QVBoxLayout, QWidget

from heta.viewer.colours import THERMAL_CMAP, cmap_lut
from heta.viewer.fypa_copies.gl_mesh_viewer import GLMeshViewer, LegendRow, MarkerGroup
from heta.viewer.fypa_copies.theme import _T

log = logging.getLogger(__name__)

MODE_TEMPERATURE = "temperature"
MODE_HEAT_FLOW = "heat_flow"
MODE_POWER = "power_density"
MODE_COPPER = "copper"
MODES = ((MODE_TEMPERATURE, "Temperature", "Temperature", "°C"),
         (MODE_HEAT_FLOW, "Heat flow", "Heat flow", "W/m"),
         (MODE_POWER, "Power density", "Power density", "W/m²"),
         (MODE_COPPER, "Copper", "Copper", ""))
#: Offered only while a scenario is shown (BoardView.base is set).
MODE_CHANGE = "change"
CHANGE_MODE = (MODE_CHANGE, "Change from design", "Change from design", "K")
#: The diverging scheme the change view opens with (0 K in the middle).
CHANGE_CMAP = "RdBu_r"
MODE_LABEL = {k: (title, unit) for k, _menu, title, unit in (*MODES, CHANGE_MODE)}
_MODE_LABEL = MODE_LABEL

_BOARD_RGB = "#2a2e35"     # the logo's package-body grey
_COPPER_RGB = "#c87533"
STATUS_RGB = {"fail": "#d9443a", "warn": "#d99a1c", "pass": "#2e9e5b", "unchecked": "#9aa0a6"}
#: The legend's words for the part-outline colours, in the legend's order.
STATUS_LEGEND = (("fail", "Over the limit"), ("warn", "Over 85 % of budget"),
                 ("pass", "Within the limit"), ("unchecked", "No junction model"))
LEGEND_STAR = "star"


def _rgb(h: str) -> tuple[float, float, float]:
    h = h.lstrip("#")
    return (int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0)


def ring_segments(geom) -> np.ndarray:
    """The edges of every ring of *geom* as GL_LINES vertex pairs (N, 2)."""
    out: list[np.ndarray] = []
    if geom is None or geom.is_empty:
        return np.zeros((0, 2), np.float32)
    polys = getattr(geom, "geoms", [geom])
    for poly in polys:
        rings = [poly.exterior, *poly.interiors] if hasattr(poly, "exterior") else [poly]
        for ring in rings:
            c = np.asarray(ring.coords, dtype=np.float32)[:, :2]
            if len(c) < 2:
                continue
            seg = np.empty((2 * (len(c) - 1), 2), np.float32)
            seg[0::2] = c[:-1]
            seg[1::2] = c[1:]
            out.append(seg)
    return np.concatenate(out) if out else np.zeros((0, 2), np.float32)


def change_field(analysis, base) -> np.ndarray | None:
    """(L, N) scenario temperature less the design's, on *analysis*'s mesh.

    A scenario's mesh is the design's when nothing in it changes the copper
    or the vias; then the difference is node by node. Otherwise (extra vias,
    a filled layer) the design's temperatures are interpolated linearly in
    the design's triangles at the scenario's nodes; a node outside every
    design triangle takes the nearest design node's value. None when the two
    have different numbers of layers."""
    t = analysis.result.t_nodes
    tb = base.result.t_nodes
    if t.shape[0] != tb.shape[0]:
        return None
    m, mb = analysis.model.mesh, base.model.mesh
    if m.n_nodes == mb.n_nodes and np.allclose(m.xy, mb.xy, atol=1e-9):
        return t - tb
    from matplotlib.tri import LinearTriInterpolator, Triangulation
    from scipy.spatial import KDTree
    tri = Triangulation(mb.xy[:, 0], mb.xy[:, 1], mb.tris)
    nearest = KDTree(mb.xy).query(m.xy)[1]
    out = np.empty_like(t)
    for li in range(t.shape[0]):
        z = LinearTriInterpolator(tri, tb[li])(m.xy[:, 0], m.xy[:, 1])
        vals = np.ma.filled(np.ma.asarray(z, dtype=float), np.nan)
        miss = ~np.isfinite(vals)
        vals[miss] = tb[li][nearest[miss]]
        out[li] = t[li] - vals
    return out


def _flat_lut(lo: str, hi: str) -> np.ndarray:
    a, b = np.array(_rgb(lo)), np.array(_rgb(hi))
    t = np.linspace(0.0, 1.0, 256)[:, None]
    rgb = (a * (1 - t) + b * t) * 255.0
    return np.concatenate([rgb, np.full((256, 1), 255.0)], axis=1).astype(np.uint8)


#: The 3D view's default camera: degrees above the board (90 = top down) and
#: turned about the vertical.
DEFAULT_3D_PITCH_DEG = 35.0
DEFAULT_3D_YAW_DEG = -20.0


class BoardView(QWidget):
    """GL heatmap plus the cursor readout strip under it."""

    #: A click on the board, in mm.
    clicked = Signal(float, float)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.viewer = GLMeshViewer()
        # FYPA's viewer exaggerates z tenfold for real stackups; HETA's 3D
        # spacing is already chosen for legibility.
        self.viewer.set_vertical_exaggeration(1.0)
        # FYPA's viewer starts 3D looking straight down (pitch 89 deg), which
        # hides the stack; HETA's 3D view exists to show the stack, so its
        # default pose (also what 0 resets to) is tilted and turned.
        self.viewer._CAM_DEFAULT_PITCH_DEG = DEFAULT_3D_PITCH_DEG
        self.viewer._CAM_DEFAULT_YAW_DEG = DEFAULT_3D_YAW_DEG
        self.viewer.mouseHoveredAt.connect(self._on_hover)
        self.viewer.clicked.connect(self.clicked.emit)
        self.viewer.legendRowClicked.connect(self._on_legend_row)
        lay.addWidget(self.viewer, 1)
        self.readout = QLabel("Open a design to see the board.")
        t = _T()
        self.readout.setStyleSheet(
            f"QLabel {{ font-family: Consolas, monospace; padding: 6px 10px; color: {t['fg']};"
            f" background-color: {t['bg']}; border-top: 1px solid {t['border']}; }}")
        self.readout.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        lay.addWidget(self.readout)

        self.board = None
        self.outline = None
        self.layers: list[tuple[int, str]] = []
        self.shapes = None
        self.analysis = None
        #: The design's analysis while a scenario is shown (else None), and
        #: what is shown, for the overlay ("Scenario: ...").
        self.base = None
        self.source_label = ""
        self.layer_index = 0
        self.mode = MODE_TEMPERATURE
        self.copper_only = False
        self.three_d = False
        self.cmap = THERMAL_CMAP
        self.levels: tuple[float, float] | None = None
        #: designator -> (mount layer index, body polygon, status)
        self.part_bodies: dict[str, tuple[int, Any, str]] = {}
        self.highlight: str | None = None
        #: Legend rows switched off by a click (as in FYPA's legend chip):
        #: LEGEND_STAR or a status ("fail", ...).
        self.hidden_legend: set[str] = set()
        self._fields: dict[str, np.ndarray] = {}
        self._trifinder = None
        self._layer_segments: dict[int, np.ndarray] = {}
        self._shown_values: np.ndarray | None = None
        self._net_index: dict[int, tuple] = {}

    # --- inputs ---------------------------------------------------------------------

    def set_board(self, board, shapes, outline, layers: list[tuple[int, str]]) -> None:
        self.board = board
        self.shapes = shapes
        self.outline = outline
        self.layers = layers
        self.analysis = None
        self.base = None
        self.source_label = ""
        if self.mode == MODE_CHANGE:
            self.mode = MODE_TEMPERATURE
        self.layer_index = min(self.layer_index, max(len(layers) - 1, 0))
        self.part_bodies = {}
        self.highlight = None
        self._fields = {}
        self._trifinder = None
        self._layer_segments = {}
        self._net_index = {}
        self._preview_mesh = self._outline_mesh(outline)
        self.readout.setText("Hover the board to read the position, net and value.")
        self.redraw(fit=True)

    def set_parts(self, bodies: dict[str, tuple[int, Any, str]]) -> None:
        self.part_bodies = bodies
        self.redraw()

    def set_analysis(self, analysis, base=None, label: str = "") -> None:
        """Show *analysis*: the design's, or a scenario's with the design's
        as *base* (which offers MODE_CHANGE) and *label* naming it."""
        self.analysis = analysis
        self.base = base if analysis is not None else None
        self.source_label = label
        if self.base is None and self.mode == MODE_CHANGE:
            self.mode = MODE_TEMPERATURE
        self._fields = {}
        self._trifinder = None
        if analysis is not None:
            self._fields[MODE_TEMPERATURE] = analysis.result.t_nodes
        self.levels = None
        self.redraw()

    def field(self, mode: str) -> np.ndarray | None:
        """(L, N) values of *mode* (None before a run)."""
        a = self.analysis
        if a is None:
            return None
        if mode not in self._fields:
            m = a.model
            if mode == MODE_HEAT_FLOW:
                self._fields[mode] = m.heat_flow_density(a.result)
            elif mode == MODE_POWER:
                self._fields[mode] = m.power_density()
            elif mode == MODE_CHANGE:
                d = change_field(a, self.base) if self.base is not None else None
                if d is None:
                    return None
                self._fields[mode] = d
            elif mode == MODE_COPPER:
                mesh = m.mesh
                out = np.zeros((len(m.layers), mesh.n_nodes))
                for li in range(len(m.layers)):
                    cu = mesh.copper[li].astype(float)
                    for k in range(3):
                        np.maximum.at(out[li], mesh.tris[:, k], cu)
                self._fields[mode] = out
        return self._fields.get(mode)

    # --- drawing ----------------------------------------------------------------------

    @staticmethod
    def _outline_mesh(outline):
        """A plain triangulation of the board for the picture before a run."""
        if outline is None or outline.is_empty:
            return None
        import triangle
        polys = getattr(outline, "geoms", [outline])
        verts: list[np.ndarray] = []
        segs: list[np.ndarray] = []
        holes: list[tuple[float, float]] = []
        n = 0
        for poly in polys:
            for k, ring in enumerate([poly.exterior, *poly.interiors]):
                c = np.asarray(ring.coords)[:-1, :2]
                if len(c) < 3:
                    continue
                verts.append(c)
                i = np.arange(len(c)) + n
                segs.append(np.stack([i, np.roll(i, -1)], axis=1))
                n += len(c)
                if k > 0:
                    from shapely.geometry import Polygon
                    p = Polygon(c).representative_point()
                    holes.append((p.x, p.y))
        if not verts:
            return None
        d: dict = {"vertices": np.concatenate(verts), "segments": np.concatenate(segs)}
        if holes:
            d["holes"] = np.asarray(holes)
        try:
            t = triangle.triangulate(d, "p")
        except Exception:  # noqa: BLE001 - a picture, not a result
            log.exception("Board outline triangulation failed")
            return None
        return np.asarray(t["vertices"], float), np.asarray(t["triangles"], np.int64)

    def _copper_segments(self, li: int) -> np.ndarray:
        if li not in self._layer_segments:
            lid = self.layers[li][0] if li < len(self.layers) else None
            segs = [ring_segments(g) for (k, _net), g in (self.shapes or {}).items()
                    if k == lid]
            self._layer_segments[li] = (np.concatenate(segs) if segs
                                        else np.zeros((0, 2), np.float32))
        return self._layer_segments[li]

    def _z_spacing(self) -> float:
        if self.outline is None:
            return 1.0
        x0, y0, x1, y1 = self.outline.bounds
        return 0.08 * max(x1 - x0, y1 - y0)

    def redraw(self, fit: bool = False) -> None:
        v = self.viewer
        a = self.analysis
        if self.outline is None:
            v.clear_mesh()
            v.clear_outlines()
            v.set_overlay_top_left("")
            v.set_overlay_top_right_legend([])
            return
        x0, y0, x1, y1 = self.outline.bounds
        bounds = (x0, x1, y0, y1)
        li = self.layer_index
        name = self.layers[li][1] if self.layers else ""
        dz = self._z_spacing()
        if a is None:
            pm = self._preview_mesh
            if pm is None:
                v.clear_mesh()
            else:
                xy, tris = pm
                v.set_mesh(xy[:, 0], xy[:, 1], tris, data_bounds=bounds)
                v.set_values(np.zeros(len(xy), np.float32))
                v.set_colormap(_flat_lut(_BOARD_RGB, _BOARD_RGB))
                v.set_levels(0.0, 1.0)
            self._shown_values = None
            v.set_overlay_top_right_legend([])
            v.set_overlay_top_left(f"<b>{name}</b><br>Copper outline. Not run yet: F5 "
                                   "runs.")
            self._draw_outlines(0.0, copper=True)
            if fit:
                v.fit_to_data()
            return

        mesh = a.model.mesh
        values = self.field(self.mode)
        if values is None:
            return
        if self.three_d:
            xs, ys, zs, tris, vals = [], [], [], [], []
            for k in range(len(a.model.layers)):
                t = mesh.tris if not self.copper_only else mesh.tris[mesh.copper[k]]
                xs.append(mesh.xy[:, 0])
                ys.append(mesh.xy[:, 1])
                zs.append(np.full(mesh.n_nodes, -k * dz))
                tris.append(t + k * mesh.n_nodes)
                vals.append(values[k])
            v.set_mesh(np.concatenate(xs), np.concatenate(ys), np.concatenate(tris),
                       data_bounds=bounds, zs=np.concatenate(zs))
            shown = np.concatenate(vals)
            z_here = -li * dz
        else:
            t = mesh.tris if not self.copper_only else mesh.tris[mesh.copper[li]]
            v.set_mesh(mesh.xy[:, 0], mesh.xy[:, 1], t, data_bounds=bounds)
            shown = values[li]
            z_here = 0.0
        self._shown_values = values[li]
        v.set_values(shown.astype(np.float32))
        if self.mode == MODE_COPPER:
            v.set_colormap(_flat_lut(_BOARD_RGB, _COPPER_RGB))
            v.set_levels(0.0, 1.0)
        else:
            v.set_colormap(cmap_lut(self.cmap))
            lo, hi = self.levels if self.levels is not None else self.data_range()
            v.set_levels(lo, hi if hi > lo else lo + 1e-9)
        title, unit = _MODE_LABEL[self.mode]
        change = self.mode == MODE_CHANGE
        k = int(np.argmax(np.abs(values[li]) if change else values[li]))
        hx, hy = mesh.xy[k]
        peak = values[li][k]
        txt = f"<b>{name}</b> - {title}" + (f" ({unit})" if unit else "")
        if change:
            txt += f"<br>largest {peak:+.3g} K at ({hx:.1f}, {hy:.1f}) mm"
        elif self.mode != MODE_COPPER:
            txt += f"<br>max {peak:.4g} at ({hx:.1f}, {hy:.1f}) mm"
        if self.source_label:
            txt = f"<b>{self.source_label}</b><br>" + txt
        if self.three_d:
            txt += "<br><i>3D: layers pulled apart, not to scale</i>"
        v.set_overlay_top_left(txt)
        self._draw_outlines(z_here, copper=self.mode == MODE_COPPER or self.copper_only)
        v.set_overlay_top_right_legend(self.legend_rows())
        markers = []
        if self.mode != MODE_COPPER and LEGEND_STAR not in self.hidden_legend:
            markers.append(MarkerGroup(xs=np.array([hx]), ys=np.array([hy]), color="#ffffff",
                                       symbol="star", size=16, zs=np.array([z_here]),
                                       occludable=False))
        v.set_markers(markers)
        if fit:
            v.fit_to_data()

    def legend_rows(self) -> list[LegendRow]:
        """The top-right legend: the star, then the outline colours in use."""
        rows: list[LegendRow] = []
        if self.mode != MODE_COPPER:
            rows.append(LegendRow(key=LEGEND_STAR, glyph="★", color="#ffffff",
                                  label="Largest change" if self.mode == MODE_CHANGE
                                  else "Hottest point",
                                  hidden=LEGEND_STAR in self.hidden_legend))
        used = {status for _li, _body, status in self.part_bodies.values()}
        rows += [LegendRow(key=k, label=label, glyph="■", color=STATUS_RGB[k],
                           hidden=k in self.hidden_legend)
                 for k, label in STATUS_LEGEND if k in used]
        return rows

    def _on_legend_row(self, key: str) -> None:
        """A legend row was clicked: hide or show what it stands for."""
        self.hidden_legend ^= {key}
        self.redraw()

    def data_range(self) -> tuple[float, float]:
        values = self.field(self.mode)
        if values is None:
            return 0.0, 1.0
        row = values if self.three_d else values[self.layer_index]
        if self.mode == MODE_CHANGE:
            # Symmetric about 0 K, so the diverging scheme's middle is "no change".
            m = max(float(np.abs(row).max()), 1e-6)
            return -m, m
        return float(row.min()), float(row.max())

    def percentile(self, q: float) -> float:
        """The *q*-th percentile of the shown quantity over the nodes."""
        values = self.field(self.mode)
        if values is None or self.analysis is None:
            return 1.0
        row = values.ravel() if self.three_d else values[self.layer_index]
        return float(np.percentile(row, q))

    def _draw_outlines(self, z: float, *, copper: bool) -> None:
        parts: list[tuple[np.ndarray, tuple[float, float, float]]] = []
        parts.append((ring_segments(self.outline), _rgb("#e6e6e6")))
        if copper or self.analysis is None:
            parts.append((self._copper_segments(self.layer_index), _rgb(_COPPER_RGB)))
        else:
            parts.append((self._copper_segments(self.layer_index), (0.08, 0.08, 0.08)))
        for des, (li, body, status) in self.part_bodies.items():
            if li != self.layer_index:
                continue
            if status in self.hidden_legend and des != self.highlight:
                continue
            colour = "#ffffff" if des == self.highlight else STATUS_RGB.get(status, "#9aa0a6")
            parts.append((ring_segments(body), _rgb(colour)))
        pos = [p for p, _c in parts if len(p)]
        if not pos:
            self.viewer.clear_outlines()
            return
        xy = np.concatenate(pos)
        xyz = np.concatenate([xy, np.full((len(xy), 1), z, np.float32)], axis=1)
        col = np.concatenate([np.tile(np.asarray(c, np.float32), (len(p), 1))
                              for p, c in parts if len(p)])
        self.viewer.set_outlines(xyz.astype(np.float32), col.astype(np.float32))

    # --- reading the board -----------------------------------------------------------

    def value_at(self, x: float, y: float) -> float | None:
        """The shown quantity at (x, y) on the shown layer, linear in the
        triangle (None off the mesh or before a run)."""
        a = self.analysis
        if a is None or self._shown_values is None:
            return None
        mesh = a.model.mesh
        if self._trifinder is None:
            from matplotlib.tri import Triangulation
            self._tri = Triangulation(mesh.xy[:, 0], mesh.xy[:, 1], mesh.tris)
            self._trifinder = self._tri.get_trifinder()
        t = int(np.asarray(self._trifinder(x, y)).ravel()[0])
        if t < 0:
            return None
        i, j, k = mesh.tris[t]
        p = mesh.xy
        det = (p[j, 1] - p[k, 1]) * (p[i, 0] - p[k, 0]) + (p[k, 0] - p[j, 0]) * (p[i, 1] - p[k, 1])
        if abs(det) < 1e-30:
            return float(self._shown_values[i])
        l1 = ((p[j, 1] - p[k, 1]) * (x - p[k, 0]) + (p[k, 0] - p[j, 0]) * (y - p[k, 1])) / det
        l2 = ((p[k, 1] - p[i, 1]) * (x - p[k, 0]) + (p[i, 0] - p[k, 0]) * (y - p[k, 1])) / det
        vals = self._shown_values
        return float(l1 * vals[i] + l2 * vals[j] + (1 - l1 - l2) * vals[k])

    def net_at(self, x: float, y: float) -> str | None:
        """The net whose copper is under (x, y) on the shown layer."""
        if not self.layers or self.shapes is None:
            return None
        li = self.layer_index
        if li not in self._net_index:
            import shapely
            lid = self.layers[li][0]
            items = [(net, g) for (k, net), g in self.shapes.items() if k == lid]
            tree = shapely.STRtree([g for _n, g in items]) if items else None
            self._net_index[li] = (tree, items)
        tree, items = self._net_index[li]
        if tree is None:
            return None
        import shapely
        pt = shapely.Point(x, y)
        for i in tree.query(pt, predicate="intersects"):
            return items[int(i)][0]
        return None

    def part_at(self, x: float, y: float) -> str | None:
        import shapely
        pt = shapely.Point(x, y)
        for des, (li, body, _s) in self.part_bodies.items():
            if li == self.layer_index and body.buffer(0.2).contains(pt):
                return des
        return None

    def _on_hover(self, x: float, y: float, inside: bool) -> None:
        if self.outline is None:
            return
        if not inside:
            self.readout.setText("")
            return
        bits = [f"x {x:8.2f}  y {y:8.2f} mm"]
        if self.layers:
            bits.append(self.layers[self.layer_index][1])
        val = self.value_at(x, y)
        if val is not None and self.mode != MODE_COPPER:
            title, unit = _MODE_LABEL[self.mode]
            bits.append(f"{title} {val:+.3g} {unit}" if self.mode == MODE_CHANGE
                        else f"{title} {val:.4g} {unit}")
        net = self.net_at(x, y)
        if net:
            bits.append(f"net {net}")
        part = self.part_at(x, y)
        if part:
            bits.append(f"part {part}")
        self.readout.setText("   ·   ".join(bits))

    def zoom_to(self, geom, margin: float = 3.0) -> None:
        """Frame *geom* (a shapely geometry) in 2D."""
        x0, y0, x1, y1 = geom.bounds
        v = self.viewer
        saved = getattr(v, "_data_bounds", None)
        v._data_bounds = (x0 - margin, x1 + margin, y0 - margin, y1 + margin)
        v.fit_to_data()
        v._data_bounds = saved

    @staticmethod
    def status_colour(status: str) -> str:
        return STATUS_RGB.get(status, "#9aa0a6")


__all__ = ["CHANGE_CMAP", "CHANGE_MODE", "MODES", "MODE_CHANGE", "MODE_COPPER",
           "MODE_HEAT_FLOW", "MODE_LABEL", "STATUS_LEGEND", "MODE_POWER", "MODE_TEMPERATURE", "BoardView",
           "change_field", "ring_segments"]
