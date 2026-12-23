"""The Board tab's picture: the thermal mesh drawn by FYPA's GL viewer.

Before a run it shows the board outline and the chosen layer's copper
edges over a plain board; after a run it colours the mesh by the chosen
quantity on the chosen layer (2D), or a stack of evenly spaced layers (3D).
At 1× the stack has the board's thickness. Larger spacings separate the layers.

Display modes (PLAN section 6):

* **Temperature** (°C) - the nodal solution, drawn linearly across each
  triangle as the P1 elements assume.
* **Heat flow** (W/m) - in-plane heat flow per unit width, ``s |grad T|``.
* **Power density** (W/m²) - where heat enters the layer.
* **Copper** - the board as before a run: every shown layer's exact copper
  in its Physical layers colour, the active one on top in 2D.
* **Swipe** - the base temperature on the left, the scenario on the right.
* **Change from design** (K) - only while a scenario is shown: the
  scenario's temperature less the design's at the same point.

Vias and plated holes (:mod:`fyta.thermal.barrels`): the drilled hole of
every barrel that reaches the shown layer is drawn as a ring, and in 3D each
barrel as a tube between the layers it joins, coloured by the temperature at
its ends in the Temperature and Change views. Before a run they are the
design's under the current conditions; after one, the barrels of the model
shown, a scenario's added vias in their own colour. The cursor readout names
the barrel under it: its kind, drill, wall and fill.

Board features (the sidebar's Board Features panel, :mod:`fyta.viewer.features`):
each row's style (:attr:`BoardView.feature_styles`) says whether the pads,
overlay, designators, vias by kind, plated and non-plated holes, the board
outline and the active layer's copper outline are drawn (following the
Physical layers) and in what colour,
transparency and style. Solid rows go to the viewer's overlay-fill
batch (with the 3D bodies), wire rows to the outlines, texts to its labels.

Realistic board (View > Realistic Board, :mod:`fyta.viewer.realistic`): where
the view shows the board's copper (before a run, and in the Copper view), it
is drawn as made: solder mask, the copper under it, bare copper in its finish
in the mask's openings, silkscreen and holes, lit as it would catch the light.
In 2D the face nearer the active layer; in 3D the board as one solid of its
true thickness (the Layer spacing does not apply). Board Features styles the
visible faces independently of the Physical layers.

Relief view (3D only, as FYPA's): every point is raised by its value on the
colour scale, per layer (each layer from its own plane) or ignoring layers
(every layer from one base, with an optional value ruler beside the board).
The lift itself is FYPA's GL viewer's (its vertex shaders); this module
sets it and keeps the outlines, the peak marker and the hover pick on the
surface.

Markers: the peak (a flame at the hottest point or the warmest air, a star at
the largest change or the highest coefficient); heat load (red up
triangle) at each part that dissipates; a heatsink (blue down triangle) at
each heatsink. The readout gives their watts, and a chassis contact's.

Shift measure (2D, as FYPA's Shift probe, fypa/viewer/probes.py): holding
Shift over the board anchors a thin white line at the cursor, and while it is
held the readout adds the cursor's offset from that point (dx, dy) and the
shown quantity's difference from it (a temperature in the chosen unit).
Releasing Shift clears it.
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
from PySide6.QtCore import QEvent, Qt, QTimer, Signal
from PySide6.QtGui import QCursor
from PySide6.QtWidgets import QApplication, QLabel, QSizePolicy, QVBoxLayout, QWidget

from fyta import display_units as du
from fyta.viewer.colours import BOARD_CMAP, cmap_lut
from fyta.viewer.features import (
    ADDED,
    BOTTOM,
    ON,
    TOP,
    BoardFeatures,
    FeatureStyle,
    default_styles,
)
from fyta.viewer.fypa_copies.gl_mesh_viewer import (
    CopperDraw,
    GLMeshViewer,
    LegendRow,
    MarkerGroup,
)
from fyta.viewer.live_theme import themed_style
from fyta.viewer.fypa_copies.via_kinds import BOARD_VIA_KINDS
from fyta.viewer.mesh_locator import mesh_locator
from fyta.viewer.plain_text import plain
from fyta.viewer.realistic import RealisticBoard, RealisticLook

log = logging.getLogger(__name__)

#: A barrel's Board Features class: its via kind, a scenario's added via, or
#: a plated hole (index into this, :meth:`BoardView._barrel_arrays` "cls").
BARREL_CLASSES: tuple[str, ...] = (*BOARD_VIA_KINDS, ADDED, "pth")
_CLS_PTH = BARREL_CLASSES.index("pth")
#: A Board Features row's visibility as a code: hidden, shown.
_VIS_CODE = {None: 0, ON: 1}
#: How far the board features stand off the outer faces in 3D, as a share of
#: the layer spacing (FYPA lifts them just clear of the copper).
FEATURE_LIFT = 0.08
#: 2D: the depth (mm of z) between one layer's plane and the next, counted
#: from the active layer, so the depth test hides the outlines behind an
#: opaque surface (:meth:`BoardView._plane_z_2d`). The 2D projection spans
#: +/-1e6 mm of z in 24 bits, about 0.12 mm a step.
WIRE_DZ_2D = 1.0
#: 3D: a part body or heatsink at least this opaque (the 3D models panel's
#: opacity) stops the hover pick; one fainter is read through.
PICK_MIN_ALPHA = 0.5
#: About how many triangles one cell of a large solid holds for the pick
#: (:meth:`BoardView._solid_cells`).
PICK_CELL_TRIANGLES = 128

MODE_TEMPERATURE = "temperature"
MODE_HEAT_FLOW = "heat_flow"
MODE_POWER = "power_density"
MODE_COPPER = "copper"
MODE_AIR = "air_temperature"
MODE_HTC = "convection"
MODES = ((MODE_TEMPERATURE, "Temperature", "Board temperature", "°C"),
         (MODE_HEAT_FLOW, "Heat flow", "Heat flow", "W/m"),
         (MODE_POWER, "Power density", "Power density", "W/m²"),
         (MODE_AIR, "Air temperature", "Air temperature", "°C"),
         (MODE_HTC, "Convection coefficient", "Convection coefficient", "W/m²K"),
         (MODE_COPPER, "Copper", "Copper", ""))
#: Offered only while a scenario is shown (BoardView.base is set).
MODE_SWIPE = "swipe"
SWIPE_MODE = (MODE_SWIPE, "Swipe", "Board temperature · Shared scale", "°C")
MODE_CHANGE = "change"
CHANGE_MODE = (MODE_CHANGE, "Change from design", "Change from design", "K")
#: The diverging scheme the change view opens with (zero in the middle).
CHANGE_CMAP = "RdBu_r"
#: The quantity kind (fyta.display_units) of the modes shown in the chosen units.
MODE_KIND = {MODE_TEMPERATURE: du.TEMP, MODE_SWIPE: du.TEMP,
             MODE_AIR: du.TEMP, MODE_CHANGE: du.DTEMP}


class _ModeLabels:
    """``{mode: (title, unit)}``, the unit as the units now are (°C, °F or K)."""

    _fixed = {k: (title, unit) for k, _menu, title, unit in (*MODES, SWIPE_MODE, CHANGE_MODE)}

    def __getitem__(self, mode: str) -> tuple[str, str]:
        title, unit = self._fixed[mode]
        kind = MODE_KIND.get(mode)
        return (title, du.unit(kind) if kind is not None else unit)

    def get(self, mode: str, default=None):
        return self[mode] if mode in self._fixed else default

    def __contains__(self, mode: object) -> bool:
        return mode in self._fixed


MODE_LABEL = _ModeLabels()

_BOARD_RGB = "#2a2e35"     # the logo's package-body grey
_COPPER_RGB = "#c87533"
STATUS_RGB = {"fail": "#d9443a", "warn": "#d99a1c", "pass": "#2e9e5b", "unchecked": "#9aa0a6"}
#: The legend's words for the part-outline colours, in the legend's order.
STATUS_LEGEND = (("fail", "Over the limit"), ("warn", "Over 85 % of budget"),
                 ("pass", "Within the limit"), ("unchecked", "No junction model"))
#: The peak's legend row (the flame or the star; the key predates the flame).
LEGEND_STAR = "star"
#: What puts heat in and what takes it out: a part's heat load, a
#: heatsink (FYPA's red up and blue down triangles, without its words).
LEGEND_POWER = "power"
LEGEND_HEATSINK = "heatsink"
POWER_RGB = "#ff3030"
HEATSINK_RGB = "#3aa8ff"
#: The role markers' size (px), the same at every zoom and every power.
ROLE_MARKER_PX = 14
LEGEND_FLOW = "flow"
LEGEND_PATHS = "paths"
LEGEND_CONTACT = "contact"
LEGEND_COIN = "coin"
#: Facets of a drawn hole or tube: fewer on a board with very many.
VIA_FACETS = ((5000, 12), (30000, 8), (10 ** 9, 5))
#: 3D: past this many tube pieces (a barrel between two neighbouring shown
#: layers) each barrel is one tube from its first shown layer to its last.
MAX_TUBE_PIECES = 60000
#: The cursor counts as on a barrel this far outside its drilled hole (mm).
VIA_PICK_MM = 0.05
#: The flow arrows' colour (a light cyan, apart from the part statuses).
FLOW_RGB = "#7fd8ff"
#: The air's paths (faint), and chassis contacts (green).
PATHS_RGB = "#a9c9de"
CONTACT_RGB = "#6fdc8c"
#: Copper coins' outlines (a bright copper, apart from the copper layers).
COIN_RGB = "#ffb36b"
#: A 3D model's parts before a run, by role: solved ones a light metal
#: blue-grey, shown ones paler, replaced ones (ghosted) a warm grey.
_MODEL_RGB = {"one temperature": (0.66, 0.70, 0.76), "conducting": (0.62, 0.68, 0.78),
              "shown only": (0.80, 0.80, 0.80), "replaced by the design": (0.85, 0.78, 0.66),
              "other": (0.75, 0.75, 0.75)}
#: The air region's 3D handles' outlines, by the axis each moves along.
HANDLE_AXIS_RGB = ("#e5534b", "#57ab5a", "#539bf5")      # the view cube's
#: The 3D models panel's selected solid is tinted towards this.
_SELECTED_RGB = (1.0, 0.75, 0.2)
#: Every this many strips of the warming air, a path line is drawn.
PATH_EVERY = 4
#: Animated air: particles, frames per second, and the drawn speed (the
#: board's length along the flow crossed in this many seconds at any air
#: speed, so slow and fast air are both watchable).
N_PARTICLES = 400
PARTICLE_FPS = 25
PARTICLE_CROSS_S = 6.0

#: Relief modes, in the order of the sidebar's Relief list (FYPA's order).
RELIEF_OFF = 0
RELIEF_PER_LAYER = 1
RELIEF_IGNORE_LAYERS = 2
RELIEF_NAMES = ("off", "per layer", "ignoring layers")
#: FYPA's default relief height: 25 % of the board's larger side.
RELIEF_DEFAULT_PCT = 25
#: 3D layer spacing (the sidebar's slider, 1x to 100x, 1x at start): the
#: drawn stack is this many times the board's true thickness (1x: the
#: stackup's own), its copper layers evenly spaced through it.
LAYER_SPACING_DEFAULT = 1


def _rgb(h: str) -> tuple[float, float, float]:
    h = h.lstrip("#")
    return (int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0)


def _rgba(c) -> tuple[float, ...]:
    """An RGB or RGBA tuple (0..1) as RGBA."""
    c = tuple(float(v) for v in c)
    return c if len(c) == 4 else (*c[:3], 1.0)


def face_field(analysis, per_face: dict, default: float) -> np.ndarray:
    """(L, N) a per-face quantity shown on each layer: the top face's on the
    upper half of the stack, the bottom face's on the rest."""
    r = analysis.result
    n_l, nn = r.t_nodes.shape
    out = np.full((n_l, nn), default, dtype=float)
    for li in range(n_l):
        face = "top" if li < n_l / 2 or n_l == 1 else "bottom"
        if face in per_face:
            out[li] = per_face[face]
    return out


def air_field(analysis) -> np.ndarray:
    """(L, N) air temperature over each layer's nearer face (deg C): the
    top's for the upper half of the stack, the bottom's for the rest; the
    ambient where the air does not warm."""
    r = analysis.result
    n_l, nn = r.t_nodes.shape
    out = np.full((n_l, nn), r.ambient_c)
    for li in range(n_l):
        face = "top" if li < n_l / 2 or n_l == 1 else "bottom"
        if face in r.air_c:
            out[li] = r.air_c[face]
    return out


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


#: Each part body is hatched at 45 degrees so it stands out from the copper
#: (or the heatmap) under it; the hatch pitch is this share of the board's
#: larger side, closer on a part too small for three lines. Board Features'
#: Component outline row turns the bodies off or fades them.
HATCH_PITCH_FRAC = 0.01
#: How far the hatch's colour is mixed from the outline's toward the board's.
HATCH_DIM = 0.45


def hatch_segments(geom, pitch: float) -> np.ndarray:
    """45-degree lines *pitch* apart (measured across them) clipped to
    *geom*, as GL_LINES vertex pairs (N, 2); their phase is fixed to the
    board's origin, so neighbouring parts' hatches line up."""
    import shapely
    if geom is None or geom.is_empty or pitch <= 0:
        return np.zeros((0, 2), np.float32)
    x0, y0, x1, y1 = geom.bounds
    step = pitch * np.sqrt(2.0)          # along x, between lines y = x - q
    qs = np.arange(np.floor((x0 - y1) / step), np.ceil((x1 - y0) / step) + 1) * step
    if not len(qs):
        return np.zeros((0, 2), np.float32)
    lines = shapely.MultiLineString([[(y0 + q - 1.0, y0 - 1.0), (y1 + q + 1.0, y1 + 1.0)]
                                     for q in qs])
    cut = geom.intersection(lines)
    segs = []
    for g in getattr(cut, "geoms", [cut]):
        c = np.asarray(getattr(g, "coords", []))
        if len(c) >= 2:
            segs += [c[0][:2], c[-1][:2]]
    return np.asarray(segs, np.float32).reshape(-1, 2)


def prepare_view(*analyses) -> None:
    """Make what the board view needs to show each analysis that would
    otherwise be built on the UI thread, at the first hover (its mesh's
    :func:`mesh_locator`). For the worker threads; a failure only leaves it
    to be built when needed."""
    for a in analyses:
        mesh = getattr(getattr(a, "model", None), "mesh", None)
        if mesh is None:
            continue
        try:
            mesh_locator(mesh)
        except Exception as e:  # noqa: BLE001 - the hover builds it instead
            log.warning("Couldn't prepare the hover lookup (%s).", e)


def comparable_layers(analysis, base) -> bool:
    """Scenarios share a board, but may change layer thicknesses and triangulation."""
    def keys(a):
        return [(layer.layer_id, layer.name) for layer in a.model.layers]
    return (analysis is not None and base is not None and keys(analysis) == keys(base)
            and len(analysis.model.layers) == len(analysis.result.t_nodes)
            and len(base.model.layers) == len(base.result.t_nodes))


def _display_field(values: np.ndarray, kind: str) -> np.ndarray:
    zero = du.from_display(0.0, kind)
    return (values - zero) / (du.from_display(1.0, kind) - zero)


def change_field(analysis, base, values=None, reference=None) -> np.ndarray | None:
    """Active minus reference on the active mesh, defaulting to board temperature.

    Interpolate linearly in the reference triangles when the meshes differ.
    Outside the reference mesh, take the nearest node's value.
    """
    t = analysis.result.t_nodes if values is None else values
    tb = base.result.t_nodes if reference is None else reference
    if t.shape[0] != tb.shape[0]:
        return None
    m, mb = analysis.model.mesh, base.model.mesh
    if m.n_nodes == mb.n_nodes and np.allclose(m.xy, mb.xy, atol=1e-9):
        return t - tb
    from scipy.spatial import KDTree
    loc = mesh_locator(mb)
    tri, bary = loc.locate_many(m.xy[:, 0], m.xy[:, 1])
    nearest = KDTree(mb.xy).query(m.xy)[1]
    out = np.empty_like(t)
    for li in range(t.shape[0]):
        vals = loc.interpolate(tb[li], tri, bary)
        miss = ~np.isfinite(vals)
        vals[miss] = tb[li][nearest[miss]]
        out[li] = t[li] - vals
    return out


def _facets(n: int) -> int:
    return next(f for limit, f in VIA_FACETS if n <= limit)


def hole_rings(x: np.ndarray, y: np.ndarray, r: np.ndarray, facets: int) -> np.ndarray:
    """Circles of radius *r* at (*x*, *y*) as GL_LINES vertex pairs (N, 2),
    each a polygon of *facets* sides."""
    if not len(x):
        return np.zeros((0, 2), np.float32)
    ang = np.linspace(0.0, 2.0 * np.pi, facets, endpoint=False)
    unit = np.stack([np.cos(ang), np.sin(ang)], axis=1)              # (f, 2)
    pts = np.stack([x, y], axis=1)[:, None, :] + r[:, None, None] * unit[None]
    seg = np.stack([pts, np.roll(pts, -1, axis=1)], axis=2)          # (m, f, 2, 2)
    return seg.reshape(-1, 2).astype(np.float32)


def tubes(x: np.ndarray, y: np.ndarray, r: np.ndarray, z_top: float, z_bottom: float,
          rgb_top: np.ndarray, rgb_bottom: np.ndarray, facets: int, *, shade: bool
          ) -> tuple[np.ndarray, np.ndarray]:
    """Open tubes from *z_top* to *z_bottom* at (*x*, *y*) with radius *r*:
    ``(positions (6 f m, 3), colours (6 f m, 3))`` for GL_TRIANGLES, each
    tube's colour running from its *rgb_top* (m, 3) to its *rgb_bottom*.
    *shade* darkens the facets turned from the light, so a tube of one
    colour reads as round."""
    m = len(x)
    if not m:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32)
    ang = np.linspace(0.0, 2.0 * np.pi, facets, endpoint=False)
    i = np.arange(facets)
    nxt = (i + 1) % facets
    # Per facet: top1, bot1, top2, top2, bot1, bot2 (FYPA's order).
    ring = np.column_stack((i, i, nxt, nxt, i, nxt)).ravel()
    is_top = np.tile(np.array([True, False, True, True, False, False]), facets)
    pos = np.empty((m, len(ring), 3), np.float32)
    pos[:, :, 0] = x[:, None] + r[:, None] * np.cos(ang)[ring][None]
    pos[:, :, 1] = y[:, None] + r[:, None] * np.sin(ang)[ring][None]
    pos[:, :, 2] = np.where(is_top, z_top, z_bottom)[None]
    col = np.where(is_top[None, :, None], rgb_top[:, None, :], rgb_bottom[:, None, :])
    if shade:
        mid = ang + np.pi / facets                     # each facet's outward normal
        light = 0.72 + 0.28 * np.abs(np.cos(mid - np.radians(50.0)))
        col = col * np.repeat(light, 6)[None, :, None]
    return pos.reshape(-1, 3), col.reshape(-1, 3).astype(np.float32)


def walls(geom, z_top: float, z_bottom: float, rgb) -> tuple[np.ndarray, np.ndarray]:
    """The side walls of *geom*'s outline from *z_top* to *z_bottom*:
    ``(positions (6 k, 3), colours (6 k, 3))`` for GL_TRIANGLES, each wall
    shaded by how it faces the light (a copper coin's block in 3D)."""
    import shapely
    pos, col = [], []
    base = np.asarray(rgb, np.float32)
    for poly in shapely.get_parts(geom):
        if poly.geom_type != "Polygon":
            continue
        xy = np.asarray(poly.exterior.coords, np.float64)
        if len(xy) < 3:
            continue
        a, b = xy[:-1], xy[1:]
        k = len(a)
        top_a = np.column_stack([a, np.full(k, z_top)])
        bot_a = np.column_stack([a, np.full(k, z_bottom)])
        top_b = np.column_stack([b, np.full(k, z_top)])
        bot_b = np.column_stack([b, np.full(k, z_bottom)])
        quad = np.stack([top_a, bot_a, top_b, top_b, bot_a, bot_b], axis=1).reshape(-1, 3)
        d = b - a
        ang = np.arctan2(d[:, 0], -d[:, 1])           # each wall's outward normal
        light = 0.72 + 0.28 * np.abs(np.cos(ang - np.radians(50.0)))
        pos.append(quad.astype(np.float32))
        col.append(np.repeat(base[None, :] * light[:, None], 6, axis=0).astype(np.float32))
    if not pos:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32)
    return np.concatenate(pos), np.concatenate(col)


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
    #: The view was redrawn (its corner text may have changed size).
    redrawn = Signal()
    #: The shown barrels changed (a design opened, a run, a scenario shown):
    #: the Board Features panel's via rows follow (:meth:`barrel_counts`).
    barrelsChanged = Signal()
    #: Select the appropriate Board Features rows before drawing the materials.
    preparingFeatures = Signal()
    #: The air velocity arrows' speeds (m/s): ``(fastest, shown, spacing)``;
    #: shown False when no arrows are drawn (the Air speed scale hides);
    #: spacing the arrows' as drawn ("5 × 5 mm").
    speedsChanged = Signal(float, bool, str)
    #: The realistic board's geometry began building in the background, or
    #: finished (built or failed): what depends on :meth:`realistic_shown`
    #: follows.
    realisticBuilding = Signal()
    realisticReady = Signal()
    #: From the build's thread: ``(RealisticBoard or None, token)``.
    _realisticBuilt = Signal(object, int)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        from fyta.viewer.swipe import SwipeHandle
        self.viewer = GLMeshViewer()
        self.swipe = SwipeHandle(self.viewer)
        self._base_values: np.ndarray | None = None
        self._base_bodies = None
        self._base_clip: dict = {}
        self._base_barrels = None
        self._base_rings = {}
        # FYPA's viewer exaggerates z tenfold for real stackups; FYTA's 3D
        # spacing is already chosen for legibility.
        self.viewer.set_vertical_exaggeration(1.0)
        # FYPA's viewer starts 3D looking straight down (pitch 89 deg), which
        # hides the stack; FYTA's 3D view exists to show the stack, so its
        # default pose (also what 0 resets to) is tilted and turned.
        self.viewer._CAM_DEFAULT_PITCH_DEG = DEFAULT_3D_PITCH_DEG
        self.viewer._CAM_DEFAULT_YAW_DEG = DEFAULT_3D_YAW_DEG
        self.viewer.mouseHoveredAt.connect(self._on_hover)
        self.viewer.clicked.connect(self._on_click)
        self.viewer.legendRowClicked.connect(self._on_legend_row)
        lay.addWidget(self.viewer, 1)
        self.readout = QLabel("Open a design to see the board.")
        themed_style(self.readout, lambda t: (
            f"QLabel {{ font-family: Consolas, monospace; padding: 6px 10px; color: {t['fg']};"
            f" background-color: {t['bg']}; border-top: 1px solid {t['border']}; }}"))
        self.readout.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        lay.addWidget(self.readout)

        self.board = None
        self.outline = None
        self.layers: list[tuple[int, str]] = []
        self.shapes = None
        self.analysis = None
        #: The reference analysis while a scenario is shown (else None), and
        #: what is shown ("Scenario: ...").
        self.base = None
        self.reference_name = None
        self.source_label = ""
        #: The Physical layers panel's active layer (stackup index), or None
        #: when its row was clicked again to clear it (see :attr:`layer_index`).
        self.active_layer: int | None = 0
        self.mode = MODE_TEMPERATURE
        self._comparison_field = MODE_TEMPERATURE
        self.copper_only = False
        #: View > Show Mesh: the thermal mesh's triangles drawn over the
        #: picture as a fine dark wireframe, as FYPA's. Only after a run (the
        #: board before one is not the thermal mesh) and not in relief.
        self.show_mesh = False
        self.three_d = False
        self.cmap = BOARD_CMAP
        self.levels: tuple[float, float] | None = None
        #: designator -> (mount layer index, body polygon, status)
        self.part_bodies: dict[str, tuple[int, Any, str]] = {}
        #: designator -> (body, pitch, hatch segments): each part's hatch,
        #: cut once (emptied with :attr:`part_bodies`).
        self._hatch_cache: dict[str, tuple[Any, float, np.ndarray]] = {}
        #: The shown parts' power (W) by designator, those that dissipate;
        #: and the parts with a heatsink, each with the other parts a shared
        #: sink also sits on (:meth:`set_parts`).
        self.part_power: dict[str, float] = {}
        self.heatsink_parts: dict[str, tuple[str, ...]] = {}
        self.highlight: str | None = None
        #: Legend rows switched off by a click (as in FYPA's legend chip):
        #: LEGEND_STAR or a status ("fail", ...).
        self.hidden_legend: set[str] = set()
        #: The design's Board Features geometry, and how each row is drawn
        #: (the sidebar's Board Features panel's :meth:`styles`).
        self.features: BoardFeatures | None = None
        self.feature_styles: dict[tuple[str, str], FeatureStyle] = default_styles()
        #: Relief view (3D only): RELIEF_*, the height as a percentage of the
        #: board's larger side, and whether the ignoring-layers relief stands
        #: its value ruler beside the board.
        self.relief_mode = RELIEF_OFF
        self.relief_pct = RELIEF_DEFAULT_PCT
        self.relief_axis_on = False
        #: 3D: the sidebar's Layer spacing (x), see :meth:`_z_spacing`.
        self.layer_spacing = LAYER_SPACING_DEFAULT
        #: View > Realistic Board, and its colours (Settings > Appearance).
        self.realistic = False
        self.look = RealisticLook()
        #: The design's realistic geometry, built in the background when first
        #: wanted (a large board takes seconds); the token names its buffers
        #: in the viewer (a new design, new buffers) and the build under way.
        self._rl: RealisticBoard | None = None
        self._rl_failed = False
        self._rl_token = 0
        self._rl_building: int | None = None
        self._realisticBuilt.connect(self._on_realistic_built,
                                     Qt.ConnectionType.QueuedConnection)
        self._star: tuple[float, float, float, float] | None = None   # x, y, value, z
        #: The layer the flame (or star) is on: (index, name).
        self._peak_layer: tuple[int, str] | None = None
        self._last_pick: tuple[float, float] | None = None
        #: 3D: the drawn part bodies and heatsinks the hover pick tests
        #: (:meth:`_pick_index`), set as they are drawn; None when none are.
        self._pick_solids: dict[str, Any] | None = None
        #: 3D: the drawn solids' triangles and what is made from them alone
        #: (:meth:`_body_geometry`), kept while the solids are the same, so
        #: a switch back to 3D or a recolour does not rebuild them.
        self._body_geo: dict[str, Any] | None = None
        #: The solid the last pick landed on, ``(kind, designator)``, or None.
        self._hit_solid: tuple[str, str] | None = None
        self._fields: dict[str, np.ndarray] = {}
        #: The shown mesh's triangle finder (mesh_locator), once needed.
        self._locator = None
        self._layer_segments: dict[int, np.ndarray] = {}
        #: (layer, step) -> that layer's copper outlines cut into pieces
        #: no longer than step (the relief on a coverage mesh).
        self._densified_copper: dict[tuple[int, float], np.ndarray] = {}
        self._mesh_edge_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._shown_values: np.ndarray | None = None
        self._net_index: dict[int, tuple] = {}
        #: 3D: draw the parts' bodies (from the analysis), coloured by their
        #: temperature in the Temperature view; grey before a run.
        self.show_bodies = True
        #: 3D: draw a STEP model's own colours (View > Model Colours) on a
        #: body not coloured by its temperature; off, bodies are plain grey.
        self.model_colours = True
        #: Before a run: designator -> (body, on the bottom), drawn grey in 3D.
        self.preview_bodies: dict[str, tuple[Any, bool]] = {}
        #: Before a run: designator -> its heatsink placed as a run would
        #: (fyta.heatsinks.SinkPlacement), its outline in 2D, its fins in 3D.
        self.preview_sinks: dict[str, Any] = {}
        #: Animated air particles (View > Animate Air Flow).
        self.animate_air = False
        self._particles: np.ndarray | None = None
        self._particle_trees: dict = {}
        self._particle_timer = QTimer(self)
        self._particle_timer.setInterval(int(1000 / PARTICLE_FPS))
        self._particle_timer.timeout.connect(self._step_particles)
        #: Editor mode: the selected part (outlined) and parts being edited
        #: before a run (designator -> body polygon, mount layer index).
        self.selected: str | None = None
        #: Editor mode is on: the parts of the side being edited are drawn
        #: and picked whatever the active layer (see :meth:`parts_layer`).
        self.editing = False
        #: The Physical layers panel's styling, per stackup index. Empty:
        #: every layer shown, opaque and solid.
        self.layer_visible: list[bool] = []
        self.layer_alpha: list[float] = []
        self.layer_solid: list[bool] = []
        self.layer_colours: list[str] = []
        #: Stackup indices whose copper triangles are on the GPU.
        self._copper_keys: set[int] = set()
        #: The shown mesh ("mesh") and, per layer, its field cut to the
        #: exact copper (:meth:`_clipped`).
        self._clip_cache: dict = {}
        #: The plain board drawn before a run (set by :meth:`set_board`).
        self._preview_mesh: tuple[np.ndarray, np.ndarray] | None = None
        #: The design's barrels under the current conditions
        #: (:class:`fyta.thermal.barrels.BarrelSpec`), drawn before a run;
        #: after one the shown analysis's are (:meth:`shown_barrels`).
        self.barrels: list = []
        #: (the barrel list, its arrays), and per layer the drawn rings.
        self._barrel_cache: tuple[Any, dict[str, Any]] | None = None
        self._ring_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
        #: (layer or -1 for every layer, barrel class, count) -> drawn rings.
        self._group_ring_cache: dict[tuple[int, int, int], np.ndarray] = {}
        #: The 3D model around the board (fyta.chassis.view.DrawnPart), and
        #: the 3D models panel's styling of every solid drawn.
        self.models: list = []
        self.hidden_solids: set[str] = set()
        self.solid_alpha: dict[str, float] = {}
        self.selected_solid: str | None = None
        #: Parts the design replaces, drawn anyway (ghosted) when asked.
        self.shown_replaced: set[str] = set()
        #: The air region round the board (fyta.cfd.region): its (lo, hi)
        #: corners in the board's frame (mm, z up from the top face), or
        #: None; gravity there (a unit vector); the Surroundings panel's
        #: styles; and in editor mode whether it is selected and the wall
        #: under the cursor or being dragged.
        self.air_region: tuple[tuple[float, float, float],
                               tuple[float, float, float]] | None = None
        self.gravity_dir: tuple[float, float, float] = (0.0, 0.0, -1.0)
        from fyta.viewer.surroundings_panel import default_styles as _surround_defaults
        self.surround_styles = _surround_defaults()
        #: The Air speed scale's window (m/s) and colour map; None: 0 to the
        #: fastest arrow.
        self.speed_levels: tuple[float, float] | None = None
        self.speed_cmap = "viridis"
        self._speeds_shown: tuple[float, bool, str] = (0.0, False, "")
        self._base_arrow_vertices: int | None = None
        #: Settings > Appearance: draw the velocity arrows solid in 3D (a
        #: cylinder for each shaft, a cone for each head) rather than as lines.
        self.arrows_3d = True
        #: The solid velocity arrows: ``(triangles, RGBA per vertex)``, drawn
        #: with the bodies; None when drawn as lines or none.
        self._arrow_cones: tuple[np.ndarray, np.ndarray] | None = None
        self._arrow_spacing = ""
        self._air_sample_key = None
        self._air_samples = []
        self._arrow_markers: np.ndarray | None = None
        self.region_selected = False
        self.region_active_side: str | None = None
        #: Shift measure: the board point (mm) Shift was pressed over, while
        #: it is held (else None); and the viewer's last hover, to refresh the
        #: readout when Shift goes down or up without a mouse move.
        self._measure_anchor: tuple[float, float] | None = None
        self._last_hover: tuple[float, float, bool] | None = None
        #: Whether the gravity arrow's tooltip is up (the cursor on it).
        self._gravity_tip_shown = False
        # Shift goes to whichever widget has the focus, so it is watched
        # application-wide (as FYPA's window does); never consumed.
        app = QApplication.instance()
        if app is not None:
            app.installEventFilter(self)

    # --- inputs ---------------------------------------------------------------------

    def set_board(self, board, shapes, outline, layers: list[tuple[int, str]],
                  meshes: dict | None = None, barrels: list | None = None) -> None:
        """*meshes*: layer id -> :class:`fyta.copper.LayerMesh`, the copper
        triangles drawn in the layers' colours before a run. *barrels*: the
        design's vias and plated holes (:meth:`set_barrels`)."""
        self.board = board
        self.barrels = list(barrels or [])
        v = self.viewer
        v.set_copper_draws([])
        v.retain_copper_geometry(())
        self._copper_keys = set()
        self._clip_cache = {}
        for k, (lid, _name) in enumerate(layers):
            lm = (meshes or {}).get(lid)
            if lm is not None and len(lm.vertices):
                v.set_copper_geometry(k, lm.vertices)
                self._copper_keys.add(k)
        self.shapes = shapes
        self.outline = outline
        self.layers = layers
        self.analysis = None
        self.base = None
        self.reference_name = None
        self.source_label = ""
        self._clear_swipe()
        if self.mode in (MODE_SWIPE, MODE_CHANGE):
            self.mode = MODE_TEMPERATURE
        if self.active_layer is not None:
            self.active_layer = min(self.active_layer, max(len(layers) - 1, 0))
        self.part_bodies = {}
        self._hatch_cache = {}
        self.preview_bodies = {}
        self.preview_sinks = {}
        self.highlight = None
        self._fields = {}
        self._locator = None
        self._mesh_edge_cache = {}
        self._layer_segments = {}
        self._densified_copper = {}
        self._net_index = {}
        self._preview_mesh = self._outline_mesh(outline)
        self._rl = None
        self._rl_failed = False
        self._rl_token += 1
        self._rl_building = None             # a build for the last design is dropped
        self.readout.setText("Hover the board to read the position, net and value.")
        self.barrelsChanged.emit()
        self.redraw(fit=True)

    def set_parts(self, bodies: dict[str, tuple[int, Any, str]],
                  power: dict[str, float] | None = None,
                  heatsinks: dict[str, tuple[str, ...]] | None = None,
                  *, parts_only: bool = False) -> None:
        """*bodies*: :func:`fyta.analysis.part_outlines`. *power* and
        *heatsinks*: what the role markers show (:attr:`part_power`,
        :attr:`heatsink_parts`). *parts_only*: only the parts moved (a
        placed part being dragged): :meth:`redraw_parts`, not a full redraw."""
        self.part_bodies = bodies
        # A hatch is kept while its part keeps the same polygon (the cache
        # checks that): a dragged part redraws only its own.
        self._hatch_cache = {d: h for d, h in self._hatch_cache.items() if d in bodies}
        self.part_power = dict(power or {})
        self.heatsink_parts = dict(heatsinks or {})
        if self.selected is not None:
            self.set_selected(self.selected)     # its box follows the part
        if parts_only:
            self.redraw_parts()
        else:
            self.redraw()

    def redraw_parts(self) -> None:
        """Draw again only what the parts change: their outlines (and the
        heatsinks'), in 3D the bodies, the role markers and the legend. The
        field, copper and mesh stay as they were sent: a full redraw sent
        the whole field again on every move of a dragged part."""
        if self.outline is None or (self.analysis is not None and self._shown_values is None):
            self.redraw()
            return
        try:
            z = -self.layer_index * self._z_spacing() if self.three_d else 0.0
            self._draw_outlines(z)
            if self.three_d:
                self._draw_bodies(self._z_spacing())
            self.viewer.set_overlay_top_right_legend(self.legend_rows())
            self.push_markers()
        finally:
            self.redrawn.emit()

    def set_barrels(self, barrels: list) -> None:
        """The design's barrels as the conditions now make them (their
        plating, fill, or none when vias are left out): redrawn when they
        are what is shown (before a run)."""
        self.barrels = list(barrels)
        if self.analysis is None:
            self.barrelsChanged.emit()
            if self.outline is not None:
                self.redraw()

    # --- vias and plated holes ---------------------------------------------------------

    def shown_barrels(self) -> list:
        """The barrels drawn: the shown analysis's model's, else the design's."""
        a = self.analysis
        if a is not None:
            return getattr(getattr(a, "info", None), "barrels", None) or []
        return self.barrels

    def _barrel_arrays(self, *, base=False) -> dict[str, Any]:
        """The shown barrels as arrays (cached on the list itself): centre,
        hole radius, span, which a scenario added, which hold solder and the
        Board Features class (index into :data:`BARREL_CLASSES`)."""
        if base and self._base_barrels is not None:
            return self._base_barrels
        specs = (getattr(getattr(self.base, "info", None), "barrels", None) or []
                 if base else self.shown_barrels())
        if base or self._barrel_cache is None or self._barrel_cache[0] is not specs:
            from fyta.thermal.barrels import KIND_PTH, SCENARIO_VIA
            arr = {
                "specs": specs,
                "x": np.array([s.x_mm for s in specs], float),
                "y": np.array([s.y_mm for s in specs], float),
                "r": np.array([0.5 * s.hole_mm for s in specs], float),
                "top": np.array([s.top for s in specs], np.int64),
                "bottom": np.array([s.bottom for s in specs], np.int64),
                "added": np.array([s.label == SCENARIO_VIA for s in specs], bool),
                "solder": np.array([s.kind == KIND_PTH and bool(s.fill) for s in specs], bool),
                "cls": np.array([BARREL_CLASSES.index(
                    ADDED if s.label == SCENARIO_VIA else "pth" if s.kind == KIND_PTH
                    else s.kind if s.kind in BOARD_VIA_KINDS else "through")
                    for s in specs], np.int64),
                "tree": None,
            }
            if base:
                self._base_barrels = arr
                return arr
            self._barrel_cache = (specs, arr)
            self._ring_cache = {}
            self._group_ring_cache = {}
        return self._barrel_cache[1]

    def _barrel_class_styles(self) -> list[FeatureStyle]:
        """The Board Features style of each of :data:`BARREL_CLASSES`."""
        st = self.feature_styles
        hidden = FeatureStyle(None, (1.0, 1.0, 1.0))
        return [st.get(("pths", "") if c == "pth" else ("vias", c), hidden)
                for c in BARREL_CLASSES]

    def _barrel_vis(self, arr: dict[str, Any]) -> np.ndarray:
        """Per barrel, its Board Features row's visibility as a
        :data:`_VIS_CODE` (0 hidden, 1 shown)."""
        codes = np.array([_VIS_CODE.get(s.vis, 0) for s in self._barrel_class_styles()],
                         np.int64)
        return codes[arr["cls"]] if len(arr["cls"]) else np.zeros(0, np.int64)

    def _barrels_visible(self, arr: dict[str, Any]) -> np.ndarray:
        """Per barrel: its Board Features row (via kind, added vias or
        plated holes) shows it."""
        return self._barrel_vis(arr) > 0

    def barrel_counts(self) -> tuple[dict[str, int], int, int]:
        """``(vias by kind, vias a scenario adds, plated holes)`` among the
        shown barrels: the Board Features panel's rows."""
        arr = self._barrel_arrays()
        n = np.bincount(arr["cls"], minlength=len(BARREL_CLASSES)) if len(arr["cls"]) \
            else np.zeros(len(BARREL_CLASSES), np.int64)
        kinds = {k: int(n[i]) for i, k in enumerate(BOARD_VIA_KINDS) if n[i]}
        return kinds, int(n[BARREL_CLASSES.index(ADDED)]), int(n[_CLS_PTH])

    def barrel_ring_groups(self, li: int, *, added_only: bool = False, base=False
                           ) -> list[tuple[np.ndarray, tuple[float, ...]]]:
        """The drilled holes drawn on layer *li* as ``(GL_LINES vertex pairs,
        RGBA)`` per Board Features row shown: the barrels that reach *li*."""
        arr = self._barrel_arrays(base=base)
        cache = self._base_rings if base else self._group_ring_cache
        if not len(arr["x"]):
            return []
        on_li = (arr["top"] <= li) & (arr["bottom"] >= li)
        out = []
        for c, style in enumerate(self._barrel_class_styles()):
            if added_only and BARREL_CLASSES[c] != ADDED:
                continue
            if not _VIS_CODE.get(style.vis, 0):
                continue
            key = (li, c, len(arr["x"]))
            if key not in cache:
                sel = (arr["cls"] == c) & on_li
                cache[key] = hole_rings(
                    arr["x"][sel], arr["y"][sel], arr["r"][sel], _facets(int(sel.sum())))
            segs = cache[key]
            if len(segs):
                out.append((segs, (*style.rgb, style.alpha)))
        return out

    def barrel_rings(self, li: int) -> tuple[np.ndarray, np.ndarray]:
        """``(the design's, a scenario's added)`` drilled holes that reach
        layer *li*, as GL_LINES vertex pairs."""
        arr = self._barrel_arrays()
        key = (li, len(arr["x"]))
        if key not in self._ring_cache:
            on = (arr["top"] <= li) & (arr["bottom"] >= li)
            f = _facets(int(on.sum()))
            design, added = (hole_rings(arr["x"][sel], arr["y"][sel], arr["r"][sel], f)
                             for sel in (on & ~arr["added"], on & arr["added"]))
            self._ring_cache[key] = (design, added)
        return self._ring_cache[key]

    def barrel_tubes(self, dz: float) -> tuple[np.ndarray, np.ndarray]:
        """``(positions (3k, 3), colours (3k, 4) RGBA)`` of the barrels in 3D:
        a tube between each two neighbouring *shown* layers a barrel joins,
        for the barrels whose Board Features row is on (on a board with more
        than :data:`MAX_TUBE_PIECES` of them, one tube per barrel over its
        shown span). In the Temperature and Change views each end
        takes the colour of the value at the barrel on that layer; else the
        tubes take their Board Features row's colour. The alpha is the
        row's transparency."""
        empty = np.zeros((0, 3), np.float32), np.zeros((0, 4), np.float32)
        arr = self._barrel_arrays()
        n = len(arr["x"])
        if not n:
            return empty
        vis = self._barrel_vis(arr)
        styles = self._barrel_class_styles()
        flat = np.array([s.rgb for s in styles], np.float32)[arr["cls"]]
        alpha = np.array([s.alpha for s in styles], np.float32)[arr["cls"]]
        a = self.analysis
        values = None
        if a is not None and self.mode in (MODE_TEMPERATURE, MODE_CHANGE):
            values = self.field(self.mode)
        if values is not None:
            assert a is not None
            nodes = np.array([b.node for b in a.model.barrels], np.int64)
            if len(nodes) != n:
                values = None
        lut = cmap_lut(self.cmap).astype(np.float32)[:, :3] / 255.0
        lo, hi = self._levels_now()
        pos, col = [], []
        layers = [k for k in range(len(self.layers)) if self.layer_shown(k)]
        visible = vis > 0
        if len(layers) < 2 or not visible.any():
            return empty
        pairs = [(ka, kb, visible & (arr["top"] <= ka) & (arr["bottom"] >= kb))
                 for ka, kb in zip(layers[:-1], layers[1:], strict=True)]
        pieces = sum(int(sel.sum()) for _ka, _kb, sel in pairs)
        if pieces > MAX_TUBE_PIECES:
            # Too many to draw piece by piece: one tube per barrel, from its
            # first shown layer to its last (a temperature runs straight
            # between its ends' colours).
            sh = np.asarray(layers, np.int64)
            first = sh[np.minimum(np.searchsorted(sh, arr["top"]), len(sh) - 1)]
            last = sh[np.maximum(np.searchsorted(sh, arr["bottom"], side="right") - 1, 0)]
            ok = visible & (first >= arr["top"]) & (last <= arr["bottom"]) & (first < last)
            spans = sorted({(int(a_), int(b_)) for a_, b_ in zip(first[ok], last[ok],
                                                                 strict=True)})
            pairs = [(ka, kb, ok & (first == ka) & (last == kb)) for ka, kb in spans]
            pieces = int(ok.sum())
        f = _facets(pieces)
        for ka, kb, sel in pairs:
            if not sel.any():
                continue
            if values is not None:
                ends = []
                for k in (ka, kb):
                    t = np.clip((values[k][nodes[sel]] - lo) / (hi - lo), 0.0, 1.0)
                    ends.append(lut[np.rint(t * 255).astype(np.int64)])
                c_top, c_bot = ends
            else:
                c_top = c_bot = flat[sel]
            p, c = tubes(arr["x"][sel], arr["y"][sel], arr["r"][sel], -ka * dz, -kb * dz,
                         c_top, c_bot, f, shade=values is None)
            pos.append(p)
            # tubes() lays each barrel's vertices out together.
            col.append(np.column_stack([c, np.repeat(alpha[sel], len(p) // int(sel.sum()))]))
        if not pos:
            return empty
        return np.concatenate(pos), np.concatenate(col).astype(np.float32)

    def _draw_barrels(self, dz: float) -> None:
        """3D: the barrels as tubes (not in the relief view, whose surfaces
        leave the layers' planes)."""
        v = self.viewer
        if not self.three_d or self.relief_active() or self.realistic_shown():
            v.clear_cylinders()
            return
        pos, col = self.barrel_tubes(dz)
        coins = self.coin_walls(dz)
        if len(coins[0]):
            pos = np.concatenate([pos, coins[0]])
            col = np.concatenate([col, coins[1]]).astype(np.float32)
        if len(pos):
            v.set_cylinders(pos, col)
        else:
            v.clear_cylinders()

    def coin_walls(self, dz: float) -> tuple[np.ndarray, np.ndarray]:
        """3D: each copper coin's side walls through the shown layers
        (positions, RGBA colours)."""
        empty = np.zeros((0, 3), np.float32), np.zeros((0, 4), np.float32)
        layers = [k for k in range(len(self.layers)) if self.layer_shown(k)]
        if LEGEND_COIN in self.hidden_legend or not layers:
            return empty
        pos, col = [], []
        for _name, region, _bond, top, bottom, _kind in self._coin_regions():
            shown = [k for k in layers if top <= k <= bottom]
            if not shown:
                continue
            p, c = walls(region, -top * dz, -bottom * dz, _rgb(COIN_RGB))
            if len(p):
                pos.append(p)
                col.append(np.column_stack([c, np.ones(len(c), np.float32)]))
        if not pos:
            return empty
        return np.concatenate(pos), np.concatenate(col).astype(np.float32)

    def barrel_at(self, x: float, y: float, *, base=False):
        """The barrel whose drilled hole (x, y) is in on the shown layer
        (the nearest, within :data:`VIA_PICK_MM` of its edge), or None."""
        arr = self._barrel_arrays(base=base)
        if not len(arr["x"]):
            return None
        visible = self._barrels_visible(arr)
        if arr["tree"] is None:
            from scipy.spatial import KDTree
            arr["tree"] = KDTree(np.column_stack([arr["x"], arr["y"]]))
        li = self.layer_index
        best, best_d = None, np.inf
        for i in arr["tree"].query_ball_point((x, y), float(arr["r"].max()) + VIA_PICK_MM):
            d = float(np.hypot(arr["x"][i] - x, arr["y"][i] - y))
            if (d <= arr["r"][i] + VIA_PICK_MM and d < best_d and visible[i]
                    and arr["top"][i] <= li <= arr["bottom"][i]):
                best, best_d = arr["specs"][i], d
        return best

    def set_preview_bodies(self, bodies: dict[str, tuple[Any, bool]],
                           redraw: bool = True,
                           sinks: dict[str, Any] | None = None) -> None:
        """The parts' bodies drawn (grey) in 3D before a run: designator ->
        ``(fyta.bodies.BodyShape, on the bottom)``; and *sinks*, their
        heatsinks (designator -> fyta.heatsinks.SinkPlacement), drawn in 2D
        and 3D. Redrawn only when they changed (and *redraw*)."""
        sinks = dict(sinks or {})
        old = self.preview_bodies
        same = (bodies.keys() == old.keys()
                and all(bodies[d][0] is old[d][0] and bodies[d][1] == old[d][1]
                        for d in bodies))
        old_s = self.preview_sinks
        same_s = (sinks.keys() == old_s.keys()
                  and all(sinks[d] is old_s[d] for d in sinks))
        self.preview_bodies = bodies
        self.preview_sinks = sinks
        if redraw and self.analysis is None and (
                (not same and self.three_d) or not same_s):
            self.redraw()

    def sink_places(self, *, base=False) -> dict[str, Any]:
        """The heatsinks drawn: the shown run's, else before a run the
        preview's (designator -> fyta.heatsinks.SinkPlacement)."""
        if self.analysis is None:
            return self.preview_sinks
        a = self.base if base else self.analysis
        return getattr(getattr(a, "info", None), "sink_places", None) or {}

    def replace_board(self, board) -> None:
        """The same design with other parts (placed parts added or moved):
        the copper, outline and mesh stay."""
        self.board = board

    def set_selected(self, designator: str | None) -> None:
        """Editor mode's selection: a yellow box round the part."""
        self.selected = designator
        body = self.part_bodies.get(designator) if designator else None
        self.viewer.set_editor_selection_bbox(
            None if body is None else tuple(body[1].bounds))

    def set_selected_many(self, designators: list[str]) -> None:
        """Editor mode's multi-selection: a yellow box round each part."""
        self.selected = None
        self.viewer.set_editor_selection_bboxes(
            [tuple(self.part_bodies[d][1].bounds) for d in designators
             if d in self.part_bodies])

    def parts_in(self, x0: float, y0: float, x1: float, y1: float,
                 touching: bool = False) -> list[str]:
        """The parts on the picked layer (:meth:`parts_layer`) lying wholly
        inside the rectangle, as FYPA's marquee: clipping a corner of a
        big part does not take it. With *touching*, any part whose body the
        rectangle reaches at all is taken instead."""
        from shapely.geometry import box
        from fyta.viewer.fypa_copies.editor_multiselect import normalise_rect, points_enclosed
        rect = normalise_rect(x0, y0, x1, y1)
        band = box(*rect) if touching else None
        pl = self.parts_layer()
        out = []
        for des, (li, body, _s) in self.part_bodies.items():
            if li != pl or body.is_empty:
                continue
            if touching:
                if body.intersects(band):
                    out.append(des)
                continue
            bx0, by0, bx1, by1 = body.bounds
            if points_enclosed([(bx0, by0), (bx1, by1)], rect):
                out.append(des)
        return out

    def _clear_swipe(self) -> None:
        self._particle_trees.clear()
        self._base_values = None
        self._base_bodies = None
        self._base_clip = {}
        self._base_barrels = None
        self._base_rings = {}

    @property
    def field_mode(self) -> str:
        """The physical quantity, independent of the presentation."""
        return self._comparison_field if self.mode in (MODE_SWIPE, MODE_CHANGE) else self.mode

    @property
    def temperature_field(self) -> bool:
        return self.field_mode in (MODE_TEMPERATURE, MODE_AIR)

    def set_comparison_field(self, field: str) -> None:
        if self._comparison_field != field:
            self._comparison_field = field
            self._fields.pop(MODE_CHANGE, None)
            self._base_values = None
            self.levels = None

    def mode_label(self) -> tuple[str, str]:
        title, unit = MODE_LABEL[self.field_mode]
        if self.mode == MODE_SWIPE:
            return f"{title} · Shared scale", unit
        if self.mode == MODE_CHANGE:
            return f"Δ {title}", du.unit(du.DTEMP) if self.temperature_field else unit
        return title, unit

    def base_field(self) -> np.ndarray:
        """Left side of Swipe, on its own mesh and in display units."""
        if self._base_values is None:
            assert self.base is not None
            values = self._raw_field(self._comparison_field, self.base)
            assert values is not None
            kind = MODE_KIND.get(self._comparison_field)
            self._base_values = _display_field(values, kind) if kind else values
        return self._base_values

    def set_analysis(self, analysis, base=None, label: str = "", reference_name: str | None = None) -> None:
        """Show the design or a scenario with a separate Board reference."""
        self.reference_name = reference_name
        self._air_sample_key = None
        self._air_samples = []
        self.analysis = analysis
        self.base = base if analysis is not None else None
        self.source_label = label
        self._clear_swipe()
        if self.base is None and self.mode in (MODE_SWIPE, MODE_CHANGE):
            self.mode = MODE_TEMPERATURE
        self._fields = {}
        self._locator = None
        self._mesh_edge_cache = {}
        self.levels = None
        self.barrelsChanged.emit()
        self.redraw()
        if self.animate_air:
            self.set_animate_air(True)

    def set_reference(self, base, name: str | None) -> None:
        """Change the left side without disturbing the active run or its single view."""
        self.base = base
        self.reference_name = name
        self._clear_swipe()
        self._fields.pop(MODE_CHANGE, None)
        if self.mode in (MODE_SWIPE, MODE_CHANGE):
            self.levels = None
            self.readout.clear()
            self.redraw()

    def units_changed(self) -> None:
        """The units changed: temperatures are held as shown, so build them
        again, and the colour window with them."""
        self._base_values = None
        for mode in MODE_KIND:
            self._fields.pop(mode, None)
        self._shown_values = None
        self.levels = None
        self.redraw()

    def field(self, mode: str) -> np.ndarray | None:
        """(L, N) values of *mode* (None before a run), temperatures in the
        chosen units (:mod:`fyta.display_units`), so the colour scale, the
        relief and the readout all read in them."""
        if self.analysis is None:
            return None
        if mode == MODE_SWIPE:
            mode = self._comparison_field
        if mode not in self._fields:
            if mode == MODE_CHANGE:
                if self.base is None:
                    return None
                key = self._comparison_field
                raw = change_field(self.analysis, self.base, self._raw_field(key, self.analysis),
                                   self._raw_field(key, self.base))
                kind = du.DTEMP if key in MODE_KIND else None
            else:
                raw = self._raw_field(mode, self.analysis)
                kind = MODE_KIND.get(mode)
            if raw is None:
                return None
            if kind is not None:
                raw = _display_field(raw, kind)
            self._fields[mode] = raw
        return self._fields.get(mode)

    @staticmethod
    def _raw_field(mode: str, a) -> np.ndarray | None:
        """(L, N) values of *mode* in SI for either run."""
        m = a.model
        if mode == MODE_TEMPERATURE:
            return a.result.t_nodes
        if mode == MODE_HEAT_FLOW:
            return m.heat_flow_density(a.result)
        if mode == MODE_POWER:
            return m.power_density(a.result)
        if mode == MODE_AIR:
            return air_field(a)
        if mode == MODE_HTC:
            return face_field(a, a.result.h_nodes, 0.0)
        if mode == MODE_COPPER:
            mesh = m.mesh
            out = np.zeros((len(m.layers), mesh.n_nodes))
            for li in range(len(m.layers)):
                cu = mesh.copper[li].astype(float)
                for k in range(3):
                    np.maximum.at(out[li], mesh.tris[:, k], cu)
            return out
        return None

    # --- drawing ----------------------------------------------------------------------

    @staticmethod
    def _outline_mesh(outline):
        """A plain triangulation of the board for the picture before a run."""
        if outline is None or outline.is_empty:
            return None
        import shapely
        import triangle

        from fyta.thermal.mesh import GRID_MM
        # On the mesher's grid, as the thermal mesh's outline is: Triangle ends
        # the process (an access violation, which the except below cannot
        # catch) on vertices a few nanometres apart.
        outline = shapely.set_precision(outline, GRID_MM)
        polys = [p for p in shapely.get_parts(outline) if p.geom_type == "Polygon"]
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
        """3D: the gap between adjacent layers (mm): the board's thickness
        (the stackup's) times the sidebar's Layer spacing, shared evenly
        between the gaps, so at 1x the stack is drawn as thick as it is and
        its bottom face at -thickness, where the air region and the solve
        put it."""
        n = len(self.layers or ())
        t = float(self.board.stackup.total_thickness_mm) if self.board is not None else 1.6
        spacing = 1.0 if self.realistic_shown() else self.layer_spacing
        return spacing * max(t, 1e-3) / max(n - 1, 1)

    # --- the realistic board ----------------------------------------------------------

    def realistic_available(self) -> bool:
        """Realistic rendering replaces the copper drawing only, never a result field."""
        return (self.outline is not None and not self._rl_failed
                and (self.analysis is None or self.mode == MODE_COPPER))

    def realistic_wanted(self) -> bool:
        """View > Realistic Board is on and the view can draw it."""
        return self.realistic and self.realistic_available()

    def realistic_shown(self) -> bool:
        """Drawn: wanted and built. Until its geometry is built the board is
        drawn as without."""
        return self.realistic_wanted() and self._rl is not None

    def realistic_building(self) -> bool:
        return self._rl_building is not None

    def wait_realistic(self, timeout_ms: int = 120000) -> bool:
        """Block (processing events) until a realistic build lands. For tests."""
        import time
        end = time.monotonic() + timeout_ms / 1000
        while self._rl_building is not None and time.monotonic() < end:
            QApplication.processEvents()
            time.sleep(0.01)
        return self._rl_building is None

    def set_realistic(self, on: bool) -> None:
        """View > Realistic Board."""
        if bool(on) == self.realistic:
            return
        self.realistic = bool(on)
        self.redraw()

    def set_look(self, look: RealisticLook) -> None:
        """Settings > Appearance: the realistic board's colours."""
        if look == self.look:
            return
        self.look = look
        if self.realistic_shown():
            self.redraw()

    def realistic_face(self) -> str:
        """The physical face presented to the camera."""
        return BOTTOM if self.viewer.from_bottom else TOP

    def _board_depth(self) -> float:
        """3D: the depth of the bottom face below the top (mm)."""
        n = len(self.layers)
        if n > 1:
            return (n - 1) * self._z_spacing()
        return float(self.board.stackup.total_thickness_mm) if self.board is not None else 1.6

    def _realistic_board(self) -> RealisticBoard | None:
        """The design's realistic geometry, or None while it is built: the
        first call starts the build on a thread of its own (pure geometry,
        no Qt), so the window stays responsive; the view redraws when it
        lands (:meth:`_on_realistic_built`)."""
        if (self._rl is None and not self._rl_failed
                and self._rl_building != self._rl_token):
            self._start_realistic_build()
        return self._rl

    def _start_realistic_build(self) -> None:
        import threading
        import time
        pm = self._preview_mesh
        tris = pm[0][pm[1].reshape(-1)] if pm is not None else np.zeros((0, 2))
        n = len(self.layers)
        outer = {TOP: self.layers[0][0]} if n else {}
        if n > 1:
            outer[BOTTOM] = self.layers[-1][0]
        args = (tris, self.outline, self.shapes, self.features, outer)
        token = self._rl_token
        self._rl_building = token
        relay = self._realisticBuilt

        def build() -> None:
            t0 = time.perf_counter()
            try:
                rl = RealisticBoard(*args)
                log.info("Realistic board built in %.2fs", time.perf_counter() - t0)
            except Exception:  # noqa: BLE001 - a picture: fall back to the plain one
                log.exception("Couldn't build the realistic board")
                rl = None
            try:
                relay.emit(rl, token)
            except RuntimeError:
                pass                                # the view closed meanwhile

        threading.Thread(target=build, name="fyta-realistic-board", daemon=True).start()
        self.realisticBuilding.emit()

    def _on_realistic_built(self, rl: RealisticBoard | None, token: int) -> None:
        if token != self._rl_token:
            return                                  # another design's
        self._rl_building = None
        if rl is None:
            self._rl_failed = True
        else:
            self._rl = rl
        if self.realistic:
            self.redraw()
        self.realisticReady.emit()

    def _push_realistic(self) -> None:
        """Hand the lit pass the realistic board's draws, or none."""
        v = self.viewer
        rl = self._realistic_board() if self.realistic_wanted() else None
        if rl is None:
            v.set_surface_draws([])
            return
        n = len(self.layers)
        bottom_key = n - 1 if n > 1 and (n - 1) in self._copper_keys else None
        top_key = 0 if 0 in self._copper_keys else None
        if self.three_d:
            depth = self._board_depth()
            sides = [(BOTTOM, bottom_key, -depth)] if n > 1 else [(BOTTOM, None, -depth)]
            sides.append((TOP, top_key, 0.0))
            rl.push(v, self._rl_token, depth)
        else:
            face = self.realistic_face()
            sides = [(face, top_key if face == TOP else bottom_key, 0.0)]
            rl.push(v, self._rl_token, None)
        v.set_surface_draws(rl.draws(self.look, sides, three_d=self.three_d,
                                     styles=self.feature_styles))

    def _realistic_z(self, side: str | None = None) -> float:
        """Just above the chosen face, or the nearer face for component outlines."""
        if not self.three_d:
            return 0.0
        lift = FEATURE_LIFT * self._z_spacing() * 0.25
        return -self._board_depth() - lift if (side or self.realistic_face()) == BOTTOM else lift

    def set_layer_spacing(self, value: int) -> None:
        """Rebuild the 3D stack at *value* (x). The spacing is for the eye
        only: it moves the layers (and what sits on them, the parts' bodies
        and heatsinks) apart, nothing else. The air region, the air slice,
        the velocity arrows and the 3D models round the board are drawn at
        their true heights whatever it is, and no setting or solve reads
        it."""
        if value == self.layer_spacing:
            return
        self.layer_spacing = value
        if self.three_d:
            self.redraw()

    @property
    def layer_index(self) -> int:
        """The layer the view is drawn for (the 2D field, the outlines, the
        star, the readout): the active layer, or with none active the
        nearest shown layer (the top when every layer is hidden)."""
        if self.active_layer is not None:
            return self.active_layer
        order = range(len(self.layers))
        if self.viewer.from_bottom:
            order = order[::-1]
        return next((k for k in order if self.layer_shown(k)), 0)

    @layer_index.setter
    def layer_index(self, k: int | None) -> None:
        self.active_layer = k
        # Picking a layer on the realistic 2D board has always selected its
        # nearer face. Keep the camera and the turn button in step with it.
        if k is not None and not self.three_d and self.realistic_shown() and len(self.layers) > 1:
            if self.viewer.from_bottom != (k > (len(self.layers) - 1) / 2):
                self.viewer.flip_board()

    def nearest_shown_layer(self, k: int) -> int | None:
        """The shown layer nearest layer *k* in the stackup (the upper one
        on a tie), *k* itself if shown; None when every layer is hidden."""
        shown = [j for j in range(len(self.layers)) if self.layer_shown(j)]
        return min(shown, key=lambda j: (abs(j - k), j)) if shown else None

    def layer_shown(self, k: int) -> bool:
        """Layer *k*'s eye is open."""
        return k >= len(self.layer_visible) or self.layer_visible[k]

    def _layer_filled(self, k: int) -> bool:
        """Shown and solid (not wire)."""
        return self.layer_shown(k) and (k >= len(self.layer_solid) or self.layer_solid[k])

    def _layer_alpha(self, k: int) -> float:
        return self.layer_alpha[k] if k < len(self.layer_alpha) else 1.0

    def _plane_z_2d(self, k: int) -> float:
        """2D: the plane layer *k* is drawn on, behind the active layer by
        its distance from it, nearer layers in front (:data:`WIRE_DZ_2D`):
        as seen looking through the board from the active layer. An opaque
        layer writes its depth there, hiding the outlines behind it; a
        see-through one does not, so they show over it."""
        distance = WIRE_DZ_2D * abs(k - self.layer_index)
        return distance if self.viewer.from_bottom else -distance

    def _far_first_2d(self) -> list[int]:
        """2D: the layers in draw order, farthest from the active one first
        and the active one last."""
        li = self.layer_index
        return sorted(range(len(self.layers)), key=lambda k: -abs(k - li))

    def _wire_z(self, k: int) -> float:
        """The plane layer *k*'s wire outlines are drawn on: its own in 3D;
        in 2D :meth:`_plane_z_2d`."""
        if self.three_d:
            return -k * self._z_spacing()
        return self._plane_z_2d(k)

    def _hides_behind(self, k: int) -> bool:
        """2D, a field view: layer *k* is solid and opaque, so no solid layer
        behind it is drawn (with Copper only too: through its gaps the other
        layers' fields would read as its own)."""
        return self._layer_filled(k) and self._layer_alpha(k) >= 0.999

    def _behind_2d(self) -> list[int]:
        """2D, a field view after a run: the solid layers whose surfaces are
        drawn behind the active one's, farthest first. Those it does not
        hide (it is hidden, wire or see-through), nearest first, down to the
        first opaque one."""
        if self.three_d or self.analysis is None or self.mode == MODE_COPPER:
            return []
        li = self.layer_index
        if self._hides_behind(li):
            return []
        out = []
        for k in reversed(self._far_first_2d()):
            if k == li or not self._layer_filled(k):
                continue
            out.append(k)
            if self._hides_behind(k):
                break
        return out[::-1]

    def _drawn_2d(self) -> list[int]:
        """2D: the layers whose surfaces the field is drawn on, farthest
        first, the active one last."""
        return self._behind_2d() + [self.layer_index]

    def _board_z_2d(self) -> float:
        """2D: the plain board's plane in the Copper view, behind every wire
        layer so it hides none of them."""
        distance = WIRE_DZ_2D * (len(self.layers) + 1)
        return distance if self.viewer.from_bottom else -distance

    def _layer_rgb(self, k: int, *, faded: bool = False) -> tuple[float, float, float]:
        """The layer's colour; *faded* mixes it toward the background by its
        transparency (outlines carry no alpha)."""
        rgb = _rgb(self.layer_colours[k] if k < len(self.layer_colours) else _COPPER_RGB)
        if not faded:
            return rgb
        a = self._layer_alpha(k)
        bg = (self.viewer._bg_r, self.viewer._bg_g, self.viewer._bg_b)
        return (rgb[0] * a + bg[0] * (1 - a), rgb[1] * a + bg[1] * (1 - a),
                rgb[2] * a + bg[2] * (1 - a))

    def _copper_alpha(self, k: int) -> float:
        """2D: FYSA's base copper opacity (fysa/viewer/canvas.py
        layer_alpha): the active layer strongest, the others half (all alike
        when no layer is active); times the layer's transparency. 3D: the
        layer's transparency alone, so a board with none set is solid and
        hides the far side's parts, as the field views do."""
        if self.three_d:
            return self._layer_alpha(k)
        if self.active_layer is None:
            a = 0.65
        else:
            a = 0.85 if k == self.active_layer else 0.45
        return a * self._layer_alpha(k)

    def _push_copper_draws(self) -> None:
        """Before a run, and in the Copper view after one: each shown, solid
        layer's copper filled in its colour and transparency (FYSA's look in
        2D, solid in 3D); in 2D the active layer last, on top. The other
        views draw the field instead."""
        v = self.viewer
        if self.outline is None or self.realistic_shown():
            v.set_copper_draws([])
            return
        solved = self.analysis is not None
        if solved and self.mode != MODE_COPPER:
            v.set_copper_draws([])
            return
        # After a run the Copper view draws the same: the exact copper (the
        # thermal mesh's triangles need not follow the copper's edges) over
        # the plain board, in 3D lifted a hair off its layer's board, which
        # is drawn first at the same depth.
        dz = self._z_spacing()
        lift = 0.01 if solved else 0.0
        # In 2D the farthest from the active layer first, the active one
        # last, on top; an opaque layer's copper writes its depth, hiding
        # the outlines behind it (drawn later, depth-tested).
        order = (list(range(len(self.layers) - 1, -1, -1)) if self.three_d   # bottom first
                 else self._far_first_2d())
        draws = []
        for k in order:
            if k in self._copper_keys and self._layer_filled(k):
                r, g, b = self._layer_rgb(k)
                draws.append(CopperDraw(key=k, z=-k * dz if self.three_d
                                        else self._plane_z_2d(k),
                                        lift_3d=lift * dz,
                                        under=False,
                                        passes=[((r, g, b, self._copper_alpha(k)),
                                                 None, None)],
                                        depth=not self.three_d
                                        and self._layer_alpha(k) >= 0.999))
        v.set_copper_draws(draws)

    def set_show_mesh(self, on: bool) -> None:
        """View > Show Mesh: draw the thermal mesh's triangles over the
        picture (after a run)."""
        self.show_mesh = bool(on)
        self._push_mesh_edges()

    def _push_mesh_edges(self) -> None:
        v = self.viewer
        v.set_show_mesh_edges(self.show_mesh and self.analysis is not None
                              and self.outline is not None)
        # In 3D the Copper view's copper is lifted a hair off its board
        # (_push_copper_draws): the wireframe goes a hair higher, on it.
        v.set_mesh_edges_lift(0.02 * self._z_spacing()
                              if self.three_d and self.mode == MODE_COPPER else 0.0)

    def _layer_surface(self, k: int, values, *, base=False):
        """``(xy, triangles, node values)`` drawn for layer *k* after a run.
        The Copper view: the plain board, the copper drawn over it exactly
        (:meth:`_push_copper_draws`); with Copper only, no board. Copper
        only in the other views: the field cut to the layer's exact copper."""
        a = self.base if base else self.analysis
        assert a is not None
        mesh = a.model.mesh
        if self.mode == MODE_COPPER:
            t = mesh.tris if not self.copper_only else mesh.tris[:0]
            return mesh.xy, t, np.zeros(mesh.n_nodes)
        if not self.copper_only:
            return mesh.xy, mesh.tris, values[k]
        cf = self._clipped(k, base=base)
        return cf.xy, cf.tris, cf.values(values[k])

    def _clipped(self, k: int, *, base=False):
        """Layer *k*'s thermal mesh cut to its exact copper, kept per mesh
        (a second or two on a dense pour; then cached)."""
        from PySide6.QtCore import Qt
        from PySide6.QtGui import QGuiApplication

        from fyta.viewer.copper_clip import clip_field
        a = self.base if base else self.analysis
        assert a is not None
        mesh = a.model.mesh
        cache = self._base_clip if base else self._clip_cache
        if cache.get("mesh") is not mesh:
            cache.clear()
            cache["mesh"] = mesh
        cf = cache.get(k)
        if cf is None:
            import shapely
            lid = self.layers[k][0] if k < len(self.layers) else None
            geoms = [g for (gl, _n), g in (self.shapes or {}).items() if gl == lid]
            share = mesh.copper[k]
            if not geoms:
                # No exact copper held: the triangles mostly copper.
                share = (share > 0.5).astype(float)
            QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            try:
                cu = None
                if geoms:
                    # Nets on a layer do not overlap: their polygons as one
                    # (a union takes seconds on a dense layer), unless they
                    # touch.
                    parts = shapely.get_parts(np.array(geoms, dtype=object))
                    cu = shapely.multipolygons(parts[shapely.get_type_id(parts) == 3])
                    if not cu.is_valid:
                        cu = shapely.union_all(geoms)
                cf = cache[k] = clip_field(mesh.xy, mesh.tris, share, cu)
            finally:
                QGuiApplication.restoreOverrideCursor()
        return cf

    def redraw(self, fit: bool = False) -> None:
        try:
            self._redraw(fit)
            self.push_air_arrows()
        finally:
            self.redrawn.emit()

    def _redraw(self, fit: bool = False) -> None:
        self.preparingFeatures.emit()
        if self.mode == MODE_SWIPE and (self.three_d
                                       or not comparable_layers(self.analysis, self.base)):
            self.mode = self._comparison_field
        swipe = self.mode == MODE_SWIPE
        self.swipe.show_split(swipe)
        self._sync_particle_timer()
        v = self.viewer
        v.set_board_bottom_z(-self._board_depth() if self.outline is not None else 0.0)
        a = self.analysis
        if self.outline is None:
            v.clear_mesh()
            v.clear_outlines()
            v.set_overlay_top_right_legend([])
            v.set_relief_height(0.0)
            v.clear_relief_axis()
            v.clear_cylinders()
            v.clear_overlay_fills()
            v.clear_overlay_labels()
            v.set_surface_draws([])
            return
        x0, y0, x1, y1 = self.outline.bounds
        bounds = (x0, x1, y0, y1)
        li = self.layer_index
        name = self.layers[li][1] if self.layers else ""
        dz = self._z_spacing()
        self._push_copper_draws()
        self._push_realistic()
        realistic = self.realistic_shown()
        if a is None:
            pm = self._preview_mesh
            if pm is None:
                v.clear_mesh()
            else:
                xy, tris = pm
                # In 2D the board lies behind every wire layer's outlines.
                v.set_mesh(xy[:, 0], xy[:, 1], tris, data_bounds=bounds,
                           zs=None if self.three_d
                           else np.full(len(xy), self._board_z_2d()))
                v.set_values(np.zeros(len(xy), np.float32))
                v.set_colormap(_flat_lut(_BOARD_RGB, _BOARD_RGB))
                v.set_levels(0.0, 1.0)
                if self.three_d or realistic:
                    # The layers' copper alone: a board under each would
                    # hide the layers below. The realistic board is its own.
                    v.set_mesh_draw_ranges(np.zeros(0, np.int64), np.zeros(0, np.int64))
            self._shown_values = None
            self._star = None
            v.set_show_mesh_edges(False)
            v.set_relief_height(0.0)
            v.clear_relief_axis()
            v.set_overlay_top_right_legend(self.legend_rows())
            self._draw_outlines(self._realistic_z() if realistic and self.three_d
                                else -li * dz if self.three_d else 0.0)
            self._draw_bodies(dz)
            self._draw_barrels(dz)
            self._draw_features()
            self.push_markers()
            if fit:
                v.fit_to_data()
            return

        mesh = a.model.mesh
        values = self.field(self.mode)
        if values is None:
            return
        if self.three_d:
            # Every layer is uploaded; the Physical layers panel's hidden and
            # wire layers are left out of the draw ranges, and its
            # transparency is the per-vertex alpha.
            xs, ys, zs, tris, vals, alpha = [], [], [], [], [], []
            firsts, counts, first, n0 = [], [], 0, 0
            for k in range(len(a.model.layers)):
                xy_k, t, val_k = self._layer_surface(k, values)
                xs.append(xy_k[:, 0])
                ys.append(xy_k[:, 1])
                zs.append(np.full(len(xy_k), -k * dz))
                tris.append(t + n0)
                vals.append(val_k)
                alpha.append(np.full(len(xy_k), self._layer_alpha(k), np.float32))
                n0 += len(xy_k)
                if self._layer_filled(k):
                    firsts.append(first)
                    counts.append(3 * len(t))
                first += 3 * len(t)
            v.set_mesh(np.concatenate(xs), np.concatenate(ys), np.concatenate(tris),
                       data_bounds=bounds, zs=np.concatenate(zs))
            all_alpha = np.concatenate(alpha)
            transparent = float(all_alpha.min()) < 0.999
            # Keep the runs separate when orbiting can reverse the blend order.
            if transparent or len(counts) < len(a.model.layers):
                v.set_mesh_draw_ranges(np.array(firsts, np.int64), np.array(counts, np.int64))
            v.set_vertex_alpha(all_alpha if transparent else None)
            shown = np.concatenate(vals)
            z_here = -li * dz
        else:
            # The Copper view's plain board lies behind every wire layer's
            # outlines. A field: the active layer's surface, over the solid
            # layers it does not hide (:meth:`_behind_2d`), each on its own
            # plane (:meth:`_plane_z_2d`). The layers' eyes, wire and
            # transparency apply in 2D too; a see-through surface writes no
            # depth, so the outlines behind it show.
            xs, ys, zs, tris, vals, alpha = [], [], [], [], [], []
            firsts, counts, writes, first, n0 = [], [], [], 0, 0
            # Each half retains its own mesh, including any added thermal vias.
            layers = self._drawn_2d()
            runs = [(False, k, values) for k in layers]
            if swipe:
                runs = [(True, k, self.base_field()) for k in layers] + runs
            for base, k, field in runs:
                xy_k, t, val_k = self._layer_surface(k, field, base=base)
                xs.append(xy_k[:, 0])
                ys.append(xy_k[:, 1])
                zs.append(np.full(len(xy_k), self._board_z_2d() if self.mode == MODE_COPPER
                                  else self._plane_z_2d(k)))
                tris.append(t + n0)
                vals.append(val_k)
                alpha.append(np.full(len(xy_k), self._layer_alpha(k), np.float32))
                n0 += len(xy_k)
                if self._layer_filled(k):
                    firsts.append(first)
                    counts.append(3 * len(t))
                    writes.append(self._layer_alpha(k) >= 0.999)
                first += 3 * len(t)
            v.set_mesh(np.concatenate(xs), np.concatenate(ys), np.concatenate(tris),
                       data_bounds=bounds, zs=np.concatenate(zs))
            if swipe or len(writes) < len(zs) or not all(writes):
                v.set_mesh_draw_ranges(np.array(firsts, np.int64), np.array(counts, np.int64),
                                       depth_write=writes)
            if swipe:
                v.set_swipe_runs(len(firsts) // 2, self.swipe.fraction)
            all_alpha = np.concatenate(alpha)
            v.set_vertex_alpha(all_alpha if all_alpha.size and float(all_alpha.min()) < 0.999
                               else None)
            shown = np.concatenate(vals)
            z_here = 0.0
        if realistic:
            # The realistic board stands for the Copper view's plain board.
            v.set_mesh_draw_ranges(np.zeros(0, np.int64), np.zeros(0, np.int64))
            if self.three_d:
                z_here = self._realistic_z()
        self._shown_values = values[li]
        v.set_values(shown.astype(np.float32))
        self._push_mesh_edges()
        if self.mode == MODE_COPPER:
            v.set_colormap(_flat_lut(_BOARD_RGB, _BOARD_RGB))
            v.set_levels(0.0, 1.0)
        else:
            v.set_colormap(cmap_lut(self.cmap))
            lo, hi = self.levels if self.levels is not None else self.data_range()
            v.set_levels(lo, hi if hi > lo else lo + 1e-9)
        self.apply_relief()
        change = self.mode == MODE_CHANGE
        def score(arr: np.ndarray) -> np.ndarray:
            return np.abs(arr) if change else arr

        k = int(np.argmax(score(values[li])))
        hx, hy = mesh.xy[k]
        peak = values[li][k]
        # The flame: in 3D the peak of every layer shown, on its own layer
        # (the active layer's peak read as the board's hottest point when
        # the active layer was a cooler one); in 2D the layer on screen's.
        pk_li = li
        if self.three_d:
            shown_ks = [j for j in range(len(values)) if self.layer_shown(j)]
            if shown_ks:
                pk_li = max(shown_ks, key=lambda j: float(score(values[j]).max()))
        self._peak_layer = (pk_li, a.model.layers[pk_li].name
                            if pk_li < len(a.model.layers) else name)
        self._draw_outlines(z_here)
        self._draw_bodies(dz)
        self._draw_barrels(dz)
        self._draw_features()
        v.set_overlay_top_right_legend(self.legend_rows())
        if pk_li == li:
            self._star = ((float(hx), float(hy), float(peak), z_here)
                          if self.layer_shown(li) else None)
        else:
            kp = int(np.argmax(score(values[pk_li])))
            px, py = mesh.xy[kp]
            self._star = (float(px), float(py), float(values[pk_li][kp]), -pk_li * dz)
        self.push_markers()
        self.push_relief_axis()
        if fit:
            v.fit_to_data()

    # --- part bodies in 3D ------------------------------------------------------------

    def drawn_solids(self) -> list[tuple[str, str]]:
        """``(kind, designator)`` of each solid drawn in 3D, in the order of
        :meth:`body_triangles`' owner index: the part bodies, then the
        heatsinks; before a run, the preview bodies and heatsinks."""
        a = self.analysis
        bodies = (self.preview_bodies if a is None
                  else getattr(a, "bodies", None) or {})
        return ([("body", d) for d in sorted(bodies)]
                + [("sink", d) for d in sorted(self.sink_places())])

    def body_triangles(self, dz: float) -> tuple[np.ndarray, np.ndarray]:
        """``(positions (3k, 3), solid index per triangle)`` of every part body
        and heatsink of the shown analysis (:meth:`drawn_solids`), or before a
        run of every preview body and heatsink, standing on its mounting layer at its true
        height (mm): a STEP model's own triangles, else the outline extruded;
        a sink's generated fins."""
        pos, owner, _rgb = self._body_triangles(dz)
        return pos, owner

    def _body_triangles(self, dz: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """:meth:`body_triangles` and each triangle's colour from its STEP
        model, ``(k, 3)`` sRGB (NaN where it has none). Kept between calls
        (:meth:`_body_geometry`): read-only."""
        geo = self._body_geometry(dz)
        return geo["pos"], geo["owner"], geo["rgb"]

    def _solid_sources(self) -> tuple[list[tuple[str, str]], list[Any], list[bool], int]:
        """``(solids, their objects, on the bottom, layer count)``: each of
        :meth:`drawn_solids`' body (fyta.bodies.BodyShape) or heatsink
        placement, and its side."""
        a = self.analysis
        solids = self.drawn_solids()
        if a is None:
            bodies = {d: b for d, (b, _bot) in self.preview_bodies.items()}
            bottoms = {d for d, (_b, bot) in self.preview_bodies.items() if bot}
            n_l = len(self.layers or ())
        else:
            bodies = getattr(a, "bodies", None) or {}
            bottoms = {r.designator for r in a.part_rows
                       if str(r.side).upper().startswith("B")}
            n_l = len(a.model.layers)
        sinks = self.sink_places()
        objs: list[Any] = []
        bots: list[bool] = []
        for kind, des in solids:
            if kind == "sink":
                o = sinks[des]
                bot = bool(o.bottom)
            else:
                o = bodies[des]
                # The body knows its side; the part rows (powered parts
                # only) cover analyses saved before it did.
                bot = bool(getattr(o, "bottom", False)) or des in bottoms
            objs.append(o)
            bots.append(bot)
        return solids, objs, bots, n_l

    def _body_geometry(self, dz: float) -> dict[str, Any]:
        """The drawn solids' triangles (``pos``, ``owner``), their model
        colours (``rgb``) and facing light (``light``), kept in
        :attr:`_body_geo` while the solids are the same objects (a changed
        part's body or sink is a new one) at the same layer spacing with
        the same outer layers shown. The entry also keeps the hover pick
        index (``pick``) and the colours drawn (``fills``) made from it."""
        solids, objs, bots, n_l = self._solid_sources()
        key = (float(dz), n_l, self.layer_shown(0), self.layer_shown(n_l - 1),
               tuple(solids), tuple(map(id, objs)), tuple(bots))
        old = self._body_geo
        if old is not None and old["key"] == key:
            return old
        pos, owner, rgb = self._build_body_triangles(dz, solids, objs, bots, n_l)
        # Shade by facing, so a box reads as a box.
        tri = pos.reshape(-1, 3, 3)
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        size = np.sqrt(np.einsum("ij,ij->i", n, n))
        facing = np.abs(n @ np.array([0.3, 0.4, 0.866], np.float32)) / np.maximum(size, 1e-12)
        light = (0.65 + 0.35 * facing).astype(np.float32)
        for arr in (pos, owner, rgb, light):
            arr.setflags(write=False)
        # The objects are held, so their ids in the key stay theirs.
        self._body_geo = {"key": key, "objs": objs, "solids": solids, "pos": pos,
                          "owner": owner, "rgb": rgb, "light": light, "pick": None,
                          "fills": None,
                          # The last index, so solids that did not move keep
                          # their pick cells (a dragged part).
                          "prev_pick": None if old is None or old["pick"] is None
                          else old["pick"][1]}
        return self._body_geo

    def _build_body_triangles(self, dz: float, solids: list[tuple[str, str]], objs: list[Any],
                              bots: list[bool], n_l: int
                              ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """:meth:`_body_triangles` built from the solids' objects."""
        if not solids:
            return (np.zeros((0, 3), np.float32), np.zeros(0, np.int64),
                    np.zeros((0, 3), np.float32))
        pos, owner, rgb = [], [], []
        for k, ((kind, _des), b, bottom) in enumerate(zip(solids, objs, bots, strict=True)):
            if not self.layer_shown(n_l - 1 if bottom else 0):
                continue
            base = -(n_l - 1) * dz if bottom else 0.0
            sign = -1.0 if bottom else 1.0
            col = None
            if kind == "sink":
                tri = np.array(b.triangles, dtype=np.float64)
                tri[:, 2] = base + sign * np.maximum(tri[:, 2], 0.0)
            elif b.mesh_xyz is not None and b.mesh_tris is not None and len(b.mesh_tris):
                v = np.array(b.mesh_xyz, dtype=np.float64)
                v[:, 2] = base + sign * np.maximum(v[:, 2], 0.0)
                tri = v[np.asarray(b.mesh_tris)].reshape(-1, 3)
                # Analyses saved before bodies kept their colours have none.
                col = getattr(b, "mesh_rgb", None)
                if col is not None and len(col) != len(b.mesh_tris):
                    col = None
            else:
                tri = _extrude(b.outline, base + sign * b.z_bottom_mm,
                               base + sign * max(b.z_top_mm, b.z_bottom_mm + 0.2))
            if len(tri):
                pos.append(tri)
                owner.append(np.full(len(tri) // 3, k))
                rgb.append(np.full((len(tri) // 3, 3), np.nan, np.float32) if col is None
                           else np.asarray(col, dtype=np.float32))
        if not pos:
            return (np.zeros((0, 3), np.float32), np.zeros(0, np.int64),
                    np.zeros((0, 3), np.float32))
        return (np.concatenate(pos).astype(np.float32), np.concatenate(owner),
                np.concatenate(rgb))

    # --- the air region round the board (fyta.cfd.region) -----------------------------

    def set_air_region(self, bounds, gravity: tuple[float, float, float]) -> None:
        """The region's (lo, hi) corners (board frame, mm), or None; and
        gravity's direction in the board's frame."""
        self.air_region = bounds
        gx, gy, gz = (float(v) for v in gravity)
        self.gravity_dir = (gx, gy, gz)
        self.redraw()

    def refresh_region(self, bounds) -> None:
        """The region moved (a wall dragged): redraw only what shows it -
        the outlines, the see-through fills and the markers (its handles) -
        not the board's mesh."""
        self.air_region = bounds
        if self.outline is None:
            return
        dz = self._z_spacing()
        z = -self.layer_index * dz if self.three_d else 0.0
        self._draw_outlines(z)
        self._draw_bodies(dz)
        self.push_markers()
        self.viewer.update()

    def set_surround_styles(self, styles: dict) -> None:
        """The Surroundings panel changed: draw by its new styles."""
        old = self.surround_styles
        self.surround_styles = dict(styles)
        # Velocity controls need only update the air overlay. A path or
        # animation toggle can reuse the GPU buffers as well as the trace.
        if (old.keys() == styles.keys() and "air_velocity" in old
                and all(old[k] == v for k, v in styles.items() if k != "air_velocity")):
            from dataclasses import replace
            before, after = old["air_velocity"], styles["air_velocity"]
            flow = after.flow
            if (flow.mode == "Streamlines" and after.shown and self.viewer._n_arrow_vertices
                    and replace(before, flow=replace(before.flow, lines=flow.lines,
                                                    animate=flow.animate)) == after):
                self.viewer.set_flow_display(flow.lines, flow.animate)
            else:
                self.push_air_arrows()
            return
        self.redraw()

    def region_drawn(self) -> tuple[tuple[float, float, float],
                                    tuple[float, float, float]] | None:
        """The region's corners as drawn: in 3D at their true heights (the
        layer spacing does not stretch it), in 2D flat on the board's
        plane."""
        if self.air_region is None or self.board is None:
            return None
        lo, hi = self.air_region
        if not self.three_d:
            return (lo[0], lo[1], 0.0), (hi[0], hi[1], 0.0)
        return (lo[0], lo[1], float(lo[2])), (hi[0], hi[1], float(hi[2]))

    def region_line_groups(self) -> list[tuple[np.ndarray, tuple[float, ...]]]:
        """``(segments (2k, 3), RGBA)``: the region's edges (yellow when
        selected in editor mode, the wall under the cursor brighter) and the
        gravity arrow, as the Surroundings panel shows them."""
        from fyta.viewer import air_region_view as arv
        b = self.region_drawn()
        if b is None or self.relief_active():
            return []
        lo, hi = b
        out: list[tuple[np.ndarray, tuple[float, ...]]] = []
        st = self.surround_styles.get("air_region")
        if st is not None and st.shown:
            if self.three_d:
                segs = arv.box_edges(lo, hi)
            else:
                plan = arv.plan_edges(lo, hi)
                segs = np.column_stack([plan, np.zeros(len(plan))])
            rgba = ((*_SELECTED_RGB, 1.0) if self.region_selected
                    else (*st.rgb, st.alpha))
            out.append((segs, rgba))
            side = self.region_active_side
            if side is not None and self.editing:
                if self.three_d:
                    hl = arv.face_edges(lo, hi, side)
                else:
                    plan = arv.plan_edges(lo, hi)
                    k = arv.PLAN_EDGE_ORDER.get(side)
                    hl = (np.column_stack([plan[2 * k:2 * k + 2], np.zeros(2)])
                          if k is not None else np.zeros((0, 3)))
                if len(hl):
                    out.append((hl, (1.0, 1.0, 1.0, 1.0)))
        g = self.surround_styles.get("gravity")
        if g is not None and self._gravity_shown():
            out.append((arv.gravity_arrow(lo, hi, self.gravity_dir), (*g.rgb, g.alpha)))
        return out

    def _gravity_shown(self) -> bool:
        """Whether the gravity arrow is drawn: its row on, and in the plan
        view only for a vertical board ("down" lies in it)."""
        g = self.surround_styles.get("gravity")
        return (g is not None and g.shown and self.region_drawn() is not None
                and not self.relief_active()
                and (self.three_d or abs(self.gravity_dir[2]) < 0.5))

    def gravity_under(self, px: float, py: float, tol_px: float = 6.0) -> bool:
        """Whether the widget pixel (*px*, *py*) is on the gravity arrow (as
        drawn, within *tol_px*)."""
        if not self._gravity_shown():
            return False
        from fyta.viewer import air_region_view as arv
        b = self.region_drawn()
        if b is None:
            return False
        segs = arv.gravity_arrow(*b, self.gravity_dir)
        scr = np.array([self.viewer.world_to_screen(*p) for p in segs], float)
        return arv.distance_to_segments(scr, (px, py)) <= tol_px

    def _gravity_tip(self, inside: bool) -> None:
        """Name the gravity arrow in a tooltip while the cursor is on it."""
        from PySide6.QtCore import QPoint
        from PySide6.QtWidgets import QToolTip
        v = self.viewer
        px = getattr(v, "_last_hover_pixel", None)
        on = inside and px is not None and self.gravity_under(px[0], px[1])
        if on:
            QToolTip.showText(v.mapToGlobal(QPoint(int(px[0]), int(px[1]))),
                              "Gravity: the way down", v)
        elif self._gravity_tip_shown:
            QToolTip.hideText()
        self._gravity_tip_shown = on

    def _region_fills(self) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """The region's faces, faintly, in 3D when its row is solid."""
        st = self.surround_styles.get("air_region")
        b = self.region_drawn()
        if (b is None or not self.three_d or st is None or not st.shown or not st.solid
                or self.relief_active()):
            return [], []
        from fyta.viewer import air_region_view as arv
        tri = arv.box_faces(*b).astype(np.float32)
        col = np.tile(np.array([*st.rgb, 0.10 * st.alpha], np.float32), (len(tri), 1))
        return [tri], [col]

    def region_handles(self) -> dict[str, tuple[float, float, float]]:
        """3D editor mode: the region's six handles (each face's centre, as
        drawn), while the region is shown; else none."""
        st = self.surround_styles.get("air_region")
        b = self.region_drawn()
        if (not (self.editing and self.three_d) or b is None or st is None or not st.shown
                or self.relief_active()):
            return {}
        from fyta.viewer import air_region_view as arv
        return arv.face_centres(*b)

    def _region_handle_markers(self) -> list[MarkerGroup]:
        handles = self.region_handles()
        if not handles:
            return []
        from fyta.viewer import air_region_view as arv
        sides = list(handles)
        pts = np.array([handles[s] for s in sides], float)
        active = self.region_active_side
        groups = []
        for side, p in zip(sides, pts, strict=True):
            # The outline in the colour of the axis the handle moves along
            # (x red, y green, z blue, as the view cube's), the fill yellow
            # while it is the one being dragged.
            axis, _sign = arv.axis_of(side)
            groups.append(MarkerGroup(xs=p[:1], ys=p[1:2], zs=p[2:3],
                                      color="#ffd040" if side == active else "#ffffff",
                                      symbol="s", size=12, edge_color=HANDLE_AXIS_RGB[axis],
                                      edge_width=2.4, occludable=False))
        return groups

    def _air_slice_fills(self) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """3D, after a run with solved air: the air's temperature on a level
        plane at the Surroundings panel's height over the top face (under
        the bottom face when negative), on the board's colour scale."""
        st = self.surround_styles.get("air_slice")
        a = self.analysis
        air = getattr(a, "air", None)
        if (st is None or not st.shown or not self.three_d or air is None
                or self.relief_active() or self.board is None):
            return [], []
        from fyta.viewer import air_region_view as arv
        t = float(self.board.stackup.total_thickness_mm)
        h = float(getattr(st, "height_mm", 5.0))
        z_true = h if h >= 0 else -t + h
        z_drawn = z_true                       # true height: not the layer spacing
        d0 = du.to_display(0.0, du.TEMP)
        d1 = du.to_display(1.0, du.TEMP)
        parts = []
        if hasattr(air, "slice_cells"):
            cells = air.slice_cells(z_true)
        else:                          # an older saved solve: one grid
            g = air.grid
            k = arv.slice_layer(np.asarray(g.zf), z_true)
            cells = [(g.xf, g.yf, air.result.T[:, :, k], g.owner[:, :, k] < 0)]
        for xf, yf, tk, keep in cells:
            parts.append(arv.slice_quads(np.asarray(xf), np.asarray(yf), z_drawn,
                                         d0 + (d1 - d0) * tk, keep))
        if not parts or not sum(len(p[0]) for p in parts):
            return [], []
        pos = np.concatenate([p[0] for p in parts])
        v = np.concatenate([p[1] for p in parts])
        lo, hi = self.levels if self.levels is not None else self.data_range()
        lut = cmap_lut(self.cmap).astype(np.float32) / 255.0
        f = np.clip((v - lo) / (hi - lo), 0.0, 1.0) if hi > lo else np.zeros(len(v))
        col = lut[np.round(f * 255).astype(int)].copy()
        col[:, 3] = st.alpha
        return [pos.astype(np.float32)], [col.astype(np.float32)]

    def _air_fields(self) -> tuple:
        air = getattr(self.analysis, "air", None)
        return (getattr(self.base, "air", None), air) if self.mode == MODE_SWIPE else (air,)

    def has_air_velocity(self) -> bool:
        """Either half of Swipe can supply the solved velocity field."""
        return (self.air_region is not None and not self.relief_active()
                and any(hasattr(field, "velocity_at") for field in self._air_fields()))

    def air_arrows(self) -> tuple[np.ndarray, np.ndarray, float]:
        """Velocity lines, RGB and fastest speed on the selected section.
        Grid keeps the open wings. Adaptive has one shaft per pair and
        Streamlines add an arc coordinate to each end of the pair.
        """
        from fyta.viewer import air_region_view as arv
        from fyta.viewer.airflow import sample
        self._arrow_spacing = ""
        self._arrow_markers = None
        none = (np.zeros((0, 3)), np.zeros((0, 3)), 0.0)
        self._arrow_cones = None
        st = self.surround_styles.get("air_velocity")
        self._base_arrow_vertices = None
        if st is None or not st.shown or self.board is None or not self.has_air_velocity():
            return none
        assert self.air_region is not None
        fields = self._air_fields()
        plane = st.plane if self.three_d else "level"
        if plane not in arv.ARROW_PLANES:
            plane = "level"
        t = float(self.board.stackup.total_thickness_mm)
        lo, hi = self.air_region
        ax = arv.ARROW_PLANES[plane]
        if plane == "level":
            at = st.height_mm if st.height_mm >= 0 else -t + st.height_mm
        elif ax is None:
            at = 0.0                                   # (the whole region)
        else:
            b = self.outline.bounds if self.outline is not None else (lo[0], lo[1], hi[0],
                                                                      hi[1])
            mid = 0.5 * (b[ax] + b[ax + 2])
            at = mid + st.offset_mm
        style = st.flow
        stream = style.mode == "Streamlines"
        key = (tuple(map(id, fields)), tuple(lo), tuple(hi), plane, at, self.three_d, st.spacing_mm,
               style.mode, style.density, style.minimum, self.speed_levels,
               None if stream else (style.size, style.length))
        if self._air_sample_key != key:
            def read(field, levels):
                if not hasattr(field, "velocity_at"):
                    return None
                return sample(field, lo, hi, plane, float(at), st.spacing_mm, style,
                              not self.three_d, levels)

            samples = [read(field, self.speed_levels) for field in fields]
            if len(fields) == 2 and self.speed_levels is None:
                # The scale affects seed selection and length as well as colour.
                # Only the slower field needs tracing again on the shared scale.
                peak = max((s.fastest for s in samples if s is not None), default=0.)
                for i, data in enumerate(samples):
                    if data is not None and data.fastest < peak:
                        samples[i] = read(fields[i], (0., peak))
            self._air_samples = samples
            self._air_sample_key = key

        fastest = 0.
        batches = []
        if len(fields) == 2:
            self._base_arrow_vertices = 0
        for i, data in enumerate(self._air_samples):
            if data is None:
                continue
            fastest = max(fastest, data.fastest)
            if data.spacing:
                self._arrow_spacing = du.fmt_dims(data.spacing, du.LENGTH, ".1f", " × ")
            if not len(data.xyz):
                continue
            batch = self._air_vertices(data, style, ax)
            if i == 0 and len(fields) == 2:
                # Grid, Adaptive and Streamlines emit different numbers of vertices.
                self._base_arrow_vertices = len(batch[0])
            batches.append(batch)
        if not batches:
            return none[0], none[1], fastest
        segs, col, self._arrow_markers = batches[0]
        if len(batches) == 2:
            right, colours, markers = batches[1]
            segs = np.concatenate((segs, right))
            col = np.concatenate((col, colours))
            if self._arrow_markers is not None and markers is not None:
                self._arrow_markers = np.concatenate((self._arrow_markers, markers))
        return segs, col, fastest

    def _air_vertices(self, data, style, ax):
        """Line vertices, colour and optional arrowhead attributes for one run."""
        from fyta.viewer import air_region_view as arv

        if style.colour == "Magnitude":
            lut = cmap_lut(self.speed_cmap).astype(np.float32)[:, :3] / 255.0
            rgb = lut[np.round(data.strength * 255).astype(int)]
        else:
            rgb = np.full((len(data.xyz), 3), float(style.colour == "White"), np.float32)
        if style.mode == "Streamlines":
            scale = style.scale(data.strength) * style.size / 100
            return data.xyz, rgb, np.column_stack((data.arc, scale))
        drawn, vec = data.xyz, data.delta
        assert vec is not None
        length = np.linalg.norm(vec, axis=1)
        if self.three_d and self.arrows_3d:
            # Solid: a cylinder for each shaft and a cone for each head,
            # shaded by its facing (as the 3D models), so it reads from any
            # angle. Drawn with the bodies, so no lines.
            tris, nrm = arv.arrow_cones(drawn, vec, length)
            shade = 0.55 + 0.45 * np.abs(nrm @ np.array([0.3, 0.4, 0.866]))
            tri_rgb = np.repeat(rgb, arv.ARROW_TRIANGLES, axis=0) * shade[:, None]
            col4 = np.ones((len(tri_rgb), 4), np.float32)
            col4[:, :3] = tri_rgb
            self._arrow_cones = (tris.astype(np.float32), np.repeat(col4, 3, axis=0))
            return np.zeros((0, 3)), np.zeros((0, 3)), None
        if style.mode == "Adaptive":
            segs = np.stack([drawn, drawn + vec], axis=1).reshape(-1, 3)
            markers = np.full((len(segs), 2), -1., np.float32)
            return segs, np.repeat(rgb, 2, axis=0), markers
        normal = np.zeros(3)
        normal[ax if ax is not None else 2] = 1.
        segs = arv.arrow_segments(drawn, vec, length, normal)
        return segs, np.repeat(rgb, 6, axis=0), None

    @property
    def speeds_shown(self) -> tuple[float, bool, str]:
        """The arrows' fastest speed (m/s), whether they are drawn and their
        spacing, as :attr:`speedsChanged` last said."""
        return self._speeds_shown

    def push_air_arrows(self) -> None:
        """Draw :meth:`air_arrows` (or clear them) and tell the Air speed
        scale (:attr:`speedsChanged`) when what it shows changes."""
        had_cones = getattr(self, "_arrow_cones", None) is not None
        segs, col, fastest = self.air_arrows()
        st = self.surround_styles.get("air_velocity")
        shown = (fastest, bool(st is not None and st.shown and fastest > 0),
                 self._arrow_spacing)
        if shown != self._speeds_shown:
            self._speeds_shown = shown
            previous_range = self.speed_levels
            self.speedsChanged.emit(*shown)
            # A new plane or spacing can reset a narrowed speed scale.
            if self.speed_levels != previous_range:
                segs, col, _ = self.air_arrows()
        if len(segs):
            style = self.surround_styles["air_velocity"].flow
            stream = style.mode == "Streamlines"
            self.viewer.set_arrows(segs.astype(np.float32), colors=col,
                                   markers=self._arrow_markers, lines=stream and style.lines,
                                   animate=stream and style.animate,
                                   swipe_split=self._base_arrow_vertices)
        else:
            self.viewer.clear_arrows()
        if self.three_d and (had_cones or self._arrow_cones is not None):
            # the cones are solid fills, drawn with the bodies
            self._draw_bodies(self._z_spacing())

    def region_side_at(self, x: float, y: float) -> str | None:
        """Editor mode, plan view: the region's wall under (x, y) mm (within
        a few pixels), or None."""
        if self.air_region is None or self.three_d or not self._region_pickable():
            return None
        from fyta.viewer import air_region_view as arv
        tol = 6.0 * max(float(getattr(self.viewer, "_mm_per_pixel", 0.1)), 1e-6)
        lo, hi = self.air_region
        return arv.plan_side_at(lo, hi, x, y, tol)

    def _region_pickable(self) -> bool:
        """The region can be clicked: drawn (its Surroundings row on, the
        relief view off)."""
        st = self.surround_styles.get("air_region")
        return st is not None and st.shown and not self.relief_active()

    def region_under_px(self, px: float, py: float, tol_px: float = 6.0) -> bool:
        """3D: whether the widget pixel (*px*, *py*) is on one of the
        region's edges as drawn (within *tol_px*)."""
        b = self.region_drawn()
        if not self.three_d or b is None or not self._region_pickable():
            return False
        from fyta.viewer import air_region_view as arv
        segs = arv.box_edges(*b)
        scr = np.array([self.viewer.world_to_screen(*p) for p in segs], float)
        return arv.distance_to_segments(scr, (px, py)) <= tol_px

    def _sink_fields(self, tri, owner, solids, col, lut, lo: float, hi: float,
                     dz: float) -> None:
        """Solved air's conducting heatsinks: each triangle coloured by the
        sink's own temperature beside it (hottest at the base over the part,
        coolest at the fin tips), in place in *col*."""
        from fyta.cfd.coupling import sink_field
        a = self.analysis
        assert a is not None
        n_l = len(a.model.layers)
        t = float(self.board.stackup.total_thickness_mm) if self.board is not None else 1.6
        sinks = self.sink_places()
        cen = tri.mean(axis=1)
        for k, (kind, des) in enumerate(solids):
            if kind != "sink":
                continue
            sel = owner == k
            if not sel.any():
                continue
            p = cen[sel].copy()
            sp = sinks.get(des)
            if sp is not None and sp.bottom:
                base = -(n_l - 1) * dz
                p[:, 2] = -t - (base - p[:, 2])       # drawn back to the board's frame
            temps = sink_field(a.air, des, p)
            if temps is None:
                continue
            ok = np.isfinite(temps)
            d0 = du.to_display(0.0, du.TEMP)
            tv = d0 + (du.to_display(1.0, du.TEMP) - d0) * temps[ok]
            f = np.clip((tv - lo) / (hi - lo), 0.0, 1.0) if hi > lo else np.zeros(len(tv))
            idx = np.flatnonzero(sel)[ok]
            col[idx, :3] = lut[np.round(f * 255).astype(int)][:, :3]

    # --- the 3D model around the board (fyta.chassis) ---------------------------------

    def set_models(self, parts: list) -> None:
        """The model's parts to draw (:class:`fyta.chassis.view.DrawnPart`)."""
        self.models = list(parts)
        self.redraw()

    def set_solid_style(self, hidden: set[str], alpha: dict[str, float],
                        selected: str | None) -> None:
        """The 3D models panel's styling: hidden keys (``body:U1``,
        ``sink:U1``, ``model:<path>``), each key's opacity, the selected
        one (tinted)."""
        self.hidden_solids = set(hidden)
        self.solid_alpha = dict(alpha)
        self.selected_solid = selected
        if self.three_d:
            self._draw_bodies(self._z_spacing())

    def set_arrows_3d(self, on: bool) -> None:
        """Settings > Appearance: the velocity arrows solid in 3D, or lines."""
        self.arrows_3d = bool(on)
        self.push_air_arrows()

    def set_model_colours(self, on: bool) -> None:
        """View > Model Colours: draw the STEP models' own colours on the
        parts' bodies (where they are not coloured by temperature)."""
        self.model_colours = bool(on)
        if self.three_d:
            self._draw_bodies(self._z_spacing())

    def _model_fills(self, dz: float, lut, lo: float, hi: float
                     ) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray],
                                list[np.ndarray]]:
        """``(opaque positions, colours, see-through positions, colours)``."""
        op, oc, tp, tc = [], [], [], []
        for m in getattr(self, "models", []):
            if m.key in self.hidden_solids or (m.replaced and m.key not in self.shown_replaced):
                continue
            tri = np.array(m.tris, dtype=np.float64)   # true heights
            k = len(tri)
            base = np.array(_MODEL_RGB.get(m.role, _MODEL_RGB["other"]), np.float32)
            col = np.tile(np.append(base, 1.0).astype(np.float32), (k, 1))
            if m.temps is not None and lut is not None:
                t = np.broadcast_to(np.asarray(m.temps, dtype=np.float64), (k,))
                # The shown unit is a linear map of deg C.
                d0 = du.to_display(0.0, du.TEMP)
                t = d0 + (du.to_display(1.0, du.TEMP) - d0) * t
                f = np.clip((t - lo) / (hi - lo), 0.0, 1.0) if hi > lo else np.zeros(k)
                col[:, :3] = lut[np.round(f * 255).astype(int)][:, :3]
            n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
            col[:, :3] *= (0.65 + 0.35 * np.abs(n @ np.array([0.3, 0.4, 0.866])))[:, None]
            if m.key == self.selected_solid:
                col[:, :3] = 0.55 * col[:, :3] + 0.45 * np.array(_SELECTED_RGB)
            alpha = self.solid_alpha.get(m.key, 0.35 if m.replaced else 1.0)
            col[:, 3] = alpha
            pos = tri.reshape(-1, 3).astype(np.float32)
            vcol = np.repeat(col, 3, axis=0)
            (op if alpha >= 0.999 else tp).append(pos)
            (oc if alpha >= 0.999 else tc).append(vcol)
        return op, oc, tp, tc

    def _draw_bodies(self, dz: float) -> None:
        """The overlay-fill batch: the Board Features rows drawn solid, the
        parts' bodies and heatsinks (3D) and the imported model's parts;
        opaque ones first, so depth does not hide what is behind the
        see-through ones."""
        fp, fc = self._feature_fills(dz)
        bp, bc = self._body_fills(dz)
        rp, rc = self._region_fills()
        sp, sc = self._air_slice_fills()
        cones = getattr(self, "_arrow_cones", None) if self.three_d else None
        ap, ac = ([cones[0]], [cones[1]]) if cones is not None else ([], [])
        solid = [i for i, c in enumerate(fc) if float(c[:, 3].min()) >= 0.999]
        clear = [i for i in range(len(fc)) if i not in solid]
        # The air region's faint faces last, as the viewer's veil: drawn
        # after the copper and writing no depth, so they hide nothing.
        parts_p = [fp[i] for i in solid] + bp + ap + sp + [fp[i] for i in clear] + rp
        parts_c = [fc[i] for i in solid] + bc + ac + sc + [fc[i] for i in clear] + rc
        parts_p = [q for q in parts_p if len(q)]
        parts_c = [q for q in parts_c if len(q)]
        if not parts_p:
            self.viewer.clear_overlay_fills()
            return

        def joined(parts: list[np.ndarray]) -> np.ndarray:
            # One run (the bodies alone) is passed as it is, not copied.
            out = parts[0] if len(parts) == 1 else np.concatenate(parts)
            return out.astype(np.float32, copy=False)

        self.viewer.set_overlay_fills(joined(parts_p), joined(parts_c),
                                      veil_count=sum(len(q) for q in rp))

    def _body_fills(self, dz: float) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """``(positions, RGBA colours)`` triangle runs of the parts' bodies,
        heatsinks and the imported model's parts in 3D, in draw order."""
        a = self.analysis
        old_pick, self._pick_solids = self._pick_solids, None
        models = [m for m in getattr(self, "models", []) if m.key not in self.hidden_solids]
        if not (self.three_d and self.show_bodies and not self.relief_active()
                and (self.drawn_solids() or models)):
            return [], []
        geo = self._body_geometry(dz)
        pos, owner, solids = geo["pos"], geo["owner"], geo["solids"]
        lut = None
        lo = hi = 0.0
        if self.mode == MODE_TEMPERATURE and a is not None:
            lut = cmap_lut(self.cmap).astype(np.float32) / 255.0
            lo, hi = self.levels if self.levels is not None else self.data_range()
        op, oc, tp, tc = self._model_fills(dz, lut, lo, hi)
        if not len(pos):
            return op + tp, oc + tc
        rgba = np.tile(np.array([0.62, 0.64, 0.68, 1.0], np.float32), (len(solids), 1))
        for k, (kind, _des) in enumerate(solids):
            if kind == "sink":
                rgba[k] = (0.72, 0.74, 0.78, 1.0)       # bare aluminium grey
        # Solids coloured by their temperature: their model's colours give way.
        by_temp = np.zeros(len(solids), dtype=bool)
        if lut is not None and a is not None:
            for k, (kind, des) in enumerate(solids):
                sr = a.result.sinks.get(des) if kind == "sink" else None
                t = sr.t_c if sr is not None else (
                    a.result.bodies_c.get(des) if kind == "body" else None)
                if t is not None:
                    t = du.to_display(t, du.TEMP)
                    f = 0.0 if hi <= lo else min(max((t - lo) / (hi - lo), 0.0), 1.0)
                    rgba[k] = lut[int(round(f * 255))]
                    by_temp[k] = True
        keys = [f"{kind}:{des}" for kind, des in solids]
        for k, key in enumerate(keys):
            rgba[k, 3] = self.solid_alpha.get(key, 1.0)
        sinks_off = LEGEND_HEATSINK in self.hidden_legend
        shown = np.array([key not in self.hidden_solids
                          and not (sinks_off and key.startswith("sink:"))
                          for key in keys], dtype=bool)
        sel = next((k for k, key in enumerate(keys) if key == self.selected_solid), -1)

        # What the hover pick tests: the solids drawn, but not those made
        # see-through, which the cursor reads through. Kept while those
        # are the same solids, with the cells its picks have built.
        pickable = shown & (rgba[:, 3] >= PICK_MIN_ALPHA)
        pick_key = pickable.tobytes()
        if geo["pick"] is not None and geo["pick"][0] == pick_key:
            self._pick_solids = geo["pick"][1]
        else:
            m = pickable[owner]
            tris = pos.reshape(-1, 3, 3)
            self._pick_solids = self._pick_index(
                tris if m.all() else tris[m], owner if m.all() else owner[m], solids,
                old_pick or geo.pop("prev_pick", None))
            geo["pick"] = (pick_key, self._pick_solids)
        geo.pop("prev_pick", None)

        # The colours drawn, kept while every solid's colour, opacity and
        # showing, the selection and View > Model Colours are as they were.
        # A conducting heatsink in solved air: coloured by its own field.
        air = getattr(a, "air", None) if a is not None else None
        field = (lut, lo, hi, dz) if lut is not None and air is not None else None
        fill_key = (rgba.tobytes(), by_temp.tobytes(), shown.tobytes(), sel,
                    bool(self.model_colours), id(air) if field is not None else None,
                    (lo, hi, dz) if field is not None else None)
        if geo["fills"] is None or geo["fills"][0] != fill_key:
            geo["fills"] = (fill_key, self._colour_bodies(geo, rgba, by_temp, shown, sel,
                                                          field))
        p_solid, c_solid, p_clear, c_clear = geo["fills"][1]
        # Bodies (opaque ones first), the model's opaque parts, then
        # everything see-through, so depth does not hide what is behind.
        return [p_solid, *op, p_clear, *tp], [c_solid, *oc, c_clear, *tc]

    def _colour_bodies(self, geo: dict[str, Any], rgba: np.ndarray, by_temp: np.ndarray,
                       shown: np.ndarray, sel: int, field: tuple | None = None
                       ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """``(opaque positions, their colours, see-through positions, their
        colours)`` per vertex of the solids in *geo* that are *shown*: each
        solid's *rgba*, or its model's own colours where it has them and is
        not coloured by its temperature (*by_temp*), solid *sel* tinted,
        shaded by facing. *field*: ``(lut, lo, hi, dz)`` to colour a
        conducting heatsink by its solved temperature field."""
        keep = shown[geo["owner"]]

        def kept(arr: np.ndarray) -> np.ndarray:
            return arr if keep.all() else arr[keep]

        owner, own_rgb, light = kept(geo["owner"]), kept(geo["rgb"]), kept(geo["light"])
        pos = geo["pos"] if keep.all() else geo["pos"].reshape(-1, 3, 3)[keep].reshape(-1, 3)
        col = rgba[owner]
        if self.model_colours:
            mine = ~np.isnan(own_rgb[:, 0]) & ~by_temp[owner]
            if mine.any():
                col[:, :3] = np.where(mine[:, None], own_rgb, col[:, :3])
        if field is not None:
            lut, lo, hi, dz = field
            self._sink_fields(pos.reshape(-1, 3, 3).astype(np.float64), owner, geo["solids"],
                              col, lut, lo, hi, dz)
        if sel >= 0:
            # A solid's triangles are one run (owner ascending).
            a, b = np.searchsorted(owner, sel), np.searchsorted(owner, sel, side="right")
            col[a:b, :3] = 0.55 * col[a:b, :3] + 0.45 * np.array(_SELECTED_RGB, np.float32)
        col[:, :3] *= light[:, None]
        vcol = np.repeat(col, 3, axis=0)
        opaque = rgba[:, 3] >= 0.999
        if opaque[owner].all():
            out = (pos, vcol, pos[:0], vcol[:0])
        else:
            solid = np.repeat(opaque[owner], 3)
            out = (pos[solid], vcol[solid], pos[~solid], vcol[~solid])
        for arr in out:
            arr.setflags(write=False)
        return out

    # --- board features (the Board Features panel) -----------------------------------

    def _outline_rgba(self) -> tuple[float, float, float, float] | None:
        """The board outline's colour, or None when its row hides it."""
        st = self.feature_styles.get(("board_outline", ""))
        if st is None or st.vis is None:
            return None
        return (*st.rgb, st.alpha)

    def _copper_outline_rgba(self) -> tuple[float, float, float, float] | None:
        """The active layer's copper outline colour (the Copper outline
        row's, in every view: in the layer's own colour it vanished over the
        Copper view's fill), or None when the row hides it."""
        st = self.feature_styles.get(("copper_outline", ""))
        if st is None or st.vis is None:
            return None
        return (*st.rgb, st.alpha)

    def _side_shown(self, style: FeatureStyle | None, side: str) -> bool:
        """Whether a Top / Bottom (or through, *side* "") feature with *style*
        is drawn: its row is on, and a Top / Bottom one's copper layer is
        shown."""
        if style is None or style.vis is None:
            return False
        if side not in (TOP, BOTTOM):
            return True
        n = len(self.layers)
        return n > 0 and self.layer_shown(0 if side == TOP else n - 1)

    def _feature_faces(self) -> list[str]:
        """Draw the nearer features last in 2D. In 3D depth handles this."""
        if not self.three_d and self.viewer.from_bottom:
            return [TOP, BOTTOM]
        return [BOTTOM, TOP]

    def _feature_z(self, side: str) -> float:
        """The plane a feature on *side* is drawn on: 0 in 2D; in 3D just
        off the outer face (FYPA's lift)."""
        if not self.three_d:
            return 0.0
        dz = self._z_spacing()
        if side == TOP:
            return FEATURE_LIFT * dz
        return -(max(len(self.layers), 1) - 1) * dz - FEATURE_LIFT * dz

    def _features_drawn(self) -> bool:
        return (self.features is not None and self.outline is not None
                and not self.relief_active())

    def _feature_runs(self):
        """``(key, face, mesh, style)`` of every pad / silkscreen / hole mesh
        drawn, in draw order (non-plated holes last, on both faces in 3D)."""
        if not self._features_drawn() or self.realistic_shown():
            return
        assert self.features is not None
        st = self.feature_styles
        for side in self._feature_faces():
            for key in ("soldermask", "pads", "silkscreen", "designators"):
                mesh = self.features.meshes.get((key, side))
                style = st.get((key, side))
                if mesh is not None and mesh.n_items and self._side_shown(style, side):
                    yield key, side, mesh, style
        mesh = self.features.meshes.get(("npth", "both"))
        style = st.get(("npth", ""))
        if mesh is not None and mesh.n_items and self._side_shown(style, ""):
            for side in (self._feature_faces() if self.three_d else [TOP]):
                yield "npth", side, mesh, style

    def _feature_outlines(self) -> list[tuple[np.ndarray, tuple[float, ...], float]]:
        """The rows drawn as wire: ``(segments, RGBA, z)`` for the outlines."""
        return [(mesh.edges, (*style.rgb, style.alpha), self._feature_z(side))
                for _key, side, mesh, style in self._feature_runs()
                if not style.solid and len(mesh.edges)]

    def _feature_fills(self, _dz: float) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """The rows drawn solid: ``(positions (3k, 3), RGBA (3k, 4))`` runs."""
        pos, col = [], []
        for _key, side, mesh, style in self._feature_runs():
            if not style.solid or not len(mesh.tris):
                continue
            p = np.empty((len(mesh.tris), 3), np.float32)
            p[:, :2] = mesh.tris
            p[:, 2] = self._feature_z(side)
            pos.append(p)
            col.append(np.tile(np.array([*style.rgb, style.alpha], np.float32), (len(p), 1)))
        return pos, col

    def _realistic_outlines(self) -> list[tuple[np.ndarray, tuple[float, ...], float]]:
        """Outlines lie on the actual faces, even with an inner layer selected."""
        out = []
        faces = [TOP, BOTTOM] if self.three_d else [self.realistic_face()]
        edge = self._outline_rgba()
        copper = self._copper_outline_rgba()
        for side in faces:
            z = self._realistic_z(side)
            li = 0 if side == TOP else len(self.layers) - 1
            if edge is not None:
                out.append((ring_segments(self.outline), edge, z))
            if copper is not None and (side == TOP or len(self.layers) > 1):
                out.append((self._copper_segments(li), copper, z))
            # Design drills are in the lit pass. Added vias are scenario geometry.
            for segments, colour in self.barrel_ring_groups(li, added_only=True):
                out.append((segments, colour, z))
            if self.features is None:
                continue
            for key in ("soldermask", "pads", "silkscreen", "npth"):
                variant = "" if key == "npth" else side
                st = self.feature_styles.get((key, variant))
                if st is None or st.vis is None or st.solid:
                    continue
                mesh = (self.features.drills.get((side, "npth", "", False)) if key == "npth"
                        else self.features.meshes.get((key, side)))
                if mesh is not None and len(mesh.edges):
                    out.append((mesh.edges, (*st.rgb, st.alpha), z))
                if key == "soldermask":
                    out.append((ring_segments(self.outline), (*st.rgb, st.alpha), z))
        return out

    def _draw_features(self) -> None:
        # Texts are board geometry in their rows (as printed), so the viewer
        # has no feature labels; clear any a previous design left.
        self.viewer.clear_overlay_labels()

    def set_feature_styles(self, styles: dict[tuple[str, str], FeatureStyle]) -> None:
        """The Board Features panel changed: draw by its new styles."""
        self.feature_styles = dict(styles)
        self.redraw()

    def peak_symbol(self) -> str:
        """The peak marker's symbol: a flame where it is the hottest point or
        the warmest air, the star where it is the largest change (which may
        be a cooling) or the highest convection coefficient."""
        return "star" if self.mode == MODE_CHANGE or self.field_mode == MODE_HTC else "flame"

    def role_markers(self, *, with_hidden: bool = False, base=False,
                     ) -> list[tuple[str, list[str], np.ndarray]]:
        """``(legend key, designators, (n, 2) points)`` of the parts' role
        markers on the layer whose parts are drawn (:meth:`parts_layer`):
        a heat load at each dissipating part's body centre; a heatsink
        at its placed centre (before a run, one that could not be placed at
        the centre of the parts it sits on). Rows hidden in the legend are
        left out unless *with_hidden* (the legend lists them, to show them
        again)."""
        out: list[tuple[str, list[str], np.ndarray]] = []
        if not self.layer_shown(self.layer_index) and not self.editing:
            return out
        pl = self.parts_layer()
        bodies = self._bodies_for(base)
        power = ({p.designator for p in getattr(self.base, "parts", ()) if p.dissipates}
                 if base else self.part_power)
        if with_hidden or LEGEND_POWER not in self.hidden_legend:
            des = [d for d, (li, _b, _s) in bodies.items() if li == pl and d in power]
            if des:
                pts = [bodies[d][1].centroid for d in des]
                out.append((LEGEND_POWER, des, np.array([(p.x, p.y) for p in pts])))
        if with_hidden or LEGEND_HEATSINK not in self.hidden_legend:
            des, pts = [], []
            places = self.sink_places(base=base)
            n_l = len(self.layers)
            for d, sp in places.items():
                if (n_l - 1 if sp.bottom else 0) == pl:
                    des.append(d)
                    pts.append((sp.cx, sp.cy))
            if self.analysis is None:
                import shapely
                for d, also in self.heatsink_parts.items():
                    if d in places:
                        continue
                    own = self.part_bodies.get(d)
                    if own is None or own[0] != pl:
                        continue
                    under = [own[1]] + [self.part_bodies[o][1] for o in also
                                        if o in self.part_bodies
                                        and self.part_bodies[o][0] == pl]
                    c = shapely.union_all(under).centroid
                    des.append(d)
                    pts.append((c.x, c.y))
            if des:
                out.append((LEGEND_HEATSINK, des, np.array(pts, float)))
        return out

    def push_markers(self) -> None:
        """The peak (flame or star) and the role markers, on the relief
        surface when the relief is on (markers carry their z, so this re-runs
        when the colour window moves)."""
        if self.mode == MODE_SWIPE and self.base is not None:
            self.viewer.set_swipe_markers(self._markers(base=True), self._markers())
        else:
            self.viewer.set_markers(self._markers())

    def _markers(self, *, base=False) -> list[MarkerGroup]:
        st = self._star
        if base and st is not None:
            assert self.base is not None
            values = self.base_field()[self.layer_index]
            peak = int(np.argmax(values))
            x, y = self.base.model.mesh.xy[peak]
            st = (x, y, values[peak], 0.0)
        z_layer = (-self.layer_index * self._z_spacing()) if self.three_d else 0.0
        groups = self.particle_groups(z_layer, base=base)
        pl = self.parts_layer()
        z_parts = (-pl * self._z_spacing()) if self.three_d else 0.0
        for key, _des, pts in self.role_markers(base=base):
            groups.append(MarkerGroup(
                xs=pts[:, 0], ys=pts[:, 1],
                color=POWER_RGB if key == LEGEND_POWER else HEATSINK_RGB,
                symbol="tri_up" if key == LEGEND_POWER else "tri_down",
                size=ROLE_MARKER_PX, zs=np.full(len(pts), z_parts), occludable=False))
        groups += self._region_handle_markers()
        if (st is None or self.mode == MODE_COPPER or self.analysis is None
                or LEGEND_STAR in self.hidden_legend):
            return groups
        x, y, val, z = st
        z = self.relief_surface_z(z, val)
        peak = self.peak_symbol()
        return groups + [
            MarkerGroup(xs=np.array([x]), ys=np.array([y]), color="#ffffff",
                        symbol=peak, size=20 if peak == "flame" else 16,
                        zs=np.array([z]), occludable=False)]

    # --- relief view (FYPA's, fypa/viewer/viewport.py at e37b443) ----------------------

    def relief_active(self) -> bool:
        """Relief asked for and meaningful: 3D, solved, not the Copper view."""
        return (self.three_d and self.relief_mode != RELIEF_OFF
                and self.analysis is not None and self.mode != MODE_COPPER)

    def relief_height_mm(self) -> float:
        """Full-scale lift (mm): the slider's share of the board's larger side."""
        if not self.relief_active() or self.outline is None:
            return 0.0
        x0, y0, x1, y1 = self.outline.bounds
        return max(x1 - x0, y1 - y0) * self.relief_pct / 100.0

    def apply_relief(self) -> None:
        """Push the relief variant and height to the GL viewer. In the
        ignoring-layers relief the common base is the top copper layer (z
        0), so the surface rises above the board."""
        v = self.viewer
        n = len(self.analysis.model.layers) if self.analysis is not None else 1
        if self.relief_active() and self.relief_mode == RELIEF_IGNORE_LAYERS:
            v.set_relief_layers_ignored(True, pivot_z=0.0,
                                        stack_depth=(n - 1) * self._z_spacing())
        else:
            v.set_relief_layers_ignored(False)
        v.set_relief_height(self.relief_height_mm())

    def _levels_now(self) -> tuple[float, float]:
        lo, hi = self.levels if self.levels is not None else self.data_range()
        return lo, (hi if hi > lo else lo + 1e-9)

    def relief_fraction(self, value: float | None) -> float:
        """0..1 position of *value* in the colour window: what it lifts by."""
        if value is None or not np.isfinite(value):
            return 0.0
        lo, hi = self._levels_now()
        return min(1.0, max(0.0, (float(value) - lo) / (hi - lo)))

    def relief_surface_z(self, layer_z: float, value: float) -> float:
        """z of the drawn surface of a layer at *layer_z* where it shows
        *value* (the layer plane when the relief is off): the CPU mirror of
        the viewer's vertex shader."""
        span = self.viewer.relief_z_span()
        if span <= 0.0:
            return layer_z
        return self.viewer.relief_layer_z(layer_z) + span * self.relief_fraction(value)

    def push_relief_axis(self) -> None:
        """The ruler beside the board (ignoring-layers relief, when ticked):
        round values from the colour scale's Min to its Max."""
        v = self.viewer
        v.set_relief_axis_visible(self.relief_axis_on)
        if (not self.relief_axis_on or not self.relief_active()
                or self.relief_mode != RELIEF_IGNORE_LAYERS or self.outline is None):
            v.clear_relief_axis()
            return
        from fyta.viewer.fypa_copies.relief_axis import relief_axis_ticks
        from fyta.viewer.fypa_copies.scale_controls import _GradientBar
        lo, hi = self._levels_now()
        unit = self.mode_label()[1]
        divisor, prefix = _GradientBar._si_scale(lo, hi, unit)
        x0, y0, x1, y1 = self.outline.bounds
        v.set_relief_axis(relief_axis_ticks(lo, hi, divisor=divisor), prefix + unit,
                          (x0, x1, y0, y1))

    def levels_changed(self) -> None:
        """The colour window moved: the mesh and outlines follow in the
        shader; the star and the ruler carry their own values."""
        if self.relief_active():
            self.push_markers()
            self.push_relief_axis()

    def legend_rows(self) -> list[LegendRow]:
        """The top-right legend: the peak (flame or star), heat load
        and heatsinks, the air and contacts, the outline colours in use.
        Before a run, heat loads and heatsinks. (The vias, plated holes and
        the board outline are the Board Features panel's.)"""
        rows: list[LegendRow] = []
        # Only what is drawn: the role markers and part outlines are those
        # of the parts on the layer whose parts are drawn (parts_layer).
        drawn_roles = {key for key, _d, _p in self.role_markers(with_hidden=True)}
        if self.mode == MODE_SWIPE:
            drawn_roles.update(k for k, _d, _p in self.role_markers(with_hidden=True, base=True))
        role_rows = []
        if LEGEND_POWER in drawn_roles:
            role_rows.append(LegendRow(key=LEGEND_POWER, glyph="▲", color=POWER_RGB,
                                       label="Heat load",
                                       hidden=LEGEND_POWER in self.hidden_legend))
        if LEGEND_HEATSINK in drawn_roles:
            role_rows.append(LegendRow(key=LEGEND_HEATSINK, glyph="▼", color=HEATSINK_RGB,
                                       label="Heatsink",
                                       hidden=LEGEND_HEATSINK in self.hidden_legend))
        if self.analysis is None:
            return role_rows
        if self.mode != MODE_COPPER:
            peak = self.peak_symbol()
            # "Hottest point" only where it is the board's: 3D with every
            # layer shown; otherwise the layer it is on is named.
            n_layers = len(getattr(self.analysis.model, "layers", ()))
            whole = self.three_d and all(self.layer_shown(j) for j in range(n_layers))
            on = (f" on {self._peak_layer[1]}"
                  if self._peak_layer is not None and not whole and n_layers > 1 else "")
            rows.append(LegendRow(key=LEGEND_STAR, glyph="★", color="#ffffff",
                                  symbol="" if peak == "star" else peak,
                                  label=("Largest change" if self.mode == MODE_CHANGE
                                         else "Warmest air" if self.field_mode == MODE_AIR
                                         else "Highest coefficient" if self.field_mode == MODE_HTC
                                         else "Peak heat flow" if self.field_mode == MODE_HEAT_FLOW
                                         else "Peak power density" if self.field_mode == MODE_POWER
                                         else "Hottest point" if not on
                                         else "Hottest") + on,
                                  hidden=LEGEND_STAR in self.hidden_legend))
        rows += role_rows
        if self.flow_angle() is not None or (self.mode == MODE_SWIPE
                                              and self.flow_angle(base=True) is not None):
            rows.append(LegendRow(key=LEGEND_FLOW, glyph="➜", color=FLOW_RGB,
                                  label="Air flow", hidden=LEGEND_FLOW in self.hidden_legend))
        if self.mode == MODE_AIR and self._streamed():
            rows.append(LegendRow(key=LEGEND_PATHS, glyph="―", color=PATHS_RGB,
                                  label="Air paths", hidden=LEGEND_PATHS in self.hidden_legend))
        if self._contact_regions():
            rows.append(LegendRow(key=LEGEND_CONTACT, glyph="■", color=CONTACT_RGB,
                                  label="Chassis contact",
                                  hidden=LEGEND_CONTACT in self.hidden_legend))
        coins = self._coin_regions()
        if self.mode == MODE_SWIPE:
            coins = coins + self._coin_regions(base=True)
        if coins:
            peds = any(r[5] == "pedestal" for r in coins)
            rows.append(LegendRow(key=LEGEND_COIN, glyph="■", color=COIN_RGB,
                                  label="Copper coin / pedestal" if peds else "Copper coin",
                                  hidden=LEGEND_COIN in self.hidden_legend))
        pl = self.parts_layer()
        used = ({status for li, _body, status in self.part_bodies.values() if li == pl}
                if self.layer_shown(self.layer_index) or self.editing else set())
        if self.mode == MODE_SWIPE and self.layer_shown(self.layer_index):
            used.update(status for li, _, status in self._bodies_for(True).values() if li == pl)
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
        # Every layer in 3D; in 2D those drawn (the active one, and any
        # shown through it).
        row = values if self.three_d else values[self._drawn_2d()]
        if self.mode == MODE_SWIPE:
            left = self.base_field()[self._drawn_2d()]
            return min(float(row.min()), float(left.min())), max(float(row.max()), float(left.max()))
        if self.mode == MODE_CHANGE:
            # Symmetric about zero, so the diverging scheme's middle is "no change".
            m = max(float(np.abs(row).max()), 1e-6)
            return -m, m
        return float(row.min()), float(row.max())

    def percentile(self, q: float) -> float:
        """The *q*-th percentile of the shown quantity over the nodes."""
        values = self.field(self.mode)
        if values is None or self.analysis is None:
            return 1.0
        row = values.ravel() if self.three_d else values[self._drawn_2d()].ravel()
        return float(np.percentile(row, q))

    def _mesh_edges(self, li: int) -> tuple[np.ndarray, np.ndarray]:
        """``(board edge, copper edge)`` of layer *li* as GL_LINES vertex
        pairs of mesh node indices, taken from the mesh itself: the edges
        used by one triangle, and the edges with copper on one side only.
        The relief view draws these instead of the drawn outlines (FYPA's
        ``_layer_boundary_edges``, fypa/viewer/render.py at e37b443): each
        end is a mesh node, so it is lifted by that node's own value and
        the line follows the surface exactly. (Sampling at the node's xy
        instead can miss the mesh on its boundary, dropping that end to the
        layer plane.) A conforming mesh follows every copper edge, so the
        two are the same lines; a coverage mesh does not (its triangles hold
        a share of copper), so :meth:`_draw_outlines` draws the copper's own
        outlines there instead of these copper edges."""
        cached = self._mesh_edge_cache.get(li)
        if cached is not None:
            return cached
        a = self.analysis
        assert a is not None
        mesh = a.model.mesh
        tris = np.asarray(mesh.tris, np.int64)
        cu = np.asarray(mesh.copper[li]) > 0.5
        e = np.concatenate((tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]))
        e.sort(axis=1)
        cu3 = np.tile(cu, 3)
        key_e = e[:, 0] * (int(tris.max()) + 1) + e[:, 1]
        _u, first, inv, counts = np.unique(key_e, return_index=True, return_inverse=True,
                                           return_counts=True)
        n_cu = np.bincount(inv, weights=cu3.astype(float))
        edges = e[first]
        out = (edges[counts == 1].ravel(), edges[n_cu == 1].ravel())
        self._mesh_edge_cache[li] = out
        return out

    @staticmethod
    def _densify(segs: np.ndarray, step: float) -> np.ndarray:
        """GL_LINES pairs cut into pieces no longer than *step* mm, so a
        line lifted by the relief bends with the surface under it."""
        if not len(segs):
            return segs
        a, b = segs[0::2].astype(float), segs[1::2].astype(float)
        n = np.maximum(1, np.ceil(np.hypot(*(b - a).T) / step).astype(np.int64))
        seg_of = np.repeat(np.arange(len(n)), n)          # each piece's segment
        k = np.arange(len(seg_of)) - np.repeat(np.cumsum(n) - n, n)
        nn = n[seg_of].astype(float)
        d = (b - a)[seg_of]
        out = np.empty((2 * len(seg_of), 2))
        out[0::2] = a[seg_of] + d * (k / nn)[:, None]
        out[1::2] = a[seg_of] + d * ((k + 1) / nn)[:, None]
        return out.astype(np.float32)

    #: At most this many pieces for one layer's densified copper outlines;
    #: past it the pieces get longer.
    _MAX_DENSIFIED_PIECES = 2_000_000

    def _copper_on_relief(self, li: int, step: float) -> np.ndarray:
        """Layer *li*'s copper outlines cut to ride the relief (cached)."""
        key = (li, step)
        if key not in self._densified_copper:
            segs = self._copper_segments(li)
            if len(segs):
                total = float(np.hypot(*(segs[1::2] - segs[0::2]).T).sum())
                step = max(step, total / self._MAX_DENSIFIED_PIECES)
            self._densified_copper = {k: v for k, v in self._densified_copper.items()
                                      if k[0] != li}          # one step per layer
            self._densified_copper[key] = self._densify(segs, step)
        return self._densified_copper[key]

    def parts_layer(self) -> int:
        """The stackup index of the layer whose parts are drawn and picked:
        the active layer. In editor mode, the side being edited instead (the
        bottom while the bottom layer is active, else the top, as Place Part
        chooses its side), so an inner active layer still has parts to
        click."""
        if not self.editing:
            return self.layer_index
        n = len(self.layers)
        return n - 1 if n > 1 and self.layer_index == n - 1 else 0

    def _part_outline_groups(self, li: int, step: float = 0.0, *, base=False,
                             ) -> list[tuple[np.ndarray, tuple[float, ...]]]:
        """``(segments, RGBA)`` of the parts mounted on layer *li*: each
        body's outline in its status colour and its hatch. *step* > 0 cuts
        the lines into pieces that long (mm), to ride the relief. With
        Board Features' Component outline row off, only the highlighted
        part; its transparency fades the others."""
        out: list[tuple[np.ndarray, tuple[float, ...]]] = []
        st = self.feature_styles.get(("component_outline", ""))
        shown = st is not None and st.vis is not None
        alpha = st.alpha if st is not None else 1.0
        hatch = self.outline is not None
        if hatch:
            bx0, by0, bx1, by1 = self.outline.bounds
            board_pitch = HATCH_PITCH_FRAC * max(bx1 - bx0, by1 - by0)
            board_rgb = np.asarray(_rgb(_BOARD_RGB))
        for des, (pli, body, status) in self._bodies_for(base).items():
            if pli != li:
                continue
            if des != self.highlight and (status in self.hidden_legend or not shown):
                continue
            colour = "#ffffff" if des == self.highlight else STATUS_RGB.get(status, "#9aa0a6")
            # The highlighted part stays solid, whatever the row's transparency.
            a = 1.0 if des == self.highlight else alpha
            if hatch:
                bb = body.bounds
                pitch = min(board_pitch, min(bb[2] - bb[0], bb[3] - bb[1]) / 3.0)
                dim = (1.0 - HATCH_DIM) * np.asarray(_rgb(colour)) + HATCH_DIM * board_rgb
                hit = self._hatch_cache.get(des)
                if hit is not None and hit[0] is body and hit[1] == pitch:
                    h = hit[2]
                else:
                    h = hatch_segments(body, pitch)
                    self._hatch_cache[des] = (body, pitch, h)
                out.append((self._densify(h, step) if step > 0.0 else h, (*dim, a)))
            segs = ring_segments(body)
            out.append((self._densify(segs, step) if step > 0.0 else segs, (*_rgb(colour), a)))
        return out

    def _bodies_for(self, base: bool) -> dict:
        if not base:
            return self.part_bodies
        if self._base_bodies is None:
            from fyta.analysis import part_outlines
            assert self.base is not None
            self._base_bodies = part_outlines(self.board, self.base.parts, self.base, every=True)
        return self._base_bodies

    def _run_outlines(self, z: float, z_parts: float, step: float, *, base=False):
        """The lines that can differ between runs (in Swipe, clipped with their mesh)."""
        li = self.layer_index
        parts = [] if self.realistic_shown() else self.barrel_ring_groups(li, base=base)
        pl = self.parts_layer()
        groups = self._part_outline_groups(pl, step if pl == li else 0.0, base=base)
        flat: list[tuple[np.ndarray, tuple[float, ...], float]] = []
        if pl == li:
            parts += groups
        else:
            flat += [(p, c, z_parts) for p, c in groups]
        if LEGEND_HEATSINK not in self.hidden_legend:
            for sp in self.sink_places(base=base).values():
                if (len(self.layers) - 1 if sp.bottom else 0) == li:
                    segs = ring_segments(sp.outline)
                    parts.append((self._densify(segs, step) if step else segs, _rgb("#8fb3d9")))
        for segs, colour in ((self.flow_arrow_segments(base=base), FLOW_RGB),
                             (self.duct_segments(base=base), FLOW_RGB),
                             (self.air_path_segments(), PATHS_RGB)):
            if len(segs):
                flat.append((segs, _rgb(colour), z))
        if LEGEND_CONTACT not in self.hidden_legend:
            for _name, cli, region in self._contact_regions(base=base):
                if cli == li:
                    flat.append((ring_segments(region), _rgb(CONTACT_RGB), z))
        if LEGEND_COIN not in self.hidden_legend:
            # A coin's outline on each layer it spans.
            for _name, region, _bond, top, bottom, _kind in self._coin_regions(base=base):
                if top <= li <= bottom:
                    flat.append((ring_segments(region), _rgb(COIN_RGB), z))
        return [(p, c, z) for p, c in parts], flat

    def _draw_outlines(self, z: float) -> None:
        # (segments, colour) or, for mesh edges, (segments, colour, node values)
        parts: list[tuple] = []
        relief_on = self.relief_active() and self._shown_values is not None
        pl = self.parts_layer()
        # The parts ride the active layer's plane (and its relief) when they
        # are its own; else (editor mode) they lie flat on their own layer's.
        own = pl == self.layer_index
        z_parts = z if own or not self.three_d else -pl * self._z_spacing()
        realistic = self.realistic_shown()
        if realistic and self.three_d:
            z_parts = z
        if not self.layer_shown(self.layer_index) and not realistic:
            # The active layer is hidden: the board edge, on the nearest
            # shown layer's plane in 3D (on its own empty plane it floats
            # away from everything drawn), and the other layers; in editor
            # mode the parts too, to click.
            near = self.nearest_shown_layer(self.layer_index)
            z_edge = (-near * self._z_spacing()
                      if self.three_d and near is not None else z)
            flat = self._layer_outlines()
            edge = self._outline_rgba()
            if edge is not None:
                flat.append((ring_segments(self.outline), edge, z_edge))
            flat += self._feature_outlines()
            if self.editing:
                flat += [(p, c, z_parts) for p, c in self._part_outline_groups(pl)]
            self._push_outlines([], flat, relief_on)
            return
        step = 0.0
        if relief_on:
            # Mesh edges, each end lifted by its node's own value. On a
            # coverage mesh no edge follows the copper, so its outlines are
            # drawn instead, cut short and lifted by the value under them.
            assert self.analysis is not None
            mesh = self.analysis.model.mesh
            vals_n = np.asarray(self._shown_values, float)
            board_e, copper_e = ((mesh.xy[ix], vals_n[ix])
                                 for ix in self._mesh_edges(self.layer_index))
            step = self._z_spacing() / 40.0          # ~0.5 mm on a 250 mm board
            from fyta.thermal.mesh import MODE_COVERAGE
            if (getattr(mesh, "info", None) or {}).get("mode") == MODE_COVERAGE:
                copper_e = (self._copper_on_relief(self.layer_index, step), None)
        if not realistic:
            if not relief_on:
                board_e, copper_e = ((ring_segments(self.outline), None),
                                     (self._copper_segments(self.layer_index), None))
            edge = self._outline_rgba()
            if edge is not None:
                parts.append((board_e[0], edge, board_e[1]))
            copper_rgba = self._copper_outline_rgba()
            if self._layer_filled(self.layer_index) and copper_rgba is not None:
                # Wire layers already have their own edges in _layer_outlines.
                parts.append((copper_e[0], copper_rgba, copper_e[1]))
        flat = (self._realistic_outlines() if realistic else
                self._layer_outlines() + self._feature_outlines())
        lifted = [(*g[:2], z, *g[2:]) for g in parts]
        run, extra = self._run_outlines(z, z_parts, step)
        if self.mode == MODE_SWIPE:
            left, left_extra = self._run_outlines(z, z_parts, step, base=True)
            common: list[tuple] = [g[:3] for g in lifted] + flat
            left += left_extra
            self._push_outlines([], common + left + run + extra, False)
            self.viewer.set_swipe_lines(sum(len(g[0]) for g in common), sum(len(g[0]) for g in left))
        else:
            self._push_outlines(lifted + run, flat + extra, relief_on)

    # --- the air's direction ----------------------------------------------------------

    def flow_angle(self, *, base=False) -> float | None:
        """The shown run's flow direction (degrees from +x), or None when its
        air is not forced."""
        a = self.base if base else self.analysis
        st = getattr(a, "settings", None)
        if st is None or st.h_mode != "forced":
            return None
        return float(st.flow_angle_deg)

    def _streamed(self) -> bool:
        a = self.analysis
        return a is not None and bool(getattr(a.result, "air_c", None))

    def _contact_regions(self, *, base=False) -> list:
        a = self.base if base else self.analysis
        return list(getattr(getattr(a, "info", None), "contact_regions", None) or [])

    def _coin_regions(self, *, base=False) -> list:
        """``(name, region, bond, top, bottom, kind)`` of the shown run's copper
        coins and pedestals (top .. bottom: the layers they span)."""
        a = self.base if base else self.analysis
        return list(getattr(getattr(a, "info", None), "coin_regions", None) or [])

    def coin_at(self, x: float, y: float) -> list[str]:
        """The copper coin under (x, y), after a run."""
        if LEGEND_COIN in self.hidden_legend:
            return []
        import shapely
        pt = shapely.Point(x, y)
        for name, region, bond, top, bottom, kind in self._coin_regions():
            if top <= self.layer_index <= bottom and region.covers(pt):
                what = "pedestal" if kind == "pedestal" else "copper coin"
                return [f"{what} {name} ({bond})"]
        return []

    def _flow_frame(self, *, base=False):
        """``(d, n, s range, n range, size)`` of the flow over the board's
        hull, or None when the air is still."""
        ang = self.flow_angle(base=base)
        if ang is None or self.outline is None:
            return None
        t = np.radians(ang)
        d = np.array([np.cos(t), np.sin(t)])
        nrm = np.array([-np.sin(t), np.cos(t)])
        ring = np.asarray(self.outline.convex_hull.exterior.coords)[:, :2]
        ps, pn = ring @ d, ring @ nrm
        size = float(max(ps.max() - ps.min(), pn.max() - pn.min()))
        return d, nrm, (float(ps.min()), float(ps.max())), (float(pn.min()),
                                                              float(pn.max())), size

    def _clipped_lines(self, d, nrm, s_rng, n_values) -> np.ndarray:
        """Lines along the flow at each of *n_values*, clipped to the board."""
        import shapely
        segs = []
        if self.outline is None:
            return np.zeros((0, 2), np.float32)
        for n_at in n_values:
            a0 = (s_rng[0] - 1.0) * d + n_at * nrm
            a1 = (s_rng[1] + 1.0) * d + n_at * nrm
            cut = self.outline.intersection(shapely.LineString([a0, a1]))
            for g in getattr(cut, "geoms", [cut]):
                c = np.asarray(getattr(g, "coords", []))
                if len(c) >= 2:
                    segs += [c[0][:2], c[-1][:2]]
        return np.asarray(segs, np.float32).reshape(-1, 2)

    def air_path_segments(self) -> np.ndarray:
        """Faint lines along the warming air's strips (every
        :data:`PATH_EVERY`-th), in the Air temperature view."""
        if (self.mode != MODE_AIR or not self._streamed()
                or LEGEND_PATHS in self.hidden_legend):
            return np.zeros((0, 2), np.float32)
        fr = self._flow_frame()
        if fr is None:
            return np.zeros((0, 2), np.float32)
        from fyta.thermal.build import N_TUBES
        d, nrm, s_rng, n_rng, _size = fr
        w = (n_rng[1] - n_rng[0]) / N_TUBES
        ns = [n_rng[0] + (k + 0.5) * w for k in range(PATH_EVERY // 2, N_TUBES, PATH_EVERY)]
        return self._clipped_lines(d, nrm, s_rng, ns)

    def duct_segments(self, *, base=False) -> np.ndarray:
        """The duct's side walls, when the air is a volume or a fan's: two
        lines along the flow the duct's width apart, centred on the board."""
        a = self.base if base else self.analysis
        st = getattr(a, "settings", None)
        fr = self._flow_frame(base=base)
        if (st is None or fr is None or st.flow_m3_h is None
                or LEGEND_FLOW in self.hidden_legend):
            return np.zeros((0, 2), np.float32)
        d, nrm, s_rng, n_rng, size = fr
        mid = 0.5 * (n_rng[0] + n_rng[1])
        half = 0.5 * st.duct_width_mm
        segs = []
        for n_at in (mid - half, mid + half):
            segs += [(s_rng[0] - 0.05 * size) * d + n_at * nrm,
                     (s_rng[1] + 0.05 * size) * d + n_at * nrm]
        return np.asarray(segs, np.float32)

    # --- animated air ----------------------------------------------------------------

    def set_animate_air(self, on: bool) -> None:
        self.animate_air = on
        self._particles = None
        self._sync_particle_timer()
        if not self._particle_timer.isActive():
            self.push_markers()

    def _sync_particle_timer(self) -> None:
        flowing = self.animate_air and (
            self.flow_angle() is not None
            or (self.mode == MODE_SWIPE and self.flow_angle(base=True) is not None))
        if flowing and not self._particle_timer.isActive():
            self._particle_timer.start()
        elif not flowing:
            self._particle_timer.stop()

    def _step_particles(self) -> None:
        """Move the particles one frame along the flow; ones leaving the
        board start again at its leading edge, anywhere across it."""
        # Fractions map to each run's own flow direction and board extents.
        rng = np.random.default_rng()
        if self._particles is None:
            self._particles = rng.random((N_PARTICLES, 2))
        p = self._particles
        p[:, 0] += 1.0 / (PARTICLE_CROSS_S * PARTICLE_FPS)
        gone = p[:, 0] > 1.0
        p[gone, 0] = 0.0
        p[gone, 1] = rng.random(int(gone.sum()))
        self.push_markers()

    def particle_groups(self, z: float, *, base=False) -> list:
        """The particles inside the board as marker groups, coloured by the
        air's temperature where they are (8 bands of the colour scale)."""
        a = self.base if base else self.analysis
        fr = self._flow_frame(base=base)
        if not self.animate_air or self._particles is None or a is None or fr is None:
            return []
        import shapely
        d, nrm, s_rng, n_rng, _ = fr
        along = s_rng[0] + self._particles[:, :1] * (s_rng[1] - s_rng[0])
        across = n_rng[0] + self._particles[:, 1:2] * (n_rng[1] - n_rng[0])
        xy = along * d + across * nrm
        inside = shapely.contains_xy(self.outline, xy[:, 0], xy[:, 1])
        xy = xy[inside]
        if not len(xy):
            return []
        air = air_field(a)[self.layer_index]
        mesh = a.model.mesh
        tree = self._particle_trees.get(base)
        if tree is None or tree[0] is not mesh:
            from scipy.spatial import KDTree
            tree = (mesh, KDTree(mesh.xy))
            self._particle_trees[base] = tree
        _dist, idx = tree[1].query(xy)
        vals = air[idx]
        lo, hi = float(air.min()), float(air.max())
        lut = cmap_lut(self.cmap)
        bands = np.clip(((vals - lo) / max(hi - lo, 1e-9) * 8).astype(int), 0, 7)
        out = []
        for b in range(8):
            sel = bands == b
            if not sel.any():
                continue
            c = lut[int(round((b + 0.5) / 8 * 255))]
            color = f"#{int(c[0]):02x}{int(c[1]):02x}{int(c[2]):02x}"
            out.append(MarkerGroup(xs=xy[sel, 0], ys=xy[sel, 1], color=color, symbol="o",
                                   size=5, zs=np.full(int(sel.sum()), z), occludable=False))
        return out

    def flow_arrow_segments(self, *, base=False) -> np.ndarray:
        """Three arrows (GL_LINES vertex pairs) on the board just inside its
        leading edge, pointing along the flow, spread across its width (each
        starts where its line enters the outline): none when the air is
        still or the legend row is hidden."""
        ang = self.flow_angle(base=base)
        if ang is None or self.outline is None or LEGEND_FLOW in self.hidden_legend:
            return np.zeros((0, 2), np.float32)
        import shapely
        t = np.radians(ang)
        d = np.array([np.cos(t), np.sin(t)])
        nrm = np.array([-np.sin(t), np.cos(t)])
        ring = np.asarray(self.outline.convex_hull.exterior.coords)[:, :2]
        ps, pn = ring @ d, ring @ nrm
        size = float(max(ps.max() - ps.min(), pn.max() - pn.min()))
        length = 0.12 * size
        inset = 0.03 * size
        head = 0.3 * length
        mid_n = 0.5 * (pn.min() + pn.max())
        width = pn.max() - pn.min()
        segs = []
        for f in (-1 / 3, 0.0, 1 / 3):
            n_at = mid_n + f * width
            a0 = (ps.min() - size) * d + n_at * nrm
            a1 = (ps.max() + size) * d + n_at * nrm
            cut = self.outline.intersection(shapely.LineString([a0, a1]))
            if cut.is_empty:
                continue
            entry = min(float((np.asarray(g.coords)[:, :2] @ d).min())
                        for g in getattr(cut, "geoms", [cut]))
            tail = (entry + inset) * d + n_at * nrm
            tip = tail + length * d
            segs += [tail, tip]
            for side in (1.0, -1.0):
                back = -d * np.cos(np.radians(25)) + side * nrm * np.sin(np.radians(25))
                segs += [tip, tip + head * back]
        return np.asarray(segs, np.float32).reshape(-1, 2)

    def _layer_outlines(self) -> list[tuple[np.ndarray, tuple[float, ...], float]]:
        """Copper outlines in the layers' colours, each on its own plane (not
        lifted by the relief): every shown layer set to wire, and in 2D each
        solid layer drawn behind the active one (:meth:`_behind_2d`), faded
        by its transparency.

        In 2D they are painted in order, so the layers farthest from the
        active one come first and the nearest last, on top: as seen looking
        through the board from the active layer. They lie behind the active
        layer too, hidden where an opaque surface nearer covers them
        (:meth:`_plane_z_2d`)."""
        behind = set(self._behind_2d())
        out = []
        for k in self._far_first_2d():
            if not self.layer_shown(k):
                continue
            if not self._layer_filled(k) or k in behind:
                out.append((self._copper_segments(k), self._layer_rgb(k, faded=True),
                            self._wire_z(k)))
        return out

    def _push_outlines(self, lifted, flat, relief_on: bool) -> None:
        """Send outline segments to the viewer, each (segments, colour, z):
        *lifted* ride the relief surface, *flat* stay on their plane. A
        lifted group may carry a fourth item, its vertices' values (mesh
        edges: their nodes' own), used instead of sampling the field."""
        groups = [(g[0], g[1], g[2], True, g[3] if len(g) > 3 else None)
                  for g in lifted if len(g[0])]
        groups += [(p, c, z, False, None) for p, c, z in flat if len(p)]
        # The air region and gravity: whole 3D segments, never lifted. The
        # region can reach well past the board: the 3D depth range holds it.
        self.viewer.set_scene_extra_box(self.region_drawn() if self.three_d else None)
        lines3d = [(p, c) for p, c in self.region_line_groups() if len(p)]
        if not groups and not lines3d:
            self.viewer.clear_outlines()
            return
        parts_xyz = [np.concatenate([g[0], np.full((len(g[0]), 1), g[2])], axis=1)
                     for g in groups] + [p for p, _c in lines3d]
        xyz = np.concatenate(parts_xyz).astype(np.float32)
        col = np.concatenate([np.tile(np.asarray(_rgba(g[1]), np.float32), (len(g[0]), 1))
                              for g in groups]
                             + [np.tile(np.asarray(_rgba(c), np.float32), (len(p), 1))
                                for p, c in lines3d])
        relief = None
        if relief_on:
            # Each vertex carries the value under it, so the shader lifts
            # it with the copper (FYPA's (value, weight) pairs); off the
            # mesh, and on a wire layer, it stays on the base.
            vals = np.concatenate([
                np.asarray(g[4], float) if g[4] is not None
                else self._sample(g[0][:, 0], g[0][:, 1]) if g[3]
                else np.full(len(g[0]), np.nan)
                for g in groups] + [np.full(len(p), np.nan) for p, _c in lines3d])
            ok = np.isfinite(vals)
            relief = np.stack([np.where(ok, vals, 0.0), ok.astype(float)],
                              axis=1).astype(np.float32)
        self.viewer.set_outlines(xyz.astype(np.float32), col.astype(np.float32),
                                 relief=relief)

    # --- reading the board -----------------------------------------------------------

    def _mesh_locator(self):
        """The shown mesh's triangle finder (None before a run)."""
        if self._locator is None and self.analysis is not None:
            self._locator = mesh_locator(self.analysis.model.mesh)
        return self._locator

    def _sample(self, xs, ys) -> np.ndarray:
        """The shown layer's values at many points (NaN off the mesh)."""
        if self._shown_values is None:
            return np.full(np.shape(xs), np.nan)
        return self._mesh_locator().sample(self._shown_values, xs, ys)

    # Ray march for the relief hover pick (after FYPA's _relief_ray_hit,
    # fypa/viewer/probes.py at e37b443): samples down the relief's z range,
    # then bisection on the bracketing step. The samples are taken all at
    # once, only where the ray is over the mesh, and close enough together
    # that a grazing ray does not step over a thin column (a BGA ball's pad).
    _RELIEF_PICK_XY_STEP_MM = 0.02
    _RELIEF_PICK_MAX_SAMPLES = 50000
    _RELIEF_PICK_BISECT = 12

    def _relief_ray_hit(self, x_px: float, y_px: float, z_base: float,
                        span: float) -> tuple[float, float] | None:
        """Where the cursor ray first meets the shown layer's relief surface
        ``z = z_base + span * t(value)``, marching from the camera so a
        ridge in front hides the slope behind. (x, y) or None off the mesh."""
        gl = self.viewer
        z_hi = z_base + span
        a = np.asarray(gl.screen_to_world_at_z(x_px, y_px, z_hi), float)
        b = np.asarray(gl.screen_to_world_at_z(x_px, y_px, z_base), float)
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            return None
        # The ray is xy = a + s (b - a), z = z_hi - s span, s in [0, 1];
        # clip s to the mesh's bounding box (slab test).
        assert self.analysis is not None
        xy = self.analysis.model.mesh.xy
        lo_xy, hi_xy = xy.min(axis=0), xy.max(axis=0)
        s0, s1 = 0.0, 1.0
        for k in (0, 1):
            d = b[k] - a[k]
            if abs(d) < 1e-12:
                if not lo_xy[k] <= a[k] <= hi_xy[k]:
                    return None
                continue
            t1, t2 = (lo_xy[k] - a[k]) / d, (hi_xy[k] - a[k]) / d
            s0, s1 = max(s0, min(t1, t2)), min(s1, max(t1, t2))
        if s0 > s1:
            return None
        travel = float(np.hypot(*(b - a))) * (s1 - s0)
        n = int(min(self._RELIEF_PICK_MAX_SAMPLES,
                    max(2, np.ceil(travel / self._RELIEF_PICK_XY_STEP_MM) + 1)))
        if gl.from_bottom:
            s0, s1 = s1, s0
        direction = -1 if gl.from_bottom else 1
        s = np.linspace(s0, s1, n)
        pts = a + s[:, None] * (b - a)
        vals = self._sample(pts[:, 0], pts[:, 1])
        lo, hi = self._levels_now()
        frac = np.clip((np.where(np.isfinite(vals), vals, lo) - lo) / (hi - lo), 0.0, 1.0)
        gap = direction * (1.0 - s - frac)
        crossed = np.isfinite(vals) & (gap <= 0.0)
        if not crossed.any():
            return None
        i = int(np.argmax(crossed))
        best = (float(pts[i, 0]), float(pts[i, 1]))
        if i == 0:
            return best
        lo_s, hi_s = s[i - 1], s[i]          # before and after the crossing
        for _ in range(self._RELIEF_PICK_BISECT):
            mid = 0.5 * (lo_s + hi_s)
            mx, my = a + mid * (b - a)
            v = self.value_at(mx, my)
            if v is not None and direction * (1.0 - mid - self.relief_fraction(v)) <= 0:
                hi_s, best = mid, (float(mx), float(my))
            else:
                lo_s = mid
        return best

    # --- 3D pick of the part bodies and heatsinks -----------------------------------

    @staticmethod
    def _pick_index(tris: np.ndarray, owner: np.ndarray, solids: list[tuple[str, str]],
                    old: dict[str, Any] | None = None) -> dict[str, Any] | None:
        """The drawn solids' triangles *tris* (k, 3, 3), each solid's run
        (*owner*, its index into *solids*, ascending, as the solids are
        drawn) and bounding box, for :meth:`_solid_hit`. None when there
        are none. *tris* is kept as given (float32 from the drawing, not
        copied); a solid's cells are made double when first built. The
        cells of a solid whose triangles are as in the *old* index (a
        redraw that moved nothing) are kept, so they are not built again."""
        if not len(tris):
            return None
        start = np.flatnonzero(np.r_[True, owner[1:] != owner[:-1]])
        ks = owner[start]
        # The three corners element-wise: far faster than min over axis 1.
        t_lo = np.minimum(np.minimum(tris[:, 0], tris[:, 1]), tris[:, 2])
        t_hi = np.maximum(np.maximum(tris[:, 0], tris[:, 1]), tris[:, 2])
        new = {"tris": tris, "solids": [solids[int(k)] for k in ks], "start": start,
               "end": np.append(start[1:], len(tris)),
               "lo": np.minimum.reduceat(t_lo, start, axis=0).astype(np.float64),
               "hi": np.maximum.reduceat(t_hi, start, axis=0).astype(np.float64)}
        cells = (old or {}).get("cells") or {}
        if old is not None and cells:
            at = {s: j for j, s in enumerate(old["solids"])}
            kept = {}
            for j, s in enumerate(new["solids"]):
                jo = at.get(s)
                if jo is not None and jo in cells and np.array_equal(
                        tris[new["start"][j]:new["end"][j]],
                        old["tris"][old["start"][jo]:old["end"][jo]]):
                    kept[j] = cells[jo]
            if kept:
                new["cells"] = kept
        return new

    def _cursor_ray(self, x_px: float, y_px: float) -> tuple[np.ndarray, np.ndarray] | None:
        """3D: the cursor's ray ``(near point, far point - near point)`` in
        board mm, the stack's true z (the viewer's stretch divided out), as
        :meth:`GLMeshViewer.screen_to_world_at_z` builds it."""
        v = self.viewer
        inv, ok = v._current_mvp().inverted()
        if not ok:
            return None
        m = np.array([[r.x(), r.y(), r.z(), r.w()] for r in (inv.row(i) for i in range(4))])
        nx = 2.0 * float(x_px) / max(1, v.width()) - 1.0
        ny = 1.0 - 2.0 * float(y_px) / max(1, v.height())
        ends = []
        for nz in (-1.0, 1.0):
            p = m @ np.array([nx, ny, nz, 1.0])
            if abs(p[3]) < 1e-12:
                return None
            ends.append(p[:3] / p[3])
        d = ends[1] - ends[0]
        if not (np.isfinite(ends[0]).all() and np.isfinite(d).all()) or not d.any():
            return None
        return ends[0], d

    def _solid_hit(self, o: np.ndarray, d: np.ndarray
                   ) -> tuple[float, tuple[str, str], np.ndarray] | None:
        """The first drawn part body or heatsink the ray ``o + t d`` (t >= 0)
        meets: ``(t, (kind, designator), the point)``, or None."""
        idx = self._pick_solids
        if idx is None:
            return None
        # The solids whose box the ray passes through, nearest first; in
        # each, its cells' boxes the same way, then their triangles.
        best: tuple[float, int] | None = None
        t_in, near = _ray_boxes(o, d, idx["lo"], idx["hi"])
        for j in near:
            if best is not None and t_in[j] > best[0]:
                break
            tris, start, end, lo, hi = self._solid_cells(int(j))
            c_in, cells = _ray_boxes(o, d, lo, hi)
            for k in cells:
                if best is not None and c_in[k] > best[0]:
                    break
                t = _ray_triangles(o, d, tris[start[k]:end[k]])
                if t is not None and (best is None or t < best[0]):
                    best = (t, int(j))
        if best is None:
            return None
        return best[0], idx["solids"][best[1]], o + best[0] * d

    def _solid_cells(self, j: int) -> tuple[np.ndarray, np.ndarray, np.ndarray,
                                            np.ndarray, np.ndarray]:
        """Solid *j* of the pick index as cells of a few triangles each:
        ``(its triangles grouped by cell, each cell's start, end, box low,
        box high)``. A large STEP model's triangles go into a grid of cells
        by their centres, so a pick tests only the cells the ray crosses;
        built at the first pick after a redraw."""
        idx = self._pick_solids
        assert idx is not None
        cache = idx.setdefault("cells", {})
        if j not in cache:
            tris = idx["tris"][idx["start"][j]:idx["end"][j]].astype(np.float64)
            n = len(tris)
            if n <= 4 * PICK_CELL_TRIANGLES:
                cache[j] = (tris, np.array([0]), np.array([n]),
                            idx["lo"][j:j + 1], idx["hi"][j:j + 1])
            else:
                c = tris.mean(axis=1)
                lo, hi = c.min(axis=0), c.max(axis=0)
                g = max(2, int(round((n / PICK_CELL_TRIANGLES) ** (1.0 / 3.0))))
                cell = np.clip(((c - lo) / np.maximum(hi - lo, 1e-12) * g).astype(np.int64),
                               0, g - 1)
                key = (cell[:, 0] * g + cell[:, 1]) * g + cell[:, 2]
                order = np.argsort(key, kind="stable")
                tris, key = tris[order], key[order]
                start = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
                cache[j] = (tris, start, np.append(start[1:], n),
                            np.minimum.reduceat(tris.min(axis=1), start, axis=0),
                            np.maximum.reduceat(tris.max(axis=1), start, axis=0))
        return cache[j]

    def _body_pick(self, x_px: float, y_px: float, z_here: float
                   ) -> tuple[tuple[str, str], tuple[float, float]] | None:
        """3D: the part body or heatsink under the cursor, when it is in
        front of the shown layer's plane where the cursor meets it (else
        the board hides it, or it is behind the layer the readout reads) or
        that point is off the board: ``((kind, designator), (x, y))``."""
        if self._pick_solids is None:
            return None
        ray = self._cursor_ray(x_px, y_px)
        if ray is None:
            return None
        o, d = ray
        hit = self._solid_hit(o, d)
        if hit is None:
            return None
        t, solid, p = hit
        if abs(d[2]) > 1e-12:
            t_plane = (z_here - o[2]) / d[2]
            if 0.0 <= t_plane < t and self.outline is not None:
                import shapely
                q = o + t_plane * d
                if self.outline.covers(shapely.Point(float(q[0]), float(q[1]))):
                    return None
        return solid, (float(p[0]), float(p[1]))

    def pick(self, x: float, y: float) -> tuple[float, float]:
        """The board point under the cursor. *x*, *y* are the viewer's own
        guess (its z = 0 plane); in 3D the ray is cast at the shown layer's
        plane, or onto its relief surface. In 3D a part body or heatsink
        drawn in front of that takes the pick (:attr:`_hit_solid`), and the
        point is where the cursor meets it."""
        self._hit_solid = None
        v = self.viewer
        px = getattr(v, "_last_hover_pixel", None)
        if not self.three_d or px is None:
            return x, y
        z_here = -self.layer_index * self._z_spacing()
        # The bodies are not drawn on the relief, so there is nothing to hit.
        body = self._body_pick(px[0], px[1], z_here)
        if body is not None:
            self._hit_solid = body[0]
            return body[1]
        # Even before a solve, the underside is below the z=0 plane.
        span = v.relief_z_span() if self.analysis is not None else 0.0
        if span > 0.0:
            hit = self._relief_ray_hit(px[0], px[1], v.relief_layer_z(z_here), span)
            if hit is not None:
                return hit
        return v.screen_to_world_at_z(px[0], px[1], z_here)

    def _on_click(self, x: float, y: float) -> None:
        if self.three_d and self._last_pick is not None:
            x, y = self._last_pick
        self.clicked.emit(x, y)

    def on_base_side(self, x: float, y: float) -> bool:
        if self.mode != MODE_SWIPE:
            return False
        px, _ = self.viewer.world_to_screen(x, y)
        return px < self.viewer.width() * self.swipe.fraction

    def swipe_values_at(self, x: float, y: float) -> tuple[float | None, float | None]:
        """Sample each triangle independently at the same physical coordinate."""
        if self.mode != MODE_SWIPE:
            return None, None
        return self.value_at(x, y, base=True), self.value_at(x, y, base=False)

    def value_at(self, x: float, y: float, *, base: bool | None = None) -> float | None:
        """The shown quantity at (x, y) on the shown layer, linear in the
        triangle (None off the mesh or before a run)."""
        a = self.analysis
        if a is None or self._shown_values is None:
            return None
        if base is None:
            base = self.on_base_side(x, y)
        if base:
            assert self.base is not None
            loc = mesh_locator(self.base.model.mesh)
        else:
            loc = self._mesh_locator()
        values = self.base_field()[self.layer_index] if base else self._shown_values
        tri, bary = loc.locate_many([x], [y])
        if tri[0] < 0:
            return None
        value = float(loc.interpolate(values, tri, bary)[0])
        return value if np.isfinite(value) else None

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

    def heat_at(self, x: float, y: float, part: str | None) -> list[str]:
        """The readout's heat words at (x, y): what *part* dissipates and,
        after a run, what it gives its heatsink and what that sink takes to
        the air; what a chassis contact under the cursor takes out."""
        return self.part_heat(part) + self.contact_at(x, y)

    def part_heat(self, part: str | None) -> list[str]:
        """What *part* dissipates and, after a run, what it gives its
        heatsink and what that sink takes in all (a sink on several parts)."""
        out: list[str] = []
        if not part:
            return out
        r = getattr(self.analysis, "result", None)
        if part in self.part_power:
            out.append(f"dissipates {self.part_power[part]:.3g} W")
        into = (getattr(r, "sink_parts", None) or {}).get(part)
        if into is not None:
            out.append(f"to heatsink {into[1]:.3g} W")
        sink = (getattr(r, "sinks", None) or {}).get(part)
        if sink is not None and len(sink.per_part) > 1:
            out.append(f"heatsink takes {sink.heat_w:.3g} W in all")
        return out

    def contact_at(self, x: float, y: float) -> list[str]:
        """After a run, what the chassis contact under (x, y) takes out."""
        r = getattr(self.analysis, "result", None)
        if r is None or LEGEND_CONTACT in self.hidden_legend:
            return []
        import shapely
        pt = shapely.Point(x, y)
        taken = getattr(r, "contacts_w", None) or {}
        for name, cli, region in self._contact_regions():
            if cli == self.layer_index and region.covers(pt):
                w = taken.get(name)
                return [f"chassis contact {name}"
                        + (f" takes {w:.3g} W" if w is not None else "")]
        return []

    def temps_at(self, x: float, y: float, part: str | None,
                 sink: str | None = None) -> list[str]:
        """The readout's lumped temperatures at (x, y), after a run: *part*'s
        junction and case (a two-resistor part's; any other has only the
        board under it, which the field reads) and the heatsink there: the
        part's own, else *sink* (the one the 3D pick hit), else the one
        whose plan outline is under the cursor, named by the part it is on;
        a sink the 3D pick tests is read only when it is hit. Each is one
        value over the whole part or sink. In the temperature view; the
        change view reads each one's change from the design; the other
        views read none."""
        r = getattr(self.analysis, "result", None)
        if r is None or self.field_mode != MODE_TEMPERATURE or self.mode == MODE_SWIPE:
            return []
        change = self.mode == MODE_CHANGE
        b = getattr(self.base, "result", None) if change else None
        if change and b is None:
            return []

        def words(name: str, t: float | None, t_base: float | None) -> list[str]:
            if t is None:
                return []
            if not change:
                return [f"{name} {du.number(t, du.TEMP, '.4g')} {du.unit(du.TEMP)}"]
            if t_base is None:          # not in the design: no change to read
                return []
            return [f"{name} {du.number(t - t_base, du.DTEMP, '+.3g')} {du.unit(du.DTEMP)}"]

        out: list[str] = []
        pr = (getattr(r, "parts", None) or {}).get(part) if part else None
        if pr is not None and pr.t_case_c is not None:
            pb = (getattr(b, "parts", None) or {}).get(part) if b is not None else None
            if pb is not None and pb.t_case_c is None:
                pb = None               # no junction model in the design
            out += words("junction", pr.t_junction_c, getattr(pb, "t_junction_c", None))
            out += words("case", pr.t_case_c, getattr(pb, "t_case_c", None))
        sinks = getattr(r, "sinks", None) or {}
        into = (getattr(r, "sink_parts", None) or {}).get(part) if part else None
        host, name = (into[0], "heatsink") if into is not None else (None, "")
        if host is None and sink is not None:
            host, name = sink, f"heatsink on {sink}"
        if host is None and LEGEND_HEATSINK not in self.hidden_legend:
            import shapely
            pt = shapely.Point(x, y)
            pl, n_l = self.parts_layer(), len(self.layers)
            picked = ({des for kind, des in self._pick_solids["solids"] if kind == "sink"}
                      if self.three_d and self._pick_solids is not None else set())
            for des, sp in self.sink_places().items():
                if (des in sinks and des not in picked
                        and (n_l - 1 if sp.bottom else 0) == pl
                        and sp.outline.covers(pt)):
                    host, name = des, f"heatsink on {des}"
                    break
        sr = sinks.get(host) if host is not None else None
        if sr is not None:
            sb = (getattr(b, "sinks", None) or {}).get(host) if b is not None else None
            out += words(name, sr.t_c, getattr(sb, "t_c", None))
        return out

    def part_at(self, x: float, y: float) -> str | None:
        import shapely
        pt = shapely.Point(x, y)
        pl = self.parts_layer()
        for des, (li, body, _s) in self.part_bodies.items():
            if li == pl and body.buffer(0.2).contains(pt):
                return des
        return None

    # --- Shift measure ----------------------------------------------------------------

    def eventFilter(self, obj, event) -> bool:  # noqa: N802 (Qt override)
        et = event.type()
        if (et in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease)
                and event.key() == Qt.Key.Key_Shift and not event.isAutoRepeat()):
            # A key event passes the application's filters once per widget
            # it is offered to, so both handlers ignore a repeat.
            if et == QEvent.Type.KeyPress:
                self._on_shift_pressed()
            else:
                self.end_measure()
        elif et == QEvent.Type.WindowDeactivate and obj is self.window():
            self.end_measure()
        return False

    def _on_shift_pressed(self) -> None:
        if (self._measure_anchor is not None or not self.isVisible()
                or not self.window().isActiveWindow()):
            return
        v = self.viewer
        local = v.mapFromGlobal(QCursor.pos())
        if not (0 <= local.x() < v.width() and 0 <= local.y() < v.height()):
            return
        self.begin_measure(*v.screen_to_world(local.x(), local.y()))

    def measure_allowed(self) -> bool:
        """2D only, as in FYPA (in 3D the line would sit on one plane while
        the pick follows the shown layer), and not in editor mode, where
        Shift adds parts to the selection."""
        return self.outline is not None and not self.three_d and not self.editing

    def begin_measure(self, x: float, y: float) -> None:
        """Anchor the Shift measure at board point (x, y), in mm."""
        if not self.measure_allowed():
            return
        self._measure_anchor = (x, y)
        # A zero-length line shows the anchor at once; moves grow it.
        self.viewer.set_measurement_line(x, y, x, y)
        self._on_hover(x, y, True)

    def end_measure(self, refresh: bool = True) -> None:
        """Clear the Shift measure; *refresh* reads the cursor again."""
        if self._measure_anchor is None:
            return
        self._measure_anchor = None
        self.viewer.clear_measurement_line()
        if refresh and self._last_hover is not None:
            self._on_hover(*self._last_hover)

    def measure_bits(self, x: float, y: float, val: float | None) -> list[str]:
        """The readout's words for the Shift measure to (x, y), where the
        shown value is *val*: the offset from the anchor (dx, dy in the length
        unit) and, after a run, the value's difference from the anchor's
        (read now, so a change of units or mode while Shift is held reads
        right)."""
        if self._measure_anchor is None:
            return []
        if not self.measure_allowed():
            self.end_measure(refresh=False)
            return []
        ax, ay = self._measure_anchor
        self.viewer.set_measurement_line(ax, ay, x, y)
        bits = [f"dx {du.number(x - ax, du.LENGTH, '+.2f')}  "
                f"dy {du.number(y - ay, du.LENGTH, '+.2f')} {du.unit(du.LENGTH)}"]
        if self.analysis is None or self.mode == MODE_COPPER:
            return bits
        a_val = self.value_at(ax, ay)
        if val is None or a_val is None:
            return bits + ["Δ n/a"]
        # Temperatures in the chosen temperature unit (°C, °F or K), as the
        # readout's own temperature; others in the mode's unit.
        unit = du.unit(du.TEMP) if self.temperature_field else self.mode_label()[1]
        return bits + [f"Δ {val - a_val:+.4g} {unit}"]

    def _on_hover(self, x: float, y: float, inside: bool) -> None:
        self._last_hover = (x, y, inside)
        self._gravity_tip(inside)
        if self.outline is None:
            return
        if not inside:
            self.readout.setText("")
            return
        x, y = self.pick(x, y)
        self._last_pick = (x, y)
        bits = [f"x {du.number(x, du.LENGTH, '.2f')}  y {du.number(y, du.LENGTH, '.2f')} "
                f"{du.unit(du.LENGTH)}"]
        if self.layers:
            bits.append(self.layers[self.layer_index][1])
        if self.mode == MODE_SWIPE:
            left, right = self.swipe_values_at(x, y)
            unit = self.mode_label()[1]
            temp = self.temperature_field
            fmt = ".1f" if temp else ".4g"

            def number(val):
                return "—" if val is None else f"{val:{fmt}} {unit}"

            lhs, rhs = ("Left", "Right") if self.reference_name else ("Base", "Scenario")
            bits += [f"{lhs} {number(left)}", f"{rhs} {number(right)}"]
            if left is not None and right is not None:
                delta, diff_unit = ("ΔT", du.unit(du.DTEMP)) if temp else ("Δ", unit)
                bits.append(f"{delta} {right - left:+{fmt}} {diff_unit}")
            base = self.on_base_side(x, y)
            part = self.part_at(x, y)
            if part:
                bits.append(part)
            barrel = self.barrel_at(x, y, base=base)
            if barrel is not None:
                bits.append(barrel.describe())
            bits += self.measure_bits(x, y, left if base else right)
            self.readout.setText(plain("   ·   ".join(bits)))
            return
        val = self.value_at(x, y)
        if val is not None and self.mode != MODE_COPPER:
            title, unit = self.mode_label()
            bits.append(f"{title} {val:+.3g} {unit}" if self.mode == MODE_CHANGE
                        else f"{title} {val:.4g} {unit}")
        # In 3D the body or heatsink the cursor is on, else the part whose
        # outline the board point is in. On a solid the board's own features
        # (copper, contacts, barrels) are hidden under it, so none is read.
        hit = self._hit_solid
        net = self.net_at(x, y) if hit is None else None
        if net:
            bits.append(f"net {net}")
        sink = hit[1] if hit is not None and hit[0] == "sink" else None
        part = (hit[1] if hit[0] == "body" else None) if hit is not None else self.part_at(x, y)
        # The part's own values go in brackets after its name, closer set,
        # so a long readout keeps them together and fits.
        temps = self.temps_at(x, y, part, sink)
        if part:
            own = temps + self.part_heat(part)
            bits.append(f"part {part} [{' · '.join(own)}]" if own else f"part {part}")
        else:
            bits += temps
        if hit is None:
            bits += self.contact_at(x, y)
            bits += self.coin_at(x, y)
            barrel = self.barrel_at(x, y)
            if barrel is not None:
                bits.append(barrel.describe())
        bits += self.measure_bits(x, y, val)
        self.readout.setText(plain("   ·   ".join(bits)))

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


__all__ = ["SWIPE_MODE", "MODE_SWIPE", "comparable_layers", "CHANGE_CMAP", "CHANGE_MODE", "MODES", "MODE_CHANGE", "MODE_COPPER",
           "MODE_AIR", "MODE_HEAT_FLOW", "MODE_HTC", "MODE_LABEL", "RELIEF_IGNORE_LAYERS", "RELIEF_NAMES",
           "RELIEF_OFF", "RELIEF_PER_LAYER", "STATUS_LEGEND", "MODE_POWER", "MODE_TEMPERATURE", "BoardView",
           "change_field", "prepare_view", "ring_segments"]


def _ray_boxes(o: np.ndarray, d: np.ndarray, lo: np.ndarray, hi: np.ndarray
               ) -> tuple[np.ndarray, np.ndarray]:
    """``(t where the ray o + t d enters each box, the boxes it passes
    through at t >= 0, nearest first)``; boxes (k, 3) low and high
    corners, padded a little so a flat one is still hit (slabs)."""
    safe = np.where(np.abs(d) < 1e-30, 1e-30, d)
    t1 = (lo - 1e-6 - o) / safe
    t2 = (hi + 1e-6 - o) / safe
    t_in = np.minimum(t1, t2).max(axis=1)
    t_out = np.maximum(t1, t2).min(axis=1)
    near = np.flatnonzero(t_out >= np.maximum(t_in, 0.0))
    return t_in, near[np.argsort(t_in[near], kind="stable")]


def _ray_triangles(o: np.ndarray, d: np.ndarray, tris: np.ndarray) -> float | None:
    """The smallest t >= 0 at which the ray ``o + t d`` meets one of
    *tris* (k, 3, 3), either face (Moller-Trumbore), or None."""
    v0 = tris[:, 0]
    e1 = tris[:, 1] - v0
    e2 = tris[:, 2] - v0
    p = np.cross(d, e2)
    det = np.einsum("ij,ij->i", e1, p)
    ok = np.abs(det) > 1e-12 * np.maximum(
        np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1) * np.linalg.norm(d), 1e-300)
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    s = o - v0
    u = np.einsum("ij,ij->i", s, p) * inv
    q = np.cross(s, e1)
    w = (q @ d) * inv
    t = np.einsum("ij,ij->i", e2, q) * inv
    eps = 1e-9
    hit = ok & (u >= -eps) & (w >= -eps) & (u + w <= 1.0 + eps) & (t >= 0.0)
    if not hit.any():
        return None
    return float(t[hit].min())


def _extrude(outline, z0: float, z1: float) -> np.ndarray:
    """Triangles (3k, 3) of *outline* extruded from z0 to z1: top, bottom
    and sides."""
    import shapely
    out: list[np.ndarray] = []
    polys = list(getattr(outline, "geoms", [outline]))
    for poly in polys:
        if poly.is_empty or poly.geom_type != "Polygon":
            continue
        caps = [t for t in shapely.delaunay_triangles(poly).geoms
                if poly.buffer(1e-6).contains(t.centroid)]
        for t in caps:
            xy = np.asarray(t.exterior.coords)[:3]
            for z in (z0, z1):
                out.append(np.column_stack([xy, np.full(3, z)]))
        ring = np.asarray(poly.exterior.coords)
        for (xa, ya), (xb, yb) in zip(ring[:-1], ring[1:], strict=True):
            out.append(np.array([[xa, ya, z0], [xb, yb, z0], [xb, yb, z1]]))
            out.append(np.array([[xa, ya, z0], [xb, yb, z1], [xa, ya, z1]]))
    return np.concatenate(out) if out else np.zeros((0, 3))
