"""The layered board model: P1 finite elements on each copper layer's sheet.

Every copper layer is a 2D sheet on the shared mesh (:mod:`fyta.thermal.mesh`)
with one temperature per node. Its in-plane conductance per square (W/K) is,
triangle by triangle,

    s_e = k_Cu t_Cu c_e + sum over its laminate share of k_xy t

where ``c_e`` is 1 on copper and 0 on bare laminate, and each dielectric ply
is shared half-and-half by the copper layers either side of it (a soldermask
ply wholly by its outer layer). The element matrix is the standard linear
triangle's ``s_e A_e grad(phi_i) . grad(phi_j)``.

Between neighbouring layers the laminate conducts through its thickness:
node ``i`` of layer ``l`` couples to node ``i`` of layer ``l + 1`` with
``A_i / R''`` where ``A_i`` is the node's lumped area and
``R'' = sum t / k_z`` over the plies between them, plus half of each copper
layer's thickness over k_Cu. Plated barrels (vias, through-hole pads) add
``k_Cu A / dz`` between the layers they join, over their drilled hole, with
``A`` the wall's copper plus the bore's fill as the copper that conducts the
same (:mod:`fyta.thermal.barrels`).

Copper coins and pedestals (:class:`CoinBlock`, :mod:`fyta.coins`): inside a
coin's outline each layer it spans conducts as the coin's metal over its share
of the board's thickness inside the span, ``s = k_coin h_l`` (the copper and
the laminate it carries alike), and each pair of neighbouring layers in the
span is joined, node to node, by the metal
between them, ``A_i (1 / R''_coin - 1 / R'')`` on top of the laminate's own
``A_i / R''`` (so the two together are the metal's ``A_i / R''_coin``, with
``R''_coin`` the layers' pitch over ``k_coin``). Where the board's laminate is
cut by hidden sheets, the laminate's chain through them stays as well, in
parallel: it carries ``k_z / k_coin`` of the metal's share (under 0.1 %).
A press-fit coin's side wall is a band inside its outline whose sheets
conduct across it as the interface does (``w h_l / R''_wall``).

The outer faces lose heat to the air by convection and radiation, a Robin
term ``(h_c + h_r,i) A_i`` on the diagonal (lumped). ``h_c`` comes from a
correlation at the face's mean temperature (:mod:`fyta.thermal.convection`),
or is entered; ``h_r,i`` is the radiation coefficient linearised at node
``i``'s own temperature. Both depend on the answer, so the solve iterates
(fixed point on the coefficients) until no node moves by more than the
tolerance. Board area under a part's body is not exposed (the part's case
top takes that route instead).

Part bodies (:class:`PartBody`): a body is one isothermal node. It loses heat
from its top and sides by convection and radiation, standing in the boundary
layer its board face has grown: in natural air at the face's own coefficient
(its correlation and length) at the body's temperature; in forced air at the
face's local flat-plate coefficient averaged over the body's run along the
flow from the board's leading edge (:attr:`PartBody.flow_s_mm`). An open
underside (standoff above :data:`OPEN_GAP_MM`) loses heat by convection only.
The board under a body is shaded: those nodes lose no heat to the air, and are
joined to the body across the air gap instead, ``(k_air / gap + h_r,gap) A``
(:func:`fyta.thermal.convection.gap_h`). A two-resistor part's body is its
case node, shading the board but not joined to it across the gap: its
theta_JB is measured with all the junction's heat to the board, including
what crosses from the moulding into the board under it, so a gap path would
count that twice. Any other body (a part without a package model, an
unpowered part) gets a node of its own, joined across the gap.

Parts with a two-resistor model (JESD15-3 style: theta_JC to the case top,
theta_JB to the board) add a junction node and a case node; the junction
couples to the board through the nodes under the part's pads (weighted by
pad area), the case loses heat to the air like a face. A part without one
whose heat goes in through its pads gets a node of its own, tied to them by
:data:`PAD_TIE_K_PER_W` (a fallback, not a measured value): its power goes
in there and leaves by the pads the copper takes it from. A part given a heat
area puts its power straight into the board there.

Units: millimetres for geometry, W/(m K) for conductivity, W/(m^2 K) for h,
watts and kelvin. Temperatures are solved as rises over the ambient.

Heatsinks (:class:`SinkNode`): one isothermal node each, joined to its
part's case (or body) node, or to the board under it, through the interface
and the base's spreading resistance, and losing heat to the air by the
sink's own conductance (:mod:`fyta.heatsinks`), both re-evaluated every
iteration at the current temperatures.

Chassis contacts (:class:`ContactNodes`): a Robin term ``h_c A (T - T_c)``
on a face's nodes, the region covered (no air there); a contact held at a
temperature is a :class:`FixedRegion`.

The air: convection goes to the *local* air temperature, ambient unless an
:class:`AirStream` warms it along the flow (each node's air carries the
heat the face, bodies and sinks upstream of it in the same streamline gave
it: ``T_air = T_in + Q_upstream / (m_dot c_p)``, lagging one iteration).
Radiation goes to the surroundings, which may be at their own temperature,
and each face's own (``Face.t_surround_c``: the sky over the top, the
ground under the bottom, a hot object in part of the view, folded into one
black temperature); the parts, heatsinks on a face see that face's. Sun
absorbed on a face's open board and on the tops of the bodies on it
(``Face.sun_w_m2``, ``body_sun_w_m2``) is a fixed heat input, reported as
the "sun absorbed" route (negative: heat coming in).
A face may carry a local coefficient along the flow (``local_x_mm``).

The board's edges (``edge_height_mm``) lose heat by convection and
radiation to the ambient; thick laminate between two layers may be cut by
hidden sheets (``inner_sheets``), unknowns after the heatsinks', so heat
spreads through it as well as across.

What it leaves out: the warmed air at the edges (they see the ambient);
the soldermask's own through-thickness resistance (about 1e-4 m^2K/W
for 25 um, small next to 1/h ~ 0.1); the drilled holes' missing laminate;
heat spreading inside a part body beyond its two resistors; temperature
dependence of conductivities.
"""
from __future__ import annotations

import atexit
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
import scipy.sparse as sp

from fyta.thermal import _board_cache
from fyta.thermal.convection import (
    FACE_DOWN,
    FACE_UP,
    FACE_VERTICAL,
    KELVIN,
    SIGMA_SB,
    FaceCoefficient,
    continuous_natural_h,
    forced_h,
    forced_h_local,
    gap_h,
    natural_h,
    radiation_h,
)
from fyta.thermal.mesh import ThermalMesh

log = logging.getLogger(__name__)

H_NATURAL = "natural"
H_FORCED = "forced"
H_FIXED = "fixed"
BOARD_PATH_PADS = "pads"
BOARD_PATH_EP = "exposed pad"
#: Assumption: a body standing further off the board than this has an open
#: underside (air flows under it) rather than a still air gap. Natural
#: convection in a horizontal layer heated from below sets in at Ra = 1708
#: (Incropera section 9.8), which for a 30 K difference is a gap of about
#: 5 mm; this threshold is set lower, at a typical tall standoff, so a lifted
#: part is not credited with a long conduction path it does not have.
OPEN_GAP_MM = 1.0
#: Assumption: the thinnest gap used under a body (solder joint height), so
#: a body recorded flat on the board is not joined to it by a vanishing gap.
MIN_GAP_MM = 0.05


@dataclass
class SheetLayer:
    """One copper layer's sheet. ``laminate_kt`` is the sum of k_xy t
    (W/K per square) of the laminate share it carries."""
    name: str
    layer_id: int
    copper_t_mm: float
    k_copper: float
    laminate_kt: float


@dataclass
class Face:
    """An outer face's boundary condition.

    ``kind`` is :data:`FACE_UP`, :data:`FACE_DOWN` or :data:`FACE_VERTICAL`;
    ``h_mode`` :data:`H_NATURAL` (correlation), :data:`H_FORCED` (flat
    plate at ``air_speed``) or :data:`H_FIXED` (``h_fixed``);
    ``length_m`` the correlation's length; ``emissivity`` used when
    ``radiation`` is on."""
    kind: str = FACE_UP
    h_mode: str = H_NATURAL
    h_fixed: float = 10.0
    air_speed: float = 0.0
    length_m: float = 0.05
    emissivity: float = 0.9
    radiation: bool = True
    #: Air pressure over the sea-level value (altitude).
    p_ratio: float = 1.0
    #: Forced air with a local coefficient: each node's distance (mm) from
    #: the leading edge along the flow; None for the plate's average.
    local_x_mm: np.ndarray | None = None
    #: The air warming along the flow over this face, or None.
    stream: AirStream | None = None
    #: Forced air: a factor on each node's coefficient (the wakes behind
    #: tall parts), or None.
    h_factor: np.ndarray | None = None
    #: What this face (and the parts, heatsinks on it) radiates to, deg C;
    #: None: the solve's surroundings.
    t_surround_c: float | None = None
    #: Sun absorbed (W/m^2) by the face's open board, and by the tops of
    #: the part bodies on it (already times each one's absorptivity).
    sun_w_m2: float = 0.0
    body_sun_w_m2: float = 0.0
    #: Solved air (fyta.cfd.coupling): each node's convection coefficient
    #: (W/m^2K) and its local air's rise over the ambient (K), from the air
    #: solve; None: the correlations and the ambient.
    solved_h: np.ndarray | None = None
    solved_air_rise: np.ndarray | None = None
    #: Solved air's radiation (fyta.cfd.radiation): each node's own
    #: surroundings (deg C), what it sees by view factor; None: the face's.
    solved_t_sur: np.ndarray | None = None

    def h_conv(self, t_surface_c: float, t_ambient_c: float,
               length_m: float | None = None) -> FaceCoefficient:
        length = self.length_m if length_m is None else length_m
        if self.h_mode == H_FIXED:
            return FaceCoefficient(self.h_fixed, float("nan"), float("nan"), length,
                                   "entered", False)
        if self.h_mode == H_FORCED:
            return forced_h(self.air_speed, t_surface_c, t_ambient_c, length, self.p_ratio)
        return natural_h(self.kind, t_surface_c, t_ambient_c, length, self.p_ratio)

    def _solved_h(self, area: np.ndarray, total: float, weighted: np.ndarray | None = None
                  ) -> tuple[FaceCoefficient, np.ndarray]:
        """The product for the mean is also the nodal conductance before unit conversion."""
        h = np.asarray(self.solved_h, dtype=np.float64)
        ha = np.multiply(h, area, out=weighted)
        mean = float(ha.sum() / total) if total > 0 else float(h.mean())
        return (FaceCoefficient(mean, float("nan"), float("nan"), self.length_m,
                                "solved air (area mean)", False), h)

    def h_nodes(self, t_mean_c: float, t_ambient_c: float, area: np.ndarray
                ) -> tuple[FaceCoefficient, np.ndarray | float]:
        """``(the face's coefficient, per node or one value)``: the solved
        air's when given, the local coefficient along the flow when the face
        has one, else the face's mean."""
        if self.solved_h is not None:
            return self._solved_h(area, float(area.sum()))
        if self.h_mode == H_FORCED and (self.local_x_mm is not None
                                        or self.h_factor is not None):
            if self.local_x_mm is not None:
                h = forced_h_local(self.air_speed, self.local_x_mm, t_mean_c, t_ambient_c,
                                   self.p_ratio)
                name = "local flat plate along the flow (Incropera eq. 7.23 / 7.36)"
            else:
                h = np.full(len(area), self.h_conv(t_mean_c, t_ambient_c).h)
                name = self.h_conv(t_mean_c, t_ambient_c).correlation
            if self.h_factor is not None:
                h = h * self.h_factor
                name += ", wakes behind tall parts"
            tot = float(area.sum())
            mean = float((h * area).sum() / tot) if tot > 0 else float(h.mean())
            return (FaceCoefficient(mean, float("nan"), float("nan"), self.length_m,
                                    name + ", area mean", False), h)
        hc = self.h_conv(t_mean_c, t_ambient_c)
        return hc, hc.h


@dataclass
class AirStream:
    """Forced air over a face, warming as it goes. ``s_mm``: each node's
    distance along the flow; ``tube``: the streamline (a strip along the
    flow) it is in; ``cap_w_k``: each strip's ``m_dot c_p`` (W/K).
    ``mix_mm``: sideways mixing between neighbouring strips, as a lateral
    diffusion length (a plume's spread grows as ``sqrt(2 mix_mm s)``; 0: none),
    across strips ``tube_w_mm`` wide."""
    s_mm: np.ndarray
    tube: np.ndarray
    cap_w_k: np.ndarray
    mix_mm: float = 0.0
    tube_w_mm: float = 1.0
    #: Slices along the flow at whose boundaries the strips mix.
    n_slices: int = 200

    def __post_init__(self) -> None:
        self._order = np.lexsort((self.tube, self.s_mm))

    def node_cap(self) -> np.ndarray:
        """Each node's strip capacity C (W/K)."""
        return self.cap_w_k[self.tube]

    def _mix(self, air: np.ndarray, ds_mm: float) -> None:
        """Mix the strips' air over *ds_mm* of flow, in place: lateral
        diffusion, ``dA/ds = mix A'' / w^2``, explicit in stable sub-steps,
        no flux through the outer strips' edges. Conserves sum C A when the
        strips' capacities are equal."""
        r = self.mix_mm * ds_mm / max(self.tube_w_mm, 1e-9) ** 2
        if r <= 0 or len(air) < 2:
            return
        steps = int(np.ceil(r / 0.25))
        k = r / steps
        for _ in range(steps):
            lap = np.zeros_like(air)
            lap[1:] += air[:-1] - air[1:]
            lap[:-1] += air[1:] - air[:-1]
            air += k * lap

    def march(self, g_w_k: np.ndarray, gt_w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(air in, air out)`` rise (K) at each node, marching down the
        flow with the temperatures held: node i exchanges ``g_w_k[i]`` W/K
        with its strip's air at a rise of ``gt_w[i] / g_w_k[i]`` (several
        things at one node weighted by their g), ``C (out - in) = g (T -
        out)``, so ``out = (C in + g T) / (C + g)``. Implicit: stable for any
        g / C, and the air gains exactly what the nodes give it at their air
        temperature (each node's air is the air leaving it). With mixing, the
        strips exchange heat at each slice boundary."""
        order = self._order
        to = self.tube[order].tolist()
        so = self.s_mm[order]
        g = g_w_k[order].tolist()
        gt = gt_w[order].tolist()
        cap = self.cap_w_k.tolist()
        state = np.zeros(len(cap))
        a_in = [0.0] * len(order)
        a_out = [0.0] * len(order)
        mixing = self.mix_mm > 0
        if mixing:
            s0, s1 = float(so[0]), float(so[-1])
            step = max((s1 - s0) / self.n_slices, 1e-9)
            bounds = so.tolist()
            next_cut = s0 + step
        air = state.tolist()
        for i, k in enumerate(to):
            if mixing and bounds[i] >= next_cut:
                state[:] = air
                n_cut = int((bounds[i] - next_cut) // step) + 1
                self._mix(state, n_cut * step)
                air = state.tolist()
                next_cut += n_cut * step
            a = air[k]
            a_in[i] = a
            c = cap[k]
            a = (c * a + gt[i]) / (c + g[i])
            air[k] = a
            a_out[i] = a
        res_in, res_out = np.empty(len(order)), np.empty(len(order))
        res_in[order] = a_in
        res_out[order] = a_out
        return res_in, res_out


@dataclass
class SinkNode:
    """A heatsink as one isothermal node.

    ``attach``: ``"case"`` (the case or body node of part ``designator``,
    else ``board_nodes`` when it has none) or ``"board"`` (``board_nodes``
    with ``board_weights``, on stack layer ``layer``). ``air(t_sink, t_air,
    t_surround)`` gives ``(g_conv, g_rad, r_series, how)``: its conductance to
    the air (W/K) and a resistance in series before it (the base, C/W);
    ``link(g_air)`` the interface and spreading resistance (C/W) to what it
    is attached to. ``air_node``: the mesh node whose air it sits in."""
    designator: str
    layer: int
    air: Callable[[float, float, float], tuple[float, float, float, str]]
    link: Callable[[float], float]
    attach: str = "case"
    board_nodes: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    board_weights: np.ndarray = field(default_factory=lambda: np.zeros(0))
    air_node: int = 0
    label: str = ""
    air_nodes: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    air_weights: np.ndarray = field(default_factory=lambda: np.zeros(0))
    #: Further parts the same sink sits on (a shared sink), each with its
    #: own interface and attachment.
    extra_links: list[SinkLink] = field(default_factory=list)
    #: Solved air (fyta.cfd.coupling): the sink's convection conductance to
    #: its local air (W/K, the fins resolved, taken at the node's one
    #: temperature) and that air's rise over the ambient (K); None: its own
    #: model's and the air at its node.
    solved_g: float | None = None
    solved_air_rise: float | None = None
    #: The interface's resistance alone (C/W) to the first part; and, with
    #: solved air's conducting sink (its base and fins cells of the grid,
    #: which carry the spreading), whether the link is that alone.
    interface_r: float | None = None
    solved_conducting: bool = False

    def all_links(self) -> list[SinkLink]:
        return [SinkLink(self.designator, self.link, self.attach, self.board_nodes,
                         self.board_weights, self.interface_r), *self.extra_links]


@dataclass
class SinkLink:
    """One part a heatsink is joined to: its case or body node (``attach``
    "case") or the board under it (``board_nodes`` / ``board_weights``),
    through ``link(g_air)`` C/W."""
    designator: str
    link: Callable[[float], float]
    attach: str = "case"
    board_nodes: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    board_weights: np.ndarray = field(default_factory=lambda: np.zeros(0))
    #: The interface's resistance alone (C/W), for a conducting solved sink.
    interface_r: float | None = None


@dataclass
class ContactNodes:
    """A chassis contact: nodes of stack layer ``layer`` with their covered
    area (mm^2), joined with ``h`` W/(m^2 K) to a chassis at ``t_c`` (None:
    the ambient)."""
    name: str
    layer: int
    nodes: np.ndarray
    area_mm2: np.ndarray
    h: float
    t_c: float | None = None


@dataclass
class SinkResult:
    designator: str
    t_c: float
    #: Heat through it to the air (W).
    heat_w: float
    t_air_c: float
    #: Its effective sink-to-air resistance, (T_sink - T_air) / heat, C/W
    #: (radiation included, to the surroundings).
    theta_sa: float | None
    how: str
    #: What it was joined to: "case", "body" or "board" (the first part's).
    attached: str
    #: The heat each part it sits on gave it (W), by designator.
    per_part: dict[str, float] = field(default_factory=dict)


@dataclass
class Barrel:
    """A plated barrel at mesh node ``node`` joining stack layers
    ``top`` .. ``bottom`` (inclusive). ``area_mm2`` is the copper
    cross-section that conducts as it does: its plated wall, plus whatever
    fills its bore scaled by that fill's conductivity over copper's
    (:mod:`fyta.thermal.barrels`).

    ``nodes`` / ``weights`` (summing to 1), when given, spread its joint
    with each layer over its drilled hole, where its wall meets the copper,
    instead of the one node at its centre: a sheet joined at a single node
    is a point contact, whose spreading resistance grows without limit as
    the mesh is refined (logarithmically), so the answer would depend on
    the mesh."""
    node: int
    top: int
    bottom: int
    area_mm2: float
    label: str = ""
    nodes: np.ndarray | None = None
    weights: np.ndarray | None = None

    def spread(self) -> tuple[np.ndarray, np.ndarray]:
        """``(nodes, weights)`` its joint with a layer goes through."""
        if self.nodes is not None and self.weights is not None and len(self.nodes):
            return np.asarray(self.nodes), np.asarray(self.weights)
        return np.array([self.node]), np.array([1.0])


@dataclass
class CoinBlock:
    """A copper coin on the mesh (:mod:`fyta.coins`): what it changes in the
    layers' sheets and between them.

    ``tris`` / ``share``: the triangles it covers and each one's share
    inside its outline (0..1, its side-wall band included); ``sheet``: each
    spanned layer's in-plane conductance per square (W/K) where it is the
    coin's metal (``layers``, their stack indices; None: every layer).
    ``band`` / ``band_sheet``: a press-fit coin's side-wall band, each of
    ``tris``' share in it and each spanned layer's conductance per square
    there (None: a bonded coin). ``nodes`` / ``node_area_mm2``: the coin's
    area lumped onto the mesh's nodes; ``g_gap`` (L - 1,): the conductance
    per area (W/(m^2 K)) it adds between layers l and l + 1 (0 outside its
    span)."""
    name: str
    tris: np.ndarray
    share: np.ndarray
    sheet: np.ndarray
    nodes: np.ndarray
    node_area_mm2: np.ndarray
    g_gap: np.ndarray
    band: np.ndarray | None = None
    band_sheet: np.ndarray | None = None
    k: float = 0.0
    layers: np.ndarray | None = None

    def rows(self, n_layers: int) -> np.ndarray:
        """The stack indices of the layers it spans."""
        return np.arange(n_layers) if self.layers is None else np.asarray(self.layers)

    def in_gap(self, li: int) -> bool:
        """Whether it spans the laminate between layers li and li + 1."""
        rows = self.rows(len(self.g_gap) + 1)
        return bool(np.isin(li, rows) and np.isin(li + 1, rows))

    def joins(self, li: int) -> np.ndarray:
        """Each of :attr:`nodes`' conductance (W/K) between layers li, li + 1."""
        if li >= len(self.g_gap):
            return np.zeros(len(self.nodes))
        return self.node_area_mm2 * 1e-6 * float(self.g_gap[li])


@dataclass
class PartThermal:
    """A part's heat input and thermal model.

    ``nodes`` / ``weights``: the mesh nodes under its pads on stack layer
    ``layer`` and their share (sum 1). With ``theta_jb`` and ``theta_jc``
    set the part is a two-resistor model; otherwise its power goes into those
    nodes directly. ``case_area_mm2`` is the case top's area (for the 2R
    model's case-to-air route)."""
    designator: str
    power_w: float
    layer: int
    nodes: np.ndarray
    weights: np.ndarray
    theta_jb: float | None = None
    theta_jc: float | None = None
    case_area_mm2: float = 0.0
    case_emissivity: float = 0.9
    #: Mesh nodes under the part's body and pads (its footprint), for its
    #: heat routes.
    footprint_nodes: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    #: How the junction reaches the board: through all its pads by theta_JB
    #: (:data:`BOARD_PATH_PADS`) or through its exposed pad by theta_JC
    #: bottom (:data:`BOARD_PATH_EP`; ``theta_jb`` then holds that value).
    board_path: str = "pads"
    #: Mesh nodes and their shares (sum 1) of the board reference of psi_JB
    #: (JESD51-8's thermocouple): the lead's pad at the middle of the
    #: package's longest side (``ref_on`` "pad"), or the board there just
    #: outside the body ("board"). Empty: off the board.
    ref_nodes: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    ref_weights: np.ndarray = field(default_factory=lambda: np.zeros(0))
    ref_on: str = ""

    #: A part without a two-resistor model: its pads tied to a node of its
    #: own by this resistance in all (K/W), shared by their weights, and its
    #: power put in at that node (:data:`PAD_TIE_K_PER_W`). None: its power
    #: goes straight into those nodes by their weights.
    pad_tie_k_per_w: float | None = None

    @property
    def two_resistor(self) -> bool:
        return self.theta_jb is not None and self.theta_jc is not None

    @property
    def tied(self) -> bool:
        return not self.two_resistor and self.pad_tie_k_per_w is not None


#: The fallback tie (K/W, in all) between a part with no package model and its
#: pads. Every part conducts between its own pads (a die and its bumps, a
#: resistor's alumina, an inductor's core), so its heat leaves by the pads the
#: copper can take it from, not a fixed share through each. 1 K/W is well under
#: the board's spreading resistance under a part (tens of K/W), so the pads run
#: close to one temperature, and no stiffer than a typical exposed pad's
#: theta_JC(bottom), so the solve is no harder. Not a measured value: a package
#: model (theta_JC and theta_JB) replaces it.
PAD_TIE_K_PER_W = 1.0


@dataclass
class PartBody:
    """A part's 3D body as one isothermal node.

    ``layer``: the stack layer it sits on; ``top_area_mm2`` / ``side_area_mm2``
    / ``bottom_area_mm2`` the areas open to the air (the bottom only when the
    body stands clear of the board); ``height_mm`` the side's height (its
    convection length); ``perimeter_mm`` the top's perimeter (0: a square's).
    ``shade_nodes`` / ``shade_area_mm2``: the mounting layer's nodes under
    the body and their shaded area, joined to the body across ``gap_mm``
    (0: not joined). ``source`` says where the shape came from."""
    designator: str
    layer: int
    top_area_mm2: float
    side_area_mm2: float = 0.0
    height_mm: float = 0.0
    perimeter_mm: float = 0.0
    bottom_area_mm2: float = 0.0
    gap_mm: float = 0.0
    shade_nodes: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    shade_area_mm2: np.ndarray = field(default_factory=lambda: np.zeros(0))
    emissivity: float = 0.9
    source: str = ""
    #: The mesh node whose air it sits in (-1: the ambient's), and the
    #: nodes under it with their shares, over which it gives its heat to a
    #: warming stream (empty: all at ``air_node``).
    air_node: int = -1
    air_nodes: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    air_weights: np.ndarray = field(default_factory=lambda: np.zeros(0))
    #: Solved air (fyta.cfd.coupling): the body's convection conductance to
    #: its local air (W/K) and that air's rise over the ambient (K); None:
    #: the correlations and the air at its node.
    solved_g: float | None = None
    solved_air_rise: float | None = None
    #: Forced air: where the body runs along the flow, from the board's
    #: leading edge (mm, its upstream and downstream ends); None: not known
    #: (its own lengths are used).
    flow_s_mm: tuple[float, float] | None = None
    #: Solved air (fyta.cfd.coupling): what the body sees by radiation
    #: (deg C, through the air grid from its top); None: its face's
    #: surroundings.
    solved_t_sur: float | None = None


@dataclass
class FixedRegion:
    """Nodes of stack layer ``layer`` held at ``t_c`` (a heatsink or chassis
    contact)."""
    name: str
    layer: int
    nodes: np.ndarray
    t_c: float


@dataclass
class PartResult:
    designator: str
    power_w: float
    t_junction_c: float
    t_case_c: float | None
    t_board_c: float
    to_board_w: float
    to_case_w: float
    #: The body's temperature (its case node), and the heat reaching it from
    #: the board across the gap under it (W).
    t_body_c: float | None = None
    gap_w: float = 0.0
    #: Its heatsink's temperature and the heat through it (W).
    t_sink_c: float | None = None
    sink_w: float = 0.0
    #: The board at the package's edge (:attr:`PartThermal.ref_nodes`), the
    #: reference of psi_JB; None where the part has none.
    t_board_edge_c: float | None = None

    @property
    def psi_jt(self) -> float | None:
        """Junction-to-top characterisation parameter (JESD51-2A), as
        mounted: (Tj - T case top) / the part's whole power, C/W. Only a
        two-resistor part has a junction and a case to take it from."""
        if self.t_case_c is None or self.power_w <= 0:
            return None
        return (self.t_junction_c - self.t_case_c) / self.power_w

    @property
    def psi_jb(self) -> float | None:
        """Junction-to-board characterisation parameter (JESD51-2A /
        JESD51-8), as mounted: (Tj - the board at the package's edge) / the
        part's whole power, C/W."""
        if self.t_case_c is None or self.t_board_edge_c is None or self.power_w <= 0:
            return None
        return (self.t_junction_c - self.t_board_edge_c) / self.power_w


@dataclass
class ThermalResult:
    """Steady-state temperatures and heat routes.

    ``t_nodes[l]`` is layer ``l``'s node temperatures (deg C)."""
    t_nodes: np.ndarray
    ambient_c: float
    parts: dict[str, PartResult]
    routes_w: dict[str, float]
    face_h: dict[str, FaceCoefficient]
    face_h_rad_mean: dict[str, float]
    iterations: int
    converged: bool
    power_in_w: float
    balance_error_w: float
    solve_s: float
    method: str
    info: dict = field(default_factory=dict)
    #: Every body's temperature (deg C), powered or not, by designator.
    bodies_c: dict[str, float] = field(default_factory=dict)
    #: Every heatsink, by its part's designator.
    sinks: dict[str, SinkResult] = field(default_factory=dict)
    #: Each part with a heatsink on it: ``(the sink's designator, the heat
    #: the part gives it in W, "case" / "body" / "board")``.
    sink_parts: dict[str, tuple[str, float, str]] = field(default_factory=dict)
    #: The convection coefficient at each node of each face (W/(m^2 K); 0
    #: where the face is covered).
    h_nodes: dict[str, np.ndarray] = field(default_factory=dict)
    #: The local air temperature over each face ("top", "bottom"), per
    #: node (deg C), where the air warms along the flow.
    air_c: dict[str, np.ndarray] = field(default_factory=dict)
    #: The radiation surroundings' temperature (deg C).
    surround_c: float | None = None
    #: What each face radiated to (deg C), by "top" / "bottom".
    surround_faces_c: dict[str, float] = field(default_factory=dict)
    #: The sun absorbed by the board, its parts' tops (W).
    sun_w: float = 0.0
    #: The hidden laminate sheets' temperatures (deg C): for each gap
    #: between layer l and l + 1, its sheets top to bottom (often none).
    t_hidden: list[list[np.ndarray]] = field(default_factory=list)
    #: The heat each chassis contact takes out (W), by its name; the
    #: ``routes_w`` entries "chassis contacts" and "fixed regions" split up.
    contacts_w: dict[str, float] = field(default_factory=dict)
    #: What each add-on with unknowns of its own reported (:class:`Extra`),
    #: by its ``name`` (the chassis solids: :mod:`fyta.chassis.thermal`).
    extras: dict[str, Any] = field(default_factory=dict)

    @property
    def t_max_c(self) -> float:
        temps = [float(self.t_nodes.max())] if self.t_nodes.size else []
        temps += [p.t_junction_c for p in self.parts.values()]
        temps += [s.t_c for s in self.sinks.values()]
        return max(temps) if temps else self.ambient_c


class Extra(Protocol):
    """An add-on with unknowns of its own after the board's, the parts',
    the heatsinks' and the hidden sheets' (the chassis solids). The model
    gives it its first unknown (``base``) on every call.

    * :meth:`size`: how many unknowns;
    * :meth:`conduction`: its temperature-independent couplings, among its
      own unknowns and to the model's (``rows, cols, vals`` of a symmetric
      matrix, each coupling given both ways);
    * :meth:`add_heat`: its heat input into ``q``;
    * :meth:`iterate`: each iteration, its exchange with the air and the
      surroundings at the current rises: conductances onto ``diag`` and
      conductance x reference rise onto ``extra`` (the right-hand side);
      with a box (``box``: the convection and radiation accumulators), what
      faces the box's inside goes onto ``diag`` with no right-hand side and
      onto the accumulators, which join it to the box's nodes;
    * ``box_nodes`` (optional): ``(air unknown, radiation unknown, vent
      conductance W/K)`` when the add-on is the board's box, else None;
    * :meth:`report`: after the solve, ``(heat routes W, what to keep)``:
      the routes join the board's (they must add up to its heat to the air
      so the balance holds), the rest goes to ``ThermalResult.extras``."""

    name: str

    def size(self, model: ThermalModel) -> int: ...

    def conduction(self, model: ThermalModel, base: int
                   ) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]: ...

    def add_heat(self, model: ThermalModel, base: int, q: np.ndarray) -> None: ...

    def iterate(self, model: ThermalModel, base: int, rise: np.ndarray, ambient_c: float,
                t_sur: float, diag: np.ndarray, extra: np.ndarray,
                box: tuple[np.ndarray, np.ndarray] | None = None) -> None: ...

    def report(self, model: ThermalModel, base: int, rise: np.ndarray, ambient_c: float,
               t_sur: float) -> tuple[dict[str, float], Any]: ...


#: Anderson acceleration of the coefficient iteration: how many earlier
#: steps it mixes (0: off; :class:`_Anderson`).
ANDERSON_DEPTH = 3
#: ... from after this many first steps: the step away from the starting
#: guess is not one of the pattern the rest settle into, and mixing it in
#: cost a million-unknown board with a 390 deg C part an iteration (6 for
#: 5) once radiation was linearised by its tangent; twelve other boards
#: took the same number either way, and one more when two were left out.
ANDERSON_SKIP = 1


class _Anderson:
    """Anderson acceleration (Walker and Ni, "Anderson acceleration for
    fixed-point iterations", SIAM J. Numer. Anal. 49, 2011, type II) of the
    coefficient iteration ``x -> G(x)``: the next iterate is the
    combination of the last few ``G`` values whose step ``G(x) - x`` is
    smallest in the least-squares sense. The iteration's fixed point and
    its stopping test are unchanged (a plain step's size); only the path to
    it is shorter: the coefficients lag the temperatures by a nearly
    constant factor each step (about 0.16 in still air), which is what it
    removes. It starts again from a plain step whenever the step grows."""

    def __init__(self, depth: int) -> None:
        self.depth = depth
        self._g: list[np.ndarray] = []
        self._f: list[np.ndarray] = []
        self._last = np.inf
        self.restarts = 0

    def next(self, x: np.ndarray, g: np.ndarray) -> np.ndarray:
        f = g - x
        size = float(np.max(np.abs(f))) if len(f) else 0.0
        if size > self._last:
            self._g.clear()
            self._f.clear()
            self.restarts += 1
        self._last = size
        self._g.append(g.copy())
        self._f.append(f)
        if len(self._f) > self.depth + 1:
            self._g.pop(0)
            self._f.pop(0)
        if len(self._f) < 2:
            return g
        d_f = [b - a for a, b in zip(self._f[:-1], self._f[1:], strict=True)]
        # The least-squares mix from the few columns' inner products (a 3 x 3
        # problem at most) rather than through the million-row matrix.
        gram = np.array([[float(a @ b) for b in d_f] for a in d_f])
        rhs = np.array([float(a @ f) for a in d_f])
        gamma, *_ = np.linalg.lstsq(gram, rhs, rcond=1e-12)
        out = g.copy()
        for k, gk in enumerate(gamma):
            out -= gk * (self._g[k + 1] - self._g[k])
        return out


#: Radiation linearised by its tangent, 4 eps sigma T^3, rather than its
#: secant, eps sigma (T + T_s)(T^2 + T_s^2): Newton's step for the radiation
#: terms. Both are exact at the converged temperatures; the secant lags
#: behind the answer wherever a surface runs far hotter than its
#: surroundings (over twice the tangent's slope short at 390 deg C).
NEWTON_RADIATION = True


def _rad_tangent_ratio(t_c, t_sur_c):
    """Radiation's tangent over its secant at surface temperature *t_c*
    (deg C, scalar or array) and surroundings *t_sur_c* (one, or each
    node's: solved air's view factors)."""
    t = np.asarray(t_c, dtype=np.float64) + KELVIN
    ts = np.asarray(t_sur_c, dtype=np.float64) + KELVIN
    return 4.0 * t ** 3 / ((t + ts) * (t * t + ts * ts))


#: Start the coefficient iteration from a uniform first guess at the rise
#: (:meth:`ThermalModel._start_rise`) rather than from the ambient, on a
#: board with no add-ons (a chassis) and nothing held at a temperature.
START_GUESS = True
#: ... capped at this (K): a guess, not a result.
START_GUESS_MAX_K = 200.0


#: The coefficient iteration factorises its matrix on this many first
#: iterations (one when it starts from the guess above, whose coefficients
#: are already close), then reuses the last factorisation as the
#: preconditioner of a conjugate-gradient solve
#: (:meth:`ThermalModel._solve_step`) ...
FACTOR_ITERATIONS = 2
FACTOR_ITERATIONS_GUESSED = 1
#: ... and factorises again after a CG solve that needed more than this many
#: back-substitutions (the factorisation has grown stale). A count, not the
#: times measured, so the same model always takes the same path to the same
#: answer: a factorisation costs about 9 back-substitutions at 0.4 million
#: unknowns and 20 at a million, and a CG solve on a fresh one takes 1 to 3.
#: A solve that, at the rate of its first few steps, would need over twice
#: as many stops there and factorises at once (a kept factorisation far
#: from this matrix, :data:`KEEP_FACTOR`).
REFACTOR_CG_STEPS = 8
#: The correlations' heat transfer coefficients are a poor approximation
#: to those of the adjacent cells. On the first exchange with solved air
#: redo the numbers on the existing reordering, then reuse that factor.
#: The PCG residual and temperature tests stay the same. A forced wake can
#: amplify even a tiny change in iterate (see docs/perf-fem.md), which
#: moves the exchange a run stops on and not the answer it settles to.
REFACTOR_AIR = True
#: When two successive changes in the converged board are nearly aligned,
#: extrapolate a starting guess for the next full board solve.
PREDICT_AIR = True
#: Refresh a preconditioner which needs several corrections per step.
REFRESH_AIR = True
#: For larger boards, the coupled run already has Numba loaded. Reuse
#: its worker threads for the sparse products and the PCG updates.
FAST_EXCHANGE = True
EXCHANGE_ROWS = 100_000
#: The conjugate-gradient solve aims at this share of the tolerance on the
#: largest rise ...
CG_TOL_SHARE = 1e-3
#: ... and stops at a relative residual no looser than this.
CG_RTOL_MAX = 1e-8
#: An iteration that is not the last stops its conjugate-gradient solve
#: once the residual is this share of what it started at (0: every solve to
#: the tolerance above). The start is the last iterate, so its residual is
#: how far the coefficients still are from settled: a solve much tighter
#: than that is spent on an answer the next iteration replaces. The
#: iteration that passes the stopping test is then solved on to the full
#: tolerance and tested again (:meth:`ThermalModel.solve`), so the answer
#: reported is as exact a solution of its system as before; one expected to
#: pass it, from how the last two steps shrank, is solved to it outright.
#: At 0.01 thirteen boards (0.4 to 1.4 million unknowns, still and forced
#: air, boxed, with a chassis) took the iterations they take at 0.001, with
#: 13 back-substitutions where 15 were on the largest.
CG_FORCING = 1e-2


#: Keep a solve's factorisation for the next solve in the same process
#: (:func:`_keep`): a run after editing a power or a condition has the same
#: mesh and couplings, so the same matrix but for its coefficients, and the
#: last factorisation preconditions its conjugate-gradient solves from the
#: first iteration: no reordering and no factorisation (about half of a
#: million-unknown solve). A matrix with another pattern (another mesh,
#: other parts) releases it and starts afresh; one whose values have moved
#: far (another stackup) factorises again on the kept analysis, by the rule
#: above; one with the very values it was made from (the same model again)
#: is solved with it directly, as a first solve is, to the same bits. The
#: answer is each system's own solution either way.
KEEP_FACTOR = True
#: ... when it takes no more than this share of the memory free at the end
#: of the solve (it is 3 GB at a million unknowns), or this many MB where
#: the free memory cannot be read.
KEEP_FACTOR_SHARE = 0.25
KEEP_FACTOR_MB = 1024.0
#: On a small system the choice of ordering saves less than a millisecond.
SUPERLU_ORDER_ROWS = 4096
_KEPT: list[_Pardiso] = []
_KEPT_LOCK = threading.Lock()
#: One thread at a time finds a mesh's conduction pattern (:class:`_Structure`):
#: the solve waits for the one being found ahead of it, not finds its own.
_STRUCTURE_LOCK = threading.Lock()
_MODEL_STRUCTURE_LOCK = threading.Lock()


def _free_memory_mb() -> float | None:
    """The physical memory free now (MB), or None where it cannot be read."""
    import os
    import sys
    try:
        if sys.platform == "win32":
            import ctypes

            class _Status(ctypes.Structure):
                _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32),
                            ("total_phys", ctypes.c_uint64), ("avail_phys", ctypes.c_uint64),
                            ("total_page", ctypes.c_uint64), ("avail_page", ctypes.c_uint64),
                            ("total_virtual", ctypes.c_uint64),
                            ("avail_virtual", ctypes.c_uint64),
                            ("avail_extended", ctypes.c_uint64)]

            st = _Status()
            st.length = ctypes.sizeof(_Status)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return None
            return st.avail_phys / 2 ** 20
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2 ** 20
    except (OSError, ValueError, AttributeError):
        return None


def _take_kept() -> _Pardiso | None:
    """The kept factorisation, now the caller's to keep again or release."""
    with _KEPT_LOCK:
        return _KEPT.pop() if _KEPT else None


def _fits_factor(size_mb: float) -> bool:
    """The same memory bound for a retained direct solve on either backend."""
    free = _free_memory_mb()
    limit = KEEP_FACTOR_MB if free is None else KEEP_FACTOR_SHARE * free
    return 0 <= size_mb <= limit


def _keep(handle: _Pardiso) -> None:
    """Keep *handle*'s factorisation for the next solve, in place of the
    one kept; or release it, when keeping is off or it is too large
    (:data:`KEEP_FACTOR_SHARE`)."""
    if not (KEEP_FACTOR and handle.factorised and _fits_factor(handle.memory_mb)):
        handle.release()
        return
    with _KEPT_LOCK:
        old = _KEPT.pop() if _KEPT else None
        _KEPT.append(handle)
    if old is not None and old is not handle:
        old.release()


def release_kept() -> None:
    """Free CPU factors and card work kept for the next solve (a design closed)."""
    _board_cache.release()
    handle = _take_kept()
    if handle is not None:
        handle.release()


atexit.register(release_kept)


#: Keep the last conduction matrix made on a mesh with the mesh, for a
#: model on it with the same conduction
#: (:meth:`ThermalModel.conduction_matrix`).
REUSE_CONDUCTION = True


#: PARDISO's settings (1-based ``iparm`` numbers, as MKL's manual): MKL's
#: own defaults except the reordering, METIS on all cores (2 = 3), no
#: iterative refinement after each back-substitution (8 = 0), and the
#: improved two-level parallel factorisation (24 = 10). The refinement
#: doubled every solve's time for a residual already ~1e-10, and the
#: conjugate-gradient solve that reuses the factorisation refines its
#: answer anyway. Measured on a 1.4 million unknown board: factorise 5.0 s
#: either way, each solve 0.41 s -> 0.17 s. The two-level factorisation
#: (12 Dec 2026, 20-core hybrid CPU): numeric factorisation 0.65 -> 0.29 s
#: at 0.4 million unknowns, 0.92 -> 0.67 s at 1.4 million, the residual
#: unchanged (~1e-13); it also stopped the factorisation slowing down when
#: MKL takes the efficiency cores as well as the performance cores.
PARDISO_IPARM = {1: 1, 2: 3, 8: 0, 10: 8, 11: 0, 13: 0, 21: 1, 24: 10, 25: 0, 27: 0}


def _mkl_workers(ps) -> int | None:
    """The local oneMKL worker limit, if the optional runtime exposes it."""
    library = getattr(ps, "libmkl", None)
    limit = getattr(library, "MKL_Get_Max_Threads", None)
    if limit is None:
        limit = getattr(library, "mkl_get_max_threads", None)
    return int(limit()) if limit is not None else None


def _packed_upper(indptr, indices, workers):
    """Try the compiled one-based CSR packing on large board matrices."""
    if not (100_000 <= len(indices) <= 50_000_000) or indices.dtype != np.int32:
        return None
    from fyta.thermal._native import board_setup, indices as native_indices
    pack = getattr(board_setup(), "upper_triangle", None)
    if pack is not None:
        try:
            return pack(native_indices(indptr), native_indices(indices), min(workers or 1, 8))
        except (ValueError, TypeError, MemoryError):
            # Unsupported index width, row order or diagonal. The normal
            # path below will either pack this matrix or report the error.
            pass
    return None


class _Pardiso:
    """One PARDISO handle for a whole coefficient iteration, for an SPD
    matrix given whole (its upper triangle is what PARDISO reads).

    The reordering and symbolic analysis (phase 11, about half of a
    factorisation) depend only on where the matrix's nonzeros are, which
    the iteration does not change: it is done once, and each new matrix
    with the same pattern is factorised numerically only (phase 22). The
    1-based index arrays PARDISO wants are made once per pattern, not on
    every back-substitution as pypardiso's own ``solve`` does."""

    def __init__(self, first_diag: np.ndarray | None = None) -> None:
        self.ps = _new_pardiso(2)
        self._workers: int | None = None
        # _Ahead can supply diagonal positions for its first analysis.
        # Never use them when reanalysing a different pattern.
        self._first_diag = first_diag
        self._indptr: np.ndarray | None = None
        self._indices: np.ndarray | None = None
        self._ia = self._ja = None
        self._data: np.ndarray | None = None
        #: Which of the whole matrix's entries are its upper triangle's.
        self._upper = np.zeros(0, dtype=np.int64)
        self.n = 0
        self.analyses = 0
        self.factorisations = 0
        self.pattern: object | None = None
        #: Whether it holds a numeric factorisation now.
        self.factorised = False
        #: The retained numbers came from the air grid, not the correlations.
        self.from_air = False
        self.factor_token: object | None = None

    def __del__(self) -> None:
        # MKL's memory is not Python's: a handle dropped on an error path
        # would leave its factorisation (GBs) allocated. Not while Python is
        # shutting down (the process's memory goes with it).
        try:
            import sys
            if sys.is_finalizing():
                return
            self.release()
        except Exception:  # noqa: BLE001 - nothing to do about it here
            pass

    def same_workers(self) -> bool:
        """The two-level factors can give a wrong answer without reporting
        an error when oneMKL's thread limit changes after analysis."""
        return self._workers == _mkl_workers(self.ps)

    def matches(self, a: sp.csr_matrix) -> bool:
        """Whether *a* (sorted indices) has the pattern analysed."""
        return (self._indptr is not None and self._indices is not None
                and a.shape[0] == self.n and len(a.indices) == len(self._indices)
                and np.array_equal(a.indptr, self._indptr)
                and np.array_equal(a.indices, self._indices))

    def made_from(self, a: sp.csr_matrix) -> bool:
        """Whether the factorisation held is of *a* (which has the pattern
        analysed, :meth:`matches`), value for value."""
        return (self.factorised and self._data is not None
                # The first entry is a surface diagonal. A changed value
                # saves gathering the entire upper triangle just to reject
                # it. A match still has to pass the full comparison.
                and (not len(self._upper) or a.data[self._upper[0]] == self._data[0])
                and np.array_equal(a.data[self._upper], self._data))

    @property
    def memory_mb(self) -> float:
        """What the factorisation holds (MB; MKL's ``iparm(17)``)."""
        return float(self.ps.iparm[16]) / 1024.0

    def _call(self, phase: int, b: np.ndarray | None = None) -> np.ndarray:
        import ctypes
        ps = self.ps
        assert self._ia is not None and self._ja is not None and self._data is not None
        if b is None:
            b = np.zeros(self.n)
        b = np.ascontiguousarray(b, dtype=np.float64)
        # Phase 33 writes every element of its separate output vector.
        x = np.empty_like(b) if phase == 33 else np.zeros_like(b)
        err = ctypes.c_int32(0)
        i32 = ctypes.POINTER(ctypes.c_int32)
        f64 = ctypes.POINTER(ctypes.c_double)
        ps._mkl_pardiso(ps.pt.ctypes.data_as(ctypes.POINTER(ps._pt_type[0])),
                        ctypes.byref(ctypes.c_int32(1)), ctypes.byref(ctypes.c_int32(1)),
                        ctypes.byref(ctypes.c_int32(ps.mtype)),
                        ctypes.byref(ctypes.c_int32(phase)),
                        ctypes.byref(ctypes.c_int32(self.n)),
                        self._data.ctypes.data_as(f64), self._ia.ctypes.data_as(i32),
                        self._ja.ctypes.data_as(i32), ps.perm.ctypes.data_as(i32),
                        ctypes.byref(ctypes.c_int32(1)), ps.iparm.ctypes.data_as(i32),
                        ctypes.byref(ctypes.c_int32(0)), b.ctypes.data_as(f64),
                        x.ctypes.data_as(f64), ctypes.byref(err))
        if err.value != 0:
            from pypardiso.pardiso_wrapper import PyPardisoError
            raise PyPardisoError(err.value)
        return x

    def has_pattern(self, indptr: np.ndarray, indices: np.ndarray) -> bool:
        """Whether this is the pattern analysed (sorted indices)."""
        return (self._indptr is not None and self._indices is not None
                and len(indptr) == self.n + 1 and len(indices) == len(self._indices)
                and np.array_equal(indptr, self._indptr)
                and np.array_equal(indices, self._indices))

    def analyse(self, indptr: np.ndarray, indices: np.ndarray,
                data: np.ndarray | None = None) -> None:
        """Phase 11 for a whole matrix's pattern (sorted indices), its
        values (*data*) perhaps still to come: the reordering reads only
        where the entries are (no scaling or matching: ``iparm`` 11 and 13
        are 0), so :meth:`factorize` of a matrix with this pattern goes
        straight to the numbers."""
        if self._indptr is not None:
            self.release()
        self.pattern = None
        n = len(indptr) - 1
        diag, self._first_diag = self._first_diag, None
        self._workers = _mkl_workers(self.ps)
        packed = _packed_upper(indptr, indices, self._workers)
        if packed is not None:
            self._upper, self._ia, self._ja = packed
        elif diag is not None and n and len(indices) < 2**31 - 1:
            # In a sorted row the upper triangle starts at its diagonal.
            # In the whole array its entries are contiguous except for a
            # jump over each row's lower entries. Accumulate those jumps
            # directly to avoid an array of row numbers for the whole mesh.
            ia = np.empty(n + 1, dtype=np.int32)
            ia[0] = 1
            ia[1:] = indptr[1:] - diag
            np.cumsum(ia, dtype=np.int32, out=ia)
            upper = np.ones(ia[-1] - 1, dtype=np.int32)
            upper[ia[:-1] - 1] = 1 + diag - indptr[:-1]
            upper[0] -= 1
            np.cumsum(upper, dtype=np.int32, out=upper)
            self._upper, self._ia = upper, ia
        else:
            row = np.repeat(np.arange(n), np.diff(indptr))
            self._upper = np.nonzero(indices >= row)[0]
            counts = np.bincount(row[self._upper], minlength=n)
            if not counts.all():
                raise ValueError("singular matrix: an empty row")
            self._ia = np.concatenate(([1], 1 + np.cumsum(counts))).astype(np.int32)
        self.n = n
        self._indptr, self._indices = indptr.copy(), indices.copy()
        self._data = np.zeros(len(self._upper)) if data is None else data[self._upper]
        if packed is None:
            self._ja = indices[self._upper].astype(np.int32, copy=False)
            self._ja += 1
        self._call(11)
        self.analyses += 1

    def factorize(self, a: sp.csr_matrix) -> None:
        self.pattern = None
        self.from_air = False
        self.factor_token = None
        if not a.has_sorted_indices:
            a.sort_indices()
        if self.same_workers() and self.matches(a):
            # The upper triangle's entries are where they were last time.
            self._data = a.data[self._upper]
        else:
            self.analyse(a.indptr, a.indices, a.data)
        self.factorised = False
        self._call(22)
        self.factorisations += 1
        self.factorised = True

    def solve(self, b) -> np.ndarray:
        return self._call(33, np.asarray(b, dtype=np.float64))

    def release(self) -> None:
        """Phase -1, all of this handle's memory: phase 0 frees only the
        factor and leaves the ordering and symbolic analysis."""
        if self._indptr is None:
            return
        self._indptr = self._indices = None
        self.factorised = False
        self.pattern = None
        self.from_air = False
        self.factor_token = None
        self._call(-1)


def _hint_mkl_rt() -> None:
    """Point pypardiso at MKL's runtime before it is first imported: its
    import makes a solver of its own, which (with ``PYPARDISO_MKL_RT``
    unset) globs the whole Python install for the library, 0.17 s each
    time. Where the ``mkl`` wheel puts it is checked directly; elsewhere
    (a frozen build) pypardiso's own search runs as before."""
    import os
    import sys
    if os.environ.get("PYPARDISO_MKL_RT"):
        return
    from pathlib import Path
    for d in (Path(sys.prefix) / "Library" / "bin", Path(sys.prefix) / "lib"):
        try:
            found = sorted(d.glob("*mkl_rt*.dll" if sys.platform == "win32" else "libmkl_rt.so*"),
                           key=lambda p: len(p.name))
        except OSError:
            continue
        if found:
            os.environ["PYPARDISO_MKL_RT"] = str(found[0])
            return


def _new_pardiso(mtype: int):
    """A ``pypardiso`` solver with :data:`PARDISO_IPARM`. pypardiso looks for
    MKL's runtime on every construction and on Windows globs the whole Python
    install for it (about 0.35 s); the first one found goes into
    ``PYPARDISO_MKL_RT``, which it reads first (as FYPA's
    ``pdnsolver.fem.new_pardiso_solver``)."""
    import os

    _hint_mkl_rt()
    import pypardiso
    ps = pypardiso.PyPardisoSolver(mtype=mtype)
    if not os.environ.get("PYPARDISO_MKL_RT"):
        name = getattr(getattr(ps, "libmkl", None), "_name", None)
        if name:
            os.environ["PYPARDISO_MKL_RT"] = str(name)
    for k, v in PARDISO_IPARM.items():
        ps.set_iparm(k, v)
    return ps


class _SheetPattern:
    """The sparse pattern a sheet's triangles make (the mesh's, the same for
    every sheet), with where each triangle's entries go in it: a sheet's
    matrix is then its values summed into place (:meth:`values`), and the
    sheets stack down a matrix's diagonal without sorting (:meth:`stack`)."""

    def __init__(self, rows: np.ndarray, cols: np.ndarray, nn: int) -> None:
        self.nn = nn
        self._inv, self.indices, self.rows = _pattern_of(rows, cols, nn)
        self.row_counts = np.bincount(self.rows, minlength=nn)

    @staticmethod
    def _by_rows(rows: np.ndarray, cols: np.ndarray, nn: int
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """``(place of each entry, columns, rows)`` of the pattern: the
        entries dealt out to their rows and sorted within each (scipy's
        kernels), not all sorted together (5x the time at a million
        triangles). None when those kernels are not to be had."""
        try:
            import importlib
            tools = importlib.import_module("scipy.sparse._sparsetools")
            to_csr, sort_rows = tools.coo_tocsr, tools.csr_sort_indices
        except (ImportError, AttributeError):
            return None
        count = len(rows)
        small = np.int32 if max(nn, count) < 2**31 else np.int64
        indptr = np.zeros(nn + 1, dtype=small)
        indices = np.empty(count, dtype=small)
        entry = np.empty(count, dtype=small)
        try:
            to_csr(nn, nn, count, rows, cols, np.arange(count, dtype=small),
                   indptr, indices, entry)
            sort_rows(nn, indptr, indices, entry)
        except (TypeError, ValueError):
            return None
        row = np.repeat(np.arange(nn, dtype=small), np.diff(indptr))
        first = np.ones(count, dtype=bool)
        first[1:] = (indices[1:] != indices[:-1]) | (row[1:] != row[:-1])
        inv = np.empty(count, dtype=np.int64)
        inv[entry] = np.cumsum(first, dtype=small) - 1
        return inv, indices[first], row[first]

    def values(self, entries: np.ndarray) -> np.ndarray:
        """A sheet's values in the pattern's order, from its triangles'
        entries (in the order of the rows and columns given)."""
        return np.bincount(self._inv, weights=entries.ravel(), minlength=len(self.indices))

    def boundary_edges(self) -> np.ndarray:
        """The mesh's boundary edges, sorted by the smaller then larger
        endpoint. Each triangle supplies one of each directed edge in
        its local matrix. A boundary edge therefore occurs just once in
        the sorted pattern's upper triangle."""
        counts = np.bincount(self._inv, minlength=len(self.indices))
        edge = (self.rows < self.indices) & (counts == 1)
        return np.column_stack((self.rows[edge], self.indices[edge]))

    def stack(self, blocks: list[tuple[int, np.ndarray]], n: int) -> sp.csr_matrix:
        """The n x n matrix with each ``(first unknown, values)`` sheet on
        its diagonal (the sheets do not overlap)."""
        blocks = sorted(blocks, key=lambda b: b[0])
        counts = np.zeros(n, dtype=np.int64)
        for start, _v in blocks:
            counts[start:start + self.nn] = self.row_counts
        indptr = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(counts, out=indptr[1:])
        if blocks:
            indices = np.concatenate([np.add(self.indices, start, dtype=np.int64)
                                      for start, _v in blocks])
            data = np.concatenate([v for _s, v in blocks])
        else:
            indices, data = np.zeros(0, dtype=np.int64), np.zeros(0)
        out = sp.csr_matrix((data, indices, indptr), shape=(n, n))
        out.has_sorted_indices = True
        return out


def _pattern_of(rows: np.ndarray, cols: np.ndarray, n: int
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(place of each entry, columns, rows)`` of the pattern the entries
    at ``(rows, cols)`` of an n x n matrix make, in row then column order
    (an entry given twice has one place)."""
    # Most boards fit the row numbers, column numbers and entry positions
    # in 32 bits. Keep the temporary sort buffers at that width.
    small = np.int32 if max(n, rows.size) < 2**31 else np.int64
    rows = np.ascontiguousarray(rows, dtype=small).ravel()
    cols = np.ascontiguousarray(cols, dtype=small).ravel()
    found = _SheetPattern._by_rows(rows, cols, n)
    if found is None:
        key = np.multiply(rows, n, dtype=np.int64) + cols
        uniq, inv = np.unique(key, return_inverse=True)
        found = (inv.ravel(), uniq % n, uniq // n)
    return found


def _locate(indptr: np.ndarray, indices: np.ndarray, rows: np.ndarray, cols: np.ndarray
            ) -> tuple[np.ndarray, np.ndarray]:
    """The places in a sorted CSR pattern of the entries at ``(rows, cols)``,
    or where they would be inserted. Each row is bisected, all at once."""
    if not len(indices):
        return np.zeros(len(rows), dtype=np.int64), np.zeros(len(rows), dtype=bool)
    lo = indptr[rows].astype(np.int64)
    end = indptr[rows + 1].astype(np.int64)
    hi = end
    last = len(indices) - 1
    while True:
        open_ = lo < hi
        if not open_.any():
            break
        mid = (lo + hi) // 2
        less = indices[np.minimum(mid, last)] < cols
        lo = np.where(open_ & less, mid + 1, lo)
        hi = np.where(open_ & ~less, mid, hi)
    found = (lo < end) & (indices[np.minimum(lo, last)] == cols)
    return lo, found


def _insert(indptr: np.ndarray, indices: np.ndarray, rows: np.ndarray, cols: np.ndarray
            ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The sorted pattern ``(indptr, indices)`` with the entries at ``(rows,
    cols)`` (each once, in row then column order) put in where it had none:
    ``(indptr, indices, where each of them is now, moved)``, an entry that
    was at ``p`` being at ``p + moved[p]``."""
    n = len(indptr) - 1
    lo, found = _locate(indptr, indices, rows, cols)
    new = np.nonzero(~found)[0]
    before = lo[new]                        # ascending, so the order holds
    if len(new):
        grown = np.zeros(n + 1, dtype=np.int64)
        np.add.at(grown, rows[new] + 1, 1)
        np.cumsum(grown, out=grown)
        indptr = indptr + grown
        out = np.insert(indices, before, cols[new])
    else:
        out = indices
    # Each entry moves by at most the number of new entries.
    small = np.int32 if len(new) < 2**31 else np.int64
    moved = np.zeros(len(indices) + 1, dtype=small)
    if len(new):
        np.add.at(moved, before, 1)
        np.cumsum(moved, dtype=small, out=moved)
    at = np.empty(len(cols), dtype=np.int64)
    at[found] = lo[found] + moved[lo[found]]
    at[new] = before + np.arange(len(new))
    return indptr, out, at, moved


class _Base:
    """The pattern of a board's sheets and the laminate between them, with
    a diagonal on every row: what a mesh and a stack alone decide (no part,
    barrel or heatsink), so it is found as soon as the mesh is triangulated
    (:func:`start_structure`), while the parts are still being placed.

    Numbered compactly: the copper layers' sheets, then the hidden sheets
    (``inner[l]`` of them between layers l and l + 1), each a full set of
    mesh nodes. A model's own numbering puts its single unknowns between
    the two (:class:`_Structure`)."""

    def __init__(self, sheet: _SheetPattern, n_layers: int, inner: tuple[int, ...]) -> None:
        nn = sheet.nn
        self.nn, self.n_layers, self.inner = nn, n_layers, tuple(inner)
        n_sheets = n_layers + sum(inner)
        n = self.n = n_sheets * nn
        # A laminate link joins corresponding nodes of two sheets. Its
        # column therefore comes before *all* the row's in-plane columns,
        # or after them. Store the sheet pairs and their original order.
        links: list[list[tuple[int, int]]] = [[] for _ in range(n_sheets)]
        at, pairs = n_layers, 0
        for li in range(n_layers - 1):
            n_here = inner[li] if li < len(inner) else 0
            chain = [li, *range(at, at + n_here), li + 1]
            at += n_here
            for a, b in zip(chain[:-1], chain[1:], strict=True):
                links[a].append((b, pairs))
                links[b].append((a, pairs + 1))
                pairs += 2

        # Start with a single sorted sheet, including a diagonal even for
        # an isolated node with no triangles.
        m = len(sheet.indices)
        diag = np.flatnonzero(sheet.rows == sheet.indices)
        missing = np.ones(nn, dtype=bool)
        missing[sheet.rows[diag]] = False
        counts = sheet.row_counts + missing
        ptr = np.zeros(nn + 1, dtype=np.int64)
        np.cumsum(counts, out=ptr[1:])
        width = int(ptr[-1])
        nnz = width * n_sheets + pairs * nn
        small = np.int32 if nnz < 2**31 else np.int64
        if len(diag) == nn:
            place = np.arange(m, dtype=small)
        else:
            below = sheet.rows[sheet.indices < sheet.rows]
            diag = ptr[:-1] + np.bincount(below, minlength=nn)
            present = np.ones(width, dtype=bool)
            present[diag[missing]] = False
            place = np.flatnonzero(present).astype(small)
        self.indptr = np.empty(n + 1, dtype=np.int64)
        self.indices = np.empty(nnz, dtype=small)
        self.sheet_at = np.empty(m * n_sheets, dtype=small)
        self.link_at = np.empty(pairs * nn, dtype=small)
        self.diag_at = np.empty(n, dtype=small)
        start = 0
        nodes = np.arange(nn, dtype=small)
        cols = sheet.indices.astype(small, copy=False)
        rows = sheet.rows.astype(small, copy=False)
        offsets: dict[int, np.ndarray] = {}
        for k, neighbours in enumerate(links):
            # Each row gains the same number of columns. This gives the
            # positions in sorted order without merging two sparse matrices.
            count = len(neighbours)
            before = sum(dest < k for dest, _ in neighbours)
            block = slice(k * nn, (k + 1) * nn)
            shift = start + count * nodes
            self.indptr[block] = ptr[:-1] + shift
            self.diag_at[block] = diag + shift + before
            local = self.sheet_at[k * m:(k + 1) * m]
            if count not in offsets:
                offsets[count] = place + count * rows
            np.add(offsets[count], start + before, out=local)
            self.indices[local] = cols + k * nn
            if width != m:
                self.indices[self.diag_at[block]] = nodes + k * nn
            for j, (dest, pair) in enumerate(sorted(neighbours)):
                pos = self.indptr[block] + j
                if dest > k:
                    pos += counts
                self.indices[pos] = nodes + dest * nn
                self.link_at[pair * nn:(pair + 1) * nn] = pos
            start += width + count * nn
        self.indptr[n] = nnz


class _Structure:
    """Where a model's conduction matrix's entries are: the board's own
    pattern (:class:`_Base`) in the model's numbering (its *single*
    unknowns, parts' and bodies' and heatsinks', between the copper layers'
    and the hidden sheets'; *extra* more at the end, the add-ons'), with
    the entries at ``(rows, cols)`` put in (barrels, parts' resistors, the
    add-ons' conduction), and where each value goes in it (:meth:`matrix`
    writes them straight into place).

    The pattern does not depend on the values: an entry that comes to zero
    is stored (two right-angled triangles across an edge, as a lattice of
    refinement points makes). So it is known before the values are, and
    PARDISO's reordering can start while they are still being worked out
    (:class:`_Ahead`)."""

    def __init__(self, base: _Base, single: int, extra: int, rows: np.ndarray,
                 cols: np.ndarray) -> None:
        nb = base.n_layers * base.nn
        n = self.n = base.n + single + extra
        p0 = int(base.indptr[nb])           # the hidden sheets' entries start here
        count = len(base.indices)
        # The single unknowns' rows go in after the copper layers', a
        # diagonal each. Only the hidden sheets' columns move up.
        small = np.int32 if count + single + extra + len(rows) < 2**31 else np.int64
        if single or extra:
            indices = np.empty(count + single + extra, dtype=small)
            indices[:p0] = base.indices[:p0]
            indices[p0:p0 + single] = nb + np.arange(single)
            indices[p0 + single:count + single] = base.indices[p0:]
            indices[count + single:] = base.n + single + np.arange(extra)
            if single and nb < base.n:
                for block in (indices[:p0], indices[p0 + single:count + single]):
                    np.add(block, single, out=block, where=block >= nb)
            indptr = np.concatenate((base.indptr[:nb + 1], p0 + 1 + np.arange(single),
                                     base.indptr[nb + 1:] + single,
                                     count + single + 1 + np.arange(extra)))
        else:
            indptr, indices = base.indptr, base.indices
        diag_at = np.concatenate((base.diag_at[:nb].astype(np.int64), p0 + np.arange(single),
                                  base.diag_at[nb:].astype(np.int64) + single,
                                  count + single + np.arange(extra)))
        # The entries joining single unknowns: found where the pattern has
        # them (a barrel between two layers with no hidden sheet between is
        # the laminate's entry too), put in where not.
        place, idx_u, row_u = _pattern_of(rows, cols, n)
        indptr, indices, at, moved = _insert(indptr, indices, row_u, idx_u)
        self.indptr, self.indices = indptr, indices
        self.nnz = len(indices)
        # The sheets' places are in order. Those past the single unknowns'
        # rows move up together. Keep the maps compact throughout the shift.
        sheet_at = base.sheet_at.astype(small)
        link_at = base.link_at.astype(small)
        if single and nb < base.n:
            sheet_at[np.searchsorted(sheet_at, p0):] += single
            np.add(link_at, single, out=link_at, where=link_at >= p0)
        if self.nnz > count + single + extra:
            sheet_at += moved[sheet_at]
            link_at += moved[link_at]
            diag_at += moved[diag_at]
        self.sheet_at = sheet_at
        self.loose_at = np.concatenate((link_at, at[place].astype(small)))
        self.diag_at = diag_at

    def matrix(self, sheets: list[np.ndarray], loose: np.ndarray, diag: np.ndarray
               ) -> sp.csr_matrix:
        """The matrix of the stacked sheets' values (in the mesh pattern's
        order, the sheets by their first unknown), the loose entries' (the
        laminate's, two a node for each pair of sheets joined, then those
        given with their rows and columns; summed where two share a place)
        and *diag* more on the diagonal."""
        data = (np.bincount(self.loose_at, weights=loose, minlength=self.nnz)
                if len(loose) else np.zeros(self.nnz))
        # Each sheet has its own places. Scatter them one at a time to
        # avoid both a concatenated copy and a gather of the whole stack.
        if sheets:
            for at, values in zip(self.sheet_at.reshape(len(sheets), -1), sheets, strict=True):
                data[at] += values
        data[self.diag_at] += diag
        out = sp.csr_matrix((data, self.indices, self.indptr), shape=(self.n, self.n))
        out.has_sorted_indices = True
        return out


def _sheet_pattern(mesh: ThermalMesh) -> _SheetPattern:
    """The mesh's own pattern, kept with it."""
    sheet = mesh._cache.get("sheet_pattern")
    if sheet is None:
        small = np.int32 if max(mesh.n_nodes, 9 * len(mesh.tris)) < 2**31 else np.int64
        tris = mesh.tris.astype(small, copy=False)
        sheet = mesh._cache["sheet_pattern"] = _SheetPattern(
            np.repeat(tris, 3, axis=1).ravel(), np.tile(tris, (1, 3)).ravel(),
            mesh.n_nodes)
    return sheet


def _base(mesh: ThermalMesh, n_layers: int, inner: tuple[int, ...]) -> _Base:
    """The board's own pattern on *mesh* for this stack, kept with the mesh
    (one thread at a time: a second waits for the first's)."""
    key = (n_layers, tuple(inner))
    with _STRUCTURE_LOCK:
        hit = mesh._cache.get("base")
        if hit is None or hit[0] != key:
            hit = mesh._cache["base"] = (key, _Base(_sheet_pattern(mesh), n_layers, tuple(inner)))
        return hit[1]


def start_structure(mesh: ThermalMesh, n_layers: int, inner_sheets: list[int]) -> None:
    """Find the board's own conduction pattern on *mesh* on a thread, for
    the model about to be built on it (the build calls this as soon as the
    mesh is triangulated: nothing else is needed for it)."""
    if not ANALYSE_AHEAD:
        return
    inner = tuple(int(k) for k in inner_sheets[:max(n_layers - 1, 0)])
    inner += (0,) * (max(n_layers - 1, 0) - len(inner))

    def run() -> None:
        try:
            _base(mesh, n_layers, inner)
        except Exception:  # noqa: BLE001 - the solve then finds it itself
            log.debug("No conduction pattern found ahead", exc_info=True)
    threading.Thread(target=run, name="fyta-structure", daemon=True).start()


#: Matrices with at least this many rows are multiplied by a vector on
#: threads, a block of rows each (:func:`_parallel_matvec`).
PARALLEL_MATVEC_ROWS = 200_000
#: Sum the unchanged matrix on the host during a likely final card solve.
OVERLAP_BALANCE_ROWS = 200_000
_MATVEC_POOL = None
_EMPTY = np.empty(0)


def _matrix_workers():
    """Shared CPU workers for reading independent rows or summing a matrix."""
    import os
    from concurrent.futures import ThreadPoolExecutor

    global _MATVEC_POOL
    workers = min(max((os.cpu_count() or 1) - 1, 1), 12)
    if _MATVEC_POOL is None:
        _MATVEC_POOL = ThreadPoolExecutor(workers, thread_name_prefix="fyta-matvec")
    return _MATVEC_POOL, workers


def _balance_sum(values: np.ndarray, size: int) -> float | None:
    """NumPy's buffer size can affect rounding. If a caller changed
    its local setting, leave the sum on that thread."""
    return float(values.sum()) if np.getbufsize() == size else None


class _CompiledProduct:
    """Sparse product and residual buffers that can be reused independently.
    PCG keeps the residual in place while forming the next product."""

    def __init__(self, a, kernels, product, residual) -> None:
        self.a, self.kernels = a, kernels
        self.product, self.residual = product, residual
        self.laminate: Callable | None = None
        self._x = self._rhs = None
        for buf in (product, residual):
            if buf is not None and (buf.shape != (a.shape[0],) or buf.dtype != np.float64
                                    or not buf.flags.carray or np.may_share_memory(buf, a.data)):
                raise ValueError("Invalid matrix product buffer")
        if product is not None and residual is not None and np.may_share_memory(product, residual):
            raise ValueError("Overlapping matrix product buffers")

    def __call__(self, x, rhs=_EMPTY):
        a = self.a
        original = x
        self._x = self._rhs = None
        x = np.ascontiguousarray(x, dtype=np.float64).ravel()
        if len(x) != a.shape[1] or len(rhs) not in (0, a.shape[0]):
            raise ValueError("Sparse matrix and vector sizes disagree")
        out = self.residual if len(rhs) else self.product
        if out is None:
            out = np.empty(a.shape[0])
        elif np.may_share_memory(x, out) or np.may_share_memory(rhs, out):
            raise ValueError("Invalid matrix product buffer")
        if (self.laminate is not None and x.flags.aligned
                and (not len(rhs) or (rhs.dtype == np.float64 and rhs.flags.carray))):
            self.laminate(a.data, x, out, rhs)
        else:
            self.kernels.matvec(a.indptr, a.indices, a.data, x, out, rhs)
        if out is self.residual:
            self._x, self._rhs = original, rhs
        return out

    def checked_copy(self, x: np.ndarray) -> np.ndarray:
        """An accepted start needs independent storage. Its last residual
        describes the copy too, until the next product overwrites it."""
        out = x.copy()
        if self._x is x:
            self._x = out
        return out

    def checked_balance(self, a, b, x) -> float | None:
        """Consume the card's just-checked host residual for this equation.
        Keep only its scalar heat imbalance before the scratch is reused."""
        if self._x is x and self._rhs is b and self.a is a and self.residual is not None:
            self._x = self._rhs = None
            return float(self.residual.sum())
        return None


def _parallel_matvec(a: sp.csr_matrix, kernels=None, *, buffer: np.ndarray | None = None,
                     residual: np.ndarray | None = None):
    """``(a @ x)`` on threads for a large CSR matrix: each thread multiplies
    a block of its rows (scipy's kernel lets go of the GIL), the same sums
    in the same order as one thread, 4x faster at a million unknowns. A
    small matrix gets its own ``a @ x``. Each compiled product overwrites
    *buffer* when supplied. Each residual can reuse a separate array."""
    n = a.shape[0]
    if kernels is not None:
        return _CompiledProduct(a, kernels, buffer, residual)
    if n < PARALLEL_MATVEC_ROWS:
        return lambda x: a @ x
    pool, workers = _matrix_workers()
    if workers < 2:
        return lambda x: a @ x
    try:
        import importlib
        csr_matvec = importlib.import_module("scipy.sparse._sparsetools").csr_matvec
    except (ImportError, AttributeError):
        return lambda x: a @ x
    cuts = np.linspace(0, n, workers + 1).astype(np.int64)
    blocks = []
    for i in range(workers):
        s, e = int(cuts[i]), int(cuts[i + 1])
        p0, p1 = int(a.indptr[s]), int(a.indptr[e])
        # Slices of a's own arrays (views), its row pointers rebased.
        blocks.append((s, e, a.indptr[s:e + 1] - a.indptr[s], a.indices[p0:p1], a.data[p0:p1]))
    n_col = a.shape[1]

    def matvec(x):
        x = np.ascontiguousarray(x, dtype=np.float64).ravel()
        out = np.zeros(n)

        def one(block):
            s, e, ptr, idx, val = block
            csr_matvec(e - s, n_col, ptr, idx, val, x, out[s:e])
        list(pool.map(one, blocks))
        return out
    return matvec


def _with_diagonal(k: sp.csr_matrix) -> sp.csr_matrix:
    """*k* (sorted indices) with an explicit zero on every diagonal it has
    no entry for (an unknown with no conduction of its own: a body
    standing clear of the board, a box's air), inserted in place."""
    if not k.has_sorted_indices:
        k.sort_indices()
    n = k.shape[0]
    row = np.repeat(np.arange(n), np.diff(k.indptr))
    has = np.zeros(n, dtype=bool)
    has[row[k.indices == row]] = True
    missing = np.nonzero(~has)[0]
    if not len(missing):
        return k
    at = np.array([k.indptr[r] + np.searchsorted(k.indices[k.indptr[r]:k.indptr[r + 1]], r)
                   for r in missing], dtype=np.int64)
    indices = np.insert(k.indices, at, missing)
    data = np.insert(k.data, at, 0.0)
    step = np.zeros(n + 1, dtype=np.int64)
    step[missing + 1] = 1
    indptr = k.indptr + np.cumsum(step)
    out = sp.csr_matrix((data, indices, indptr), shape=k.shape)
    out.has_sorted_indices = True
    return out


def _diagonal_positions(k: sp.csr_matrix) -> np.ndarray | None:
    """Where each row's diagonal entry is in ``k.data`` (sorted indices),
    or None when some row has none stored."""
    if not k.has_sorted_indices:
        k.sort_indices()
    n = k.shape[0]
    row = np.repeat(np.arange(n), np.diff(k.indptr))
    pos = np.nonzero(k.indices == row)[0]
    return pos if len(pos) == n else None


def _add_diagonal(k: sp.csr_matrix, pos: np.ndarray | None, diag: np.ndarray
                  ) -> sp.csr_matrix:
    """``k + diag(diag)`` as a new matrix with *k*'s pattern: the values
    added in place of a copy at *pos* (:func:`_diagonal_positions`), where a
    sparse sum would merge the two patterns every time."""
    if pos is None:
        return (k + sp.diags(diag)).tocsr()
    data = k.data.copy()
    data[pos] += diag
    out = sp.csr_matrix((data, k.indices, k.indptr), shape=k.shape)
    out.has_sorted_indices = True
    return out


def _coupled_pattern(indptr: np.ndarray, indices: np.ndarray, diagonal: np.ndarray,
                     more: sp.csr_matrix):
    """Merge the sorted couplings into a conduction pattern. Return its
    row pointers, columns and diagonal positions, where to add the
    couplings and, if it grew, a mask for the original entries."""
    row, col = more.tocoo(copy=False).row, more.indices
    lo, found = _locate(indptr, indices, row, col)
    new = np.flatnonzero(~found)
    if not len(new):
        return indptr, indices, diagonal, lo, None
    # Entries arrive in row then column order. Every earlier insertion
    # contributes exactly one to the shift.
    at = lo + np.cumsum(~found)
    at[new] -= 1
    slots = at[new]
    size = len(indices) + len(slots)
    keep = np.ones(size, dtype=bool)
    keep[slots] = False
    out = np.empty(size, dtype=indices.dtype)
    out[keep], out[slots] = indices, col[new]
    # A diagonal moves by all previous rows' new entries, plus this
    # row's new entries below the diagonal. Knowing these positions
    # also saves expanding every row number for the solver's ordering.
    grew = np.zeros_like(indptr)
    rr = row[new]
    np.add.at(grew, rr + 1, 1)
    np.cumsum(grew, out=grew)
    diag = diagonal + grew[:-1]
    np.add.at(diag, rr[col[new] < rr], 1)
    return indptr + grew, out, diag, at, keep


class _Merged:
    """The conduction matrix with an iteration's coefficients on its
    diagonal and its changing couplings (air, gaps, heatsinks) added, in
    one pattern found once: the couplings join the same unknowns every
    iteration, so after the first only values are written, where a sparse
    sum would merge the two patterns (the whole matrix) each time. Couplings
    with another pattern than the last (none seen) find the pattern again.
    Each matrix returned shares its values with the next: it is read
    (factorised, multiplied) before the next is asked for."""

    def __init__(self, k: sp.csr_matrix, k_diag: np.ndarray | None, kernels=None,
                 film_rows: int | None = None) -> None:
        self.k = k
        self.k_diag = k_diag
        self.kernels = kernels
        self.film_rows = k.shape[0] if k_diag is None or film_rows is None else film_rows
        if not 0 <= self.film_rows <= k.shape[0]:
            raise ValueError("Film rows outside the sparse pattern")
        self._base_diag = (k.data[k_diag[:self.film_rows]] if k_diag is not None
                           else np.zeros(0))
        self._more: tuple[np.ndarray, np.ndarray] | None = None
        self._indptr = self._indices = None
        self._base_at = np.zeros(0)
        self.pattern: object | None = None
        self._diag = self._at = np.zeros(0, dtype=np.int64)
        self._data = np.zeros(0)
        self._is_plain = False
        self._laminate_pattern: object | None = None
        self._laminate: Callable | None = None

    def laminate_product(self, model, a):
        """The prefix can change on every iteration. Check the suffix
        once for each pattern, including after an inserted coupling."""
        if self._laminate_pattern is not self.pattern:
            self._laminate_pattern = self.pattern
            self._laminate = None
            if self.pattern is not None and self.kernels is not None:
                self._laminate = self.kernels.laminate_plan(model, self, a)
        return self._laminate

    def _find(self, more: sp.csr_matrix) -> None:
        k = self.k
        assert self.k_diag is not None
        self._indptr, self._indices, diag, at, keep = _coupled_pattern(
            k.indptr, k.indices, self.k_diag, more)
        if keep is None:
            self._data = k.data.copy()
        else:
            self._data = np.zeros(len(keep), dtype=k.data.dtype)
            self._data[keep] = k.data
        self._diag = diag[:self.film_rows]
        self._at = at
        self._more = (more.indptr.copy(), more.indices.copy())
        self._base_at = self._data[at]
        self.pattern = object()
        self._is_plain = False

    def _plain(self) -> None:
        """No couplings: the conduction matrix's own pattern."""
        assert self.k_diag is not None
        self._indptr, self._indices = self.k.indptr, self.k.indices
        self._data, self._diag = self.k.data.copy(), self.k_diag[:self.film_rows]
        self._at = np.zeros(0, dtype=np.int64)
        self._more = None
        self._base_at = np.zeros(0)
        self.pattern = object()
        self._is_plain = True

    def matrix(self, diag: np.ndarray, more: sp.csr_matrix | None) -> sp.csr_matrix:
        """``k + diag(diag) + more``, with zero losses beyond the film rows."""
        if len(diag) != self.film_rows:
            raise ValueError("Film vector and sparse pattern disagree")
        if self.k_diag is None:
            a = _add_diagonal(self.k, self.k_diag, diag)
            return a if more is None else (a + more).tocsr()
        if more is None:
            if not self._is_plain:
                self._plain()
            values = np.zeros(0)
        else:
            if not more.has_sorted_indices:
                more.sort_indices()
            if (self._more is None or len(self._more[1]) != len(more.indices)
                    or not np.array_equal(self._more[0], more.indptr)
                    or not np.array_equal(self._more[1], more.indices)):
                self._find(more)
            values = more.data
        # Only these two sets of entries ever change. Restore the couplings
        # first, as some of them are themselves diagonal entries. This
        # needs no copy of the entire merged matrix to restore from.
        data = self._data
        data[self._at] = self._base_at
        if self.kernels is not None:
            self.kernels.diagonal(data, self._diag, self._base_diag, diag)
        else:
            data[self._diag] = self._base_diag + diag
        data[self._at] += values
        out = sp.csr_matrix((data, self._indices, self._indptr), shape=self.k.shape)
        out.has_sorted_indices = True
        return out


def _sum_sparse(mats: list, n: int) -> sp.csr_matrix | None:
    """The sum of the sparse matrices in *mats* (None skipped) as one
    matrix, from their entries together: one merge into the big matrix
    instead of one each."""
    mats = [m for m in mats if m is not None]
    if not mats:
        return None
    if len(mats) == 1:
        m = mats[0].tocsr()
        if not m.has_canonical_format:
            m = m.copy()
            m.sum_duplicates()
        return m
    mats = [m.tocoo() for m in mats]
    return sp.coo_matrix((np.concatenate([m.data for m in mats]),
                          (np.concatenate([m.row for m in mats]),
                           np.concatenate([m.col for m in mats]))), shape=(n, n)).tocsr()


def _residual(a: sp.csr_matrix, b: np.ndarray, x: np.ndarray,
              matvec: Callable | None, kernels) -> np.ndarray:
    if kernels is None:
        return b - (matvec(x) if matvec is not None else a @ x)
    if x.shape != (a.shape[1],) or b.shape != (a.shape[0],):
        raise ValueError("Sparse matrix and vector sizes disagree")
    if isinstance(matvec, _CompiledProduct) and matvec.a is a:
        return matvec(x, b)
    r = np.empty(len(b))
    kernels.matvec(a.indptr, a.indices, a.data, x, r, b)
    return r


def _pcg(a: sp.csr_matrix, b: np.ndarray, x0: np.ndarray, solve: Callable, rtol: float,
         forcing: float = 0.0, maxiter: int = 50, patience: int = 0,
         matvec: Callable | None = None, kernels=None) -> tuple[np.ndarray, int, bool, bool]:
    """Conjugate gradients on ``a x = b`` from *x0*, *solve* (a
    factorisation of a matrix near *a*) its preconditioner. Stops when the
    residual is under ``rtol |b|``, or, with *forcing*, under that share of
    the residual it started with if that is larger. With *patience*, gives
    up when, at the rate of its steps so far (four at least), it would need
    more than that many: the preconditioner is far from *a*.
    ``(x, back-substitutions, reached, tight)``: *reached* False when it ran
    out of steps, gave up or broke down, *tight* whether the answer meets
    ``rtol``."""
    mv = matvec if matvec is not None else (lambda v: a @ v)
    x = (np.asarray(x0, dtype=np.float64) if kernels is not None
         else np.array(x0, dtype=np.float64))
    r = _residual(a, b, x, mv, kernels)
    tight = rtol * float(np.linalg.norm(b))
    size = float(np.linalg.norm(r))
    stop = max(tight, forcing * size) if forcing > 0 else tight
    used = 0
    start = size
    if size <= stop:
        return x.copy() if kernels is not None else x, used, True, size <= tight
    z = np.asarray(solve(r))
    used += 1
    # PARDISO gives the caller a fresh vector on every solve.
    p = z if isinstance(getattr(solve, "__self__", None), _Pardiso) else z.copy()
    rz = float(r @ z)
    for _ in range(maxiter):
        ap = mv(p)
        pap = float(p @ ap)
        if not (pap > 0 and np.isfinite(pap) and np.isfinite(rz)):
            return x, used, False, False
        alpha = rz / pap
        if kernels is not None:
            # The first step writes its own answer straight from x0.
            # Following steps can update that answer in place.
            dest = np.empty_like(x) if used == 1 else x
            kernels.update(dest, x, p, r, ap, alpha)
            x = dest
        else:
            x += alpha * p
            r -= alpha * ap
        size = float(np.linalg.norm(r))
        if size <= stop:
            return x, used, True, size <= tight
        if patience > 0 and used >= 4:
            rate = (size / start) ** (1.0 / used)
            if rate >= 1 or used + np.log(stop / size) / np.log(rate) > patience:
                return x, used, False, False
        z = np.asarray(solve(r))
        used += 1
        rz_new = float(r @ z)
        if kernels is not None:
            kernels.direction(p, z, rz_new / rz)
        else:
            p *= rz_new / rz
            p += z
        rz = rz_new
    return x, used, False, False


def _close_balance(a: sp.csr_matrix, b: np.ndarray, x: np.ndarray,
                   matvec: Callable | None = None, kernels=None, *,
                   residual_sum: float | None = None, total: float | None = None) -> np.ndarray:
    """*x* moved by the one uniform shift that makes the residual of
    ``a x = b`` sum to nothing. The sum of the residual is the heat the
    answer leaves unaccounted for (conduction moves heat between the
    unknowns and drops out of it): what the routes add up to, less the
    power. The shift is that over the summed conductance to the
    surroundings, a billionth of a kelvin for a residual at the solve's
    tolerance, and is the best correction a uniform one can be (it can only
    bring the answer nearer the system's own, in the energy norm)."""
    if total is None:
        total = float(a.data.sum())
    if not (total > 0 and np.isfinite(total)):
        return x
    if residual_sum is None:
        residual_sum = float(_residual(a, b, x, matvec, kernels).sum())
    return x + residual_sum / total


def _solver(a: sp.csr_matrix, handle: _Pardiso | None = None, *, symmetric_order: bool = False):
    """``(solve(b), method, release, handle)`` for the SPD matrix *a*: MKL
    PARDISO when it is installed, as FYPA, else SuperLU. *handle*: the
    PARDISO handle of an earlier factorisation in the same solve, whose
    analysis is reused when *a* has its pattern (:class:`_Pardiso`)."""
    try:
        if handle is None:
            handle = _Pardiso()
        handle.factorize(a)
        return handle.solve, "pardiso", handle.release, handle
    except Exception:  # noqa: BLE001 - optional accelerator
        if handle is not None:
            try:
                handle.release()
            except Exception:  # noqa: BLE001
                pass
        import scipy.sparse.linalg as spla
        csc = a.tocsc()
        if symmetric_order and a.shape[0] >= SUPERLU_ORDER_ROWS:
            # Ordering the symmetric pattern can cut fill substantially.
            # SuperLU also needs its symmetric mode to preserve that order.
            # Keep its default pivot threshold and the usual fallback.
            try:
                lu = spla.splu(csc, permc_spec="MMD_AT_PLUS_A", options={"SymmetricMode": True})
                return lu.solve, "superlu", None, None
            except RuntimeError:
                pass
        f = spla.factorized(csc)
        return f, "superlu", None, None


#: Find a model's conduction pattern and start PARDISO's reordering of the
#: first matrix on a thread of their own (:class:`_Ahead`), while the build
#: finishes and the solve works out the matrix's values.
ANALYSE_AHEAD = True


class _Ahead:
    """A model's conduction pattern found (:class:`_Structure`), then the
    pattern of the first matrix its solve factorises reordered (PARDISO's
    phase 11, about a third of a first factorisation), on a thread of
    their own: neither needs a conductance, so both can run while the
    copper's shares are still being worked out and while the solve assembles
    the values, which then go straight to the numeric factorisation.

    Nothing is taken on trust: the solve uses the handle only for a matrix
    with exactly the pattern analysed (:meth:`_Pardiso.matches`; any other
    is analysed afresh, as without this), and the reordering reads no
    values, so the factorisation is the one the solve would have made
    itself, to the same bits. None is started while a factorisation of
    this many unknowns is kept (:func:`_ahead_wanted`): a repeat run most
    likely needs no reordering at all."""

    def __init__(self, model: ThermalModel) -> None:
        from concurrent.futures import Future
        self.model = model
        self.n = model.n_unknowns
        self._handle: Future = Future()
        self._done = False
        threading.Thread(target=self._run, name="fyta-ahead", daemon=True).start()

    def __reduce__(self):
        return (type(None), ())          # a thread's work: not for a file

    def _run(self) -> None:
        handle = None
        try:
            model = self.model
            st = model._structure()
            pattern = model._first_pattern(st)
            if pattern is not None:
                handle = _Pardiso(pattern[2])
                handle.analyse(pattern[0], pattern[1])
        except Exception:  # noqa: BLE001 - the solve then does it all itself
            log.debug("Nothing analysed ahead of the solve", exc_info=True)
            if handle is not None:
                try:
                    handle.release()
                except Exception:  # noqa: BLE001
                    pass
            handle = None
        self._handle.set_result(handle)

    def take(self) -> _Pardiso | None:
        """The handle with its analysis (waited for), the caller's to
        release; None when there is none, or it was taken or dropped."""
        if self._done:
            return None
        self._done = True
        return self._handle.result()

    def drop(self) -> None:
        """Not wanted: released when the thread has made it."""
        if self._done:
            return
        self._done = True

        def release(fut) -> None:
            handle = fut.result()
            if handle is not None:
                handle.release()
        self._handle.add_done_callback(release)


def _ahead_wanted(n: int) -> bool:
    """Whether to start on a solve of *n* unknowns ahead of it: not while
    a factorisation of as many is kept, which the solve most likely uses
    as it is (the model edited and run again)."""
    if not ANALYSE_AHEAD:
        return False
    with _KEPT_LOCK:
        return not (_KEPT and _KEPT[-1].n == n)


def _on_air(fn: str, obj, u: int, g: float) -> list[tuple[str, int, int, float]]:
    """A body's or heatsink's exchange with a warming stream, as ``(face,
    node, unknown, g)``: at its own node, or shared between the nodes it
    stands over."""
    if len(obj.air_nodes):
        return [(fn, int(k), u, g * float(w))
                for k, w in zip(obj.air_nodes, obj.air_weights, strict=True)]
    return [(fn, obj.air_node, u, g)]


class _GapPattern:
    """Sorted sparse places for the fixed body-to-board connections.

    SciPy sums duplicate entries in the order of the CSR row sort.
    Tag each entry with its input position and make the same stable
    row grouping, then let CSR perform the column sort once. Repeating
    that sum in input order can change a body's diagonal by a few ulps.
    """

    def __init__(self, rows: np.ndarray, cols: np.ndarray, n: int) -> None:
        order = np.argsort(rows, kind="stable")
        ptr = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(np.bincount(rows, minlength=n), out=ptr[1:])
        tags = sp.csr_matrix((order.astype(float), cols[order], ptr), shape=(n, n))
        tags.sort_indices()
        self.order = tags.data.astype(np.intp)
        grouped = rows[self.order]
        first = np.ones(len(cols), dtype=bool)
        first[1:] = ((grouped[1:] != grouped[:-1]) |
                     (tags.indices[1:] != tags.indices[:-1]))
        self.at = np.cumsum(first) - 1
        tags.sum_duplicates()
        self.out = tags

    def matrix(self, values: np.ndarray) -> sp.csr_matrix:
        self.out.data[:] = np.bincount(self.at, weights=values[self.order])
        return self.out


@dataclass
class _ExchangeReport:
    """The last board state needed only for the report, never for the air.

    The rises and coefficients are the ones used in the last solve.
    In particular the surface tangent still refers to that solve's
    coefficient temperatures. The change vector is workspace scratch, so
    finish or discard this report before beginning another board solve.
    """

    result: ThermalResult
    rise: np.ndarray
    moved: np.ndarray
    air: dict[str, np.ndarray]
    surroundings: dict[str, Any]
    conductance: dict[str, tuple[np.ndarray, np.ndarray]]
    tangent: dict[str, np.ndarray]

    def finish(self, work: _ExchangeWorkspace) -> None:
        start = time.perf_counter()
        model, result = work.model, self.result
        nn = model.mesh.n_nodes
        routes: dict[str, float] = {}
        for name, layer, area in (("top", 0, work.areas[0]),
                                  ("bottom", model.n_layers - 1, work.areas[1])):
            ids = slice(layer * nn, (layer + 1) * nn)
            r = self.rise[ids]
            gc, gr = self.conductance[name]
            result.h_nodes[name] = np.where(area > 0, gc / np.maximum(area * 1e-6, 1e-30), 0.0)
            routes[f"{name} convection"] = float((gc * (r - self.air[name])).sum())
            rr = self.surroundings[name]
            routes[f"{name} radiation"] = float((gr * (r - rr)).sum()
                                                + (self.tangent[name] * self.moved[ids]).sum())
        # Preserve the original order of the additions in the heat balance.
        result.routes_w = routes | result.routes_w
        result.balance_error_w = result.power_in_w - sum(result.routes_w.values())
        gap = model._gap_matrix(self.rise, result.ambient_c, work.bodies, work)
        if gap is not None:
            flow = gap @ self.rise
            for b, u in work.bodies:
                if (part := result.parts.get(b.designator)) is not None:
                    # Heat into the body across the gap is minus its row's flow.
                    part.gap_w = float(-flow[u]) if b.gap_mm > 0 and len(b.shade_nodes) else 0.0
        base = model._inner_base()
        for li in range(model.n_layers - 1):
            count = model.inner_sheets[li] if li < len(model.inner_sheets) else 0
            end = base + count * nn
            result.t_hidden.append(list((result.ambient_c + self.rise[base:end]).reshape(count, nn)))
            base = end
        result.solve_s += time.perf_counter() - start
        log.info("Thermal solve: %d unknowns, %d iteration(s), %.2f s (%s); "
                 "%.3g W in, balance error %.2g W", len(self.rise), result.iterations,
                 result.solve_s, result.method, result.power_in_w, result.balance_error_w)


class _ExchangeWorkspace:
    """Work shared by successive solves of one board during a coupled run.

    The mesh, heat sources, connections and shaded areas are fixed for
    these solves. The bodies and sinks here are references to the model's
    own objects so each exchange sees the new coefficients. This is local
    to the run, never attached to a model saved in the GUI or shared with
    another solve on the same mesh.
    """

    def __init__(self, model: ThermalModel, *, refactor: bool = False) -> None:
        self.model = model
        # A completed live air result can identify its retained factor
        # without owning it. A saved copy cannot match by identity.
        self.start_factor_token: object | None = None
        self.factor_token = object()
        self.refactor = refactor
        self.predict = refactor and PREDICT_AIR
        self.reuse_lu = refactor
        self.native_cube = refactor
        self.lu: tuple[object, Callable] | None = None
        self.exchanges_since_factor = self.slow_first_steps = 0
        self.step: np.ndarray | None = None
        self._spare_step: np.ndarray | None = None
        self.scale = 0.0
        self.sources = model.heat_vector()
        self.power_in = float(self.sources.sum())
        self.diag = np.empty_like(self.sources)
        self.extra = np.empty_like(self.sources)
        self.newton = np.empty_like(self.sources)
        self.areas = model.face_areas()
        self.area_totals = {"top": self.areas[0].sum(), "bottom": self.areas[1].sum()}
        self._face_work: dict[str, np.ndarray] = {}
        self.bodies = model.body_nodes()
        self.sinks = model.sink_nodes()
        self.edges = model._edge_nodes()
        self.merged: _Merged | None = None
        self.gap: _GapPattern | None = None
        self.defer_reports = False
        self._report: _ExchangeReport | None = None
        self.kernels: Any = None
        self.board_gpu: Any = None
        self.sun_w = 0.0
        if any(f.sun_w_m2 > 0 or f.body_sun_w_m2 > 0 for f in (model.top, model.bottom)):
            # Sunlight absorbed by the open faces and the tops of their
            # bodies. It is independent of the changing air conditions.
            sun = np.zeros_like(self.sources)
            nn = model.mesh.n_nodes
            last = model.n_layers - 1
            for layer, face, area in ((0, model.top, self.areas[0]),
                                      (last, model.bottom, self.areas[1])):
                if face.sun_w_m2 > 0:
                    sun[layer * nn:(layer + 1) * nn] += face.sun_w_m2 * area * 1e-6
            for b, u in self.bodies:
                face = model.bottom if b.layer == last else model.top
                if face.body_sun_w_m2 > 0:
                    sun[u] += face.body_sun_w_m2 * max(b.top_area_mm2, 0.0) * 1e-6
            self.sun_w = float(sun.sum())
            self.sources += sun

    def face_array(self, name: str) -> np.ndarray:
        """Coefficient scratch belongs to the current exchange. Any earlier
        report was finished or discarded before assembly started."""
        if name not in self._face_work:
            self._face_work[name] = np.empty(self.model.mesh.n_nodes)
        return self._face_work[name]

    def finish_report(self, result: ThermalResult) -> None:
        """Complete the latest board result without another solve.
        Only the coupled driver opts in. Direct solves report immediately."""
        if result.info.get("preview"):
            raise ValueError("A Draft preview requires a full board solve")
        if not result.info.get("report_pending"):
            return
        if self._report is None or self._report.result is not result:
            raise ValueError("Only the latest exchange can supply a board report")
        self._report.finish(self)
        self._report = None
        del result.info["report_pending"]

    def predicted_start(self, start: np.ndarray) -> np.ndarray:
        """The older change is free once its scale has been fitted."""
        if self.scale <= 0 or self.step is None:
            return start
        spare = self._spare_step
        if spare is None or np.may_share_memory(start, spare):
            spare = self._spare_step = np.empty_like(self.step)
        np.multiply(self.scale, self.step, out=spare)
        np.add(start, spare, out=spare)
        return spare

    def record_step(self, start: np.ndarray | None, answer: np.ndarray) -> None:
        """Fit the last board change as a multiple of the preceding one.
        Extrapolate by at most one such step, only along a steady trend.
        The next solve still has to pass both of its usual stopping tests."""
        # The coefficient iteration has finished with its predicted start.
        # Reuse that space to record the latest change, keeping the other
        # vector for the next prediction. Never overwrite a caller's array.
        prev, spare = self.step, self._spare_step
        if spare is not None and (np.may_share_memory(answer, spare)
                                  or (start is not None and np.may_share_memory(start, spare))):
            spare = None
        self.step = None if start is None else np.subtract(answer, start, out=spare)
        self._spare_step = prev
        self.scale = 0.0
        if prev is None or self.step is None:
            return
        dot = float(prev @ self.step)
        if dot <= 0:
            return
        length2 = float(prev @ prev)
        scale = 1.0 if dot >= length2 else dot / length2
        # The projection must account for at least 80% of the squared
        # change. Also reject a rapidly growing step through the cap.
        if scale * dot >= 0.8 * float(self.step @ self.step):
            self.scale = scale

    def keep_lu(self, factor: dict) -> None:
        """Reuse a SuperLU factor only within this one run. Estimate 32
        bytes per stored entry to allow for the values, indices, supernode
        storage and permutations. Skip solvers that cannot report a size."""
        if not KEEP_FACTOR or not self.reuse_lu or factor.get("lu_pattern") is None:
            return
        solve = factor["solve"]
        nnz = getattr(getattr(solve, "__self__", None), "nnz", 0)
        if nnz > 0 and _fits_factor(32.0 * nnz / 2**20):
            self.lu = (factor["lu_pattern"], solve)

    def first_correction(self, factor: dict) -> None:
        """A factor close to the current matrix needs one back substitution.
        After two first corrections in a row needing more, refresh it at
        the next exchange. Leave at least five exchanges between refreshes."""
        if factor.get("factorised") or factor.get("pardiso") is None:
            self.exchanges_since_factor = self.slow_first_steps = 0
            return
        self.exchanges_since_factor += 1
        self.slow_first_steps = self.slow_first_steps + 1 if factor.get("backsubs", 0) > 1 else 0
        if self.slow_first_steps >= 2 and self.exchanges_since_factor >= 4:
            self.refactor = True


@dataclass
class ThermalModel:
    mesh: ThermalMesh
    layers: list[SheetLayer]
    #: ``r_between[l]``: area resistance (m^2 K/W) between layer l and l+1.
    r_between: list[float]
    top: Face
    bottom: Face
    barrels: list[Barrel] = field(default_factory=list)
    parts: list[PartThermal] = field(default_factory=list)
    fixed: list[FixedRegion] = field(default_factory=list)
    #: Part bodies. A two-resistor part without one keeps a top-only case
    #: of ``case_area_mm2``.
    bodies: list[PartBody] = field(default_factory=list)
    #: Heatsinks, each an unknown after the bodies'.
    sinks: list[SinkNode] = field(default_factory=list)
    #: Chassis contacts with a contact resistance.
    contacts: list[ContactNodes] = field(default_factory=list)
    #: Copper coins: metal through the board's thickness.
    coins: list[CoinBlock] = field(default_factory=list)
    #: Extra heat per (layer, node), W (copper Joule heat later).
    node_heat_w: np.ndarray | None = None
    #: Per-triangle share (0..1) of the top / bottom face open to the air.
    top_open: np.ndarray | None = None
    bottom_open: np.ndarray | None = None
    k_copper_barrel: float = 390.0
    #: Board edges: each layer's share (mm) of the board's thickness at the
    #: outline (and its cut-outs), losing heat by convection and radiation;
    #: empty: adiabatic edges.
    edge_height_mm: list[float] = field(default_factory=list)
    #: The edges' natural-convection length (m): a vertical strip as tall as
    #: the board is thick when it lies flat, as the board is tall standing.
    edge_length_m: float = 1.6e-3
    #: Thick laminate: ``inner_sheets[l]`` hidden sheets between layer l and
    #: l + 1, evenly spaced through it, each carrying ``inner_kt[l]`` of the
    #: laminate's in-plane conductance (W/K per square). They are unknowns
    #: after the heatsinks', not layers: nothing outside the solve sees them.
    inner_sheets: list[int] = field(default_factory=list)
    inner_kt: list[float] = field(default_factory=list)
    #: Add-ons with unknowns of their own, after the hidden sheets'
    #: (:class:`Extra`: the chassis solids).
    extras: list[Any] = field(default_factory=list)
    _k: sp.csr_matrix | None = None

    # --- sizes -------------------------------------------------------------

    @property
    def n_layers(self) -> int:
        return len(self.layers)

    @property
    def n_board(self) -> int:
        return self.n_layers * self.mesh.n_nodes

    def two_r_parts(self) -> list[PartThermal]:
        return [p for p in self.parts if p.two_resistor]

    def body_nodes(self) -> list[tuple[PartBody, int]]:
        """Every body with its unknown: a two-resistor part's case node, or a
        node of its own after the parts' nodes. A two-resistor part without
        a body gets a top-only one from ``case_area_mm2``, not shading."""
        two_r = {p.designator: k for k, p in enumerate(self.two_r_parts())}
        given = set()
        out: list[tuple[PartBody, int]] = []
        free = self.n_board + 2 * len(two_r)
        for b in self.bodies:
            given.add(b.designator)
            k = two_r.get(b.designator)
            if k is not None:
                out.append((b, self.n_board + 2 * k + 1))
            else:
                out.append((b, free))
                free += 1
        for k, p in enumerate(self.two_r_parts()):
            if p.designator not in given:
                out.append((PartBody(p.designator, p.layer, top_area_mm2=p.case_area_mm2,
                                     emissivity=p.case_emissivity, source="case top"),
                            self.n_board + 2 * k + 1))
        return out

    def tied_parts(self) -> list[PartThermal]:
        return [p for p in self.parts if p.tied]

    def _tie_base(self) -> int:
        """The first tied part's node (after the bodies' own nodes)."""
        two_r = {p.designator for p in self.two_r_parts()}
        own = sum(1 for b in self.bodies if b.designator not in two_r)
        return self.n_board + 2 * len(two_r) + own

    def _n_before_sinks(self) -> int:
        return self._tie_base() + len(self.tied_parts())

    @property
    def n_unknowns(self) -> int:
        return self.extra_bases()[-1]

    def extra_bases(self) -> list[int]:
        """Each add-on's first unknown, and after them the total."""
        at = self._inner_base() + sum(self.inner_sheets) * self.mesh.n_nodes
        out = [at]
        for ex in self.extras:
            at += ex.size(self)
            out.append(at)
        return out

    def _inner_base(self) -> int:
        """The first hidden sheet's first unknown (after the heatsinks)."""
        return self._n_before_sinks() + len(self.sinks)

    def inner_uids(self, li: int) -> list[np.ndarray]:
        """The unknowns of the hidden sheets between layer *li* and *li* + 1,
        top to bottom (each a full set of mesh nodes)."""
        nn = self.mesh.n_nodes
        at = self._inner_base() + sum(self.inner_sheets[:li]) * nn
        n_here = self.inner_sheets[li] if li < len(self.inner_sheets) else 0
        return [at + k * nn + np.arange(nn) for k in range(n_here)]

    def edge_lengths_mm(self) -> np.ndarray:
        """Each node's share (mm) of the mesh's boundary: half of each
        boundary edge it ends (the outline and its cut-outs)."""
        m = self.mesh
        kept = m._cache.get("edge_lengths")
        if kept is not None:
            return kept.copy()
        sheet = m._cache.get("sheet_pattern")
        if sheet is not None:
            b = sheet.boundary_edges()
        else:
            # An edge query outside a solve need not assemble a sheet.
            tris = np.asarray(m.tris, np.int64)
            pairs = (tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]])
            e = np.sort(np.concatenate(pairs), axis=1)
            key = e[:, 0] * (int(tris.max()) + 1) + e[:, 1]
            _u, first, counts = np.unique(key, return_index=True, return_counts=True)
            b = e[first[counts == 1]]
        ln = np.hypot(*(m.xy[b[:, 1]] - m.xy[b[:, 0]]).T)
        out = np.zeros(m.n_nodes)
        np.add.at(out, b[:, 0], 0.5 * ln)
        np.add.at(out, b[:, 1], 0.5 * ln)
        m._cache["edge_lengths"] = out.copy()
        return out

    def _edge_nodes(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Each layer's boundary nodes with their area of edge (m²)."""
        if not any(h > 0 for h in self.edge_height_mm):
            return None, None
        ln = self.edge_lengths_mm()
        on = np.nonzero(ln > 0)[0]
        us, aa = [], []
        for li, hgt in enumerate(self.edge_height_mm[:self.n_layers]):
            if hgt > 0 and len(on):
                us.append(self.uid(li, on))
                aa.append(ln[on] * hgt * 1e-6)
        return (np.concatenate(us), np.concatenate(aa)) if us else (None, None)

    def sink_nodes(self) -> list[tuple[SinkNode, int, list[int | None]]]:
        """Every heatsink with its unknown and, for each of its links, the
        unknown it is joined to (a case or body node), None for the board."""
        by_des = {b.designator: u for b, u in self.body_nodes()}
        base = self._n_before_sinks()
        out = []
        for i, s in enumerate(self.sinks):
            tos = [by_des.get(lk.designator) if lk.attach == "case" else None
                   for lk in s.all_links()]
            out.append((s, base + i, tos))
        return out

    def _body_air(self, body: PartBody, t_body_c: float, ambient_c: float,
                  t_surround_c: float | None = None) -> tuple[float, float]:
        """``(convection, radiation)`` conductance (W/K) from a body to the
        air at *ambient_c* (its local air) and to the surroundings."""
        face = self.top if body.layer == 0 else self.bottom
        t_sur = ambient_c if t_surround_c is None else t_surround_c
        a_top = (max(body.top_area_mm2, 1e-6) * 1e-6
                 if body.top_area_mm2 > 0 or not body.side_area_mm2 else 0.0)
        a_side = (body.side_area_mm2 * 1e-6
                  if body.side_area_mm2 > 0 and body.height_mm > 0 else 0.0)
        hr = radiation_h(body.emissivity, t_body_c, t_sur) if face.radiation else 0.0
        rad = hr * (a_top + a_side)
        if body.solved_g is not None:
            # The adjacent cells already supplied the conductance.
            return float(body.solved_g), rad

        def h(kind: str, length_m: float) -> float:
            if face.h_mode == H_NATURAL:
                return natural_h(kind, t_body_c, ambient_c, length_m, face.p_ratio).h
            return face.h_conv(t_body_c, ambient_c, length_m=length_m).h

        conv = 0.0
        # Natural air: the body's top and sides stand in the boundary layer
        # the board's face has grown (its air rises along the face, warmed
        # by it), not in still air of their own, so they take the face's
        # coefficient (its correlation and length) at the body's
        # temperature. The body's own sizes give a 3 mm side the coefficient
        # of a lone 3 mm plate, several times the face's: against a measured
        # board (docs/eveloy-board-check.md) that sent about twice the heat
        # out of the part's surface. Forced air: as below.
        in_face = face.h_mode == H_NATURAL
        # Forced air: the body stands in the boundary layer the board has
        # grown from its leading edge, so
        # its top and sides take that local coefficient averaged over the
        # body's run along the flow (a body near the leading edge sees a
        # thin layer and a high coefficient, one far back a lower one).
        h_run = None
        if face.h_mode == H_FORCED and body.flow_s_mm is not None:
            s0, s1 = body.flow_s_mm
            xs = np.linspace(min(s0, s1), max(s0, s1), 17)
            h_run = float(np.mean(forced_h_local(face.air_speed, xs, t_body_c, ambient_c,
                                                 face.p_ratio)))
        if a_top > 0:
            if in_face:
                length = face.length_m
            elif face.kind == FACE_VERTICAL:
                length = a_top ** 0.5
            elif body.perimeter_mm > 0:
                length = body.top_area_mm2 / body.perimeter_mm * 1e-3
            else:
                length = a_top ** 0.5 / 4.0
            hc = (h_run if h_run is not None
                  else face.h_conv(t_body_c, ambient_c, length_m=length).h)
            conv += hc * a_top
        if a_side > 0:
            if h_run is not None:
                conv += h_run * a_side
            elif in_face:
                conv += face.h_conv(t_body_c, ambient_c).h * a_side
            else:
                conv += h(FACE_VERTICAL, max(a_top, 1e-12) ** 0.5) * a_side
        if body.bottom_area_mm2 > 0:
            # Faces the board, not the room: convection only.
            a_bot = body.bottom_area_mm2 * 1e-6
            kind = {FACE_UP: FACE_DOWN, FACE_DOWN: FACE_UP}.get(face.kind, FACE_VERTICAL)
            length = a_bot ** 0.5 if kind == FACE_VERTICAL else a_bot ** 0.5 / 4.0
            conv += h(kind, length) * a_bot
        return conv, rad

    def _edge_terms(self, edge_u: np.ndarray, edge_a: np.ndarray, rise: np.ndarray,
                    ambient_c: float, t_sur: float) -> tuple[np.ndarray, np.ndarray]:
        """``(convection, radiation)`` conductance (W/K) of each edge node.
        Natural air: a vertical strip :attr:`edge_length_m` tall (Churchill-
        Chu), at the edges' mean temperature; forced or entered: the top
        face's own coefficient. Radiation as the top face's, node by node."""
        face = self.top
        t = ambient_c + rise[edge_u]
        tot = float(edge_a.sum())
        t_mean = float((t * edge_a).sum() / tot) if tot > 0 else ambient_c
        if face.h_mode == H_NATURAL:
            hc = natural_h(FACE_VERTICAL, t_mean, ambient_c, self.edge_length_m,
                           face.p_ratio).h
        else:
            hc = face.h_conv(t_mean, ambient_c).h
        hr = radiation_h(face.emissivity, t, t_sur) if face.radiation else np.zeros(len(t))
        return hc * edge_a, hr * edge_a

    def _gap_matrix(self, rise: np.ndarray, ambient_c: float,
                    bodies: list[tuple[PartBody, int]], work: _ExchangeWorkspace | None = None
                    ) -> sp.csr_matrix | None:
        """The bodies' gap couplings to the board under them, at the current
        temperatures (the air's conductivity at the gap's mean)."""
        pattern = work.gap if work is not None else None
        rows, cols, vals = [], [], []
        for b, u in bodies:
            if b.gap_mm <= 0 or not len(b.shade_nodes):
                continue
            face = self.top if b.layer == 0 else self.bottom
            bu = self.uid(b.layer, b.shade_nodes)
            t_mean = ambient_c + 0.5 * (rise[u] + float(np.mean(rise[bu])))
            g = gap_h(max(b.gap_mm, MIN_GAP_MM) * 1e-3, t_mean,
                      face.emissivity, b.emissivity) * b.shade_area_mm2 * 1e-6
            if pattern is None:
                uu = np.full(len(bu), u)
                rows.extend((bu, uu, bu, uu))
                cols.extend((bu, uu, uu, bu))
            off = -g
            vals.extend((g, g, off, off))
        if not vals:
            return None
        values = np.concatenate(vals)
        if pattern is not None:
            return pattern.matrix(values)
        rr, cc = np.concatenate(rows), np.concatenate(cols)
        n = self.n_unknowns
        if work is not None and values.dtype == np.float64:
            work.gap = _GapPattern(rr, cc, n)
            return work.gap.matrix(values)
        return sp.coo_matrix((values, (rr, cc)), shape=(n, n)).tocsr()

    def uid(self, layer: int, node) -> np.ndarray:
        return layer * self.mesh.n_nodes + np.asarray(node)

    # --- assembly ----------------------------------------------------------

    def sheet_conductance(self) -> np.ndarray:
        """(L, M) in-plane conductance per square (W/K) of every triangle."""
        s = np.empty((self.n_layers, self.mesh.n_tris))
        for li, lay in enumerate(self.layers):
            s[li] = (lay.k_copper * lay.copper_t_mm * 1e-3 * self.mesh.copper[li]
                     + lay.laminate_kt)
        for c in self.coins:
            if not len(c.tris):
                continue
            # Each triangle mixes the board and the coin by its share in
            # the coin (and the side wall's band by its share in that).
            band = c.band if c.band is not None else np.zeros(len(c.tris))
            metal = np.clip(c.share - band, 0.0, 1.0)
            at = np.ix_(c.rows(self.n_layers), c.tris)
            out = s[at] * (1.0 - c.share) + c.sheet[:, None] * metal
            if c.band is not None and c.band_sheet is not None:
                out += c.band_sheet[:, None] * band
            s[at] = out
        return s

    def inner_scale(self, li: int) -> np.ndarray | None:
        """(M,) factor on the in-plane conductance of the hidden sheets
        between layers li and li + 1: 0 across the side-wall band of a
        press-fit coin spanning that laminate, whose layers already carry the
        wall's whole height through the interface (the laminate cannot go
        round it); None when no such coin has a band there."""
        out = None
        for c in self.coins:
            if c.band is None or not len(c.tris) or not c.in_gap(li):
                continue
            if out is None:
                out = np.ones(self.mesh.n_tris)
            out[c.tris] = np.clip(out[c.tris] - c.band, 0.0, 1.0)
        return out

    def conduction_matrix(self) -> sp.csr_matrix:
        """The temperature-independent part: sheets, layer coupling, barrels
        and the parts' resistors.

        The last one made on this mesh is kept with it
        (:data:`REUSE_CONDUCTION`) and handed back when everything it is
        made from is the same: a run after editing a power or a condition
        (the mesh itself is then the last run's,
        :func:`fyta.thermal.build._reused_mesh`). It is shared between the
        models that get it, and never written to."""
        if self._k is not None:
            return self._k
        m = self.mesh
        n = self.n_unknowns
        nn = m.n_nodes
        s = self.sheet_conductance()
        single, chains, inner_sheets = self._joins()
        # Each hidden sheet's gap, and the gaps a press-fit wall cuts.
        gap_of: dict[int, int] = {}
        scales: dict[int, np.ndarray] = {}
        if inner_sheets and self.coins:
            for li in range(self.n_layers - 1):
                for u in self.inner_uids(li):
                    gap_of[int(u[0])] = li
                sc = self.inner_scale(li)
                if sc is not None:
                    scales[li] = sc

        key = None
        if REUSE_CONDUCTION:
            # Everything the matrix is made from but the mesh it is kept
            # with: the numbers themselves, not what they were worked out
            # from, so it cannot be handed back for other numbers.
            import hashlib
            h = hashlib.sha256()
            h.update(repr((n, nn, self.n_layers, chains, inner_sheets, s.shape)).encode())
            for arr in (s, *single, *(scales[li] for li in sorted(scales))):
                h.update(np.ascontiguousarray(arr))
            key = h.digest()
            hit = m._cache.get("conduction")
            if hit is not None and hit[0] == key:
                self._k = hit[1]
                return hit[1]

        p = m.xy[m.tris]
        b = np.stack([p[:, 1, 1] - p[:, 2, 1], p[:, 2, 1] - p[:, 0, 1],
                      p[:, 0, 1] - p[:, 1, 1]], axis=1)
        c = np.stack([p[:, 2, 0] - p[:, 1, 0], p[:, 0, 0] - p[:, 2, 0],
                      p[:, 1, 0] - p[:, 0, 0]], axis=1)
        area = m.tri_area
        local = ((b[:, :, None] * b[:, None, :] + c[:, :, None] * c[:, None, :])
                 / (4.0 * np.maximum(area, 1e-30))[:, None, None]).reshape(len(area), 9)
        # Every sheet (each copper layer's, each hidden one's) has the same
        # pattern, the mesh's, and the whole matrix's pattern is found once
        # (:class:`_Structure`, perhaps already, ahead of this): each
        # sheet's values are summed into the mesh's pattern and written,
        # with the loose entries', straight into their places. Assembling
        # them all as loose entries sorted ~20 million of them.
        st = self._structure((single, chains, inner_sheets))
        sheet = _sheet_pattern(m)
        blocks: list[tuple[int, np.ndarray]] = []      # (first unknown, values)
        for li in range(self.n_layers):
            blocks.append((li * nn, sheet.values(local * s[li][:, None])))
        # Hidden sheets within the same slab have identical k t. Keep
        # their reduced values once, local to this assembly.
        inner_values: dict[tuple[float, int], np.ndarray] = {}
        for start, kt in inner_sheets:
            gap = gap_of.get(start, -1)
            sc = scales.get(gap)
            which = (kt, gap if sc is not None else -1)
            if which not in inner_values:
                inner_values[which] = sheet.values(
                    local * (kt if sc is None else (kt * sc)[:, None]))
            blocks.append((start, inner_values[which]))
        blocks.sort(key=lambda bl: bl[0])
        node_a = m.node_area() * 1e-6       # m^2
        diag = np.zeros(n)
        between = []
        for starts, steps, r_m2 in chains:
            g = node_a * steps / r_m2
            off = -g
            for a0, b0 in zip(starts[:-1], starts[1:], strict=True):
                diag[a0:a0 + nn] += g
                diag[b0:b0 + nn] += g
                between.extend((off, off))
        k_mat = st.matrix([v for _s, v in blocks], np.concatenate([*between, single[2]]), diag)
        self._k = k_mat
        if key is not None:
            m._cache["conduction"] = (key, k_mat, st.diag_at)
        return k_mat

    def _joins(self) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray],
                              list[tuple[list[int], int, float]], list[tuple[int, float]]]:
        """What the conduction matrix has besides the layers' own sheets:
        ``(single, chains, inner_sheets)``. *single*: the entries joining
        single unknowns (rows, columns, values): the barrels, the
        two-resistor parts' nodes and the add-ons' own conduction. *chains*:
        the sheets joined across the laminate, straight across or down a
        chain of hidden sheets, each step an equal part of the resistance
        (first unknown of each sheet in the chain, its steps, m^2 K/W).
        *inner_sheets*: each hidden sheet's (first unknown, k t)."""
        nn = self.mesh.n_nodes
        rows, cols, vals = [], [], []

        def couple(a, bb, g):
            a, bb, g = np.atleast_1d(a), np.atleast_1d(bb), np.atleast_1d(g)
            rows.extend((a, bb, a, bb))
            cols.extend((a, bb, bb, a))
            vals.extend((g, g, -g, -g))

        for br in self.barrels:
            if br.node < 0 or br.area_mm2 <= 0:
                continue
            bn, bw = br.spread()
            for li in range(max(br.top, 0), min(br.bottom, self.n_layers - 1)):
                dz = self.layer_pitch_mm(li)
                g = self.k_copper_barrel * 1e-3 * br.area_mm2 / max(dz, 1e-6)
                couple(self.uid(li, bn), self.uid(li + 1, bn), g * bw)
        for c in self.coins:
            if not len(c.nodes):
                continue
            for li in range(self.n_layers - 1):
                g = c.joins(li)
                if np.any(g > 0):
                    couple(self.uid(li, c.nodes), self.uid(li + 1, c.nodes), g)
        for k, part in enumerate(self.two_r_parts()):
            j = self.n_board + 2 * k
            cnode = j + 1
            assert part.theta_jb is not None and part.theta_jc is not None
            g_jb = 1.0 / max(part.theta_jb, 1e-9)
            couple(np.full(len(part.nodes), j), self.uid(part.layer, part.nodes),
                   g_jb * part.weights)
            couple(j, cnode, 1.0 / max(part.theta_jc, 1e-9))
        tie0 = self._tie_base()
        for k, part in enumerate(self.tied_parts()):
            assert part.pad_tie_k_per_w is not None
            g_tie = 1.0 / max(part.pad_tie_k_per_w, 1e-9)
            couple(np.full(len(part.nodes), tie0 + k), self.uid(part.layer, part.nodes),
                   g_tie * part.weights)
        for ex, base in zip(self.extras, self.extra_bases(), strict=False):
            r_, c_, v_ = ex.conduction(self, base)
            rows.extend(r_)
            cols.extend(c_)
            vals.extend(v_)
        if rows:
            single = (np.concatenate(rows).astype(np.int64),
                      np.concatenate(cols).astype(np.int64),
                      np.concatenate(vals).astype(np.float64))
        else:
            single = (np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0))
        chains: list[tuple[list[int], int, float]] = []
        inner_sheets: list[tuple[int, float]] = []       # (first unknown, k t)
        for li in range(self.n_layers - 1):
            inner = self.inner_uids(li)
            starts = [li * nn, *(int(u[0]) for u in inner), (li + 1) * nn]
            chains.append((starts, len(starts) - 1, max(self.r_between[li], 1e-12)))
            inner_sheets.extend((int(u[0]), float(self.inner_kt[li])) for u in inner)
        return single, chains, inner_sheets

    def _structure(self, joins=None) -> _Structure:
        """The conduction matrix's pattern and places (:class:`_Structure`),
        kept with the mesh for the models that join the same unknowns on
        it. It needs no conductance: not the copper's shares, nor any
        value."""
        m = self.mesh
        nn = m.n_nodes
        n = self.n_unknowns
        single = (joins if joins is not None else self._joins())[0]
        inner = tuple(int(self.inner_sheets[li]) if li < len(self.inner_sheets) else 0
                      for li in range(max(self.n_layers - 1, 0)))
        n_single = self._inner_base() - self.n_board
        n_extra = n - self._inner_base() - sum(inner) * nn
        import hashlib
        h = hashlib.sha256()
        h.update(repr((n, nn, self.n_layers, inner, n_single, n_extra)).encode())
        h.update(np.ascontiguousarray(single[0]))
        h.update(np.ascontiguousarray(single[1]))
        key = h.digest()
        hit = m._cache.get("structure")
        if hit is not None and hit[0] == key:
            return hit[1]
        base = _base(m, self.n_layers, inner)
        with _MODEL_STRUCTURE_LOCK:
            hit = m._cache.get("structure")
            if hit is None or hit[0] != key:
                hit = m._cache["structure"] = (
                    key, _Structure(base, n_single, n_extra, single[0], single[1]))
            return hit[1]

    #: ``pitch_mm[l]``: centre-to-centre distance of copper layers l, l+1,
    #: set by the builder (used for barrels).
    pitch_mm: list[float] = field(default_factory=list)

    def layer_pitch_mm(self, li: int) -> float:
        if li < len(self.pitch_mm):
            return self.pitch_mm[li]
        return 0.5 * (self.layers[li].copper_t_mm + self.layers[li + 1].copper_t_mm)

    def heat_vector(self) -> np.ndarray:
        q = np.zeros(self.n_unknowns)
        if self.node_heat_w is not None:
            q[:self.n_board] += np.asarray(self.node_heat_w, dtype=np.float64).ravel()
        k = 0
        tie = self._tie_base()
        for part in self.parts:
            if part.two_resistor:
                q[self.n_board + 2 * k] += part.power_w
                k += 1
            elif part.tied:
                q[tie] += part.power_w
                tie += 1
            else:
                np.add.at(q, self.uid(part.layer, part.nodes), part.power_w * part.weights)
        for ex, base in zip(self.extras, self.extra_bases(), strict=False):
            ex.add_heat(self, base, q)
        return q

    def _face_area(self, top: bool) -> np.ndarray:
        """Open area for one face, read-only within the model. The report
        needs it again for each part. Models on a shared mesh can shade
        different triangles, so keep and compare the actual shares."""
        m = self.mesh
        shares = self.top_open if top else self.bottom_open
        if shares is None:
            return m.node_area()
        key = ("open_area", top)
        hit = m._cache.get(key)
        if hit is None or not np.array_equal(hit[0], shares):
            hit = m._cache[key] = (shares.copy(), m.node_area(shares))
        return hit[1]

    def face_areas(self) -> tuple[np.ndarray, np.ndarray]:
        """Lumped open area (mm^2) of each node on the top and bottom faces."""
        return self._face_area(True).copy(), self._face_area(False).copy()

    # --- solve -------------------------------------------------------------

    def _link_target(self, s: SinkNode, lk: SinkLink, to: int | None
                     ) -> tuple[np.ndarray, np.ndarray] | None:
        if to is not None:
            return np.array([to]), np.array([1.0])
        if len(lk.board_nodes):
            return self.uid(s.layer, lk.board_nodes), lk.board_weights
        return None

    def _sink_matrix(self, links: list[tuple[int, int | None, SinkNode, SinkLink, float]]
                     ) -> sp.csr_matrix | None:
        """The heatsinks' links (unknown, joined-to unknown or None for the
        board, sink, link, conductance W/K) as a matrix."""
        rows, cols, vals = [], [], []
        for u, to, s, lk, g in links:
            target = self._link_target(s, lk, to)
            if target is not None:
                a, w = target
            else:
                continue
            uu = np.full(len(a), u)
            gw = g * w
            rows.extend((a, uu, a, uu))
            cols.extend((a, uu, uu, a))
            vals.extend((gw, gw, -gw, -gw))
        if not rows:
            return None
        n = self.n_unknowns
        return sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows),
                                                      np.concatenate(cols))),
                             shape=(n, n)).tocsr()

    def _air_terms(self, faces, streamed: set[str], g_face, on_air, air_in, diag: np.ndarray,
                   extra: np.ndarray) -> sp.csr_matrix | None:
        """The exchange with a warming stream, implicit at each node: with C
        the strip's capacity, G every g at the node and ``a_in`` the air
        coming in (from the last march), contributor k gives ``g_k (T_k -
        a_out)``, ``a_out = (C a_in + sum g_j T_j) / (C + G)``: ``g_k - g_k^2
        / (C + G)`` on its diagonal, ``-g_k g_j / (C + G)`` between two at one
        node (symmetric), ``g_k C a_in / (C + G)`` on the right. Adds the
        diagonal and right-hand terms in place; returns the cross terms."""
        if not streamed:
            return None
        nn = self.mesh.n_nodes
        rows, cols, vals = [], [], []
        for name, face, layer, _area in faces:
            if name not in streamed:
                continue
            gc = g_face[name][0]
            c = face.stream.node_cap()
            g_tot = gc.copy()
            mine = [(node, u, gk) for fn, node, u, gk in on_air if fn == name]
            for node, _u, gk in mine:
                g_tot[node] += gk
            den = c + g_tot
            idx = self.uid(layer, np.arange(nn))
            np.add.at(diag, idx, gc - gc * gc / den)
            np.add.at(extra, idx, gc * c / den * air_in[name])
            by_node: dict[int, list[tuple[int, float]]] = {}
            for node, u, gk in mine:
                by_node.setdefault(node, []).append((u, gk))
            for node, extras in by_node.items():
                members = [(int(idx[node]), float(gc[node]))] + extras
                d = float(den[node])
                for i, (ui, gi) in enumerate(members):
                    if i > 0:
                        diag[ui] += gi - gi * gi / d
                        extra[ui] += gi * float(c[node]) / d * air_in[name][node]
                    for j, (uj, gj) in enumerate(members):
                        if i != j:
                            rows.append(ui)
                            cols.append(uj)
                            vals.append(-gi * gj / d)
        if not rows:
            return None
        n = self.n_unknowns
        return sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()

    def prepare(self) -> None:
        """Start on what the solve needs that no conductance decides (the
        conduction pattern, PARDISO's reordering of the first matrix), on
        a thread (:class:`_Ahead`): for a model that is solved next as it
        is, called while something else is still being worked out (the
        copper's shares). A model changed afterwards is solved as if this
        had not been called."""
        old = self.mesh._cache.pop("ahead", None)
        if old is not None:
            old.drop()
        if _ahead_wanted(self.n_unknowns):
            self.mesh._cache["ahead"] = _Ahead(self)

    def _first_pattern(self, st: _Structure) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """``(indptr, indices, diagonal positions)`` of the first matrix :meth:`solve`
        factorises: the conduction pattern with the couplings that change
        with the temperatures (gaps under bodies, heatsinks' links, bodies
        and heatsinks in a warming stream) merged in as the solve merges
        them, their values left out. None when it is not known from the
        model alone (regions held at a temperature: their rows go)."""
        if self.fixed:
            return None
        n = self.n_unknowns
        nn = self.mesh.n_nodes
        bodies = self.body_nodes()
        sinks = self.sink_nodes()
        gap = self._gap_matrix(np.zeros(n), 25.0, bodies)
        smat = self._sink_matrix([(u, to, s, lk, 1.0) for s, u, tos in sinks
                                  for lk, to in zip(s.all_links(), tos, strict=True)])
        air_mat = None
        faces = (("top", self.top, 0, None), ("bottom", self.bottom, self.n_layers - 1, None))
        streamed = {name for name, face, _l, _a in faces if face.stream is not None}
        if streamed:
            face_of = {0: "top", self.n_layers - 1: "bottom"}
            on_air: list[tuple[str, int, int, float]] = []
            for b, u in bodies:
                fn = face_of.get(b.layer, "top")
                if fn in streamed and b.air_node >= 0 and b.solved_g is None:
                    on_air.extend(_on_air(fn, b, u, 1.0))
            for s, u, _tos in sinks:
                fn = face_of.get(s.layer, "top")
                if fn in streamed and s.solved_g is None:
                    on_air.extend(_on_air(fn, s, u, 1.0))
            ones = np.ones(nn)
            air_mat = self._air_terms(faces, streamed, dict.fromkeys(streamed, (ones, ones)),
                                      on_air, dict.fromkeys(streamed, np.zeros(nn)),
                                      np.zeros(n), np.zeros(n))
        more = _sum_sparse([air_mat, gap, smat], n)
        if more is None:
            return st.indptr, st.indices, st.diag_at
        if not more.has_sorted_indices:
            more.sort_indices()
        more.sum_duplicates()
        indptr, indices, diag, _at, _keep = _coupled_pattern(
            st.indptr, st.indices, st.diag_at, more)
        return indptr, indices, diag

    def exchange_workspace(self, *, refactor: bool | None = None) -> _ExchangeWorkspace:
        """Work arrays for a single call of `solve_coupled`. Discard them
        when anything but the air's boundary conditions changes.
        *refactor*: see :data:`REFACTOR_AIR`. False also disables the
        extrapolated starting guess (:data:`PREDICT_AIR`)."""
        if refactor is None:
            refactor = REFACTOR_AIR
        work = _ExchangeWorkspace(self, refactor=refactor)
        if FAST_EXCHANGE and self.n_unknowns >= EXCHANGE_ROWS:
            from fyta.thermal import _compiled_exchange
            work.kernels = _compiled_exchange.kernels()
        return work

    def solve(self, ambient_c: float = 25.0, *, tol_k: float = 1e-3,
              max_iter: int = 60, t_surround_c: float | None = None,
              on_step: Callable[[int, float], None] | None = None,
              start: np.ndarray | None = None,
              workspace: _ExchangeWorkspace | None = None, preview: bool = False,
              balance_guess: bool = False, board_gpu=None) -> ThermalResult:
        """Solve the steady state, iterating the temperature-dependent
        convection and radiation (and the air's warming, and the heatsinks'
        coefficients) until no node moves more than *tol_k*. Radiation goes
        to surroundings at *t_surround_c* (None: the ambient). *start*: every
        unknown's rise (K) to start from, as :attr:`last_rise` keeps it (a
        solve again after a small change: solved air's exchanges); None:
        the guess. *workspace*: see :meth:`exchange_workspace`.
        *on_step* is called after each iteration with ``(iteration,
        largest change in K)``; an exception from it (a cancel) ends the
        solve, the factorisation released.

        *balance_guess* can correct the first two intermediate temperature
        guesses of a standalone natural convection solve.

        *preview* is for an intermediate one-pass Draft exchange only. It
        returns unconverged temperatures, and can omit the final linear
        refinement, heat routes, balance and hidden sheets. Follow it with
        a full solve before testing for a stop or returning a result."""
        t0 = time.perf_counter()
        m = self.mesh
        nn = m.n_nodes
        n = self.n_unknowns
        if workspace is not None and (workspace.model is not self or len(workspace.sources) != n):
            raise ValueError("Exchange workspace belongs to a different board")
        if preview and (workspace is None or max_iter != 1):
            raise ValueError("Draft preview requires a workspace and max_iter=1")
        if workspace is not None:
            workspace._report = None
            if board_gpu is not None:
                raise ValueError("The coupled workspace already selects the board solver")
        quick = (preview and not self.extras and not self.fixed
                 and self.top.stream is None and self.bottom.stream is None)
        # The conduction pattern and the first matrix's reordering, started
        # by the build (:meth:`prepare`) or now, on a thread of their own
        # while the values are assembled here.
        ahead = m._cache.pop("ahead", None)
        if ahead is not None and (ahead.model is not self or ahead.n != n):
            ahead.drop()
            ahead = None
        if (ahead is None and self._k is None and board_gpu is None and _ahead_wanted(n)
                and (workspace is None or workspace.board_gpu is None)):
            ahead = _Ahead(self)
        try:
            k_mat = self.conduction_matrix()
        except BaseException:
            if ahead is not None:
                ahead.drop()
            raise
        work = workspace if workspace is not None else _ExchangeWorkspace(self)
        if board_gpu is not None:
            from fyta.thermal import _compiled_exchange
            work.kernels = _compiled_exchange.kernels()
            work.board_gpu = board_gpu
        merged = work.merged
        if merged is None or merged.k is not k_mat:
            made = m._cache.get("conduction")           # with its diagonal's positions
            # Hidden laminate sheets form a suffix with conduction alone.
            # An add-on can supply a heat load or balance on any row.
            films = self._inner_base() if not self.extras else n
            merged = work.merged = _Merged(
                k_mat, made[2] if made is not None and made[1] is k_mat
                else _diagonal_positions(k_mat), kernels=work.kernels, film_rows=films)
        power_in, sun_w = work.power_in, work.sun_w
        a_top, a_bot = work.areas
        top_layer, bot_layer = 0, self.n_layers - 1
        bodies = work.bodies
        sinks = work.sinks
        t_sur = ambient_c if t_surround_c is None else float(t_surround_c)
        faces = (("top", self.top, top_layer, a_top), ("bottom", self.bottom, bot_layer, a_bot))
        totals = work.area_totals
        face_of = {top_layer: "top", bot_layer: "bottom"}
        # Each face's surroundings (its own, or the solve's), as rises; the
        # edges see the mean of the two.
        sur_of = {name: (t_sur if face.t_surround_c is None else float(face.t_surround_c))
                  for name, face, _l, _a in faces}
        rise_of = {k: v - ambient_c for k, v in sur_of.items()}
        t_sur_edge = 0.5 * (sur_of["top"] + sur_of["bottom"])
        edge_rise = t_sur_edge - ambient_c

        fixed_u = np.zeros(0, dtype=np.int64)
        fixed_t = np.zeros(0)
        if self.fixed:
            fixed_u = np.concatenate([self.uid(f.layer, f.nodes) for f in self.fixed])
            fixed_t = np.concatenate([np.full(len(f.nodes), f.t_c - ambient_c)
                                      for f in self.fixed])
            fixed_owner = np.concatenate([np.full(len(f.nodes), k)
                                          for k, f in enumerate(self.fixed)])
            fixed_u, first = np.unique(fixed_u, return_index=True)
            fixed_t = fixed_t[first]
            fixed_owner = fixed_owner[first]       # a shared node: the first region's
        free = np.ones(n, dtype=bool) if len(fixed_u) else slice(None)
        if isinstance(free, np.ndarray):
            free[fixed_u] = False

        solved_air = self.top.solved_h is not None or self.bottom.solved_h is not None
        balance_guess = (balance_guess and workspace is None and start is None
                         and not sun_w and power_in > 0 and not any(rise_of.values())
                         and self.can_balance_guess(ambient_c, tol_k))
        factor: dict = {"first": FACTOR_ITERATIONS, "kernels": work.kernels,
                        "solved_air": solved_air, "symmetric_order": work.reuse_lu}
        if work.kernels is not None and not self.fixed and not self.extras:
            # Once assembled, the diagonal and tangent can hold the matrix
            # product and residual, respectively. CG needs both at once.
            factor["product_buffer"] = work.diag
            factor["residual_buffer"] = work.newton
        kept = _take_kept() if KEEP_FACTOR else None
        if kept is not None:
            factor.update(pardiso=kept, release=kept.release, kept=True)
            strict_seed = workspace is not None and not work.refactor
            live = (strict_seed and work.start_factor_token is not None
                    and kept.factor_token is work.start_factor_token)
            if not solved_air and (kept.from_air or strict_seed) and not live:
                # Give a sensitive air run its own correlation matrix even
                # after an ordinary solve with different coefficients.
                # Repeating a live run keeps its original preconditioner.
                factor["refactor"] = True
        if work.refactor and solved_air:
            # A kept handle still reuses its symbolic analysis. When its
            # values already match, _solve_step uses it directly.
            factor["refactor"] = True
            work.refactor = False
        if ahead is not None:
            factor["ahead"] = ahead
        previous = None
        if start is not None and len(start) == n and np.isfinite(start).all():
            # No-one modifies a starting temperature. The linear solver
            # always creates its own answer. Add-ons can keep input views,
            # so outside this private loop continue to isolate the caller.
            rise = (np.asarray(start, dtype=np.float64)
                    if workspace is not None and not self.extras and on_step is None
                    else np.array(start, dtype=np.float64))
            if (work.predict and solved_air and max_iter > 1
                    and start is getattr(self, "last_rise", None)):
                previous = start
                rise = work.predicted_start(rise)
            factor["first"] = FACTOR_ITERATIONS_GUESSED
        elif START_GUESS and not self.fixed and not self.extras:
            # Start the coefficients near where they settle, not at the
            # ambient (where natural convection's is nearly nothing, so the
            # first solve overshoots and its factorisation is a poor
            # preconditioner for the rest): the uniform rise at which the
            # faces would shed all the heat (:meth:`_start_rise`). Not with a
            # chassis, which takes much of the heat by its own paths (the
            # guess then cost iterations), nor with held regions.
            rise = np.full(n, self._start_rise(power_in + sun_w, ambient_c, t_sur, faces))
            if rise.any():
                factor["first"] = FACTOR_ITERATIONS_GUESSED
        else:
            rise = np.zeros(n)
        # The air at each node (leaving it) and coming into it, as rises.
        air: dict[str, np.ndarray] = {}
        streamed = {name for name, face, _l, _a in faces if face.stream is not None}
        air_in: dict[str, np.ndarray] = {name: np.zeros(nn) for name in streamed}
        # Solved air: each node's local air as the air solve left it (held).
        for name, face, _l, _a in faces:
            if face.solved_air_rise is not None and face.stream is None:
                air[name] = np.asarray(face.solved_air_rise, dtype=np.float64)
            else:
                air[name] = np.zeros(nn)
        face_h: dict[str, FaceCoefficient] = {}
        h_rad_mean: dict[str, float] = {}
        #: Each face's surroundings as rises over the ambient (a scalar, or
        #: per node with solved air's view factors).
        rad_rise: dict[str, Any] = {}
        method = ""
        converged = False
        iterations = 0
        diag, extra = work.diag[:merged.film_rows], work.extra
        a_full = k_mat
        g_face: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        body_g: dict[int, tuple[float, float, float, float]] = {}
        sink_state: dict[int, tuple[float, float, float, float, str]] = {}

        def air_at_node(layer: int, node: int, obj=None) -> float:
            name = face_of.get(layer, "top")
            if obj is not None and len(obj.air_nodes):
                return float((air[name][obj.air_nodes] * obj.air_weights).sum())
            return float(air[name][node]) if node >= 0 else 0.0

        # The board's edges: each layer's boundary nodes, with their area
        # (m^2) of edge; convection to the ambient (not a warmed stream).
        edge_u, edge_a = work.edges
        g_edge = (np.zeros(0), np.zeros(0))
        if streamed:
            max_iter = max(max_iter, 300)
        history: list[dict[str, np.ndarray]] = []
        # A box around the board (an add-on's ``box_nodes``): the air inside
        # and the radiation inside are two unknowns of their own. Everything
        # inside convects to the first and radiates to the second (no heat
        # stays in it: it passes the board's radiation on to the walls); the
        # air node vents to the ambient. Off: both are the fixed ambient and
        # surroundings, as before.
        box = None
        for ex, base in zip(self.extras, self.extra_bases(), strict=False):
            nodes = getattr(ex, "box_nodes", None)
            if nodes is not None and nodes(self, base) is not None:
                box = nodes(self, base)
        g_air_acc = g_rad_acc = np.zeros(0)       # sized when there is a box
        box_hist: list[np.ndarray] = []
        if box is not None:
            air_u, rad_u, g_vent = box
            g_air_acc, g_rad_acc = np.zeros(n), np.zeros(n)
            max_iter = max(max_iter, 300)
        # Not with a warming stream: its air marches between iterations
        # (with an acceleration of its own), so the temperatures alone are
        # not the iteration's state.
        accel = _Anderson(ANDERSON_DEPTH) if ANDERSON_DEPTH > 0 and not streamed else None
        pending = None

        # Radiation's tangent correction on each unknown (:data:`NEWTON_RADIATION`),
        # and by where it came from, with the rises its coefficients were
        # taken at: the routes add c (T - T0), so they hold what the solved
        # system says leaves, and the balance closes as tightly as before.
        newton = work.newton[:merged.film_rows]
        newt_face: dict[str, np.ndarray] = {}
        weighted = work.face_array("weight") if work.kernels is not None else None
        t_face = work.face_array("temperature")
        newt_edge = np.zeros(0)
        newt_body: dict[int, float] = {}
        newt_sink: dict[int, float] = {}
        rise_coef = rise
        changes: list[float] = []          # each iteration's own (not the air's)
        for iterations in range(1, max_iter + 1):  # noqa: B007 - read after the loop
            diag[:] = 0.0
            extra[:] = 0.0
            newton[:] = 0.0
            rise_coef = rise
            if box is not None:
                g_air_acc[:] = 0.0
                g_rad_acc[:] = 0.0
                # Every face radiates to the box's radiation node: at its
                # last value for the coefficients, joined through the
                # accumulators (no right-hand side).
                t_sur = ambient_c + float(rise[rad_u])
                sur_of = dict.fromkeys(sur_of, t_sur)
                rise_of = dict.fromkeys(rise_of, 0.0)
                t_sur_edge, edge_rise = t_sur, 0.0
            for name, face, layer, area in faces:
                # Each face occupies one contiguous range of unknowns.
                # No repeated indices within a face, even for a board
                # with just one layer (the two faces are visited in turn).
                idx = slice(layer * nn, (layer + 1) * nn)
                np.add(ambient_c, rise[idx], out=t_face)
                tot = totals[name]
                if iterations == 1 or face.solved_h is None:
                    # The supplied conductance stays fixed for this exchange.
                    gc = work.face_array(name + "_convection")
                    if face.solved_h is not None:
                        hc, _ = face._solved_h(area, tot, gc)
                    else:
                        t_mean = float((t_face * area).sum() / tot) if tot > 0 else ambient_c
                        hc, h_n = face.h_nodes(t_mean, ambient_c, area)
                        np.multiply(np.asarray(h_n, dtype=np.float64), area, out=gc)
                    face_h[name] = hc
                    gc *= 1e-6
                else:
                    gc = g_face[name][0]
                # Each node's surroundings: the face's, or what the node sees
                # (solved air's view factors) when given and no box node.
                if face.solved_t_sur is not None and box is None:
                    t_sur_n = np.asarray(face.solved_t_sur, dtype=np.float64)
                    if iterations == 1:
                        dst = work.face_array(name + "_surround") if t_sur_n.shape == (nn,) else None
                        rad_rise[name] = np.subtract(t_sur_n, ambient_c, out=dst)
                else:
                    t_sur_n = sur_of[name]
                    rad_rise[name] = rise_of[name]
                if (weighted is not None and name not in streamed and box is None
                        and NEWTON_RADIATION and face.radiation
                        and np.shape(t_sur_n) in ((), (nn,)) and air[name].shape == (nn,)):
                    if iterations == 1:
                        g_face[name] = (gc, work.face_array(name + "_radiation"))
                        newt_face[name] = work.face_array(name + "_tangent")
                    if np.ndim(t_sur_n) == 0:
                        t_sur_n = np.full(nn, t_sur_n, dtype=np.float64)
                    # Each row reads its cube before writing the weight.
                    # Sensitive boundaries always use NumPy's rounding.
                    t_face += KELVIN
                    if work.native_cube:
                        work.kernels.cube(t_face, weighted)
                    else:
                        np.power(t_face, 3, out=weighted)
                    work.kernels.surface(t_face, ambient_c, t_sur_n, area, face.emissivity,
                                         air[name], gc, weighted, g_face[name][1],
                                         newt_face[name], weighted, diag[idx], extra[idx],
                                         newton[idx])
                    h_rad_mean[name] = float(weighted.sum() / tot) if tot > 0 else 0.0
                    continue
                hr = (radiation_h(face.emissivity, t_face, t_sur_n)
                      if face.radiation else np.zeros(nn))
                h_rad_mean[name] = float((hr * area).sum() / tot) if tot > 0 else 0.0
                gr = hr * area * 1e-6
                g_face[name] = (gc, gr)
                newt_face[name] = (gr * (_rad_tangent_ratio(t_face, t_sur_n) - 1.0)
                                   if NEWTON_RADIATION and face.radiation else np.zeros(nn))
                newton[idx] += newt_face[name]
                diag[idx] += gr
                extra[idx] += gr * rad_rise[name]
                if name not in streamed:
                    diag[idx] += gc
                    if face.solved_air_rise is not None:
                        extra[idx] += gc * air[name]
                if box is not None:
                    g_rad_acc[idx] += gr
                    if name not in streamed:
                        g_air_acc[idx] += gc
            if edge_u is not None and edge_a is not None:
                g_edge = self._edge_terms(edge_u, edge_a, rise, ambient_c, t_sur_edge)
                diag[edge_u] += g_edge[0] + g_edge[1]
                extra[edge_u] += g_edge[1] * edge_rise
                newt_edge = (g_edge[1] * (_rad_tangent_ratio(ambient_c + rise[edge_u],
                                                             t_sur_edge) - 1.0)
                             if NEWTON_RADIATION else np.zeros(len(edge_u)))
                np.add.at(newton, edge_u, newt_edge)
                if box is not None:
                    np.add.at(g_air_acc, edge_u, g_edge[0])
                    np.add.at(g_rad_acc, edge_u, g_edge[1])
            # Things exchanging with a warming stream at a node: (face, node,
            # unknown, g); the face's own nodes are added below.
            on_air: list[tuple[str, int, int, float]] = []
            for b, u in bodies:
                ar = (float(b.solved_air_rise)
                      if b.solved_g is not None and b.solved_air_rise is not None
                      else air_at_node(b.layer, b.air_node, b))
                fn = face_of.get(b.layer, "top")
                # what it radiates to: what solved air's casting saw from it,
                # else its face's surroundings
                sur_b = (float(b.solved_t_sur) if b.solved_t_sur is not None
                         else sur_of[fn])
                sur_rise_b = sur_b - ambient_c if b.solved_t_sur is not None else rise_of[fn]
                g_conv, g_rad = self._body_air(b, ambient_c + rise[u], ambient_c + ar, sur_b)
                body_g[u] = (g_conv, g_rad, ar, sur_rise_b)
                diag[u] += g_rad
                extra[u] += g_rad * sur_rise_b
                if NEWTON_RADIATION:
                    newt_body[u] = float(g_rad * (_rad_tangent_ratio(ambient_c + rise[u],
                                                                     sur_b) - 1.0))
                    newton[u] += newt_body[u]
                if fn in streamed and b.air_node >= 0 and b.solved_g is None:
                    on_air.extend(_on_air(fn, b, u, g_conv))
                else:
                    diag[u] += g_conv
                    # To its local air: solved air's, or a held face's
                    # (no stream: 0, the ambient, as before).
                    if fn not in streamed or b.solved_g is not None:
                        extra[u] += g_conv * ar
                    if box is not None:
                        g_air_acc[u] += g_conv
                if box is not None:
                    g_rad_acc[u] += g_rad
            links = []
            for s, u, tos in sinks:
                ar = air_at_node(s.layer, s.air_node, s)
                fn = face_of.get(s.layer, "top")
                g_conv, g_rad, r_series, how = s.air(ambient_c + rise[u], ambient_c + ar,
                                                     sur_of[fn])
                if s.solved_g is not None:
                    g_conv = float(s.solved_g)
                    if s.solved_air_rise is not None:
                        ar = float(s.solved_air_rise)
                    how = "solved air"
                g_air = g_conv + g_rad
                sink_state[u] = (g_conv, g_rad, ar, 0.0, how)
                diag[u] += g_rad
                extra[u] += g_rad * rise_of[fn]
                if NEWTON_RADIATION:
                    newt_sink[u] = float(g_rad * (_rad_tangent_ratio(ambient_c + rise[u],
                                                                     sur_of[fn]) - 1.0))
                    newton[u] += newt_sink[u]
                if fn in streamed and s.solved_g is None:
                    on_air.extend(_on_air(fn, s, u, g_conv))
                else:
                    diag[u] += g_conv
                    if fn not in streamed or s.solved_g is not None:
                        extra[u] += g_conv * ar
                    if box is not None:
                        g_air_acc[u] += g_conv
                if box is not None:
                    g_rad_acc[u] += g_rad
                for lk, to in zip(s.all_links(), tos, strict=True):
                    if s.solved_conducting and lk.interface_r is not None:
                        # The grid's sink carries the base's spreading.
                        g_link = 1.0 / max(lk.interface_r, 1e-9)
                    else:
                        g_link = 1.0 / max(lk.link(g_air) + r_series, 1e-9)
                    links.append((u, to, s, lk, g_link))
            for c in self.contacts:
                idx = self.uid(c.layer, c.nodes)
                g = c.h * c.area_mm2 * 1e-6
                np.add.at(diag, idx, g)
                tc = (c.t_c if c.t_c is not None else ambient_c) - ambient_c
                np.add.at(extra, idx, g * tc)
            for ex, base in zip(self.extras, self.extra_bases(), strict=False):
                ex.iterate(self, base, rise, ambient_c, t_sur, diag, extra,
                           box=(g_air_acc, g_rad_acc) if box is not None else None)
            air_mat = self._air_terms(faces, streamed, g_face, on_air, air_in, diag, extra)
            # Radiation's tangent in place of its secant (:data:`NEWTON_RADIATION`):
            # g (T - T_s) at T0 becomes itself plus c (T - T0), c = tangent - g.
            if box is None and work.kernels is not None:
                work.kernels.complete(rise, work.sources, diag, extra[:merged.film_rows], newton)
            else:
                diag += newton
                extra[:merged.film_rows] += newton * rise[:merged.film_rows]
                if box is not None:
                    # The box's nodes at their last values as each surface's
                    # reference (the conductances are already on the diagonal);
                    # the nodes themselves are held in this solve and updated
                    # from their own balance after it (no dense rows).
                    extra += g_air_acc * rise[air_u] + g_rad_acc * rise[rad_u]
                    extra[air_u] = rise[air_u]
                    extra[rad_u] = rise[rad_u]
                    diag[air_u] += 1.0
                    diag[rad_u] += 1.0
                extra += work.sources
            # The conduction matrix with this iteration's coefficients on its
            # diagonal, then the couplings that change with the temperatures
            # (air, gaps under bodies, heatsinks) merged in at once.
            gap = self._gap_matrix(rise, ambient_c, bodies, work)
            smat = self._sink_matrix(links)
            a_full = merged.matrix(diag, _sum_sparse([air_mat, gap, smat], n))
            rhs_full = extra
            if len(fixed_u):
                a_free = a_full[free]
                a_ff = a_free[:, free]
                rhs = rhs_full[free] - a_free[:, fixed_u] @ fixed_t
            else:
                # Nothing held: the whole matrix (row and column slicing
                # would copy it twice for nothing).
                a_ff = a_full
                rhs = rhs_full
                # Identity follows the immutable CSR row/column pattern in
                # this workspace. A row/column slice uses the ordinary
                # pattern comparison instead.
                factor["pattern"] = merged.pattern
                if work.kernels is not None:
                    factor["laminate"] = merged.laminate_product(self, a_ff)
                if work.board_gpu is not None and not work.board_gpu.disabled:
                    factor.update(board_gpu=work.board_gpu, merged=merged)
            if iterations == 1 and work.lu is not None:
                if (work.lu[0] is factor.get("pattern") and KEEP_FACTOR and solved_air
                        and kept is None and not factor.get("refactor")):
                    factor.update(solve=work.lu[1], method="superlu", carried=True,
                                  lu_pattern=work.lu[0])
                work.lu = None
            # The inner solve to a thousandth of the tolerance on the largest
            # rise: far inside the iteration's own test, without the dozen
            # digits a tighter one would cost in back-substitutions. An
            # iteration that will not be the last may stop sooner
            # (:data:`CG_FORCING`); the one that passes the test (or runs
            # out of iterations) is solved on to that full tolerance, its
            # heat balance closed (:func:`_close_balance`), and tested again.
            peak = (work.kernels.maximum(rise, _EMPTY) if work.kernels is not None
                    else float(np.max(np.abs(rise))) if n else 0.0)
            rtol = min(CG_RTOL_MAX, max(1e-12, CG_TOL_SHARE * tol_k / max(peak, 1.0)))
            # Expected to pass the test (the last step, shrunk as it shrank
            # from the one before): to the full tolerance outright.
            last = (changes[-1] * min(changes[-1] / max(changes[-2], 1e-300), 1.0)
                    if len(changes) > 1 else np.inf)
            x_free = self._solve_step(a_ff, rhs, rise[free], factor, iterations, rtol,
                                      forcing=0.0 if last < tol_k else CG_FORCING,
                                      refine=CG_FORCING <= 0)
            checked = factor.pop("checked_balance", None)
            total = factor.pop("checked_total", None)
            if iterations == 1 and previous is not None and REFRESH_AIR:
                work.first_correction(factor)
            aitken = None
            for finishing in (False, True):
                if len(fixed_u) or box is not None:
                    new = np.empty(n)
                    new[free] = x_free
                    new[fixed_u] = fixed_t
                else:
                    new = x_free
                if box is not None:
                    # Each node's own balance at the new temperatures: the
                    # air takes what everything convects into it less what
                    # the vent carries out; the radiation node keeps nothing.
                    new[air_u] = float(g_air_acc @ new) / max(float(g_air_acc.sum()) + g_vent,
                                                             1e-30)
                    new[rad_u] = float(g_rad_acc @ new) / max(float(g_rad_acc.sum()), 1e-30)
                    if not finishing:
                        if accel is None:
                            box_hist.append(np.array([new[air_u], new[rad_u]]))
                        if len(box_hist) == 3:
                            x0, x1, x2 = box_hist
                            d1, d2 = x1 - x0, x2 - x1
                            dd = d2 - d1
                            den = float(dd @ dd)
                            if den > 1e-300:
                                x = x2 - float(d2 @ dd) / den * d2
                                aitken = (float(x[0]), float(x[1]))
                            box_hist.clear()
                    if aitken is not None:
                        new[air_u], new[rad_u] = aitken
                change = (work.kernels.maximum(new, rise) if work.kernels is not None
                          else float(np.max(np.abs(new - rise))) if n else 0.0)
                if quick or finishing or not (change < tol_k or iterations == max_iter):
                    break
                if checked is not None:
                    # Only the maximum change was read between the card's
                    # exact host check and this test. No coefficient, right
                    # hand side or temperature has changed.
                    x_free = _close_balance(a_ff, rhs, x_free, residual_sum=checked, total=total)
                else:
                    x_free = self._solve_step(a_ff, rhs, x_free, factor, iterations, rtol,
                                              finish=True)
            # Internal conduction cancels from the total heat balance.
            # Use the correction only for the next iteration. A plain step
            # decides convergence and supplies the temperatures and heat.
            if balance_guess and iterations <= 2 and iterations < max_iter and change >= tol_k:
                new = self._balance_guess(new, change, ambient_c, power_in, faces,
                                          bodies, edge_u, edge_a)
            changes.append(change)
            method = factor["method"]
            if accel is not None and change >= tol_k and iterations < max_iter:
                # The coefficients for the next iteration taken at the
                # accelerated temperatures; the last iteration's answer is
                # always a plain step (the exact solution of its system).
                if iterations == ANDERSON_SKIP + 1 and work.kernels is not None and not self.extras:
                    # The first Anderson step returns its plain input.
                    # Most exchanges stop before there is a second step.
                    # Defer the history copies and norm until then. No
                    # add-on can retain and change either vector here.
                    pending = (rise, new)
                    rise = new
                elif iterations > ANDERSON_SKIP:
                    if pending is not None:
                        accel.next(*pending)
                        pending = None
                    rise = accel.next(rise, new)
                else:
                    rise = new
            else:
                rise = new
            # The air for the next iteration, marched down the flow over the
            # temperatures just solved (the coefficients this iteration used).
            for name, face, layer, _area in faces:
                if face.stream is not None:
                    # The face's exchange with its air, and the bodies' and
                    # sinks' on it at their nodes: conductance (W/K) and
                    # conductance x rise (W).
                    g = g_face[name][0].copy()
                    gt = g * rise[layer * nn:(layer + 1) * nn]
                    for fn, node, u, gk in on_air:
                        if fn == name:
                            g[node] += gk
                            gt[node] += gk * rise[u]
                    new_in, new_out = face.stream.march(g, gt)
                    change = max(change, float(np.max(np.abs(new_out - air[name]))))
                    air[name], air_in[name] = new_out, new_in
            if streamed:
                # Irons-Tuck (vector Aitken) on the incoming air every third
                # iteration: the air lagging the board is a slow, nearly
                # geometric mode in a starved channel.
                history.append({k: air_in[k].copy() for k in streamed})
                if len(history) == 3:
                    x0, x1, x2 = (np.concatenate([h[k] for k in sorted(streamed)])
                                  for h in history)
                    d1, d2 = x1 - x0, x2 - x1
                    dd = d2 - d1
                    den = float(dd @ dd)
                    if den > 1e-300:
                        x = x2 - float(d2 @ dd) / den * d2
                        at = 0
                        for k in sorted(streamed):
                            air_in[k] = x[at:at + nn]
                            at += nn
                    history.clear()
            if on_step is not None:
                try:
                    on_step(iterations, change)
                except BaseException:
                    if factor.get("release") is not None:
                        factor["release"]()
                    if factor.get("ahead") is not None:
                        factor.pop("ahead").drop()
                    raise
            if change < tol_k:
                converged = not preview
                break

        if factor.get("pardiso") is not None:
            factor["pardiso"].factor_token = work.factor_token if workspace is not None else None
            _keep(factor["pardiso"])
        elif solved_air and factor.get("method") == "superlu":
            work.keep_lu(factor)
        elif factor.get("release") is not None:
            factor["release"]()
        if factor.get("ahead") is not None:
            factor.pop("ahead").drop()         # never needed (the kept one served)
        edge_air = 0.0
        if box is not None:
            # Inside, heat goes to the box's air and radiation nodes: the
            # routes below are measured against them.
            rise_of = dict.fromkeys(rise_of, float(rise[rad_u]))
            edge_rise = float(rise[rad_u])
            edge_air = float(rise[air_u])
            for name, face, _l, _a in faces:
                if face.stream is None:
                    air[name] = np.full(nn, edge_air)
            body_g = {u: (g1, g2, edge_air, edge_rise)
                      for u, (g1, g2, _ar, _sr) in body_g.items()}
            sink_state = {u: (g1, g2, edge_air, x, how)
                          for u, (g1, g2, _ar, x, how) in sink_state.items()}
        # Heat routes, with the coefficients the last solve used (consistent
        # with its temperatures to within the tolerance).
        routes: dict[str, float] = {}
        # The Newton correction vector is free after the last solve.
        moved = (np.empty(0) if quick else np.subtract(rise[:merged.film_rows],
                                                       rise_coef[:merged.film_rows], out=newton))
        if edge_u is not None and not quick:
            r = rise[edge_u]
            routes["board edge convection"] = float((g_edge[0] * (r - edge_air)).sum())
            routes["board edge radiation"] = float((g_edge[1] * (r - edge_rise)).sum()
                                                   + ((newt_edge * moved[edge_u]).sum()
                                                      if len(newt_edge) else 0.0))
        parts_out: dict[str, PartResult] = {}
        case_conv = case_rad = 0.0
        bodies_c: dict[str, float] = {}
        for b, u in bodies:
            tb = ambient_c + float(rise[u])
            bodies_c[b.designator] = tb
            if quick:
                continue
            g_conv, g_rad, ar, sur_rise_b = body_g.get(
                u, (0.0, 0.0, 0.0, rise_of[face_of.get(b.layer, "top")]))
            case_conv += g_conv * (rise[u] - ar)
            case_rad += (g_rad * (rise[u] - sur_rise_b)
                         + newt_body.get(u, 0.0) * moved[u])
        sinks_out: dict[str, SinkResult] = {}
        sink_parts: dict[str, tuple[str, float, str]] = {}
        sink_conv = sink_rad = 0.0
        two_r_names = {p.designator for p in self.two_r_parts()}
        link_heat: dict[tuple[str, str], float] = {}
        for u, to, s, lk, g in links:
            target = self._link_target(s, lk, to)
            if target is None:
                continue
            a, w = target
            link_heat[(s.designator, lk.designator)] = float(g * ((rise[a] * w).sum() - rise[u]))
        for s, u, tos in sinks:
            g_conv, g_rad, ar, _g, how = sink_state[u]
            ts = float(rise[u])
            heat_c = g_conv * (ts - ar)
            heat_r = (g_rad * (ts - rise_of[face_of.get(s.layer, "top")])
                     + newt_sink.get(u, 0.0) * float(rise[u] - rise_coef[u]))
            sink_conv += heat_c
            sink_rad += heat_r
            heat = heat_c + heat_r
            per_part = {}
            kinds = []
            for lk, to in zip(s.all_links(), tos, strict=True):
                kind = ("board" if to is None else
                        "case" if lk.designator in two_r_names else "body")
                kinds.append(kind)
                w_in = link_heat.get((s.designator, lk.designator), 0.0)
                per_part[lk.designator] = w_in
                sink_parts[lk.designator] = (s.designator, w_in, kind)
            sinks_out[s.designator] = SinkResult(
                s.designator, ambient_c + ts, float(heat), ambient_c + ar,
                (ts - ar) / heat if heat > 1e-12 else None, how, kinds[0], per_part)
        k2 = 0
        for part in self.parts:
            board_t = ambient_c + float((rise[self.uid(part.layer, part.nodes)]
                                         * part.weights).sum())
            sp_ = sink_parts.get(part.designator)
            t_sink = sinks_out[sp_[0]].t_c if sp_ is not None else None
            sink_w = sp_[1] if sp_ is not None else 0.0
            edge_t = (ambient_c + float((rise[self.uid(part.layer, part.ref_nodes)]
                                         * part.ref_weights).sum())
                      if len(part.ref_nodes) else None)
            if part.two_resistor:
                assert part.theta_jb is not None and part.theta_jc is not None
                tj = ambient_c + rise[self.n_board + 2 * k2]
                tc = ambient_c + rise[self.n_board + 2 * k2 + 1]
                to_case = (tj - tc) / part.theta_jc
                parts_out[part.designator] = PartResult(
                    part.designator, part.power_w, float(tj), float(tc), board_t,
                    to_board_w=float(part.power_w - to_case), to_case_w=float(to_case),
                    t_body_c=float(tc),
                    t_sink_c=t_sink, sink_w=sink_w, t_board_edge_c=edge_t)
                k2 += 1
            else:
                parts_out[part.designator] = PartResult(
                    part.designator, part.power_w, board_t, None, board_t,
                    to_board_w=part.power_w, to_case_w=0.0,
                    t_body_c=bodies_c.get(part.designator),
                    t_sink_c=t_sink, sink_w=sink_w)
        if bodies:
            routes["part case convection"] = float(case_conv)
            routes["part case radiation"] = float(case_rad)
        if sinks:
            routes["heatsink convection"] = float(sink_conv)
            routes["heatsink radiation"] = float(sink_rad)
        # The heat each chassis contact takes out (W), by name (contacts of
        # one name together), whether through a resistance or held.
        contacts_w: dict[str, float] = {}
        if self.contacts:
            cw = 0.0
            for c in self.contacts:
                r = rise[self.uid(c.layer, c.nodes)]
                tc = (c.t_c if c.t_c is not None else ambient_c) - ambient_c
                w = float((c.h * c.area_mm2 * 1e-6 * (r - tc)).sum())
                contacts_w[c.name] = contacts_w.get(c.name, 0.0) + w
                cw += w
            routes["chassis contacts"] = cw
        extras_out: dict[str, Any] = {}
        for ex, base in zip(self.extras, self.extra_bases(), strict=False):
            ex_routes, extras_out[ex.name] = ex.report(self, base, rise, ambient_c, t_sur)
            routes.update(ex_routes)
        if len(fixed_u):
            # A fixed node's equation is A theta = q + R, R the heat the
            # region puts in; what it takes out is -R. Its own convection is
            # already in the face routes (A includes it).
            residual = a_full @ rise - rhs_full
            taken = -residual[fixed_u]
            routes["fixed regions"] = float(taken.sum())
            per = np.bincount(fixed_owner, weights=taken, minlength=len(self.fixed))
            for f, w in zip(self.fixed, per, strict=True):
                contacts_w[f.name] = contacts_w.get(f.name, 0.0) + float(w)
        if sun_w > 0:
            # Heat coming in, so negative: the routes still add up to the
            # power dissipated.
            routes["sun absorbed"] = -sun_w
        t_nodes = ambient_c + rise[:self.n_board].reshape(self.n_layers, nn)
        air_c = {name: ambient_c + air[name] for name, face, _l, _a in faces
                 if face.stream is not None}
        solve_s = time.perf_counter() - t0
        #: Every unknown's rise (K) at this answer: the next solve's start.
        if work.predict:
            work.record_step(previous if converged else None, rise)
        self.last_rise = rise if workspace is not None and not self.extras else rise.copy()
        result = ThermalResult(
            t_nodes=t_nodes, ambient_c=ambient_c, parts=parts_out, routes_w={} if quick else routes,
            face_h=face_h, face_h_rad_mean=h_rad_mean, iterations=iterations,
            converged=converged, power_in_w=power_in, balance_error_w=float("nan"),
            solve_s=solve_s, method=method,
            info={"unknowns": n, "nodes": nn, "layers": self.n_layers,
                  "triangles": m.n_tris, **({"preview": True} if preview else {})},
            bodies_c=bodies_c, sinks=sinks_out,
            sink_parts=sink_parts,
            air_c=air_c, surround_c=t_sur, contacts_w=contacts_w,
            surround_faces_c=dict(sur_of), sun_w=sun_w, extras=extras_out)
        if not quick:
            report = _ExchangeReport(result, rise, moved, air, rad_rise if box is None else rise_of,
                                     g_face, newt_face)
            if work.defer_reports and not preview and not self.extras and not streamed:
                work._report = report
                result.info["report_pending"] = True
            else:
                report.finish(work)
        return result

    def can_balance_guess(self, ambient_c: float, tol_k: float) -> bool:
        """The initial heat balance assumes simple, continuous surface losses."""
        return (tol_k == 1e-3 and not self.fixed and not self.extras
                and not self.contacts and not self.sinks and self.node_heat_w is None
                and all(f.h_mode == H_NATURAL and f.stream is None and f.solved_h is None
                        and f.solved_air_rise is None and f.solved_t_sur is None
                        and continuous_natural_h(f.kind, ambient_c, f.length_m, f.p_ratio)
                        for f in (self.top, self.bottom))
                and all(b.solved_g is None and b.solved_t_sur is None for b in self.bodies))

    def _balance_guess(self, rise, change, ambient, power, faces, bodies, edge_u, edge_a):
        """One scalar Newton step towards the rise that sheds the power.
        Faces use the correlation's local slope and the radiation tangent.
        For the smaller surfaces use a rough combined slope between the
        secant and 1.25 times it (natural convection varying as ΔT^¼)."""
        heat = slope = 0.0
        nn = self.mesh.n_nodes
        for _, face, layer, area in faces:
            total = area.sum()
            if total <= 0:
                continue
            dt = rise[layer * nn:(layer + 1) * nn]
            weighted = dt * area
            theta = weighted.sum() / total
            if theta <= 0:
                return rise
            at = face.h_conv(ambient + theta, ambient)
            above = face.h_conv(ambient + theta + 0.01, ambient)
            if at.correlation != above.correlation:
                return rise
            heat += at.h * theta * total * 1e-6
            slope += (at.h + theta * (above.h - at.h) / 0.01) * total * 1e-6
            if face.radiation:
                ts, tr = dt + ambient + KELVIN, ambient + KELVIN
                square = ts * ts
                factor = face.emissivity * SIGMA_SB * 1e-6
                heat += factor * (weighted * (ts + tr) * (square + tr * tr)).sum()
                slope += 4 * factor * (area * ts * square).sum()
        if edge_u is not None and edge_a is not None:
            hc, hr = self._edge_terms(edge_u, edge_a, rise, ambient, ambient)
            heat += (rise[edge_u] * (hc + hr)).sum()
            slope += (hc + hr).sum() * 1.2
        for body, u in bodies:
            hc, hr = self._body_air(body, ambient + rise[u], ambient, ambient)
            heat += rise[u] * (hc + hr)
            slope += (hc + hr) * 1.2
        if not (slope > 0 and np.isfinite(heat)):
            return rise
        # Keep a correction smaller than the step and above ambient.
        shift = min((power - heat) / slope, 0.75 * change)
        if shift < 0:
            shift = max(shift, -0.75 * min(change, max(0.0, rise.min())))
        return rise + shift

    def _start_rise(self, power_w: float, ambient_c: float, t_sur: float, faces) -> float:
        """A first guess at the board's rise (K): the uniform rise at which
        its open faces, at their own convection and radiation coefficients,
        would shed *power_w*. Only where the coefficient iteration starts;
        0 when there is nothing to shed or no face to shed it from."""
        if power_w <= 0:
            return 0.0
        dt = 10.0
        areas = [(face, float(a.sum()) * 1e-6) for _name, face, _layer, a in faces]
        for _ in range(30):
            g = 0.0
            for face, a_m2 in areas:
                if a_m2 <= 0:
                    continue
                t = ambient_c + dt
                h = face.h_conv(t, ambient_c).h
                if face.radiation:
                    h += float(radiation_h(face.emissivity, t, t_sur))
                g += h * a_m2
            if g <= 0:
                return 0.0
            new = power_w / g
            if abs(new - dt) < 1e-3 * max(dt, 1.0):
                dt = new
                break
            dt = 0.5 * (dt + new)
        return float(min(dt, START_GUESS_MAX_K))

    @staticmethod
    def _solve_step(a: sp.csr_matrix, b: np.ndarray, x0: np.ndarray, factor: dict,
                    iteration: int, rtol: float = 1e-12, forcing: float = 0.0,
                    finish: bool = False, refine: bool = True) -> np.ndarray:
        """One solve of the coefficient iteration.

        Only the diagonal (the face coefficients) changes between iterations,
        and less each time, so the matrix is factorised on the first
        ``factor["first"]`` iterations (default :data:`FACTOR_ITERATIONS`)
        and then reused as the preconditioner of a conjugate-gradient solve
        (:func:`_pcg`), which then takes a few back-substitutions instead of
        a new factorisation. After a CG solve that needed more than
        :data:`REFACTOR_CG_STEPS` back-substitutions, the next iteration
        factorises afresh; one that would need over twice as many stops and
        factorises at once. A new factorisation keeps the PARDISO handle of
        the last, so its analysis is reused (:class:`_Pardiso`).
        ``factor["kept"]``: the handle is the last solve's
        (:data:`KEEP_FACTOR`), used from the first iteration when this
        matrix has its pattern.

        *forcing*: the CG solve may stop early (:data:`CG_FORCING`);
        ``factor["loose"]`` then says the answer is not known to be to
        *rtol*. *finish*: take such an answer (*x0*) on to *rtol*, whatever
        the iteration. *refine*: a direct solve is refined once; without,
        it counts as loose (finishing then checks its residual, and refines
        it by a CG step if it must)."""
        first = factor.get("first", FACTOR_ITERATIONS)
        factor.pop("checked_balance", None)
        factor.pop("checked_total", None)
        factor["loose_last"] = factor.get("loose", True) if finish else True
        factor["loose"] = False
        handle = factor.get("pardiso")
        kernels = factor.get("kernels")
        pattern = factor.get("pattern")
        mv = _parallel_matvec(a, kernels, buffer=factor.get("product_buffer"),
                              residual=factor.get("residual_buffer"))
        if isinstance(mv, _CompiledProduct):
            mv.laminate = factor.get("laminate")
        if (board_gpu := factor.get("board_gpu")) is not None:
            if finish and not factor["loose_last"]:
                return _close_balance(a, b, x0, mv, kernels)
            # The card only reads this matrix. Use the same host reduction
            # as _close_balance, during the solve. Even a rejected candidate
            # must wait for this read before scalar or matrix reuse.
            job = None
            if (finish or iteration > 1) and a.shape[0] >= OVERLAP_BALANCE_ROWS:
                pool, workers = _matrix_workers()
                if workers > 1:
                    try:
                        job = pool.submit(_balance_sum, a.data, np.getbufsize())
                    except RuntimeError:
                        pass  # No worker available. _close_balance will sum the matrix.
            try:
                candidate = board_gpu.solve(a, b, x0, factor["merged"], mv, kernels, rtol, forcing)
            finally:
                total = job.result() if job is not None else None
            if candidate is not None:
                # Keep both CPU options until the card has actually
                # passed the host residual test on the first matrix.
                if handle is not None:
                    handle.release()
                    factor.update(pardiso=None, release=None, kept=False)
                if factor.get("ahead") is not None:
                    factor.pop("ahead").drop()
                x, tight = candidate
                factor.update(method="gpu-pcg", loose=not tight)
                checked = (mv.checked_balance(a, b, x)
                           if tight and isinstance(mv, _CompiledProduct) else None)
                if finish:
                    return _close_balance(a, b, x, mv, kernels, residual_sum=checked, total=total)
                if checked is not None:
                    factor["checked_balance"] = checked
                    factor["checked_total"] = total
                return x
            factor.pop("board_gpu")
        if handle is not None and not handle.same_workers():
            # A retained factor may have come from a different worker
            # with its own oneMKL limit. Reanalyse on the current one.
            handle.release()
            factor.pop("solve", None)
            factor.update(pardiso=None, release=None, kept=False, carried=False)
            handle = None
        exact = False
        if factor.pop("kept", False) and handle is not None:
            # The last solve's factorisation: this matrix's own when it was
            # made from these very values (the same model again: solved as a
            # first solve is, to the same bits), its preconditioner when it
            # has the same pattern, else of no use.
            if not a.has_sorted_indices:
                a.sort_indices()
            if (pattern is not None and handle.pattern is pattern) or handle.matches(a):
                handle.pattern = pattern
                exact = handle.made_from(a)
                factor.update(solve=handle.solve, method="pardiso", release=handle.release,
                              carried=not exact)
            else:
                handle.release()
                handle = None
                factor.update(pardiso=None, release=None)
        if exact or handle is None:
            # The flag applies only to a retained numeric factorisation.
            factor.pop("refactor", None)
        use_cg = factor.get("solve") is not None and not exact
        if finish and not factor.get("loose_last", True):
            # Already to the tolerance: only the balance to close.
            return _close_balance(a, b, np.asarray(x0, dtype=np.float64), mv, kernels)
        if use_cg and not finish:
            use_cg = ((iteration > first or factor.get("carried", False))
                      and not factor.pop("refactor", False))
        if use_cg:
            guard = handle is not None or factor.get("carried", False)
            x, used, reached, tight = _pcg(a, b, x0, factor["solve"], rtol, forcing,
                                           patience=2 * REFACTOR_CG_STEPS if guard else 0,
                                           matvec=mv, kernels=kernels)
            factor["backsubs"] = factor.get("backsubs", 0) + used
            if reached:
                factor["cg"] = factor.get("cg", 0) + 1
                factor["loose"] = not tight
                if used > REFACTOR_CG_STEPS:
                    if handle is not None:
                        factor["refactor"] = True
                    else:
                        factor["lu_pattern"] = None
                return _close_balance(a, b, x, mv, kernels) if finish else x
        if not exact:
            if handle is None and factor.get("release") is not None:
                factor["release"]()
            if handle is None and factor.get("ahead") is not None:
                # Its pattern reordered ahead (:class:`_Ahead`): only the
                # numbers are left (a matrix with another pattern is
                # analysed afresh by the same handle).
                handle = factor.pop("ahead").take()
            # A retained SuperLU callable owns the old factors. Drop it
            # before allocating a replacement.
            factor.pop("solve", None)
            solve, method, release, handle = _solver(
                a, handle, symmetric_order=factor.get("symmetric_order", False))
            if handle is not None:
                handle.pattern = pattern
                handle.from_air = factor.get("solved_air", False)
            else:
                factor["lu_pattern"] = pattern
            factor.update(solve=solve, method=method, release=release, pardiso=handle,
                          carried=False)
            factor["factorised"] = factor.get("factorised", 0) + 1
        solve = factor["solve"]
        x = np.asarray(solve(b))
        factor["backsubs"] = factor.get("backsubs", 0) + 1
        if factor["method"] == "pardiso" and not (refine or finish):
            factor["loose"] = True
        elif factor["method"] == "pardiso":
            # One step of iterative refinement, here only (PARDISO's own,
            # iparm 8, would add a back-substitution to every CG step too):
            # the two-level factorisation's rounding left the routes' sum off
            # the power by 2e-9 of it on a badly conditioned plate (layers
            # joined through 1e-9 m^2 K/W); one step takes it to ~4e-11.
            x = x + np.asarray(solve(b - mv(x)))
            factor["backsubs"] += 1
        return _close_balance(a, b, x, mv, kernels) if finish else x

    # --- a part's heat routes -------------------------------------------------

    def part_routes(self, result: ThermalResult, part: PartThermal) -> dict[str, float]:
        """Where a part's heat goes (W), from the solved temperatures:

        * ``case to air``: off the part's body (its case): what reaches it
          through theta_JC (two-resistor parts) and across the gap from the
          board under it, less what goes on into its heatsink;
        * ``heatsink``: through its heatsink to the air;
        * ``vias``: down (or up) the plated barrels inside its footprint to
          the next copper layer;
        * ``coin``: down (or up) the copper coins' metal inside its
          footprint to the next copper layer;
        * ``laminate``: through the laminate under its footprint to the next
          copper layer;
        * ``board face to air``: off the board's own open face inside the
          footprint;
        * ``sideways``: out of the footprint in the mounting layer (the rest).

        These are the *net* flows across the footprint's boundary: a
        neighbouring part's heat passing through it mixes in, so they add up
        to the part's power only when it is the one heating that area."""
        pr = result.parts[part.designator]
        sp_ = result.sink_parts.get(part.designator)
        sink_w = float(pr.sink_w) if sp_ is not None else 0.0
        from_board = sp_ is not None and sp_[2] == "board"
        out = {"case to air": float(pr.to_case_w + pr.gap_w - (0.0 if from_board else sink_w)),
               "heatsink": sink_w, "vias": 0.0, "coin": 0.0, "laminate": 0.0,
               "board face to air": 0.0}
        foot = np.asarray(part.footprint_nodes, dtype=np.int64)
        li = part.layer
        t = result.t_nodes
        amb = result.ambient_c
        if foot.size:
            if self.n_layers > 1:
                other = li + 1 if li == 0 else li - 1
                lo = min(li, other)
                node_a = self.mesh.node_area() * 1e-6
                # Into the laminate: to the next layer, or to the nearest
                # hidden sheet when it is cut (one step of the chain).
                hidden = result.t_hidden[lo] if lo < len(result.t_hidden) else []
                t_next = (t[other] if not hidden else hidden[0] if li == lo else hidden[-1])
                g = node_a[foot] * (len(hidden) + 1) / max(self.r_between[lo], 1e-12)
                out["laminate"] = float((g * (t[li][foot] - t_next[foot])).sum())
                in_foot = set(foot.tolist())
                via = 0.0
                for br in self.barrels:
                    if br.node in in_foot and br.top <= lo and br.bottom >= lo + 1:
                        gb = (self.k_copper_barrel * 1e-3 * br.area_mm2
                              / max(self.layer_pitch_mm(lo), 1e-6))
                        bn, bw = br.spread()
                        via += gb * float((bw * (t[li][bn] - t[other][bn])).sum())
                out["vias"] = float(via)
                coin = 0.0
                for c in self.coins:
                    inside = np.isin(c.nodes, foot)
                    if inside.any():
                        n_in = c.nodes[inside]
                        coin += float((c.joins(lo)[inside]
                                       * (t[li][n_in] - t[other][n_in])).sum())
                out["coin"] = coin
            name, face = (("top", self.top) if li == 0 else ("bottom", self.bottom))
            a_open = self._face_area(li == 0)[foot] * 1e-6
            tf = t[li][foot]
            hc = result.face_h[name].h if name in result.face_h else 0.0
            hr = (radiation_h(face.emissivity, tf, amb) if face.radiation
                  else np.zeros(len(foot)))
            out["board face to air"] = float(((hc + hr) * a_open * (tf - amb)).sum())
        out["sideways"] = float(pr.to_board_w - pr.gap_w - out["vias"] - out["coin"]
                                - out["laminate"]
                                - out["board face to air"] - (sink_w if from_board else 0.0))
        return out

    # --- derived fields -----------------------------------------------------

    def heat_flow_density(self, result: ThermalResult) -> np.ndarray:
        """(L, N) in-plane heat flow per unit width (W/m) at each node: the
        triangles' ``s_e |grad T|`` averaged onto their nodes, area-weighted."""
        m = self.mesh
        p = m.xy[m.tris]
        area = np.maximum(m.tri_area, 1e-30)
        b = np.stack([p[:, 1, 1] - p[:, 2, 1], p[:, 2, 1] - p[:, 0, 1],
                      p[:, 0, 1] - p[:, 1, 1]], axis=1)
        c = np.stack([p[:, 2, 0] - p[:, 1, 0], p[:, 0, 0] - p[:, 2, 0],
                      p[:, 1, 0] - p[:, 0, 0]], axis=1)
        s = self.sheet_conductance()
        out = np.zeros((self.n_layers, m.n_nodes))
        w = m.node_area()
        for li in range(self.n_layers):
            t = result.t_nodes[li][m.tris]
            gx = (b * t).sum(axis=1) / (2 * area)       # K/mm
            gy = (c * t).sum(axis=1) / (2 * area)
            q = s[li] * np.hypot(gx, gy) * 1e3          # W/m
            acc = np.zeros(m.n_nodes)
            for k in range(3):
                np.add.at(acc, m.tris[:, k], q * area / 3.0)
            out[li] = acc / np.maximum(w, 1e-30)
        return out

    def power_density(self, result: ThermalResult | None = None) -> np.ndarray:
        """(L, N) heat input per area (W/m^2) at each node, from the parts
        put into the board directly and through their theta_JB or pad tie.
        With *result*, a tied or two-resistor part's heat is what crosses
        each pad's link at the solved temperatures; without, its power shared
        by the pads' weights."""
        q = np.zeros((self.n_layers, self.mesh.n_nodes))
        for part in self.parts:
            pr = result.parts.get(part.designator) if result is not None else None
            if pr is not None and (part.tied or part.two_resistor) and len(part.nodes):
                assert result is not None
                t_pads = result.t_nodes[part.layer][part.nodes]
                if part.tied:
                    # The node joins only its pads, so it stands P r above
                    # their weighted mean, and each pad takes g w (T - T_pad).
                    assert part.pad_tie_k_per_w is not None
                    g = 1.0 / max(part.pad_tie_k_per_w, 1e-9)
                    t_node = float((t_pads * part.weights).sum()) + part.power_w / g
                else:
                    assert part.theta_jb is not None
                    g = 1.0 / max(part.theta_jb, 1e-9)
                    t_node = pr.t_junction_c
                np.add.at(q[part.layer], part.nodes, g * part.weights * (t_node - t_pads))
                continue
            np.add.at(q[part.layer], part.nodes, part.power_w * part.weights)
        if self.node_heat_w is not None:
            q += np.asarray(self.node_heat_w).reshape(q.shape)
        a = np.maximum(self.mesh.node_area(), 1e-30) * 1e-6
        return q / a[None, :]


__all__ = ["BOARD_PATH_EP", "BOARD_PATH_PADS", "FACE_DOWN", "FACE_UP", "FACE_VERTICAL",
           "AirStream", "Barrel", "ContactNodes", "Face", "FixedRegion", "SinkLink", "SinkNode",
           "SinkResult",
           "H_FIXED", "H_FORCED", "H_NATURAL", "PartResult", "PartThermal",
           "SheetLayer", "ThermalModel", "ThermalResult"]
