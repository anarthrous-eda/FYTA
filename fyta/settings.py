"""The thermal model's settings: one place for every user choice.

Each setting that trades accuracy for speed, or stands in for something the
design does not say (orientation, air, emissivity), is listed in the
report's assumptions (:meth:`ThermalSettings.assumptions`), as PLAN section 8
asks. Saved in the project file as a plain dict.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from collections.abc import Mapping
from typing import Any

from fyta.cfd.quality import AIR_QUALITIES, quality_for
from fyta.thermal import materials as mt

ORIENTATIONS = ("horizontal", "vertical")
H_MODES = ("natural", "forced", "fixed")
AIR_INPUTS = ("speed", "volume", "fan")
#: The air model (``ThermalSettings.air_model``).
AIR_MODELS = ("correlations", "solved")
#: Each air model's name on screen and in the report.
AIR_MODEL_LABELS = {"correlations": "Correlations", "solved": "Solved air (CFD)"}
#: Where the spread power goes: evenly over the whole board, or over the
#: bodies of the parts with no power of their own (by their area).
SPREAD_BOARD = "board"
SPREAD_UNPOWERED = "unpowered"
SPREAD_REGIONS = (SPREAD_BOARD, SPREAD_UNPOWERED)
#: Which face takes it: split by the area of the parts with no power on each
#: side, half each, or one side only.
SPREAD_BY_AREA = "by_area"
SPREAD_HALF = "half"
SPREAD_TOP = "top"
SPREAD_BOTTOM = "bottom"
SPREAD_SIDES = (SPREAD_BY_AREA, SPREAD_HALF, SPREAD_TOP, SPREAD_BOTTOM)
SPREAD_REGION_LABELS = {SPREAD_BOARD: "Evenly over the board",
                        SPREAD_UNPOWERED: "Over the parts with no power"}
SPREAD_SIDE_LABELS = {SPREAD_BY_AREA: "By part area on each side", SPREAD_HALF: "Half each side",
                      SPREAD_TOP: "Top only", SPREAD_BOTTOM: "Bottom only"}
#: The settings that make up the spread (the Conditions tab does not show
#: them: they are entered with the parts' power).
SPREAD_KEYS = ("spread_power_w", "spread_region", "spread_sides", "spread_parts")

#: How fine the mesh is (the names :mod:`fyta.thermal.mesh` sizes it by).
MESH_QUALITIES = ("draft", "standard", "fine")
MESH_QUALITY_LABELS = {"draft": "Draft", "standard": "Standard", "fine": "Fine"}

#: Plated barrel wall thickness assumed when the design gives none (mm), by
#: the kind of hole: through vias and plated component holes, blind vias,
#: buried vias, microvias. These are FYPA's defaults (fypa/altium/loader.py),
#: which it gives as IPC-6012 Class 3's minimum average copper. Checked only
#: against summaries of the standard, not its tables: 25 um for through
#: holes and vias in Class 3, 20 um in Class 2
#: (https://jlcpcb.com/blog/pcb-plating-thickness); 15 um average for buried
#: via cores and 12 um for microvias
#: (https://pcbi.azurewebsites.net/tech/ipcrequirementdifferences; search
#: snippets read 6 Dec 2026). A fabricator's own figure is better.
DEFAULT_PLATING_MM = 0.025
DEFAULT_PLATING_BLIND_MM = 0.025
DEFAULT_PLATING_BURIED_MM = 0.015
DEFAULT_PLATING_MICRO_MM = 0.012
#: The settings holding each kind's plating (the kinds are
#: :data:`fyta.thermal.barrels.KINDS`).
PLATING_KEYS = {"through": "via_plating_mm", "pth": "via_plating_mm",
                "blind": "plating_blind_mm", "buried": "plating_buried_mm",
                "micro": "plating_micro_mm"}
#: Which vias have their bore filled: as the design says (its IPC-4761
#: type and fill material), every via, or none.
FILL_AUTO = "auto"
FILL_ALL = "all"
FILL_NONE = "none"
FILL_MODES = (FILL_AUTO, FILL_ALL, FILL_NONE)
FILL_MODE_LABELS = {FILL_AUTO: "As the design says", FILL_ALL: "Every via filled",
                    FILL_NONE: "No via filled"}


@dataclass
class ThermalSettings:
    ambient_c: float = 25.0
    #: "horizontal" (top face up, bottom face down) or "vertical".
    orientation: str = "horizontal"
    #: "natural" (correlations), "forced" (flat plate at air_speed) or
    #: "fixed" (h_top / h_bottom).
    h_mode: str = "natural"
    h_top: float = 10.0
    h_bottom: float = 10.0
    air_speed_m_s: float = 1.0
    #: Where the air comes from, in the board's plane: degrees from +x
    #: (0: flowing along +x, 90: along +y).
    flow_angle_deg: float = 0.0
    #: "speed" (``air_speed_m_s``), "volume" (``air_volume_m3_h`` through a
    #: duct ``duct_width_mm`` x ``duct_height_mm``: speed = flow / area) or
    #: "fan" (the flow where ``fan_curve`` meets the system's resistance,
    #: ``system_dp_pa`` at ``system_flow_m3_h``, through the duct).
    air_input: str = "speed"
    #: A fan's curve: ``[[flow m^3/h, static pressure Pa], ...]``.
    fan_curve: list = field(default_factory=list)
    system_dp_pa: float = 20.0
    system_flow_m3_h: float = 30.0
    air_volume_m3_h: float = 30.0
    duct_width_mm: float = 100.0
    duct_height_mm: float = 30.0
    #: The bottom face sees the same air as the top, or its own speed.
    bottom_air_same: bool = True
    air_speed_bottom_m_s: float = 1.0
    #: Forced air: a local coefficient along the flow (high at the leading
    #: edge) instead of the plate's average.
    local_h: bool = False
    #: Forced air: the air warms as it passes the board, in a channel of
    #: this height over each face (a card cage, a lid), so parts downstream
    #: see warmer air.
    air_heating: bool = False
    channel_top_mm: float = 20.0
    channel_bottom_mm: float = 20.0
    #: Sideways mixing of the warming air between strips (mm, a lateral
    #: diffusion length; 0: none).
    air_mixing_mm: float = 0.0
    #: Forced air: wakes behind tall parts change the coefficient downstream
    #: (weaker in the recirculation, stronger where the flow reattaches).
    wakes: bool = False
    wake_factor: float = 0.7
    wake_peak: float = 1.3
    #: The board in a closed box (one air temperature inside), its walls
    #: losing heat to the room; ``box_vent_m3_h`` of air through it.
    enclosure: bool = False
    box_l_mm: float = 200.0
    box_w_mm: float = 150.0
    box_h_mm: float = 60.0
    box_wall_mm: float = 2.0
    box_wall_k: float = 167.0
    box_emissivity: float = 0.77
    box_vent_m3_h: float = 0.0
    #: The gap between the board's bottom face and the wall it faces (the
    #: floor, for a board lying flat): its standoffs' height. 0: not given.
    #: It moves no temperature; the Checklist judges the box's fit with it.
    box_standoff_mm: float = 0.0
    #: The air region round the board (:class:`fyta.cfd.region.AirRegion` as
    #: a dict: its six clearances and face conditions; empty: not set, so
    #: the box's own size places it). With it set, the box's size and the
    #: standoff above follow it (:func:`fyta.cfd.region.sync_box`).
    air_region: dict = field(default_factory=dict)
    #: The air model: "correlations" (the published formulas, fast) or
    #: "solved" (the air round the board solved, fyta.cfd.coupling).
    air_model: str = "correlations"
    #: Accuracy of the air solve only. Board triangle size is a separate choice.
    air_quality: str = "standard"
    #: Solved air's grid: its smallest cell (at the solids' faces) and its
    #: largest (mm).
    air_fine_mm: float = 2.0
    air_max_mm: float = 8.0
    #: Solved air's turbulence: "laminar" or "lvel" (fyta.cfd.turbulence).
    air_turbulence: str = "laminar"
    #: Solved air: the air's viscosity, conductivity and buoyancy at its own
    #: temperature (fyta.cfd.fv3d.air_properties), not fixed at the ambient.
    air_variable_properties: bool = True
    #: Solved air: the most air iterations a run takes (they share out
    #: between the exchanges with the board model).
    air_max_iterations: int = 3000
    #: Solved air: a fine grid only in a box round the board, nested in a
    #: coarse one over the region (fyta.cfd.nest), else one grid throughout.
    #: On a graphics card one grid is used either way (faster there).
    air_nest: bool = True
    #: Solved air: the equations' matrices and solves in "single" or
    #: "double" precision (the fields stay double), and where the linear
    #: solves run: "auto" (an NVIDIA card when there is one), "gpu" or "cpu".
    air_precision: str = "single"
    air_device: str = "auto"
    #: Optional sparse board solve for the correlations. Solved air has
    #: its own device selection and uses its own sensitivity checks.
    board_device: str = "cpu"
    #: Radiation surroundings at the air's temperature, or their own.
    surround_same: bool = True
    surround_c: float = 25.0
    #: The bottom face sees surroundings of its own (outdoors: the ground
    #: under a board whose top sees the sky); ``surround_c`` is then the
    #: top's. Only with ``surround_same`` off.
    surround_split: bool = False
    surround_bottom_c: float = 25.0
    #: A hot (or cold) object in view: an engine, an oven wall, a
    #: neighbouring card. It fills ``hot_view_top`` / ``hot_view_bottom`` of
    #: each face's view (the view factor, 0 - 1), black, at ``hot_object_c``;
    #: the surroundings fill the rest.
    hot_object: bool = False
    hot_object_c: float = 100.0
    hot_view_top: float = 0.2
    hot_view_bottom: float = 0.0
    #: Sun (or a lamp) on the board: the irradiance landing on each face
    #: (W/m^2), absorbed at ``solar_absorptivity`` (the parts' tops at the
    #: package's). In a box the sun falls on the box instead
    #: (``box_sun_lid_w_m2``, ``box_sun_side_w_m2``).
    sun: bool = False
    sun_top_w_m2: float = mt.SUN_PEAK_W_M2
    sun_bottom_w_m2: float = 0.0
    solar_absorptivity: float = field(
        default_factory=lambda: mt.solar_absorptivities()[mt.DEFAULT_SOLAR_BOARD].value)
    box_sun_lid_w_m2: float = mt.SUN_PEAK_W_M2
    #: On one of the box's long sides (length x height).
    box_sun_side_w_m2: float = 0.0
    box_absorptivity: float = field(
        default_factory=lambda: mt.solar_absorptivities()[mt.DEFAULT_SOLAR_BOX].value)
    #: Height above sea level (m): thinner air convects less.
    altitude_m: float = 0.0
    #: Chassis contacts: regions of a board face held at a temperature or
    #: joined to a chassis through a contact resistance
    #: (:class:`fyta.contacts.Contact` dicts).
    contacts: list = field(default_factory=list)
    #: Copper coins: solid metal blocks through the board's thickness
    #: (:class:`fyta.coins.Coin` dicts).
    coins: list = field(default_factory=list)
    #: The copper layer that is the board's metal base (an insulated metal
    #: substrate board): solid over the whole board, of ``base_metal`` (a
    #: :func:`fyta.thermal.materials.coin_materials` name); "" for none. Its
    #: thickness is the stackup's (set on the Stackup tab).
    base_layer: str = ""
    base_metal: str = mt.DEFAULT_COIN
    radiation: bool = True
    emissivity: float = field(
        default_factory=lambda: mt.emissivities()[mt.DEFAULT_EMISSIVITY].value)
    #: Dielectric used for plies with no material chosen.
    dielectric: str = mt.DEFAULT_DIELECTRIC
    conductor: str = mt.DEFAULT_CONDUCTOR
    #: Barrel wall of through vias and plated component holes (mm).
    via_plating_mm: float = DEFAULT_PLATING_MM
    #: Barrel wall of blind vias, buried vias and microvias (mm). A project
    #: saved before these existed takes ``via_plating_mm`` for all three.
    plating_blind_mm: float = DEFAULT_PLATING_BLIND_MM
    plating_buried_mm: float = DEFAULT_PLATING_BURIED_MM
    plating_micro_mm: float = DEFAULT_PLATING_MICRO_MM
    include_vias: bool = True
    #: One of :data:`FILL_MODES`: which vias have their bore filled.
    via_fill_mode: str = FILL_AUTO
    #: The fill (a :func:`fyta.thermal.materials.via_fills` name) of every
    #: via when ``via_fill_mode`` is "all", and of a via the design says is
    #: filled without naming a material FYTA knows.
    via_fill: str = mt.DEFAULT_VIA_FILL
    #: A fitted through-hole part's plated holes hold its soldered leads:
    #: their bores are solder (off: empty tubes, as a bare board).
    pth_solder: bool = True
    #: Join an exposed-pad package's junction to its exposed pad through
    #: theta_JC(bottom), instead of to all its pads through theta_JB.
    exposed_pad_path: bool = True
    #: Model the parts' 3D bodies: each loses heat from its top and sides,
    #: and the board under it is joined to it across the gap (off: a
    #: two-resistor part's case loses heat from its top only, and the board
    #: under it is simply covered).
    part_bodies: bool = True
    #: The board's edges lose heat by convection and radiation (off: the
    #: edges are adiabatic).
    board_edges: bool = True
    #: Thick laminate between two copper layers is cut by hidden sheets, so
    #: heat spreads through it as well as across it (off: one step from
    #: copper layer to copper layer).
    laminate_sheets: bool = True
    #: Largest mesh triangle (mm^2); 0 = automatic (~30 000 triangles).
    mesh_max_area_mm2: float = 0.0
    #: Copper edges are simplified by this much before meshing (mm).
    mesh_simplify_mm: float = 0.01
    #: How the mesh meets the copper (:mod:`fyta.thermal.mesh`): "auto"
    #: follows every copper edge unless the board is too dense, then
    #: "coverage" (each triangle its share of copper); "conforming" always
    #: follows every edge.
    mesh_mode: str = "auto"
    #: How fine the mesh is: "draft" (larger triangles, for quick runs while
    #: setting a design up), "standard" or "fine" (smaller, to check that an
    #: answer no longer moves with the mesh). It sizes the automatic largest
    #: triangle and the triangles near the hot parts
    #: (:data:`fyta.thermal.mesh.QUALITY_AREA`).
    mesh_quality: str = "standard"
    #: Iteration tolerance on the temperature (K).
    tolerance_k: float = 1e-3
    #: The spread ("peanut butter") power (W): the low-power parts' heat as
    #: one figure, spread over the board instead of entered part by part.
    #: It comes on top of the parts' own power.
    spread_power_w: float = 0.0
    #: :data:`SPREAD_BOARD` or :data:`SPREAD_UNPOWERED`.
    spread_region: str = SPREAD_BOARD
    #: One of :data:`SPREAD_SIDES`.
    spread_sides: str = SPREAD_BY_AREA
    #: The parts whose power a part import put into :attr:`spread_power_w`
    #: because it was under the small-parts figure: designator -> W. An
    #: import takes out the share of each part it gives a power before
    #: adding the new one, so importing again replaces a part's heat instead
    #: of counting it twice.
    spread_parts: dict = field(default_factory=dict)

    @property
    def spread_parts_w(self) -> float:
        """The small parts' share of the spread power (W)."""
        return float(sum(self.spread_parts.values()))
    #: A 3D model around the board (an enclosure, brackets): its file, where
    #: the board is in it, each part's role and material, the contacts
    #: (:class:`fyta.chassis.setup.ChassisSetup` as a dict; empty: none).
    chassis: dict = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any] | None) -> ThermalSettings:
        out = cls()
        for f in fields(cls):
            if d and f.name in d:
                try:
                    cur = getattr(out, f.name)
                    v = d[f.name]
                    setattr(out, f.name, type(cur)(v) if not isinstance(cur, bool)
                            else bool(v))
                except (TypeError, ValueError):
                    pass
        if d and "via_plating_mm" in d:
            # Saved when one plating served every barrel: it still does.
            for key in ("plating_blind_mm", "plating_buried_mm", "plating_micro_mm"):
                if key not in d:
                    setattr(out, key, out.via_plating_mm)
        if out.via_fill_mode not in FILL_MODES:
            out.via_fill_mode = FILL_AUTO
        if out.via_fill not in mt.via_fills():
            out.via_fill = mt.DEFAULT_VIA_FILL
        if out.air_input not in AIR_INPUTS:
            out.air_input = "speed"
        if out.mesh_mode not in ("auto", "conforming", "coverage"):
            out.mesh_mode = "auto"
        if out.mesh_quality not in MESH_QUALITIES:
            out.mesh_quality = "standard"
        if not 0 < out.spread_power_w < 1e6:    # negative, NaN or inf: none
            out.spread_power_w = 0.0
        parts: dict[str, float] = {}
        for des, w in (out.spread_parts.items() if isinstance(out.spread_parts, dict) else ()):
            try:
                w = float(w)
            except (TypeError, ValueError):
                continue
            if 0 < w < 1e6:
                parts[str(des)] = w
        out.spread_parts = parts
        if not 0 < out.box_standoff_mm < 1e6:   # negative, NaN or inf: not given
            out.box_standoff_mm = 0.0
        for key in ("hot_view_top", "hot_view_bottom", "solar_absorptivity",
                    "box_absorptivity"):
            v = getattr(out, key)
            setattr(out, key, min(max(v, 0.0), 1.0) if v == v else 0.0)
        for key in ("sun_top_w_m2", "sun_bottom_w_m2", "box_sun_lid_w_m2",
                    "box_sun_side_w_m2"):
            v = getattr(out, key)
            setattr(out, key, v if 0 <= v < 1e6 else 0.0)
        if out.spread_region not in SPREAD_REGIONS:
            out.spread_region = SPREAD_BOARD
        if out.spread_sides not in SPREAD_SIDES:
            out.spread_sides = SPREAD_BY_AREA
        curve = []
        for pt in out.fan_curve:
            try:
                q, p = float(pt[0]), float(pt[1])
            except (TypeError, ValueError, IndexError):
                continue
            if q >= 0 and p >= 0:
                curve.append([q, p])
        out.fan_curve = sorted(curve)
        out.contacts = [dict(c) for c in out.contacts if isinstance(c, dict)]
        out.coins = [dict(c) for c in out.coins if isinstance(c, dict)]
        out.base_layer = str(out.base_layer or "")
        if out.base_metal not in mt.coin_materials():
            out.base_metal = mt.DEFAULT_COIN
        if not isinstance(out.chassis, dict):
            out.chassis = {}
        if not isinstance(out.air_region, dict):
            out.air_region = {}
        if out.air_model not in AIR_MODELS:
            out.air_model = "correlations"
        if out.air_quality not in AIR_QUALITIES:
            out.air_quality = "standard"
        if out.air_turbulence not in ("laminar", "lvel"):
            out.air_turbulence = "laminar"
        if out.air_precision not in ("single", "double"):
            out.air_precision = "single"
        if out.air_device not in ("auto", "gpu", "cpu"):
            out.air_device = "auto"
        if out.board_device not in ("cpu", "gpu"):
            out.board_device = "cpu"
        if not 50 <= out.air_max_iterations <= 100000:
            out.air_max_iterations = 3000
        if not 0.05 <= out.air_fine_mm <= 50:
            out.air_fine_mm = 2.0
        if not out.air_fine_mm <= out.air_max_mm <= 500:
            out.air_max_mm = max(8.0, out.air_fine_mm)
        if out.orientation not in ORIENTATIONS:
            out.orientation = "horizontal"
        if out.h_mode not in H_MODES:
            out.h_mode = "natural"
        if out.dielectric not in mt.dielectrics():
            out.dielectric = mt.DEFAULT_DIELECTRIC
        if out.conductor not in mt.conductors():
            out.conductor = mt.DEFAULT_CONDUCTOR
        return out

    # --- derived -------------------------------------------------------------

    @property
    def flow_m3_h(self) -> float | None:
        """The volume flow through the duct (m^3/h), when the air is given as
        a volume or a fan; None for a speed."""
        if self.air_input == "volume":
            return self.air_volume_m3_h
        if self.air_input == "fan":
            from fyta.fans import operating_point
            op = operating_point(self.fan_curve, self.system_dp_pa, self.system_flow_m3_h)
            return op.flow_m3_h if op is not None else 0.0
        return None

    @property
    def top_speed_m_s(self) -> float:
        """The free-stream speed over the top face (m/s)."""
        q = self.flow_m3_h
        if q is not None:
            area = max(self.duct_width_mm * self.duct_height_mm, 1e-6) * 1e-6
            return q / 3600.0 / area
        return self.air_speed_m_s

    @property
    def bottom_speed_m_s(self) -> float:
        return self.top_speed_m_s if self.bottom_air_same else self.air_speed_bottom_m_s

    def plating_mm(self, kind: str) -> float:
        """The barrel wall (mm) of a hole of *kind*
        (:data:`fyta.thermal.barrels.KINDS`)."""
        return float(getattr(self, PLATING_KEYS.get(kind, "via_plating_mm")))

    def describe_plating(self) -> str:
        """The platings in words, in the units shown: one figure when every
        kind has the same."""
        from fyta import display_units as du
        t, bl, bu, mi = (self.via_plating_mm, self.plating_blind_mm, self.plating_buried_mm,
                         self.plating_micro_mm)
        if t == bl == bu == mi:
            return du.fmt_g(t, du.THIN)
        return (f"through and component holes {du.fmt_g(t, du.THIN)}, blind "
                f"{du.fmt_g(bl, du.THIN)}, buried {du.fmt_g(bu, du.THIN)}, microvias "
                f"{du.fmt_g(mi, du.THIN)}")

    def describe_spread(self) -> str:
        """The spread power in words ("" when there is none)."""
        if self.spread_power_w <= 0:
            return ""
        where = ("evenly over the board" if self.spread_region == SPREAD_BOARD
                 else "over the bodies of the parts with no power, by their area")
        side = {SPREAD_BY_AREA: "split between the sides by the area of the parts with no "
                                "power on each",
                SPREAD_HALF: "half on each side", SPREAD_TOP: "on the top side only",
                SPREAD_BOTTOM: "on the bottom side only"}[self.spread_sides]
        return f"{self.spread_power_w:.4g} W spread {where}, {side}"

    @property
    def t_surround_c(self) -> float:
        """The surroundings (deg C): both faces', or the top's when the
        bottom has its own."""
        return self.ambient_c if self.surround_same else self.surround_c

    @property
    def t_surround_bottom_c(self) -> float:
        if self.surround_same:
            return self.ambient_c
        return self.surround_bottom_c if self.surround_split else self.surround_c

    def face_surround_c(self, face: str) -> float:
        """What *face* ("top" / "bottom") radiates to, as one black
        surroundings temperature (deg C): the surroundings, and the hot
        object over its share of the view, ``T^4 = F T_obj^4 + (1 - F)
        T_sur^4`` (exact for a small grey face in black surroundings)."""
        from fyta.thermal.convection import KELVIN
        t_sur = self.t_surround_c if face == "top" else self.t_surround_bottom_c
        f = (self.hot_view_top if face == "top" else self.hot_view_bottom) \
            if self.hot_object else 0.0
        if f <= 0:
            return t_sur
        t4 = f * (self.hot_object_c + KELVIN) ** 4 + (1 - f) * (t_sur + KELVIN) ** 4
        return t4 ** 0.25 - KELVIN

    def sun_w_m2(self, face: str) -> float:
        """The irradiance landing on board face *face* (W/m^2): none in a
        box (the box shades it) or with the sun off."""
        if not self.sun or self.enclosure:
            return 0.0
        return self.sun_top_w_m2 if face == "top" else self.sun_bottom_w_m2

    def box_sun_w(self) -> float:
        """The sun the box's walls absorb (W): on its lid and one long side."""
        if not (self.sun and self.enclosure):
            return 0.0
        lid = self.box_l_mm * self.box_w_mm * 1e-6
        side = self.box_l_mm * self.box_h_mm * 1e-6
        return self.box_absorptivity * (self.box_sun_lid_w_m2 * lid
                                        + self.box_sun_side_w_m2 * side)

    def describe_outdoors(self) -> list[str]:
        """The sun, split surroundings and hot object in words (for the
        assumptions), in the units shown."""
        from fyta import display_units as du
        out = []
        if not self.surround_same and self.surround_split:
            out.append(f"The bottom face radiates to surroundings at "
                       f"{du.fmt_g(self.surround_bottom_c, du.TEMP)} (the ground, say), the "
                       f"top to {du.fmt_g(self.surround_c, du.TEMP)} (the sky), both black.")
        if self.hot_object and (self.hot_view_top > 0 or self.hot_view_bottom > 0):
            out.append(f"An object at {du.fmt_g(self.hot_object_c, du.TEMP)}, black, fills "
                       f"{self.hot_view_top:.0%} of the top face's view and "
                       f"{self.hot_view_bottom:.0%} of the bottom's: each face radiates to "
                       f"{du.fmt(self.face_surround_c('top'), du.TEMP)} (top) and "
                       f"{du.fmt(self.face_surround_c('bottom'), du.TEMP)} (bottom), the "
                       "fourth-power mean. The parts, edges and heatsinks see their face's.")
        if self.sun and self.enclosure:
            out.append(f"Sun on the box: {self.box_sun_lid_w_m2:g} W/m² on its lid, "
                       f"{self.box_sun_side_w_m2:g} W/m² on one long side, absorbed at "
                       f"{self.box_absorptivity:g}: {self.box_sun_w():.3g} W into its walls, "
                       "spread over them all (one wall temperature). Steady state at that sun: "
                       "conservative, since a real box's mass and the moving sun lower the peak.")
        elif self.sun:
            out.append(f"Sun on the board: {self.sun_top_w_m2:g} W/m² on the top face, "
                       f"{self.sun_bottom_w_m2:g} W/m² on the bottom, absorbed at "
                       f"{self.solar_absorptivity:g} by the board and "
                       f"{mt.solar_absorptivities()[mt.DEFAULT_SOLAR_PACKAGE].value:g} by the "
                       "parts' tops; heatsinks, the parts' sides and the edges take none, and "
                       "nothing shades anything. Steady state at that sun: conservative.")
        return out

    def assumptions(self) -> list[str]:
        """What these settings take as given, in words for the report, in the
        units shown (:mod:`fyta.display_units`)."""
        from fyta import display_units as du
        if self.surround_same:
            out = [f"Ambient air {du.fmt_g(self.ambient_c, du.TEMP)}; surroundings for "
                   "radiation at the same temperature, black (a large room)."]
        else:
            out = [f"Ambient air {du.fmt_g(self.ambient_c, du.TEMP)}; surroundings for "
                   f"radiation at {du.fmt_g(self.surround_c, du.TEMP)}, black."]
        out.extend(self.describe_outdoors())
        if self.altitude_m:
            from fyta.thermal.convection import pressure_ratio
            out.append(f"Altitude {self.altitude_m:g} m: air at {pressure_ratio(self.altitude_m):.3f}"
                       " atm (ISA), so convection is weaker than at sea level.")
        if self.h_mode == "natural":
            out.append(f"Natural convection in still air, board {self.orientation}; "
                       "coefficients from correlations at each face's mean temperature.")
        elif self.h_mode == "forced":
            q = self.flow_m3_h
            src = (f"{du.fmt(q, du.FLOW, '.3g')} through a "
                   f"{du.fmt_dims((self.duct_width_mm, self.duct_height_mm))} duct"
                   if q is not None else "")
            if self.air_input == "fan":
                src += (f", where the fan's curve meets the system's resistance "
                        f"({du.fmt_g(self.system_dp_pa, du.PRESSURE)} at "
                        f"{du.fmt_g(self.system_flow_m3_h, du.FLOW)}, "
                        "pressure drop with the flow squared)")
            speed = du.fmt(self.top_speed_m_s, du.SPEED, ".3g") + (f" ({src})" if src else "")
            if not self.bottom_air_same:
                speed += (f" over the top, {du.fmt_g(self.air_speed_bottom_m_s, du.SPEED)} "
                          "under the bottom")
            out.append(f"Forced convection, {speed}, flowing at {self.flow_angle_deg:g} deg "
                       "from the board's +x axis; flat-plate correlation over the board's "
                       "length along the flow, "
                       + ("local along the flow (Incropera eq. 7.23 / 7.36)."
                          if self.local_h else "averaged (a starting estimate)."))
            if self.air_heating:
                out.append(f"The air warms as it passes the board: channels "
                           f"{du.fmt_g(self.channel_top_mm, du.LENGTH_BIG)} (top) and "
                           f"{du.fmt_g(self.channel_bottom_mm, du.LENGTH_BIG)} (bottom) high, "
                           "each streamline taking the heat of the board under it, "
                           + (f"mixing sideways with a "
                              f"{du.fmt_g(self.air_mixing_mm, du.LENGTH_BIG)} diffusion "
                              "length (assumed)." if self.air_mixing_mm > 0
                              else "no mixing across the flow."))
            if self.wakes:
                out.append(f"Wakes behind parts taller than 1 mm: the coefficient x "
                           f"{self.wake_factor:g} up to 2 heights downstream (the "
                           f"recirculation), then x {self.wake_peak:g} at reattachment "
                           "falling back to 1 over 4 more heights. The distances follow "
                           "wall-mounted cube studies; the factors are assumptions.")
        else:
            out.append(f"Convection coefficients entered: top {self.h_top:g}, bottom "
                       f"{self.h_bottom:g} W/(m^2 K).")
        if self.radiation:
            out.append(f"Radiation on, emissivity {self.emissivity:g} on both faces.")
        else:
            out.append("Radiation off: temperatures are overstated at natural-convection h.")
        d = mt.dielectrics().get(self.dielectric)
        if d is not None:
            out.append(f"Dielectric default {d.name} (k_xy {d.k_xy:g}, k_z {d.k_z:g} "
                       f"W/(m K)). {d.assumption}".strip())
        c = mt.conductors().get(self.conductor)
        if c is not None:
            out.append(f"Copper k {c.k:g} W/(m K) ({c.name}). {c.assumption}".strip())
        if self.include_vias:
            out.append(f"Plated barrels: {self.describe_plating()} copper wall (assumed: "
                       "the design does not say).")
            fill = mt.via_fills().get(self.via_fill)
            k = ("the board's copper" if fill is None or fill.k is None
                 else f"{fill.k:g} W/(m K)")
            if self.via_fill_mode == FILL_ALL:
                out.append(f"Every via's bore filled with {self.via_fill} ({k}), whatever "
                           "the design says.")
            elif self.via_fill_mode == FILL_NONE:
                out.append("No via's bore filled, whatever the design says: the plated wall "
                           "alone carries the heat.")
            else:
                out.append("Via fill as the design says (its IPC-4761 type and fill "
                           "material): copper, solder and conductive paste by name; a fill "
                           f"with no material FYTA knows is taken as {self.via_fill} ({k}). "
                           "Tenting, plugging and capping change nothing.")
            out.append("Plated holes of fitted through-hole parts hold soldered leads: their "
                       "bores are taken as solder throughout (the lead itself usually "
                       "conducts better); parts with a single pad (mounting holes, test "
                       "points) and press-fit pins are not told apart, the first left empty."
                       if self.pth_solder else
                       "Plated component holes are empty tubes: the leads and solder in "
                       "them are left out.")
        else:
            out.append("Vias left out of the model.")
        if self.exposed_pad_path:
            out.append("Exposed-pad packages with a theta_JC(bottom): junction joined to the "
                       "exposed pad's copper through theta_JC(bottom); their leads' path is "
                       "left out.")
        if self.part_bodies:
            out.append("Part bodies: each body is one temperature, losing heat from its top "
                       "and sides by convection and radiation; the board under it loses none "
                       "to the air and, for parts without a two-resistor model, is joined to "
                       "the body across the air gap (still air, no convection, as for a gap "
                       "under 1 mm; a body standing more than 1 mm clear has an open "
                       "underside instead). A gap not known is taken as 0.1 mm.")
        else:
            out.append("Part bodies off: a two-resistor part's case loses heat from its top "
                       "only, and the board under it is covered.")
        out.append("Board edges lose heat by convection (a vertical strip, or the faces' "
                   "coefficient in moving air) and radiation, to the ambient."
                   if self.board_edges else "Board edges adiabatic.")
        out.append("Laminate thicker than 0.4 mm between copper layers cut by up to three "
                   "hidden sheets, so heat spreads through it."
                   if self.laminate_sheets else
                   "Laminate between copper layers in one step (spreading through a thick "
                   "core under a small part understated).")
        if self.enclosure:
            vent = (f", {du.fmt_g(self.box_vent_m3_h, du.FLOW)} of room air through it"
                    if self.box_vent_m3_h > 0 else ", sealed")
            if self.box_standoff_mm > 0:
                vent += (", the board's bottom face "
                         f"{du.fmt_g(self.box_standoff_mm, du.LENGTH_BIG)} off its wall")
            out.append(f"In a {du.fmt_dims((self.box_l_mm, self.box_w_mm, self.box_h_mm))} box"
                       f"{vent}: its air is one temperature, its walls "
                       f"({du.fmt_g(self.box_wall_mm, du.LENGTH_BIG)}, "
                       f"k {self.box_wall_k:g}, emissivity {self.box_emissivity:g}) cool to the "
                       "room by natural convection and radiation; the board sees the box's "
                       "air and radiates to its walls.")
        if self.air_model == "solved":
            quality = quality_for(self)
            fine, coarse = quality.grid(self.air_fine_mm, self.air_max_mm)
            out.append(f"Solved air quality: {quality.describe(self.tolerance_k)}")
            out.append(f"Solved air: the air round the board solved on a Cartesian grid over "
                       f"the air region (cells {du.fmt_g(fine, du.LENGTH)} at the "
                       f"solids to {du.fmt_g(coarse, du.LENGTH_BIG)}), "
                       + ("turbulent by LVEL (an algebraic model, capped as the electronics "
                          "tools cap it; a channel's heat transfer about 16 % high, air over "
                          "parts about 25 % high), " if self.air_turbulence == "lvel"
                          else "laminar, ")
                       + ("the air's viscosity, conductivity and lift at its own temperature "
                          if self.air_variable_properties
                          else "constant properties (Boussinesq), ")
                       + "exchanged with the board model. It carries the board "
                       "faces', the part bodies' and the heatsinks' convection (a generated or "
                       "STEP heatsink conducts through its base and fins, joined to its part "
                       "through the interface; a rated one keeps its rating, at one "
                       "temperature); each node of the board's "
                       "faces radiates to what it sees (view factors by rays through the grid; "
                       "what it sees taken as black), the bodies and sinks to the face's "
                       "surroundings; the board's edges keep their correlations. A box's "
                       "walls are held at the correlations' inner-wall temperature.")
        if self.spread_power_w > 0:
            out.append(f"Spread power: {self.describe_spread()} (the low-power parts' heat "
                       "as one figure, on top of the parts' own power, put into the outer "
                       "copper layer of its side).")
        if self.contacts:
            out.append(f"{len(self.contacts)} chassis contact region(s) on the board faces "
                       "(see the Conditions tab).")
        if self.base_layer:
            k = mt.coin_materials()[self.base_metal].k
            out.append(f"Metal base: {self.base_layer} is {self.base_metal} ({k:g} W/(m K)), "
                       "solid over the whole board, as thick as the stackup gives it.")
        if self.coins:
            from fyta.coins import KIND_PEDESTAL, PRESS_FIT, load_coins
            coins = load_coins(self)
            press = sum(c.bond == PRESS_FIT for c in coins)
            peds = sum(c.kind == KIND_PEDESTAL for c in coins)
            out.append(f"{len(coins) - peds} copper coin(s)"
                       + (f" and {peds} pedestal(s) (the metal base rising through the "
                          "dielectric under a part)" if peds else "")
                       + ": inside each, every copper layer it spans is solid metal and the "
                       "laminate between them is its metal, in plane and through the thickness"
                       + (f"; {press} press-fit, joined to the board's layers through an "
                          "area resistance on the side wall" if press else "")
                       + " (see the Conditions tab).")
        how = {"conforming": "following every copper edge",
               "coverage": "each triangle a mix of copper and laminate by its copper share",
               }.get(self.mesh_mode, "following every copper edge unless the board is too "
                     "dense for it, then each triangle a mix of copper and laminate by its "
                     "copper share")
        quality = {"draft": "Draft quality (larger triangles, for quick runs): ",
                   "fine": "Fine quality (smaller triangles): "}.get(self.mesh_quality, "")
        out.append(f"Mesh: {quality}{how}; copper edges simplified by "
                   f"{du.fmt_g(self.mesh_simplify_mm, du.LENGTH)}"
                   + (f", triangles up to {self.mesh_max_area_mm2:g} mm^2."
                      if self.mesh_max_area_mm2 > 0 else ", automatic size."))
        return out
