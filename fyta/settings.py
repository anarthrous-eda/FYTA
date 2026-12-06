"""The thermal model's settings: one place for every user choice.

Each setting that trades accuracy for speed, or stands in for something the
design does not say (orientation, air, emissivity), is listed in the
report's assumptions (:meth:`ThermalSettings.assumptions`), as PLAN section 8
asks. Saved in the project file as a plain dict.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any

from fyta.thermal import materials as mt

ORIENTATIONS = ("horizontal", "vertical")
H_MODES = ("natural", "forced", "fixed")
AIR_INPUTS = ("speed", "volume", "fan")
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
SPREAD_KEYS = ("spread_power_w", "spread_region", "spread_sides")

#: Plated barrel wall thickness assumed when the design gives none (mm).
#: Assumption: 25 um is a common fabrication-drawing value; IPC-6012 class
#: minimums were not checked.
DEFAULT_PLATING_MM = 0.025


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
    #: Radiation surroundings at the air's temperature, or their own.
    surround_same: bool = True
    surround_c: float = 25.0
    #: Height above sea level (m): thinner air convects less.
    altitude_m: float = 0.0
    #: Chassis contacts: regions of a board face held at a temperature or
    #: joined to a chassis through a contact resistance
    #: (:class:`fyta.contacts.Contact` dicts).
    contacts: list = field(default_factory=list)
    radiation: bool = True
    emissivity: float = field(
        default_factory=lambda: mt.emissivities()[mt.DEFAULT_EMISSIVITY].value)
    #: Dielectric used for plies with no material chosen.
    dielectric: str = mt.DEFAULT_DIELECTRIC
    conductor: str = mt.DEFAULT_CONDUCTOR
    via_plating_mm: float = DEFAULT_PLATING_MM
    include_vias: bool = True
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
    #: A 3D model around the board (an enclosure, brackets): its file, where
    #: the board is in it, each part's role and material, the contacts
    #: (:class:`fyta.chassis.setup.ChassisSetup` as a dict; empty: none).
    chassis: dict = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> ThermalSettings:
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
        if out.air_input not in AIR_INPUTS:
            out.air_input = "speed"
        if out.mesh_mode not in ("auto", "conforming", "coverage"):
            out.mesh_mode = "auto"
        if not 0 < out.spread_power_w < 1e6:    # negative, NaN or inf: none
            out.spread_power_w = 0.0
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
        if not isinstance(out.chassis, dict):
            out.chassis = {}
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
        return self.ambient_c if self.surround_same else self.surround_c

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
            out.append(f"Plated barrels {du.fmt_g(self.via_plating_mm, du.THIN)} wall (assumed); "
                       "via fill not modelled.")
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
            out.append(f"In a {du.fmt_dims((self.box_l_mm, self.box_w_mm, self.box_h_mm))} box"
                       f"{vent}: its air is one temperature, its walls "
                       f"({du.fmt_g(self.box_wall_mm, du.LENGTH_BIG)}, "
                       f"k {self.box_wall_k:g}, emissivity {self.box_emissivity:g}) cool to the "
                       "room by natural convection and radiation; the board sees the box's "
                       "air and radiates to its walls.")
        if self.spread_power_w > 0:
            out.append(f"Spread power: {self.describe_spread()} (the low-power parts' heat "
                       "as one figure, on top of the parts' own power, put into the outer "
                       "copper layer of its side).")
        if self.contacts:
            out.append(f"{len(self.contacts)} chassis contact region(s) on the board faces "
                       "(see the Conditions tab).")
        how = {"conforming": "following every copper edge",
               "coverage": "each triangle a mix of copper and laminate by its copper share",
               }.get(self.mesh_mode, "following every copper edge unless the board is too "
                     "dense for it, then each triangle a mix of copper and laminate by its "
                     "copper share")
        out.append(f"Mesh: {how}; copper edges simplified by "
                   f"{du.fmt_g(self.mesh_simplify_mm, du.LENGTH)}"
                   + (f", triangles up to {self.mesh_max_area_mm2:g} mm^2."
                      if self.mesh_max_area_mm2 > 0 else ", automatic size."))
        return out
