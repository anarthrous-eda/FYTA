"""The thermal model's settings: one place for every user choice.

Each setting that trades accuracy for speed, or stands in for something the
design does not say (orientation, air, emissivity), is listed in the
report's assumptions (:meth:`ThermalSettings.assumptions`), as PLAN section 8
asks. Saved in the project file as a plain dict.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any

from heta.thermal import materials as mt

ORIENTATIONS = ("horizontal", "vertical")
H_MODES = ("natural", "forced", "fixed")
AIR_INPUTS = ("speed", "volume")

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
    #: "speed" (``air_speed_m_s``) or "volume" (``air_volume_m3_h`` through a
    #: duct ``duct_width_mm`` x ``duct_height_mm``: speed = flow / area).
    air_input: str = "speed"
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
    #: Radiation surroundings at the air's temperature, or their own.
    surround_same: bool = True
    surround_c: float = 25.0
    #: Height above sea level (m): thinner air convects less.
    altitude_m: float = 0.0
    #: Chassis contacts: regions of a board face held at a temperature or
    #: joined to a chassis through a contact resistance
    #: (:class:`heta.contacts.Contact` dicts).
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
    #: Largest mesh triangle (mm^2); 0 = automatic (~30 000 triangles).
    mesh_max_area_mm2: float = 0.0
    #: Copper edges are simplified by this much before meshing (mm).
    mesh_simplify_mm: float = 0.01
    #: Iteration tolerance on the temperature (K).
    tolerance_k: float = 1e-3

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
        out.contacts = [dict(c) for c in out.contacts if isinstance(c, dict)]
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
    def top_speed_m_s(self) -> float:
        """The free-stream speed over the top face (m/s)."""
        if self.air_input == "volume":
            area = max(self.duct_width_mm * self.duct_height_mm, 1e-6) * 1e-6
            return self.air_volume_m3_h / 3600.0 / area
        return self.air_speed_m_s

    @property
    def bottom_speed_m_s(self) -> float:
        return self.top_speed_m_s if self.bottom_air_same else self.air_speed_bottom_m_s

    @property
    def t_surround_c(self) -> float:
        return self.ambient_c if self.surround_same else self.surround_c

    def assumptions(self) -> list[str]:
        """What these settings take as given, in words for the report."""
        if self.surround_same:
            out = [f"Ambient air {self.ambient_c:g} C; surroundings for radiation at the "
                   "same temperature, black (a large room)."]
        else:
            out = [f"Ambient air {self.ambient_c:g} C; surroundings for radiation at "
                   f"{self.surround_c:g} C, black."]
        if self.altitude_m:
            from heta.thermal.convection import pressure_ratio
            out.append(f"Altitude {self.altitude_m:g} m: air at {pressure_ratio(self.altitude_m):.3f}"
                       " atm (ISA), so convection is weaker than at sea level.")
        if self.h_mode == "natural":
            out.append(f"Natural convection in still air, board {self.orientation}; "
                       "coefficients from correlations at each face's mean temperature.")
        elif self.h_mode == "forced":
            src = (f"{self.air_volume_m3_h:g} m^3/h through a {self.duct_width_mm:g} x "
                   f"{self.duct_height_mm:g} mm duct" if self.air_input == "volume" else "")
            speed = f"{self.top_speed_m_s:.3g} m/s" + (f" ({src})" if src else "")
            if not self.bottom_air_same:
                speed += f" over the top, {self.air_speed_bottom_m_s:g} m/s under the bottom"
            out.append(f"Forced convection, {speed}, flowing at {self.flow_angle_deg:g} deg "
                       "from the board's +x axis; flat-plate correlation over the board's "
                       "length along the flow, "
                       + ("local along the flow (Incropera eq. 7.23 / 7.36)."
                          if self.local_h else "averaged (a starting estimate)."))
            if self.air_heating:
                out.append(f"The air warms as it passes the board: channels {self.channel_top_mm:g}"
                           f" mm (top) and {self.channel_bottom_mm:g} mm (bottom) high, each "
                           "streamline taking the heat of the board under it, no mixing "
                           "across the flow.")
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
            out.append(f"Plated barrels {self.via_plating_mm * 1000:g} um wall (assumed); "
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
        if self.contacts:
            out.append(f"{len(self.contacts)} chassis contact region(s) on the board faces "
                       "(see the Conditions tab).")
        out.append(f"Mesh: copper edges simplified by {self.mesh_simplify_mm:g} mm"
                   + (f", triangles up to {self.mesh_max_area_mm2:g} mm^2."
                      if self.mesh_max_area_mm2 > 0 else ", automatic size."))
        return out
