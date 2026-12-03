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
        if out.orientation not in ORIENTATIONS:
            out.orientation = "horizontal"
        if out.h_mode not in H_MODES:
            out.h_mode = "natural"
        if out.dielectric not in mt.dielectrics():
            out.dielectric = mt.DEFAULT_DIELECTRIC
        if out.conductor not in mt.conductors():
            out.conductor = mt.DEFAULT_CONDUCTOR
        return out

    def assumptions(self) -> list[str]:
        """What these settings take as given, in words for the report."""
        out = [f"Ambient air {self.ambient_c:g} C; surroundings for radiation at the "
               "same temperature, black (a large room)."]
        if self.h_mode == "natural":
            out.append(f"Natural convection in still air, board {self.orientation}; "
                       "coefficients from correlations at each face's mean temperature.")
        elif self.h_mode == "forced":
            out.append(f"Forced convection, {self.air_speed_m_s:g} m/s parallel to the "
                       "board's length, flat-plate correlation (a starting estimate).")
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
        out.append(f"Mesh: copper edges simplified by {self.mesh_simplify_mm:g} mm"
                   + (f", triangles up to {self.mesh_max_area_mm2:g} mm^2."
                      if self.mesh_max_area_mm2 > 0 else ", automatic size."))
        return out
