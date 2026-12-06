"""The imported model as the board's enclosure.

Two unknowns of the solve stand for the inside (:meth:`fyta.thermal.fem.
ThermalModel.solve` with an add-on's ``box_nodes``):

* **the air inside** (one temperature, well mixed, as FYTA's plain box):
  everything inside convects to it (the board's faces and edges, the parts'
  bodies, the heatsinks, the walls' inward faces), and air vented through
  the box (``box_vent_m3_h``, plus the fan's flow when the air is forced)
  carries ``m_dot c_p (T_in - T_room)`` out to the room;
* **the radiation inside**: everything inside radiates to one node that
  keeps no heat, so what the board, the bodies and the heatsinks radiate
  lands on the walls (a one-node radiation network: every inside surface
  sees the others alike, each with its own linearised coefficient).

The walls' outward faces see the room's air and surroundings. One solve
gives all of it, its heat balance closing as the board's does: the
convection into the inside air adds up to what the vents carry out, the
radiation inside to nothing.

What it leaves out, as the plain box: the air's stratification (warmer at
the top), view factors (which wall the board sees most), and air paths
inside.
"""
from __future__ import annotations

from dataclasses import dataclass

from fyta.thermal.convection import KELVIN, air_at, pressure_ratio


@dataclass
class EnclosureResult:
    t_air_c: float
    t_wall_in_c: float
    t_radiant_c: float
    vent_w: float
    vent_m3_h: float

    def describe(self) -> str:
        from fyta import display_units as du
        vent = (f", {self.vent_w:.3g} W out with {du.fmt_g(self.vent_m3_h, du.FLOW)} of air"
                if self.vent_m3_h > 0 else ", sealed")
        return (f"Inside the model: air {du.fmt(self.t_air_c, du.TEMP)}, inward walls "
                f"{du.fmt(self.t_wall_in_c, du.TEMP)} on average, mean radiant "
                f"{du.fmt(self.t_radiant_c, du.TEMP)}{vent}.")


def vent_flow(settings) -> tuple[float, float]:
    """``(m^3/h, W/K)``: air through the box and its conductance to the room."""
    vent = max(settings.box_vent_m3_h, 0.0)
    if settings.h_mode == "forced" and settings.flow_m3_h is not None:
        vent += settings.flow_m3_h       # a fan's flow goes through the box
    a = air_at(settings.ambient_c + KELVIN, pressure_ratio(settings.altitude_m))
    return vent, a.rho * a.cp * vent / 3600.0


def solve_enclosed(model, chassis, settings, *, tol_k: float = 1e-3, on_step=None):
    """``(ThermalResult, EnclosureResult)`` for *model* with *chassis* as its
    enclosure (module doc). *chassis* must have been built enclosed (its
    two box unknowns counted before the model's matrix was made)."""
    vent, g_vent = vent_flow(settings)
    chassis.g_vent = g_vent
    chassis.room_sur_c = settings.t_surround_c
    result = model.solve(settings.ambient_c, tol_k=tol_k, on_step=on_step,
                         t_surround_c=settings.t_surround_c)
    cres = result.extras.get(chassis.name)
    t_air = cres.air_in_c if cres is not None and cres.air_in_c is not None \
        else settings.ambient_c
    wall = cres.wall_in_c if cres is not None and cres.wall_in_c is not None else t_air
    rad = cres.radiation_in_c if cres is not None and cres.radiation_in_c is not None else wall
    return result, EnclosureResult(t_air, wall, rad, g_vent * (t_air - settings.ambient_c),
                                   vent)
