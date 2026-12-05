"""The board in a box: one air temperature inside, the walls cooling to the room.

All the board's heat must leave the box, through its walls or with air
vented through it, so the inside air's temperature follows from the power
alone (a one-node enclosure; the box's air is taken as well mixed):

    P = A (T_in - T_wi) h_in  =  A (T_wi - T_wo) k / t  =  A (T_wo - T_room) h_out
        + m_dot c_p (T_in - T_room)        (vents, in parallel with the walls)

* ``h_in``: natural convection from the inside air to each wall (a vertical
  plate as tall as the box for the sides; the ceiling and floor as horizontal
  plates, L = area / perimeter) plus radiation between the inside surfaces,
  linearised at the wall's emissivity;
* ``h_out``: the same outside, plus radiation to the room's surroundings;
* the correlations are FYTA's own (:mod:`fyta.thermal.convection`, Incropera).

The board then sees the box's air as its ambient and radiates to the
inside of the walls. A sealed box's walls carry everything; with air vented
through it (or a fan's flow through it) that air carries its share.

What it leaves out: the air's stratification inside (it is warmer at the
top), the board's own position in the box, heat conducted out through
mounts and cables, and the sun.
"""
from __future__ import annotations

from dataclasses import dataclass

from fyta.thermal.convection import (
    FACE_DOWN,
    FACE_UP,
    FACE_VERTICAL,
    KELVIN,
    air_at,
    natural_h,
    pressure_ratio,
    radiation_h,
)


@dataclass(frozen=True)
class BoxResult:
    t_air_c: float
    t_wall_in_c: float
    t_wall_out_c: float
    walls_w: float
    vents_w: float
    area_m2: float
    vent_m3_h: float

    def describe(self) -> str:
        from fyta import display_units as du
        vent = (f", {self.vents_w:.3g} W out with {du.fmt_g(self.vent_m3_h, du.FLOW)} of air"
                if self.vent_m3_h > 0 else "")
        return (f"Box air {du.fmt(self.t_air_c, du.TEMP)}, walls "
                f"{du.fmt(self.t_wall_in_c, du.TEMP)} inside and "
                f"{du.fmt(self.t_wall_out_c, du.TEMP)} outside; {self.walls_w:.3g} W through "
                f"the walls{vent}.")


def _faces(l_m: float, w_m: float, h_m: float) -> list[tuple[str, float, float]]:
    """``(kind seen from outside, area m^2, correlation length m)``."""
    top = l_m * w_m
    lt = top / (2 * (l_m + w_m))
    return [(FACE_VERTICAL, 2 * (l_m + w_m) * h_m, h_m), (FACE_UP, top, lt),
            (FACE_DOWN, top, lt)]


def _wall_heat(t_in: float, t_room: float, t_sur: float, settings, p_ratio: float
               ) -> tuple[float, float, float]:
    """``(heat through the walls W, inner wall C, outer wall C)`` with the
    inside air at *t_in*."""
    l_m, w_m, h_m = (settings.box_l_mm * 1e-3, settings.box_w_mm * 1e-3,
                     settings.box_h_mm * 1e-3)
    faces = _faces(l_m, w_m, h_m)
    eps = settings.box_emissivity
    r_wall = settings.box_wall_mm * 1e-3 / max(settings.box_wall_k, 1e-9)
    t_wi = t_wo = 0.5 * (t_in + t_room)
    q = 0.0
    for _ in range(60):
        g_in = g_out = 0.0
        for kind, area, length in faces:
            # Inside: the ceiling faces down at the air, the floor up.
            kind_in = {FACE_UP: FACE_DOWN, FACE_DOWN: FACE_UP}.get(kind, FACE_VERTICAL)
            h_in = natural_h(kind_in, t_wi, t_in, length, p_ratio).h
            h_in += radiation_h(eps, t_wi, t_in)
            h_out = natural_h(kind, t_wo, t_room, length, p_ratio).h
            h_out += radiation_h(eps, t_wo, t_sur)
            g_in += h_in * area
            g_out += h_out * area
        area_all = sum(f[1] for f in faces)
        g_wall = area_all / max(r_wall, 1e-12)
        # Radiation outside goes to t_sur, convection to t_room: take the
        # outside reference as the room for the series sum (t_sur = t_room
        # unless the user set surroundings of their own).
        r_tot = 1 / g_in + 1 / g_wall + 1 / g_out
        q_new = (t_in - t_room) / r_tot
        t_wi_new = t_in - q_new / g_in
        t_wo_new = t_room + q_new / g_out
        if abs(q_new - q) < 1e-9 and abs(t_wi_new - t_wi) < 1e-6:
            q, t_wi, t_wo = q_new, t_wi_new, t_wo_new
            break
        q, t_wi, t_wo = q_new, t_wi_new, t_wo_new
    return q, t_wi, t_wo


def box_air(settings, power_w: float, vent_m3_h: float | None = None) -> BoxResult:
    """The box's inside air and walls with *power_w* inside (see the module
    doc). *vent_m3_h*: air through the box (None: the settings')."""
    t_room = settings.ambient_c
    t_sur = settings.t_surround_c
    p_ratio = pressure_ratio(settings.altitude_m)
    vent = settings.box_vent_m3_h if vent_m3_h is None else vent_m3_h
    a = air_at(t_room + KELVIN, p_ratio)
    g_vent = a.rho * a.cp * max(vent, 0.0) / 3600.0
    l_m, w_m, h_m = (settings.box_l_mm * 1e-3, settings.box_w_mm * 1e-3,
                     settings.box_h_mm * 1e-3)
    area = sum(f[1] for f in _faces(l_m, w_m, h_m))
    if power_w <= 0:
        return BoxResult(t_room, t_room, t_room, 0.0, 0.0, area, vent)

    def out(t_in: float) -> float:
        return _wall_heat(t_in, t_room, t_sur, settings, p_ratio)[0] + g_vent * (t_in - t_room)

    lo, hi = t_room, t_room + 50.0
    while out(hi) < power_w and hi < t_room + 2000:
        hi = t_room + 2 * (hi - t_room)
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        if out(mid) < power_w:
            lo = mid
        else:
            hi = mid
    t_in = 0.5 * (lo + hi)
    q_w, t_wi, t_wo = _wall_heat(t_in, t_room, t_sur, settings, p_ratio)
    return BoxResult(t_in, t_wi, t_wo, q_w, g_vent * (t_in - t_room), area, vent)
