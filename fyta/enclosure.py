"""The board in a box: one air temperature inside, the walls cooling to the room.

All the board's heat must leave the box, through its walls or with air
vented through it, so the inside air's temperature follows from the power
alone (a one-node enclosure; the box's air is taken as well mixed):

    P = A (T_in - T_wi) h_in  =  A (T_wi - T_wo) k / t        (+ vents, below)
    A (T_wi - T_wo) k / t + S  =  A h_c,out (T_wo - T_room) + sum_k A_k h_r,k (T_wo - T_sur,k)
    vents: m_dot c_p (T_in - T_room), in parallel with the walls

* ``h_in``: natural convection from the inside air to each wall (a vertical
  plate as tall as the box for the sides; the ceiling and floor as horizontal
  plates, L = area / perimeter) plus radiation between the inside surfaces,
  linearised at the wall's emissivity;
* ``h_out``: the same outside, plus radiation to the surroundings, each wall
  to its own: the lid to the top's (the sky), the floor to the bottom's (the
  ground), the sides to their fourth-power mean, each with the hot object
  over its share of the view (:meth:`fyta.settings.ThermalSettings.face_surround_c`);
* ``S``: the sun the walls absorb (lid and one long side,
  :meth:`~fyta.settings.ThermalSettings.box_sun_w`), taken in at the outer
  wall and spread over the whole box (one wall temperature: fair for metal,
  optimistic for the sunlit wall of a plastic box);
* the correlations are FYTA's own (:mod:`fyta.thermal.convection`, Incropera).

The board then sees the box's air as its ambient and radiates to the
inside of the walls. A sealed box's walls carry everything; with air vented
through it (or a fan's flow through it) that air carries its share.

What it leaves out: the air's stratification inside (it is warmer at the
top), the board's own position in the box, heat conducted out through
mounts and cables, and the box's thermal mass (the sun is held at its peak).
With sun or cold surroundings the box's air differs from the room's even
with nothing dissipated inside it.

The box's size only sets its wall area: :func:`box_fit` tells the Checklist
whether the board goes into it at all, and whether a wall is so close to a
board face that the air between them hardly moves (the board's convection is
computed as in open air).
"""
from __future__ import annotations

import math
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
    #: The sun absorbed by the walls (W).
    sun_w: float = 0.0

    def describe(self) -> str:
        from fyta import display_units as du
        vent = (f", {self.vents_w:.3g} W out with {du.fmt_g(self.vent_m3_h, du.FLOW)} of air"
                if self.vent_m3_h > 0 else "")
        return (f"Box air {du.fmt(self.t_air_c, du.TEMP)}, walls "
                f"{du.fmt(self.t_wall_in_c, du.TEMP)} inside and "
                f"{du.fmt(self.t_wall_out_c, du.TEMP)} outside; {self.walls_w:.3g} W through "
                f"the walls{vent}"
                + (f"; {self.sun_w:.3g} W of sun absorbed by the walls" if self.sun_w > 0 else "")
                + ".")


#: A gap this narrow between a board face and a wall hardly lets the air
#: circulate: a layer of air over a warm plate does not turn over below a
#: Rayleigh number of 1708 (Incropera, section 9.8), which with FYTA's air
#: is a 10 mm layer at a 20 K difference (12.7 mm at 10 K, 8.6 mm at 40 K).
TIGHT_GAP_MM = 10.0


@dataclass(frozen=True)
class BoxFit:
    """Whether the board goes into the box (:func:`box_fit`)."""
    fits: bool
    #: The box inside its walls: length, width, height, mm.
    inside_mm: tuple[float, float, float]
    #: The board with its tallest parts (and on its standoff, when one is
    #: given): its two sides and its height, mm.
    needs_mm: tuple[float, float, float]
    #: The air between the board's faces and the walls they look at, both
    #: sides together, mm (the most the box allows). None when the board
    #: does not fit, or only fits turned across the box.
    free_mm: float | None = None
    #: With a standoff given: the air over the top face and under the
    #: bottom face (the standoff), mm.
    gaps_mm: tuple[float, float] | None = None

    @property
    def tight(self) -> bool:
        """A face is within :data:`TIGHT_GAP_MM` of a wall: with a standoff
        given, where the board sits; without, wherever it sits."""
        if self.gaps_mm is not None:
            return min(self.gaps_mm) < TIGHT_GAP_MM
        return self.free_mm is not None and self.free_mm < 2 * TIGHT_GAP_MM


def _rect_fits(p: float, q: float, a: float, b: float) -> bool:
    """Whether a *p* x *q* rectangle goes into an *a* x *b* one, turned in
    its plane if it must be (Carver, "On the fitting of one rectangle inside
    another", 1957)."""
    eps = 1e-9
    p, q = max(p, q), min(p, q)
    a, b = max(a, b), min(a, b)
    if q > b + eps:
        return False
    if p <= a + eps:
        return True
    d2 = p * p + q * q
    return b * d2 + eps >= 2 * p * q * a + (p * p - q * q) * math.sqrt(d2 - a * a)


def box_fit(settings, board_mm: tuple[float, float], thickness_mm: float,
            top_mm: float = 0.0, bottom_mm: float = 0.0) -> BoxFit:
    """Whether a board of *board_mm* (its two sides) and *thickness_mm*, with
    parts *top_mm* and *bottom_mm* tall, goes into the settings' box as it is
    oriented: lying flat (its height against the box's), or standing on
    either edge along either wall. With ``box_standoff_mm`` given, the bottom
    face is that far from its wall: the parts under the board must go in the
    standoff, the rest between the standoff and the far wall."""
    wall = max(settings.box_wall_mm, 0.0)
    li, wi, hi = (max(d - 2 * wall, 0.0) for d in
                  (settings.box_l_mm, settings.box_w_mm, settings.box_h_mm))
    a, b = board_mm
    top_mm, bottom_mm = max(top_mm, 0.0), max(bottom_mm, 0.0)
    standoff = max(settings.box_standoff_mm, 0.0)
    stack = thickness_mm + top_mm + max(bottom_mm, standoff)
    eps = 1e-9

    def goes(across: float) -> bool:
        return stack <= across + eps and (standoff <= 0 or bottom_mm <= standoff + eps)

    fits, free = False, None
    if settings.orientation == "vertical":
        for up, along in ((a, b), (b, a)):
            if up > hi + eps:
                continue
            for run, across in ((li, wi), (wi, li)):
                if along <= run + eps and goes(across):
                    fits = True
                    free = max(free or 0.0, across - thickness_mm)
            # Or standing cornerwise across the box (no wall for a standoff).
            fits = fits or _rect_fits(along, thickness_mm + top_mm + bottom_mm, li, wi)
    elif goes(hi) and _rect_fits(a, b, li, wi):
        fits, free = True, hi - thickness_mm
    gaps = (free - standoff, standoff) if free is not None and standoff > 0 else None
    return BoxFit(fits, (li, wi, hi), (max(a, b), min(a, b), stack), free, gaps)


def _faces(l_m: float, w_m: float, h_m: float) -> list[tuple[str, float, float]]:
    """``(kind seen from outside, area m^2, correlation length m)``."""
    top = l_m * w_m
    lt = top / (2 * (l_m + w_m))
    return [(FACE_VERTICAL, 2 * (l_m + w_m) * h_m, h_m), (FACE_UP, top, lt),
            (FACE_DOWN, top, lt)]


def _surroundings(settings) -> dict[str, float]:
    """What each wall radiates to outside (deg C), by its kind seen from
    outside: the lid the top's, the floor the bottom's, the sides their
    fourth-power mean."""
    top = settings.face_surround_c("top") + KELVIN
    bot = settings.face_surround_c("bottom") + KELVIN
    side = (0.5 * (top ** 4 + bot ** 4)) ** 0.25
    return {FACE_UP: top - KELVIN, FACE_DOWN: bot - KELVIN, FACE_VERTICAL: side - KELVIN}


def _wall_heat(t_in: float, t_room: float, t_sur: dict[str, float], settings,
               p_ratio: float, sun_w: float = 0.0) -> tuple[float, float, float]:
    """``(heat through the walls from the inside air W, inner wall C, outer
    wall C)`` with the inside air at *t_in*, the outside walls radiating to
    *t_sur* (by wall kind) and absorbing *sun_w*. The heat may be negative:
    the sun or warm surroundings heating the box's air."""
    l_m, w_m, h_m = (settings.box_l_mm * 1e-3, settings.box_w_mm * 1e-3,
                     settings.box_h_mm * 1e-3)
    faces = _faces(l_m, w_m, h_m)
    eps = settings.box_emissivity
    r_wall = settings.box_wall_mm * 1e-3 / max(settings.box_wall_k, 1e-9)
    g_wall = sum(f[1] for f in faces) / max(r_wall, 1e-12)
    t_wi = t_wo = 0.5 * (t_in + t_room)
    q = 0.0
    for _ in range(80):
        g_in = g_oc = 0.0
        g_or: list[tuple[float, float]] = []
        for kind, area, length in faces:
            # Inside: the ceiling faces down at the air, the floor up.
            kind_in = {FACE_UP: FACE_DOWN, FACE_DOWN: FACE_UP}.get(kind, FACE_VERTICAL)
            h_in = natural_h(kind_in, t_wi, t_in, length, p_ratio).h
            h_in += radiation_h(eps, t_wi, t_in)
            g_in += h_in * area
            g_oc += natural_h(kind, t_wo, t_room, length, p_ratio).h * area
            g_or.append((radiation_h(eps, t_wo, t_sur[kind]) * area, t_sur[kind]))
        g_o = g_oc + sum(g for g, _t in g_or)
        # The outside's reference: the room for convection, each wall's
        # surroundings for its radiation, weighted by their conductances.
        t_ref = (g_oc * t_room + sum(g * t for g, t in g_or)) / g_o
        q_new = (t_in - t_ref - sun_w / g_o) / (1 / g_in + 1 / g_wall + 1 / g_o)
        t_wi_new = t_in - q_new / g_in
        t_wo_new = t_ref + (q_new + sun_w) / g_o
        done = abs(q_new - q) < 1e-9 and abs(t_wo_new - t_wo) < 1e-6
        q, t_wi, t_wo = q_new, t_wi_new, t_wo_new
        if done:
            break
    return q, t_wi, t_wo


def box_air(settings, power_w: float, vent_m3_h: float | None = None) -> BoxResult:
    """The box's inside air and walls with *power_w* inside (see the module
    doc). *vent_m3_h*: air through the box (None: the settings')."""
    t_room = settings.ambient_c
    t_sur = _surroundings(settings)
    sun = settings.box_sun_w()
    p_ratio = pressure_ratio(settings.altitude_m)
    vent = settings.box_vent_m3_h if vent_m3_h is None else vent_m3_h
    a = air_at(t_room + KELVIN, p_ratio)
    g_vent = a.rho * a.cp * max(vent, 0.0) / 3600.0
    l_m, w_m, h_m = (settings.box_l_mm * 1e-3, settings.box_w_mm * 1e-3,
                     settings.box_h_mm * 1e-3)
    area = sum(f[1] for f in _faces(l_m, w_m, h_m))
    power_w = max(power_w, 0.0)
    if power_w <= 0 and sun <= 0 and all(abs(t - t_room) < 1e-9 for t in t_sur.values()):
        return BoxResult(t_room, t_room, t_room, 0.0, 0.0, area, vent)

    def out(t_in: float) -> float:
        """Heat leaving the inside air at *t_in* (W): rises with *t_in*."""
        return (_wall_heat(t_in, t_room, t_sur, settings, p_ratio, sun)[0]
                + g_vent * (t_in - t_room))

    floor = -KELVIN + 1.0
    lo, hi = t_room - 50.0, t_room + 50.0
    while out(hi) < power_w and hi < t_room + 2000:
        hi = t_room + 2 * (hi - t_room)
    while out(lo) > power_w and lo > floor:
        lo = max(t_room - 2 * (t_room - lo), floor)
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        if out(mid) < power_w:
            lo = mid
        else:
            hi = mid
    t_in = 0.5 * (lo + hi)
    q_w, t_wi, t_wo = _wall_heat(t_in, t_room, t_sur, settings, p_ratio, sun)
    return BoxResult(t_in, t_wi, t_wo, q_w, g_vent * (t_in - t_room), area, vent, sun)
