"""Heatsinks: what the user attached to a part, and how it reaches the air.

A :class:`Heatsink` is kept on a part's setup (:class:`fyta.parts.PartSetup`
``heatsink``), so a scenario can add, change or remove one like any other
part field. Two mounts:

* **case** (:data:`MOUNT_CASE`): on the part's case top, through an interface
  material. A two-resistor part's case node, or a part body's own node, is
  joined to the sink; a part with neither has no case to join, and the sink
  is joined to the board under the part's body instead (the Checklist says
  so).
* **board** (:data:`MOUNT_BOARD`): the part *is* a heatsink (a board-mounted
  extrusion, a clip-on TO-220 sink with solder tabs): joined to the board
  through the copper under its pads (or under its outline without pads)
  through the interface, its body replaced by the sink.

How it loses heat to the air (:func:`sink_conductance`), by its ``kind``:

* **rated** (:data:`KIND_RATED`): the data sheet's sink-to-air resistance
  θSA, or its curve against air speed (``curve``, interpolated linearly in
  speed, held at its ends). A rating already includes the sink's radiation,
  so none is added. A rating is measured at one temperature rise and one
  source size; FYTA holds it constant.
* **plate fin** (:data:`KIND_PLATE`): straight fins on a flat base.
  *Forced:* the channel model of Teertstra, Yovanovich, Culham and Lemczyk
  ("Analytical forced convection modeling of plate fin heat sinks", IEEE
  SEMI-THERM 1999), as restated in Teertstra, Culham and Yovanovich, ME'99
  slides "Analytical modeling of forced convection in slotted plate fin heat
  sinks" (University of Waterloo MHTL, read 4 Dec 2026): ``Re_b* = Re_b b /
  L``, ``Re_b = U b / nu``, ``Nu_fd = Re_b* Pr / 2``, ``Nu_dev = 0.664
  Re_b*^(1/2) Pr^(1/3) (1 + 3.65 / Re_b*^(1/2))^(1/2)``, ``Nu = (Nu_fd^-3 +
  Nu_dev^-3)^(-1/3)``, ``h = Nu k / b``, b the gap between fins, L their
  length along the flow, referred to the inlet air temperature. The model
  assumes no bypass (a shrouded sink); for an open (unducted) sink FYTA takes
  the channel velocity as the approach velocity, for a ducted one as the
  approach velocity times (b + t) / b (continuity). Only the component of
  the flow along the fins is used.
  *Natural:* parallel isothermal plates, Bar-Cohen and Rohsenow (1984), as
  Incropera 6th ed. eq. 9.37 (Table 9.3, symmetric isothermal plates):
  ``Nu_b = [576 / El^2 + 2.873 / El^(1/2)]^(-1/2)``, ``El = Ra_b b / L_v``,
  L_v the channel length, taken as the fin length in every orientation:
  the case the correlation is for (a vertical base, fins running up it) and
  the one data sheets rate natural convection in. A sink lying flat or with
  its fins across gravity is reported to do somewhat worse; that is not
  modelled. Checked against a manufacturer's ratings in docs/validation.md
  (within 6 % for a bare sink at a 30 K rise).
  In forced air the two are combined as ``(h_f^3 + h_n^3)^(1/3)``
  (Churchill's mixed-convection form, Incropera eq. 9.64 with n = 3).
* **pin fin** (:data:`KIND_PIN`): round pins on a flat base, each taken as
  an isolated cylinder (the pins' interaction is left out, so this is
  optimistic in a dense array). *Forced:* cross flow, Churchill and
  Bernstein (Incropera eq. 7.54), at the approach velocity (unducted) or
  the velocity between pins, V S / (S - D) (ducted). *Natural:* pins
  standing up from a flat base as vertical plates as tall as the pin
  (Churchill-Chu, eq. 9.26); pins lying horizontal (a vertical board) as
  horizontal cylinders (Churchill-Chu, eq. 9.34).

* **elliptical pin fin** (:data:`KIND_ELLIPTIC`) and **cross-cut fin**
  (:data:`KIND_CROSSCUT`), as the heatsink generator makes them, are
  *approximated* until a published correlation for each is in
  (:data:`APPROXIMATED` says how; the Checklist flags them). Elliptical pins:
  the round-pin model with the diameter of a circle of the same perimeter,
  the air squeezed past their width across the flow when ducted, and each
  pin's fin efficiency from its true perimeter and section. Cross-cut fins:
  the plate-fin channel model over the whole length, on the fin area left
  after the cuts (with the cut ends) and the base the cuts uncover.

Fins lose heat along their height: fin efficiency ``tanh(m Lc) / (m Lc)``
with ``m = sqrt(h P / (k Ac))`` and the corrected length for a convecting tip
(Incropera eq. 3.89 / 3.92: plate ``Lc = H + t / 2``, pin ``Lc = H + D / 4``),
and the surface efficiency over fins and the base between them (eq. 3.102 -
3.103). The computed sinks radiate from their outer envelope (top, sides and
ends; the fins see each other inside it) at the finish's emissivity.

**Spreading in the base.** A part smaller than the sink's base heats the
middle of the base, which is hotter than the base on average. FYTA adds the
average spreading resistance of a uniform-flux disc on a plate cooled by a
uniform coefficient on its far face, sides adiabatic (Lee, Song, Au and Moran,
"Constriction/spreading resistance model for electronics packaging",
ASME/JSME Thermal Engineering Conference 1995, vol. 4, pp. 199-206), from
its exact series solution (:func:`spreading_resistance`), the rectangles
turned to discs of equal area as that paper does. The coefficient is the
sink's own conductance spread over its base (the paper's eq. 8). The average
over the source is used (the case is one temperature); the series for the
source's centre (:func:`spreading_psi_max`) reproduces the paper's worked
case (eps = tau = 0.1, Bi = 1: 0.641; isothermal 0.376) and Lee's 1998
Electronics Cooling example (0.66 C/W), in ``tests/test_heatsinks.py``.

**Interface.** ``tim_r_c_w`` when given; else an area resistance
``tim_r_k_cm2_w`` (K cm^2/W, as interface data sheets give it; the
material library's ``interfaces``) over the contact area; else
``tim_thickness_mm`` / ``tim_k`` over it (the contact: the smaller of the case
top and the base). With none, :data:`DEFAULT_TIM_MM` of :data:`DEFAULT_TIM_K`
is assumed.

**Further.** A sink can sit on several parts (``also_on``: a bar along a row
of TO-220s), joined to each through its own interface. ``natural_factor``
scales the still-air coefficient (a sink lying flat or with its fins across
gravity: published comparisons differ by geometry, so it is the user's to
set). ``base_k`` gives the base its own conductivity (a heat pipe or vapour
chamber base, as an effective in-plane value from its maker). The sink
library (``fyta/data/heatsinks.json``) holds manufacturers' rated sinks, each
with its source (:func:`library_entries`, narrowed by a :class:`LibraryFilter`
in the viewer's browser); it links to the makers' STEP models and does not
hold them. :func:`from_step` reads a sink's size, base and fins from its STEP
model; :func:`fit_step` turns and moves a maker's model to sit as the sink
does, for drawing.

**The user's own sinks.** What the heatsink generator makes, and rated
sinks entered from a data sheet, can be kept in the user's own library
(:func:`save_user`, a JSON file outside the project: :func:`user_library_path`),
listed beside FYTA's under their maker's name (:data:`CUSTOM_MAKER` when the
user made the sink). A generated sink's θSA in the browser is computed, not
rated.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from functools import cache
from typing import Any

import numpy as np

from fyta.thermal import materials as mt
from fyta.thermal.air import G_STANDARD
from fyta.thermal.convection import (
    KELVIN,
    air_at,
    churchill_chu_nu,
    radiation_h,
)

KIND_RATED = "rated"
KIND_PLATE = "plate fin"
KIND_PIN = "pin fin"
KIND_ELLIPTIC = "elliptical pin fin"
KIND_CROSSCUT = "cross-cut fin"
KINDS = (KIND_RATED, KIND_PLATE, KIND_PIN, KIND_ELLIPTIC, KIND_CROSSCUT)
#: The kinds whose θSA FYTA computes from their shape.
COMPUTED_KINDS = (KIND_PLATE, KIND_PIN, KIND_ELLIPTIC, KIND_CROSSCUT)
#: Kinds modelled by an approximation until a published correlation for
#: them is in: kind -> how, in words.
APPROXIMATED = {
    KIND_ELLIPTIC: "elliptical pins taken as round pins of the same perimeter (no "
                   "elliptical-pin correlation in FYTA yet)",
    KIND_CROSSCUT: "cross-cut fins taken as plate fins the whole length, on the fin area "
                   "left after the cuts (no cross-cut correlation in FYTA yet)",
}
#: The library style each computed kind is listed under (as the makers'
#: entries name theirs).
STYLE_OF_KIND = {KIND_PLATE: "plate fin", KIND_PIN: "pin fin", KIND_ELLIPTIC: "elliptical fin",
                 KIND_CROSSCUT: "cross-cut fin"}
#: A scenario's marker for "no heatsink on this part".
KIND_NONE = "none"
MOUNT_CASE = "case"
MOUNT_BOARD = "board"
MOUNTS = (MOUNT_CASE, MOUNT_BOARD)

DEFAULT_MATERIAL = "Aluminium 6063-T5"
DEFAULT_FINISH = "Aluminium, black anodised"
#: Assumption: an interface not described is a thin layer of thermal grease
#: or a gap pad: 0.1 mm at 1 W/(m K) (generic greases 0.5 - 4, pads 1 - 6
#: W/(m K) in manufacturers' tables; not a sourced value).
DEFAULT_TIM_MM = 0.1
DEFAULT_TIM_K = 1.0


@dataclass
class Heatsink:
    """A heatsink as entered. Sizes in mm. The sink's own frame: x along
    the fins (``length_mm``), y across them (``width_mm``), turned by
    ``rotation_deg`` from the part's frame and moved by ``offset_mm``."""
    kind: str = KIND_RATED
    mount: str = MOUNT_CASE
    #: Rated: θSA, C/W; and optionally ``[[speed m/s, θSA], ...]``.
    theta_sa: float | None = None
    curve: list[list[float]] = field(default_factory=list)
    length_mm: float = 20.0
    width_mm: float = 20.0
    #: Overall height, base included.
    height_mm: float = 10.0
    base_mm: float = 2.0
    fin_count: int = 8
    fin_thickness_mm: float = 1.0
    #: A round pin's diameter; an elliptical pin's axis along x (the sink's
    #: length, the way the air is meant to go).
    pin_diameter_mm: float = 1.5
    pins_x: int = 6
    pins_y: int = 6
    #: An elliptical pin's axis along y (across).
    pin_minor_mm: float = 1.0
    #: Cross-cut fins: how many cuts across the fins, and how wide each is.
    cuts: int = 0
    cut_mm: float = 1.0
    rotation_deg: float = 0.0
    offset_mm: list[float] = field(default_factory=list)
    material: str = DEFAULT_MATERIAL
    finish: str = DEFAULT_FINISH
    #: Ducted (shrouded): all the air goes between the fins.
    ducted: bool = False
    tim_r_c_w: float | None = None
    tim_thickness_mm: float | None = None
    tim_k: float | None = None
    #: A STEP model to draw instead of the generated one (path; offset and
    #: rotation in the sink's frame, origin at its base centre).
    step_model: str | None = None
    step_offset: list[float] = field(default_factory=list)
    step_rotate: list[float] = field(default_factory=list)
    #: The part's name for it, shown in the report.
    label: str = ""
    #: Further parts the same sink sits on (designators).
    also_on: list[str] = field(default_factory=list)
    #: A factor on the still-air coefficient of a computed sink.
    natural_factor: float = 1.0
    #: The base's own conductivity (W/(m K)), e.g. a vapour chamber's
    #: effective in-plane value; None: the material's.
    base_k: float | None = None
    #: The interface as an area resistance, K cm^2/W.
    tim_r_k_cm2_w: float | None = None
    #: The library entry it came from, if any.
    library: str = ""

    # --- persistence ---------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        # Fields only one kind uses are kept only for that kind.
        if self.kind != KIND_ELLIPTIC:
            d.pop("pin_minor_mm")
        if self.kind != KIND_CROSSCUT:
            d.pop("cuts")
            d.pop("cut_mm")
        return {k: v for k, v in d.items() if v not in (None, [], "")}

    @classmethod
    def from_dict(cls, d: Any) -> Heatsink | None:
        """None for anything that is not a heatsink (or the scenario's
        ``{"kind": "none"}``)."""
        if not isinstance(d, dict) or d.get("kind") == KIND_NONE:
            return None
        out = cls()
        for k, v in d.items():
            if not hasattr(out, k) or v is None:
                continue
            cur = getattr(out, k)
            try:
                if k == "curve":
                    pts = [[float(p[0]), float(p[1])] for p in v if len(p) >= 2]
                    v = sorted(p for p in pts if p[0] >= 0 and p[1] > 0)
                elif k in ("offset_mm", "step_offset", "step_rotate"):
                    v = [float(x) for x in v][:3]
                elif k == "also_on":
                    v = [str(x).strip() for x in v if str(x).strip()]
                elif isinstance(cur, bool):
                    v = bool(v)
                elif isinstance(cur, int):
                    v = int(v)
                elif k in ("theta_sa", "tim_r_c_w", "tim_thickness_mm", "tim_k", "base_k",
                           "tim_r_k_cm2_w"):
                    v = float(v)
                elif isinstance(cur, float):
                    v = float(v)
                else:
                    v = str(v)
            except (TypeError, ValueError, IndexError):
                continue
            setattr(out, k, v)
        if out.kind not in KINDS:
            out.kind = KIND_RATED
        if out.mount not in MOUNTS:
            out.mount = MOUNT_CASE
        return out

    # --- words ---------------------------------------------------------------

    def describe(self) -> str:
        from fyta import display_units as du
        where = "on its case" if self.mount == MOUNT_CASE else "board-mounted"
        size = du.fmt_dims((self.length_mm, self.width_mm, self.height_mm))
        if self.kind == KIND_RATED:
            what = (f"rated θSA {du.fmt_g(self.theta_sa, du.TRES)}" if self.theta_sa is not None
                    else "rated (no θSA)")
            if self.curve:
                what += f", curve of {len(self.curve)} points"
        elif self.kind == KIND_PLATE:
            what = (f"plate fin, {self.fin_count} fins "
                    f"{du.fmt_g(self.fin_thickness_mm, du.LENGTH_BIG)}, "
                    f"base {du.fmt_g(self.base_mm, du.LENGTH_BIG)}")
        elif self.kind == KIND_CROSSCUT:
            what = (f"cross-cut fin, {self.fin_count} fins "
                    f"{du.fmt_g(self.fin_thickness_mm, du.LENGTH_BIG)} cut "
                    f"{self.cuts} time{'s' if self.cuts != 1 else ''} "
                    f"{du.fmt_g(self.cut_mm, du.LENGTH_BIG)} wide, "
                    f"base {du.fmt_g(self.base_mm, du.LENGTH_BIG)}")
        elif self.kind == KIND_ELLIPTIC:
            what = (f"elliptical pin fin, {self.pins_x} x {self.pins_y} pins "
                    f"{du.fmt_g(self.pin_diameter_mm, du.LENGTH_BIG)} x "
                    f"{du.fmt_g(self.pin_minor_mm, du.LENGTH_BIG)}, "
                    f"base {du.fmt_g(self.base_mm, du.LENGTH_BIG)}")
        else:
            what = (f"pin fin, {self.pins_x} x {self.pins_y} pins "
                    f"⌀{du.fmt_g(self.pin_diameter_mm, du.LENGTH_BIG)}, "
                    f"base {du.fmt_g(self.base_mm, du.LENGTH_BIG)}")
        out = f"{what}, {size}, {where}"
        if self.also_on:
            out += ", also on " + ", ".join(self.also_on)
        if self.library:
            out = f"{self.library}: " + out
        return out

    @property
    def fin_height_mm(self) -> float:
        return max(self.height_mm - self.base_mm, 0.0)

    @property
    def base_area_mm2(self) -> float:
        return max(self.length_mm, 0.0) * max(self.width_mm, 0.0)

    def problems(self) -> list[str]:
        """What stops this sink being modelled, in words."""
        out = []
        if self.kind == KIND_RATED and self.theta_sa is None and not self.curve:
            out.append("a rated heatsink with no θSA")
        if self.length_mm <= 0 or self.width_mm <= 0:
            out.append("no base size")
        if self.kind in COMPUTED_KINDS:
            if self.fin_height_mm <= 0:
                out.append("no fin height (overall height not above the base)")
            if self.kind in (KIND_PLATE, KIND_CROSSCUT):
                if self.fin_count < 2:
                    out.append("fewer than 2 fins")
                elif fin_gap_mm(self) <= 0:
                    out.append("its fins fill the whole width (no gap between them)")
                if self.fin_thickness_mm <= 0:
                    out.append("no fin thickness")
            if self.kind == KIND_CROSSCUT:
                if self.cuts < 1 or self.cut_mm <= 0:
                    out.append("no cuts across the fins (a plate-fin sink)")
                elif self.cuts * self.cut_mm >= self.length_mm:
                    out.append("its cuts take the whole length (nothing of the fins left)")
            if self.kind == KIND_PIN:
                if self.pins_x < 1 or self.pins_y < 1:
                    out.append("no pins")
                elif (self.pin_diameter_mm >= self.length_mm / self.pins_x
                      or self.pin_diameter_mm >= self.width_mm / self.pins_y):
                    out.append("its pins touch (diameter not under the pitch)")
            if self.kind == KIND_ELLIPTIC:
                if self.pins_x < 1 or self.pins_y < 1:
                    out.append("no pins")
                elif self.pin_diameter_mm <= 0 or self.pin_minor_mm <= 0:
                    out.append("no pin size")
                elif (self.pin_diameter_mm >= self.length_mm / self.pins_x
                      or self.pin_minor_mm >= self.width_mm / self.pins_y):
                    out.append("its pins touch (a pin's axis not under the pitch that way)")
        return out

    @property
    def approximated(self) -> str:
        """How this kind is approximated, in words ("" when it is not)."""
        return APPROXIMATED.get(self.kind, "")

    @property
    def tim_assumed(self) -> bool:
        return (self.tim_r_c_w is None and self.tim_r_k_cm2_w is None
                and (self.tim_thickness_mm is None or self.tim_k is None))

    def k(self) -> float:
        c = mt.conductors().get(self.material) or mt.conductors()[DEFAULT_MATERIAL]
        return c.k

    def k_base(self) -> float:
        return self.base_k if self.base_k and self.base_k > 0 else self.k()

    def emissivity(self) -> float:
        e = mt.emissivities().get(self.finish) or mt.emissivities()[DEFAULT_FINISH]
        return e.value


def fin_gap_mm(hs: Heatsink) -> float:
    """The gap between neighbouring plate fins (mm)."""
    if hs.fin_count < 2:
        return 0.0
    return (hs.width_mm - hs.fin_count * hs.fin_thickness_mm) / (hs.fin_count - 1)


# --- the interface and the base ------------------------------------------------------

def interface_resistance(hs: Heatsink, contact_area_mm2: float) -> float:
    """The interface's resistance (C/W) over *contact_area_mm2*."""
    if hs.tim_r_c_w is not None:
        return max(hs.tim_r_c_w, 0.0)
    if hs.tim_r_k_cm2_w is not None:
        return max(hs.tim_r_k_cm2_w, 0.0) / max(contact_area_mm2 / 100.0, 1e-9)
    t = hs.tim_thickness_mm if hs.tim_thickness_mm is not None else DEFAULT_TIM_MM
    k = hs.tim_k if hs.tim_k is not None else DEFAULT_TIM_K
    return max(t, 0.0) * 1e-3 / (max(k, 1e-6) * max(contact_area_mm2, 1e-6) * 1e-6)


@cache
def _bessel_roots(n: int) -> np.ndarray:
    from scipy.special import jn_zeros
    return np.asarray(jn_zeros(1, n), dtype=np.float64)


def spreading_psi(eps: float, tau: float, bi: float, n_terms: int = 400) -> float:
    """Lee et al. (1995)'s dimensionless average spreading (constriction)
    resistance ``k sqrt(pi) a R``: a uniform flux over a disc of radius a =
    eps b on one face of a plate of radius b and thickness tau b, its far
    face cooled with Biot number ``h b / k``, its sides adiabatic. Their
    series (Table 1, "present"): ``(4 / (sqrt(pi) eps)) sum J1(l eps)^2 /
    (l^3 J0(l)^2) phi``, ``phi = (tanh(l tau) + l / Bi) / (1 + l / Bi
    tanh(l tau))``, l the roots of J1. The uniform part (the plate's own 1-D
    resistance and the film's) is not included."""
    from scipy.special import j0, j1
    if eps >= 1.0:
        return 0.0
    lam = _bessel_roots(n_terms)
    th = np.tanh(lam * tau)
    if bi <= 0:
        phi = 1.0 / np.maximum(th, 1e-300)
    elif math.isinf(bi):
        phi = th
    else:
        r = lam / bi
        phi = (th + r) / (1.0 + r * th)
    terms = j1(lam * eps) ** 2 / (lam ** 3 * j0(lam) ** 2) * phi
    return float(4.0 / (math.sqrt(math.pi) * eps) * terms.sum())


def spreading_psi_max(eps: float, tau: float, bi: float, n_terms: int = 400) -> float:
    """The same for the source's centre (its hottest point): ``(2 /
    sqrt(pi)) sum J1(l eps) / (l^2 J0(l)^2) phi``. The paper's worked case
    (eps = tau = 0.1, Bi = 1: 0.641; isothermal 0.376) is this form."""
    from scipy.special import j0, j1
    if eps >= 1.0:
        return 0.0
    lam = _bessel_roots(n_terms)
    th = np.tanh(lam * tau)
    if math.isinf(bi):
        phi = th
    else:
        r = lam / max(bi, 1e-300)
        phi = (th + r) / (1.0 + r * th)
    return float(2.0 / math.sqrt(math.pi)
                 * (j1(lam * eps) * phi / (lam ** 2 * j0(lam) ** 2)).sum())


def spreading_resistance(source_area_mm2: float, plate_area_mm2: float, t_mm: float,
                         k: float, g_out_w_k: float) -> float:
    """Average spreading resistance (C/W) of a source of *source_area_mm2*
    centred on a plate of *plate_area_mm2*, *t_mm* thick, conductivity *k*,
    whose far face passes *g_out_w_k* to the air (Lee et al. eq. 8: h = G /
    A_plate). 0 when the source covers the plate."""
    if source_area_mm2 <= 0 or plate_area_mm2 <= source_area_mm2:
        return 0.0
    a = math.sqrt(source_area_mm2 * 1e-6 / math.pi)
    b = math.sqrt(plate_area_mm2 * 1e-6 / math.pi)
    h = g_out_w_k / (plate_area_mm2 * 1e-6)
    psi = spreading_psi(a / b, max(t_mm, 1e-6) * 1e-3 / b, h * b / k)
    return psi / (k * math.sqrt(math.pi) * a)


# --- to the air ----------------------------------------------------------------------

@dataclass(frozen=True)
class SinkAir:
    """A sink's conductance to the air (W/K): convection to the local air,
    radiation to the surroundings, and how it was found."""
    g_conv: float
    g_rad: float
    how: str
    #: The base's own conduction resistance (C/W) of a computed sink, in
    #: series before the fins (0 for a rating, which includes it).
    r_base: float = 0.0
    extrapolated: bool = False


@dataclass(frozen=True)
class AirState:
    """The air a sink sits in."""
    speed_m_s: float = 0.0
    forced: bool = False
    #: Flow direction relative to the sink's fins (degrees; 0 along them).
    flow_to_fins_deg: float = 0.0
    #: The base stands vertical (a vertical board): pins then lie
    #: horizontal. (Plate fins use the vertical-fin correlation either way.)
    base_vertical: bool = False
    p_ratio: float = 1.0
    radiation: bool = True


def rated_theta(hs: Heatsink, air: AirState) -> float | None:
    """The rating at the air speed: the curve when there is one (forced
    air; at the curve's first point in still air, or θSA when it is given),
    else θSA."""
    if air.forced and hs.curve:
        xs = [p[0] for p in hs.curve]
        ys = [p[1] for p in hs.curve]
        return float(np.interp(air.speed_m_s, xs, ys))
    if hs.theta_sa is not None:
        return hs.theta_sa
    if hs.curve:
        return float(hs.curve[0][1])
    return None


def _plate_h(hs: Heatsink, dt: float, t_air_c: float, air: AirState) -> tuple[float, str]:
    b = fin_gap_mm(hs) * 1e-3
    t = hs.fin_thickness_mm * 1e-3
    length = hs.length_mm * 1e-3
    a = air_at(t_air_c + 0.5 * dt + KELVIN, air.p_ratio)
    # Natural: Bar-Cohen and Rohsenow, symmetric isothermal plates, the
    # channel as long as the fins.
    lv = length
    ra_b = G_STANDARD * a.beta * max(dt, 1e-3) * b ** 3 / (a.nu * a.alpha)
    el = ra_b * b / max(lv, 1e-6)
    nu_n = (576.0 / el ** 2 + 2.873 / math.sqrt(el)) ** -0.5
    h_n = nu_n * a.k / b * hs.natural_factor
    if not air.forced or air.speed_m_s <= 0:
        return h_n, "plate fin, natural: Bar-Cohen and Rohsenow (Incropera eq. 9.37)"
    v = air.speed_m_s * abs(math.cos(math.radians(air.flow_to_fins_deg)))
    u = v * (b + t) / b if hs.ducted else v
    re_b = max(u, 1e-9) * b / a.nu
    re_s = re_b * b / length
    nu_fd = re_s * a.pr / 2.0
    nu_dev = 0.664 * math.sqrt(re_s) * a.pr ** (1 / 3) * math.sqrt(1.0 + 3.65 / math.sqrt(re_s))
    nu_f = (nu_fd ** -3 + nu_dev ** -3) ** (-1 / 3)
    h_f = nu_f * a.k / b
    return ((h_f ** 3 + h_n ** 3) ** (1 / 3),
            "plate fin, forced: Teertstra et al. channel model with natural "
            "(Bar-Cohen and Rohsenow) combined as (h_f^3 + h_n^3)^1/3")


def _churchill_bernstein(re: float, pr: float) -> float:
    """Incropera eq. 7.54, a cylinder in cross flow, all Re Pr > 0.2."""
    return 0.3 + (0.62 * math.sqrt(re) * pr ** (1 / 3)
                  / (1 + (0.4 / pr) ** (2 / 3)) ** 0.25
                  * (1 + (re / 282000.0) ** 0.625) ** 0.8)


def _pin_h(hs: Heatsink, dt: float, t_air_c: float, air: AirState, *,
           d_mm: float | None = None, block_mm: float | None = None) -> tuple[float, str]:
    """*d_mm*: the diameter the correlations use (default the pin's);
    *block_mm*: the pin's width across the flow, for the squeezed velocity
    of a ducted sink (default the diameter)."""
    d = (d_mm if d_mm is not None else hs.pin_diameter_mm) * 1e-3
    block = (block_mm * 1e-3) if block_mm is not None else d
    fin_h = hs.fin_height_mm * 1e-3
    a = air_at(t_air_c + 0.5 * dt + KELVIN, air.p_ratio)
    if air.base_vertical:
        # Pins horizontal: horizontal cylinder, Churchill-Chu (eq. 9.34).
        ra = G_STANDARD * a.beta * max(dt, 1e-3) * d ** 3 / (a.nu * a.alpha)
        nu = (0.60 + 0.387 * ra ** (1 / 6)
              / (1 + (0.559 / a.pr) ** (9 / 16)) ** (8 / 27)) ** 2
        h_n = nu * a.k / d
        name_n = "horizontal cylinders (Incropera eq. 9.34)"
    else:
        ra = G_STANDARD * a.beta * max(dt, 1e-3) * fin_h ** 3 / (a.nu * a.alpha)
        h_n = churchill_chu_nu(ra, a.pr) * a.k / max(fin_h, 1e-6)
        name_n = "pins as vertical plates (Incropera eq. 9.26)"
    h_n *= hs.natural_factor
    if not air.forced or air.speed_m_s <= 0:
        return h_n, f"pin fin, natural: {name_n}"
    pitch = min(hs.length_mm / max(hs.pins_x, 1), hs.width_mm / max(hs.pins_y, 1)) * 1e-3
    v = air.speed_m_s * (pitch / max(pitch - block, 1e-6) if hs.ducted else 1.0)
    re = v * d / a.nu
    h_f = _churchill_bernstein(re, a.pr) * a.k / d
    return ((h_f ** 3 + h_n ** 3) ** (1 / 3),
            "pin fin, forced: Churchill-Bernstein cross flow (Incropera eq. 7.54) "
            f"with natural ({name_n}) combined as (h_f^3 + h_n^3)^1/3")


def fin_efficiency_plate(h: float, k: float, t_m: float, fin_h_m: float) -> float:
    """Straight rectangular fin, convecting tip (Incropera eq. 3.89 with Lc)."""
    lc = fin_h_m + t_m / 2.0
    ml = math.sqrt(2.0 * h / (k * t_m)) * lc
    return 1.0 if ml < 1e-9 else math.tanh(ml) / ml


def fin_efficiency_pin(h: float, k: float, d_m: float, fin_h_m: float) -> float:
    """Pin fin, convecting tip (Incropera eq. 3.89 with Lc = H + D / 4)."""
    lc = fin_h_m + d_m / 4.0
    ml = math.sqrt(4.0 * h / (k * d_m)) * lc
    return 1.0 if ml < 1e-9 else math.tanh(ml) / ml


def sink_conductance(hs: Heatsink, t_sink_c: float, t_air_c: float, t_surround_c: float,
                     air: AirState) -> SinkAir:
    """The sink's conductance to the air at its temperature."""
    if hs.kind == KIND_RATED:
        th = rated_theta(hs, air)
        from fyta import display_units as du
        how = (f"rated, curve at {du.fmt(air.speed_m_s, du.SPEED, '.3g')}"
               if (air.forced and hs.curve) else "rated θSA")
        extrap = bool(air.forced and hs.curve
                      and not hs.curve[0][0] <= air.speed_m_s <= hs.curve[-1][0])
        return SinkAir(1.0 / max(th or 1e9, 1e-9), 0.0, how, 0.0, extrap)
    dt = max(t_sink_c - t_air_c, 1e-3)
    k = hs.k()
    length = hs.length_mm * 1e-3
    width = hs.width_mm * 1e-3
    fin_h = hs.fin_height_mm * 1e-3
    if hs.kind in (KIND_PLATE, KIND_CROSSCUT):
        h, how = _plate_h(hs, dt, t_air_c, air)
        t = hs.fin_thickness_mm * 1e-3
        eta = fin_efficiency_plate(h, k, t, fin_h)
        a_fin = hs.fin_count * 2.0 * (fin_h + t / 2.0) * length
        a_base = max(width - hs.fin_count * t, 0.0) * length
        if hs.kind == KIND_CROSSCUT and hs.cuts >= 1:
            cut = hs.cuts * hs.cut_mm * 1e-3
            run = max(length - cut, 0.0)
            # The fins' sides and tips along what is left, the cut ends, and
            # the base the cuts uncover.
            a_fin = hs.fin_count * (2.0 * (fin_h + t / 2.0) * run
                                    + 2.0 * hs.cuts * t * fin_h)
            a_base += hs.fin_count * t * cut
            how = f"approximation: {APPROXIMATED[KIND_CROSSCUT]}; {how}"
    elif hs.kind == KIND_ELLIPTIC:
        from fyta.heatsink_shape import ellipse_perimeter
        a_mm, b_mm = hs.pin_diameter_mm / 2.0, hs.pin_minor_mm / 2.0
        per = ellipse_perimeter(a_mm, b_mm) * 1e-3
        sec = math.pi * a_mm * b_mm * 1e-6
        h, how = _pin_h(hs, dt, t_air_c, air, d_mm=per * 1e3 / math.pi,
                        block_mm=hs.pin_minor_mm)
        n = hs.pins_x * hs.pins_y
        # A pin fin of any section: m = sqrt(h P / (k A)), Lc = H + A / P
        # (Incropera eq. 3.89 with the corrected length).
        lc = fin_h + sec / max(per, 1e-12)
        ml = math.sqrt(h * per / (k * max(sec, 1e-12))) * lc
        eta = 1.0 if ml < 1e-9 else math.tanh(ml) / ml
        a_fin = n * per * lc
        a_base = max(length * width - n * sec, 0.0)
        how = f"approximation: {APPROXIMATED[KIND_ELLIPTIC]}; {how}"
    else:
        h, how = _pin_h(hs, dt, t_air_c, air)
        d = hs.pin_diameter_mm * 1e-3
        n = hs.pins_x * hs.pins_y
        eta = fin_efficiency_pin(h, k, d, fin_h)
        a_fin = n * math.pi * d * (fin_h + d / 4.0)
        a_base = max(length * width - n * math.pi * d * d / 4.0, 0.0)
    g_conv = h * (eta * a_fin + a_base)
    g_rad = 0.0
    if air.radiation:
        height = hs.height_mm * 1e-3
        envelope = length * width + 2.0 * (length + width) * height
        g_rad = radiation_h(hs.emissivity(), t_sink_c, t_surround_c) * envelope
    r_base = hs.base_mm * 1e-3 / (hs.k_base() * max(length * width, 1e-12))
    return SinkAir(g_conv, g_rad, f"{how}; fin efficiency {eta:.2f}", r_base)


def theta_sa(hs: Heatsink, *, dt_k: float = 50.0, ambient_c: float = 25.0,
             air: AirState | None = None) -> float:
    """The sink-to-air resistance (C/W) at a rise of *dt_k* (the surroundings
    at the air's temperature): what a data sheet would list, for checking a
    computed sink against one."""
    air = air or AirState()
    s = sink_conductance(hs, ambient_c + dt_k, ambient_c, ambient_c, air)
    return s.r_base + 1.0 / max(s.g_conv + s.g_rad, 1e-12)


# --- drawing ----------------------------------------------------------------------

def local_triangles(hs: Heatsink, segments: int = 12) -> np.ndarray:
    """The generated sink's triangles (3k, 3) in its own frame: x along the
    fins, origin at the base's centre, z up from the base's underside
    (:mod:`fyta.heatsink_shape`; a rated sink with no fins described is a
    block). Pins are *segments*-sided."""
    from fyta.heatsink_shape import shape_of, triangles
    return triangles(shape_of(hs), segments)


__all__ = ["APPROXIMATED", "COMPUTED_KINDS", "CUSTOM_MAKER", "DEFAULT_FINISH",
           "DEFAULT_MATERIAL", "KINDS", "KIND_CROSSCUT", "KIND_ELLIPTIC", "KIND_NONE",
           "KIND_PIN", "KIND_PLATE", "KIND_RATED", "MOUNTS", "MOUNT_BOARD", "MOUNT_CASE",
           "STYLE_OF_KIND", "USER_FIELDS", "USER_LIBRARY_ENV", "AirState", "Heatsink",
           "SinkAir", "builtin_library", "delete_user", "fin_gap_mm", "interface_resistance",
           "local_triangles", "LibraryEntry", "LibraryFilter", "StepFit", "fit_step",
           "from_library", "from_step", "interfaces", "library", "library_entries",
           "library_meta", "library_name", "manufacturers", "save_user", "sink_conductance",
           "spreading_psi", "spreading_psi_max", "spreading_resistance", "theta_sa",
           "user_library", "user_library_path"]


# --- placing a sink on the board -----------------------------------------------------

@dataclass
class SinkPlacement:
    """Where a sink sits on the board: its centre and turn in board mm and
    degrees, the face it is on, the height of its base's underside above that
    face (mm), its plan outline, and its triangles (board x y, z up from the
    mounting face) for drawing."""
    designator: str
    cx: float
    cy: float
    angle_deg: float
    bottom: bool
    z0_mm: float
    outline: Any
    triangles: np.ndarray
    source: str = "generated"


def place_sink(hs: Heatsink, designator: str, cx: float, cy: float, part_rot_deg: float,
               bottom: bool, z0_mm: float, project_dir=None) -> SinkPlacement:
    """*hs* on a part centred at (*cx*, *cy*), turned *part_rot_deg*, on the
    bottom face when *bottom* (seen through the board, mirrored), its base's
    underside *z0_mm* above the face. A STEP model replaces the generated
    triangles (not the thermal model)."""
    from pathlib import Path

    import shapely

    from fyta.bodies import _apply, _model_matrix, _place, _read

    off = list(hs.offset_mm) + [0.0] * (2 - len(hs.offset_mm[:2]))
    local = np.array([[off[0], off[1], 0.0]])
    c = _place(local, cx, cy, part_rot_deg, bottom)[0]
    lx, ly = hs.length_mm / 2.0, hs.width_mm / 2.0
    corners = np.array([[-lx, -ly, 0.0], [lx, -ly, 0.0], [lx, ly, 0.0], [-lx, ly, 0.0]])
    turn = np.radians(hs.rotation_deg)
    rot = np.array([[np.cos(turn), -np.sin(turn), 0], [np.sin(turn), np.cos(turn), 0],
                    [0, 0, 1.0]])
    corners = corners @ rot.T + [off[0], off[1], 0.0]
    outline = shapely.Polygon(_place(corners, cx, cy, part_rot_deg, bottom)[:, :2])
    source = "generated"
    tri = None
    if hs.step_model:
        p = Path(hs.step_model)
        if not p.is_absolute() and project_dir is not None:
            p = Path(project_dir) / p
        try:
            xyz, tris = _read(p)
            xyz = _apply(_model_matrix(tuple(hs.step_offset or (0, 0, 0)),
                                       tuple(hs.step_rotate or (0, 0, 0))), xyz)
            tri = xyz[np.asarray(tris)].reshape(-1, 3)
            source = f"STEP model {p.name}"
        except Exception:  # noqa: BLE001 - drawn as generated instead
            tri = None
    if tri is None:
        tri = local_triangles(hs)
    tri = tri @ rot.T + [off[0], off[1], 0.0]
    tri = _place(tri, cx, cy, part_rot_deg, bottom)
    tri[:, 2] += z0_mm
    # The fins' direction on the board: mirrored in x first on the bottom.
    angle = part_rot_deg + (180.0 - hs.rotation_deg if bottom else hs.rotation_deg)
    return SinkPlacement(designator, float(c[0]), float(c[1]), float(angle % 360.0), bottom,
                         z0_mm, outline, tri.astype(np.float64), source)


# --- the library ---------------------------------------------------------------------

def library() -> dict[str, dict[str, Any]]:
    """Manufacturers' heatsinks (``fyta/data/heatsinks.json``) and then the
    user's own (:func:`user_library`): name -> a :class:`Heatsink` dict with
    its ``source``. A user entry never hides one of FYTA's."""
    makers = builtin_library()
    return {**makers, **{k: v for k, v in user_library().items() if k not in makers}}


def builtin_library() -> dict[str, dict[str, Any]]:
    """The heatsinks that come with FYTA (``fyta/data/heatsinks.json``)."""
    return dict(mt._load("heatsinks.json")["heatsinks"])


#: The manufacturer a heatsink made in the generator is kept under unless the
#: user names its maker.
CUSTOM_MAKER = "Custom"
#: Overrides where the user's own heatsinks are kept (the tests use it).
USER_LIBRARY_ENV = "FYTA_CUSTOM_HEATSINKS"
#: What a user entry keeps: the sink and its rating, not how it sits on a part.
USER_FIELDS = ("kind", "length_mm", "width_mm", "height_mm", "base_mm", "fin_count",
               "fin_thickness_mm", "pin_diameter_mm", "pins_x", "pins_y", "pin_minor_mm",
               "cuts", "cut_mm", "material", "finish", "ducted", "natural_factor", "base_k",
               "theta_sa", "curve")


def user_library_path():
    """Where the user's own heatsinks are kept: ``custom_heatsinks.json`` in
    FYTA's folder of the user's application data (``%APPDATA%\\FYTA`` on
    Windows, ``~/.config/FYTA`` elsewhere), or :data:`USER_LIBRARY_ENV`'s path."""
    import os
    from pathlib import Path
    if os.environ.get(USER_LIBRARY_ENV):
        return Path(os.environ[USER_LIBRARY_ENV])
    base = os.environ.get("APPDATA") or str(Path.home() / ".config")
    return Path(base) / "FYTA" / "custom_heatsinks.json"


def _user_stamp() -> tuple[str, int, int]:
    p = user_library_path()
    try:
        st = p.stat()
    except OSError:
        return (str(p), 0, -1)
    return (str(p), st.st_mtime_ns, st.st_size)


@cache
def _user_raw(stamp: tuple[str, int, int]) -> dict[str, dict[str, Any]]:
    import json
    if stamp[2] < 0:
        return {}
    try:
        with open(stamp[0], encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return {}
    sinks = data.get("heatsinks") if isinstance(data, dict) else None
    return {str(k): v for k, v in (sinks or {}).items() if isinstance(v, dict)}


def user_library() -> dict[str, dict[str, Any]]:
    """The user's own heatsinks -- made in the generator, or rated ones
    entered from a data sheet -- as :func:`library` lists them (an unreadable
    file is no heatsinks)."""
    return {k: dict(v) for k, v in _user_raw(_user_stamp()).items()}


def _write_user(sinks: dict[str, dict[str, Any]]) -> None:
    import json
    import os
    p = user_library_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        json.dump({"_about": "The user's own heatsinks: made in FYTA's heatsink generator, or "
                             "rated ones entered from a data sheet. FYTA lists them in its "
                             "heatsink library beside the ones it comes with.",
                   "heatsinks": sinks}, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    os.replace(tmp, p)
    _user_raw.cache_clear()


def library_name(manufacturer: str, part_number: str) -> str:
    """A library entry's name: its maker and part number."""
    return f"{manufacturer.strip() or CUSTOM_MAKER} {part_number.strip()}".strip()


def manufacturers() -> list[str]:
    """Every manufacturer in the library (FYTA's and the user's) and
    :data:`CUSTOM_MAKER`, sorted."""
    names = {CUSTOM_MAKER}
    for name, raw in library().items():
        names.add(str(raw.get("manufacturer") or name.split(" ", 1)[0]))
    return sorted(names, key=str.casefold)


def save_user(hs: Heatsink, manufacturer: str, part_number: str, *,
              meta: dict[str, Any] | None = None, replaces: str = "") -> str:
    """Keep *hs* in the user's library under its *manufacturer* and
    *part_number* (replacing one of that name, and *replaces* when it is
    renamed), in its own frame, with *meta* (``style``, ``fits``, ``attach``,
    ``datasheet``, ``product_url``, ``model_url``, ``note``, ``source``);
    returns its library name. Raises ValueError for a name FYTA's own library
    has (its entries are not the user's to replace)."""
    import datetime
    maker = manufacturer.strip() or CUSTOM_MAKER
    pn = part_number.strip() or "Heatsink"
    name = library_name(maker, pn)
    if name in builtin_library():
        raise ValueError(f"{name} is one of the heatsinks that come with FYTA: give yours "
                         "another part number")
    d: dict[str, Any] = {k: v for k, v in hs.to_dict().items() if k in USER_FIELDS}
    if hs.kind in COMPUTED_KINDS:
        d.pop("theta_sa", None)
        d.pop("curve", None)
    today = f"{datetime.date.today():%d %b %Y}"
    d.update(manufacturer=maker, part_number=pn)
    meta = {k: str(v).strip() for k, v in (meta or {}).items()
            if k in LIBRARY_META and str(v).strip()}
    meta.setdefault("style", STYLE_OF_KIND.get(hs.kind, ""))
    meta.setdefault("source", (
        f"Made in FYTA's heatsink generator on {today}; its θSA is computed from its "
        "shape, not rated." if hs.kind in COMPUTED_KINDS else
        f"Entered from the maker's data sheet on {today}."))
    d.update({k: v for k, v in meta.items() if v})
    sinks = user_library()
    if replaces and replaces != name:
        sinks.pop(replaces, None)
    sinks[name] = d
    _write_user(sinks)
    return name


def delete_user(name: str) -> bool:
    """Take the user's heatsink *name* out of their library."""
    sinks = user_library()
    if sinks.pop(name, None) is None:
        return False
    _write_user(sinks)
    return True


def library_meta(name: str) -> dict[str, str]:
    """What the library says about its entry *name* beyond the sink
    (:data:`LIBRARY_META`)."""
    raw = library().get(name)
    if raw is None:
        return {}
    out = {k: str(raw[k]) for k in LIBRARY_META if raw.get(k)}
    # Older entries leave their maker, part number and style to their name and
    # fins, as the browser reads them.
    e = _entry(name, raw)
    if e is not None:
        for k, v in (("manufacturer", e.manufacturer), ("part_number", e.part_number),
                     ("style", e.style)):
            if v:
                out.setdefault(k, v)
    return out


#: What a library entry says about itself beyond the sink (not Heatsink fields).
LIBRARY_META = ("source", "note", "manufacturer", "part_number", "style", "fits", "attach",
                "datasheet", "product_url", "model_url")


def from_library(name: str) -> Heatsink | None:
    entry = library().get(name)
    if entry is None:
        return None
    hs = Heatsink.from_dict({k: v for k, v in entry.items() if k not in LIBRARY_META})
    if hs is not None:
        hs.library = name
    return hs


@dataclass(frozen=True)
class LibraryEntry:
    """A library heatsink with what the library says about it: who makes it,
    its part number, its style in the maker's words ("pin fin", "elliptical
    fin"), what it is made for ("BGA 27 x 27 mm"), how it is attached, and
    where its data sheet and 3D model are."""
    name: str
    heatsink: Heatsink
    manufacturer: str = ""
    part_number: str = ""
    style: str = ""
    fits: str = ""
    attach: str = ""
    source: str = ""
    note: str = ""
    datasheet: str = ""
    product_url: str = ""
    model_url: str = ""

    @property
    def user(self) -> bool:
        """One of the user's own (in :func:`user_library`), not FYTA's."""
        return self.name in user_library() and self.name not in builtin_library()

    @property
    def computed(self) -> bool:
        """Its θSA is computed from its shape (a generated sink), not rated."""
        return self.heatsink.kind in COMPUTED_KINDS

    def theta_at(self, speed_m_s: float | None) -> float | None:
        """The rating in still air (*speed_m_s* None) or at an air speed:
        None where the maker gives none (no still-air figure, or no curve).
        A computed sink's is computed at a :data:`BROWSE_RISE_K` rise in
        :data:`BROWSE_AMBIENT_C` air, along its fins."""
        hs = self.heatsink
        if self.computed:
            if hs.problems():
                return None
            air = (AirState() if speed_m_s is None
                   else AirState(speed_m_s=speed_m_s, forced=True))
            return theta_sa(hs, dt_k=BROWSE_RISE_K, ambient_c=BROWSE_AMBIENT_C, air=air)
        if speed_m_s is None:
            return hs.theta_sa
        if not hs.curve:
            return None
        return rated_theta(hs, AirState(speed_m_s=speed_m_s, forced=True))

    def words(self) -> str:
        """Everything a search looks through, lower case."""
        return " ".join((self.name, self.manufacturer, self.part_number, self.style,
                         self.fits, self.attach)).casefold()


def _entry(name: str, raw: dict[str, Any]) -> LibraryEntry | None:
    hs = Heatsink.from_dict({k: v for k, v in raw.items() if k not in LIBRARY_META})
    if hs is None:
        return None
    hs.library = name
    maker = str(raw.get("manufacturer") or name.split(" ", 1)[0])
    pn = str(raw.get("part_number") or (name[len(maker):].strip() if name.startswith(maker)
                                        else name))
    style = str(raw.get("style") or ("plate fin" if hs.fin_count >= 2 else ""))
    return LibraryEntry(name, hs, maker, pn, style, *(str(raw.get(k) or "") for k in (
        "fits", "attach", "source", "note", "datasheet", "product_url", "model_url")))


#: The rise and air a computed (custom) sink's θSA is given at in the library.
BROWSE_RISE_K = 40.0
BROWSE_AMBIENT_C = 25.0


@cache
def _library_entries(_stamp: tuple[str, int, int]) -> tuple[LibraryEntry, ...]:
    return tuple(e for name, raw in library().items()
                 if (e := _entry(name, raw)) is not None)


def library_entries() -> list[LibraryEntry]:
    """The library as entries, in the file's order (the user's own last)."""
    return list(_library_entries(_user_stamp()))


def _in(v: float, lo: float | None, hi: float | None) -> bool:
    return (lo is None or v >= lo - 1e-9) and (hi is None or v <= hi + 1e-9)


@dataclass
class LibraryFilter:
    """What the library browser narrows by. Sizes in mm, each a ``(least,
    most)`` pair with None for no limit."""
    #: Words that must all be found (in the name, maker, part number, style,
    #: what it is made for or its attachment); ``*`` and ``?`` are wildcards.
    text: str = ""
    manufacturer: str = ""
    style: str = ""
    length: tuple[float | None, float | None] = (None, None)
    width: tuple[float | None, float | None] = (None, None)
    height: tuple[float | None, float | None] = (None, None)
    #: Length and width may be swapped (the sink turned 90° on the part).
    either_way: bool = True
    #: The most θSA (C/W) allowed, in still air or at ``speed_m_s``; a sink
    #: with no figure there is left out.
    theta_max: float | None = None
    speed_m_s: float | None = None
    with_model: bool = False

    def matches(self, e: LibraryEntry) -> bool:
        import re
        hs = e.heatsink
        if self.manufacturer and e.manufacturer != self.manufacturer:
            return False
        if self.style and e.style != self.style:
            return False
        if self.with_model and not e.model_url:
            return False
        words = e.words()
        for term in self.text.casefold().split():
            if "*" in term or "?" in term:
                pat = "".join(".*" if c == "*" else "." if c == "?" else re.escape(c)
                              for c in term)
                if not re.search(pat, words):
                    return False
            elif term not in words:
                return False
        if not _in(hs.height_mm, *self.height):
            return False
        as_is = _in(hs.length_mm, *self.length) and _in(hs.width_mm, *self.width)
        turned = (self.either_way and _in(hs.width_mm, *self.length)
                  and _in(hs.length_mm, *self.width))
        if not (as_is or turned):
            return False
        if self.theta_max is not None:
            th = e.theta_at(self.speed_m_s)
            if th is None or th > self.theta_max + 1e-9:
                return False
        return True


def interfaces() -> dict[str, dict[str, Any]]:
    """Interface materials (``materials.json`` ``interfaces``): name ->
    ``{"r_k_cm2_w", "source", "assumption"}``."""
    return dict(mt._load("materials.json").get("interfaces", {}))


# --- a sink from its STEP model ------------------------------------------------------

@dataclass
class StepSink:
    """What :func:`from_step` read: the sink's dimensions and fins, and how
    sure it is."""
    heatsink: Heatsink
    notes: list[str] = field(default_factory=list)


def _section(xyz: np.ndarray, tris: np.ndarray, z: float):
    """The cross-section of a closed mesh at height *z* as polygons."""
    import shapely
    from shapely.ops import polygonize
    p = xyz[tris]
    zs = p[:, :, 2] - z
    segs = []
    for t, d in zip(p, zs, strict=True):
        above = d > 0
        if above.all() or (~above).all():
            continue
        pts = []
        for i, j in ((0, 1), (1, 2), (2, 0)):
            if (d[i] > 0) != (d[j] > 0):
                f = d[i] / (d[i] - d[j])
                pts.append(tuple((t[i] + f * (t[j] - t[i]))[:2].round(6)))
        if len(pts) == 2 and pts[0] != pts[1]:
            segs.append(shapely.LineString(pts))
    if not segs:
        return []
    merged = shapely.union_all(segs)
    return [g for g in polygonize(merged) if g.area > 1e-6]


def from_step(path, *, rotate_deg=(0.0, 0.0, 0.0)) -> StepSink:
    """A plate- or pin-fin sink's dimensions from its STEP model: the
    bounding box (length along the fins' direction), the base's thickness
    (the lowest height at which the section is no longer the whole
    footprint) and the fins or pins counted in a section half-way up them.
    The model's z must be up from its base; *rotate_deg* turns it first."""
    from fyta.geometry.step_model import placement_matrix, read_step
    m = read_step(path)
    xyz = np.asarray(m.vertices, dtype=np.float64)
    tris = np.asarray(m.triangles)
    if any(rotate_deg):
        mat = placement_matrix(translate=(0, 0, 0), rotate_deg=rotate_deg)
        xyz = xyz @ mat[:3, :3].T
    lo, hi = xyz.min(axis=0), xyz.max(axis=0)
    xyz = xyz - [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), lo[2]]
    ext = hi - lo
    notes: list[str] = []
    height = float(ext[2])
    full = float(ext[0] * ext[1])
    base = None
    steps = 60
    for k in range(1, steps):
        z = height * k / steps
        polys = _section(xyz, tris, z)
        area = sum(p.area for p in polys)
        if area < 0.85 * full:
            base = height * (k - 0.5) / steps
            break
    hs = Heatsink(kind=KIND_PLATE, height_mm=round(height, 3))
    if base is None:
        notes.append("No base found: the section is the whole footprint all the way up "
                     "(a block, not a finned sink).")
        hs.kind = KIND_RATED
        hs.length_mm, hs.width_mm = round(float(ext[0]), 3), round(float(ext[1]), 3)
        hs.base_mm = round(height, 3)
        hs.fin_count = 0
        return StepSink(hs, notes)
    hs.base_mm = round(base, 3)
    polys = _section(xyz, tris, base + 0.5 * (height - base))
    if not polys:
        notes.append("No fins found in a section half-way up.")
        return StepSink(hs, notes)
    shapes = []
    for p in polys:
        x0, y0, x1, y1 = p.bounds
        shapes.append((x1 - x0, y1 - y0, p))
    long_x = sum(1 for dx, dy, _ in shapes if dx > 3 * dy)
    long_y = sum(1 for dx, dy, _ in shapes if dy > 3 * dx)
    if long_x >= 2 or long_y >= 2:
        along_x = long_x >= long_y
        fins = [s for s in shapes if (s[0] > 3 * s[1] if along_x else s[1] > 3 * s[0])]
        thick = float(np.median([s[1] if along_x else s[0] for s in fins]))
        hs.kind = KIND_PLATE
        hs.fin_count = len(fins)
        hs.fin_thickness_mm = round(thick, 3)
        hs.length_mm = round(float(ext[0] if along_x else ext[1]), 3)
        hs.width_mm = round(float(ext[1] if along_x else ext[0]), 3)
        if not along_x:
            notes.append("The fins run along the model's y: length and width swapped "
                         "(turn the sink 90° on the part if it is drawn the other way).")
    else:
        hs.kind = KIND_PIN
        d = float(np.median([0.5 * (s[0] + s[1]) for s in shapes]))
        cx = sorted({round(s[2].centroid.x, 1) for s in shapes})
        cy = sorted({round(s[2].centroid.y, 1) for s in shapes})
        hs.pins_x, hs.pins_y = len(cx), len(cy)
        hs.pin_diameter_mm = round(d, 3)
        hs.length_mm, hs.width_mm = round(float(ext[0]), 3), round(float(ext[1]), 3)
        if hs.pins_x * hs.pins_y != len(shapes):
            notes.append(f"{len(shapes)} pins found, not a full {hs.pins_x} x {hs.pins_y} "
                         "grid: the grid is an approximation.")
    hs.step_model = str(path)
    return StepSink(hs, notes)


# --- a maker's STEP model fitted to the sink -----------------------------------------

@dataclass
class StepFit:
    """How :func:`fit_step` turns and moves a model to sit as the sink does:
    ``rotate`` and ``offset`` for :attr:`Heatsink.step_rotate` and
    :attr:`Heatsink.step_offset`, and the model's size once turned (along the
    fins, across them, high)."""
    rotate: list[float]
    offset: list[float]
    size_mm: tuple[float, float, float]
    notes: list[str] = field(default_factory=list)


#: The turns (about x, y, z; degrees) that bring each axis direction to +z.
_UPRIGHT = ((0.0, 0.0, 0.0), (180.0, 0.0, 0.0), (90.0, 0.0, 0.0), (-90.0, 0.0, 0.0),
            (0.0, -90.0, 0.0), (0.0, 90.0, 0.0))


def fit_step(path, hs: Heatsink) -> StepFit:
    """Turn and move a maker's STEP model so it sits as the generated sink
    does: base down at z = 0, centred, its longer side along the sink's.

    Makers draw their models about any origin and with any axis up. The up
    direction is taken as the one that makes the model's three sides nearest
    the sink's height, length and width and, between its two ways up (and any
    other axis about as near, as on a cube), the one whose largest downward
    flat face is the largest (a base's underside is one face; fin tips and
    the base between them are several). Clips and pins standing proud of the
    base do not matter. A note says when the model's size is not the sink's:
    the fit goes by the size entered, so enter it first."""
    from fyta.geometry.step_model import _outward_normals, placement_matrix, read_step
    m = read_step(path)
    xyz = np.asarray(m.vertices, dtype=np.float64)
    tris = np.asarray(m.triangles, dtype=np.int64)
    p = xyz[tris]
    cross = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    area2 = np.linalg.norm(cross, axis=1)
    ok = area2 > 1e-12
    sign, _fallback = _outward_normals(xyz, tris, cross, area2)
    normal = np.zeros_like(cross)
    normal[ok] = cross[ok] / area2[ok, None] * sign[ok, None]
    centre = p.mean(axis=1)
    ext0 = xyz.max(axis=0) - xyz.min(axis=0)
    tried = []
    for rot in _UPRIGHT:
        # The model's direction this turn brings to +z.
        up = placement_matrix(rotate_deg=rot)[:3, :3].T @ np.array([0.0, 0.0, 1.0])
        axis = int(np.argmax(np.abs(up)))
        height = float(ext0[axis])
        footprint = float(np.prod(np.delete(ext0, axis)))
        # The largest flat face looking straight down, as a share of the
        # footprint: a base's underside is one face; what looks down from an
        # upturned sink is split between the fin tips and the base between them.
        down = ok & (normal @ up < -0.9995)
        flat = 0.0
        if down.any():
            level = np.round(centre[down] @ up / max(0.005 * height, 1e-6))
            _levels, where = np.unique(level, return_inverse=True)
            flat = float(np.bincount(where.reshape(-1), weights=0.5 * area2[down]).max())
        a, b = (float(x) for x in np.delete(ext0, axis))
        miss = abs(height - hs.height_mm) + min(
            abs(a - hs.length_mm) + abs(b - hs.width_mm),
            abs(b - hs.length_mm) + abs(a - hs.width_mm))
        tried.append((miss / max(hs.length_mm + hs.width_mm + hs.height_mm, 1e-9),
                      flat / max(footprint, 1e-9), rot))
    notes: list[str] = []
    best = min(t[0] for t in tried)
    _miss, _flat, rot = max((t for t in tried if t[0] <= best + 0.05), key=lambda t: t[1])
    rot = list(rot)
    v = xyz @ placement_matrix(rotate_deg=np.asarray(rot, dtype=float))[:3, :3].T
    ext = v.max(axis=0) - v.min(axis=0)
    # Its longer footprint side along the sink's longer side.
    if (abs(ext[1] - hs.length_mm) + abs(ext[0] - hs.width_mm) + 1e-6
            < abs(ext[0] - hs.length_mm) + abs(ext[1] - hs.width_mm)):
        rot[2] = 90.0
        v = xyz @ placement_matrix(rotate_deg=np.asarray(rot, dtype=float))[:3, :3].T
    lo, hi = v.min(axis=0), v.max(axis=0)
    ext = hi - lo
    offset = [round(float(-0.5 * (lo[0] + hi[0])), 4), round(float(-0.5 * (lo[1] + hi[1])), 4),
              round(float(-lo[2]), 4)]
    size = (round(float(ext[0]), 3), round(float(ext[1]), 3), round(float(ext[2]), 3))
    want = (hs.length_mm, hs.width_mm, hs.height_mm)
    if any(abs(g - w) > 0.1 * max(w, 1e-9) for g, w in zip(size, want, strict=True)):
        from fyta import display_units as du
        notes.append(f"The model is {du.fmt_dims(size)}; the sink is entered as "
                     f"{du.fmt_dims(want)}.")
    return StepFit(rot, offset, size, notes)
