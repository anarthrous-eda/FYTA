"""Eveloy's single-part board: a 160-lead PQFP on the SEMI G42-88 test board,
in still air and a wind tunnel, measured (V. Eveloy, PhD thesis, Dublin City
University, 2003; data from Lohan and Davies, and Davies et al., Nokia
Research Centre). The thesis's page numbers are its own.

**The board** (p. 37, Fig. 3.9, p. 119 - 120): 116 x 78 x 1.6 mm FR-4, the same
35 um copper tracking on both sides, no planes. Fig. 3.9 is a sketch: the
part's lead ring is read off it as centred 25 mm from the left edge and 54 mm
below the top, one track running from each lead out to the board's edge
(the bottom row's to the edge connector). The thesis's own model gives the
tracking's copper share as about 60 % beside the part and 21 - 29 % farther
out (Fig. 4.12(b), its k over copper's 385 W/m K): here each track is 0.40 mm
wide for its first 10 mm (62 % at the 0.65 mm pitch) and 0.16 mm beyond
(25 %). FR-4 as FYTA's default (the thesis: 0.81 in-plane, 0.29 through,
Graebner and Azar, as FYTA's generic FR-4).

**The part** (p. 34 - 35, 60 - 61, 234, Fig. 3.23, A.1, Table 4.1): Amkor
PowerQuad 2, body 28.0 x 28.0 x 3.40 mm on a 0.375 mm standoff, leads to
31.2 mm at 0.65 mm pitch (the vendor's drawing, Fig. A.1), design II: a 7.5 mm square test die (0.67 mm thick) hung
from a 1.7 mm copper heat slug exposed on top (16 mm square), 25 um die attach
(1.9 W/m K); the leads join the slug's lip through an insulating tape (0.2
W/m K) and a 150 um lead frame. 3 W. Its two resistors are worked out from
that, not given by the thesis:

* theta_JC (junction to the top): die attach 25e-6 / (1.9 x 56.25e-6) = 0.234,
  the die 0.67e-3 / (100 x 56.25e-6) = 0.119 (silicon near 100 C), the slug
  1.7e-3 / (398 x 1.38e-4) = 0.031 (its mean section): 0.38 K/W. (Measured
  junction to top centre: 1.5 K with about 2.8 W through the slug, 0.54; the
  centre is the top's hottest point.)
* theta_JB (junction to the board through the leads): the slug as above
  (0.38), the tape (assumed 50 um over the lip's 100 mm^2, 2.5), the lead
  frame from the lip to the body's edge (4.2 mm radially, 0.15 mm, 151 W/m K
  smeared, Table 4.2: 2.0) and the leads (2.5 mm, 129 W/m K smeared over the
  four rows' 1.7e-5 m^2: 1.15): about 6 K/W, the least certain figure here:
  run.py also runs 4 and 9.

**Still air** (p. 140 - 142, Fig. 4.22, Table 4.23): the board vertical, free
air 57.5 mm past each vertical edge, 62 mm in front of the part's side,
61.4 mm behind, 84 mm above, a floor at the board's bottom edge; radiation
from the part and board. **Wind tunnel** (p. 141, Fig. 4.23, Table 4.23):
the board vertical on its connector, the air along its 78 mm width from the
part's side, 57.5 mm upstream to 100 mm downstream, the test section 128 mm
high and 125 mm across (walls); the board is taken 6 mm above the floor and
centred across. Measured (Table 3.13, design II, ambient 17 C): junction
80.6, 67.3, 58.8, 48.2 C at 0, 1, 2, 4 m/s (+-0.7 C). The thesis's own
FloTHERM model: -2.3, -2.1, -1.7, +2.0 C (Table 5.2).
"""
from __future__ import annotations

import dataclasses

from fyta.importers.altium.extract import Pt2D, RawPad, RawPcbComponent
from tests.design_builder import DesignBuilder, two_layer_stackup

BOARD_W, BOARD_H = 78.0, 116.0
CX, CY = 25.0, BOARD_H - 54.0
BODY_MM, BODY_H_MM, STANDOFF_MM = 28.0, 3.40, 0.375
N_SIDE, PITCH = 40, 0.65
ROW_MM = 15.3                      # the lands' centres from the part's centre
LAND_L, LAND_W = 1.6, 0.35
NEAR_W, NEAR_MM, FAR_W = 0.40, 10.0, 0.16
CONNECTOR_Y = 8.0                  # the bottom row's tracks stop at the connector
EDGE = 1.0                         # tracks stop this far from the board's edge
POWER_W = 3.0
AMBIENT_C = 17.0
THETA_JC = 0.38
THETA_JB = 6.0

#: Table 3.13, design II: air speed (m/s) -> junction (C), ambient 17 C.
MEASURED = {0.0: 80.6, 1.0: 67.3, 2.0: 58.8, 4.0: 48.2}
#: Table 5.2: the thesis's FloTHERM model's error (C), laminar (k-e at 4 m/s:
#: +0.9).
THESIS_MODEL_ERROR = {0.0: -2.3, 1.0: -2.1, 2.0: -1.7, 4.0: 2.0}


def board(near_w: float = NEAR_W, far_w: float = FAR_W):
    """The SEMI board with U1 on it (lands and tracks on top, the same
    tracks on the bottom)."""
    b = DesignBuilder(stackup=two_layer_stackup(gap_mm=1.53))
    b.components.append(RawPcbComponent(designator="U1", center=Pt2D(CX, CY),
                                        rotation_deg=0.0, layer_name="TOP",
                                        footprint="PQFP-160", parameters={}))
    k = 0
    for n in range(N_SIDE):
        s = (n - 0.5 * (N_SIDE - 1)) * PITCH
        for (lx, ly, w, h, d) in ((-ROW_MM, s, LAND_L, LAND_W, (-1, 0)),
                                  (ROW_MM, s, LAND_L, LAND_W, (1, 0)),
                                  (s, -ROW_MM, LAND_W, LAND_L, (0, -1)),
                                  (s, ROW_MM, LAND_W, LAND_L, (0, 1))):
            k += 1
            net = f"N{k}"
            x, y = CX + lx, CY + ly
            b.pads.append(RawPad(center=Pt2D(x, y), width_mm=w, height_mm=h, hole_mm=0.0,
                                 shape=2, rotation_deg=0.0, layer_id=1,
                                 net_index=b.net(net), designator=str(k), component_index=0,
                                 is_through_hole=False, is_smt=True))
            dx, dy = d
            if dx:
                end = EDGE if dx < 0 else BOARD_W - EDGE
                mid = x + dx * NEAR_MM
                mid = max(min(mid, BOARD_W - EDGE), EDGE)
                segs = [((x, y), (mid, y), near_w), ((mid, y), (end, y), far_w)]
            else:
                end = CONNECTOR_Y if dy < 0 else BOARD_H - EDGE
                mid = y + dy * NEAR_MM
                segs = [((x, y), (x, mid), near_w), ((x, mid), (x, end), far_w)]
            for a, e, wid in segs:
                if abs(a[0] - e[0]) + abs(a[1] - e[1]) < 1e-6:
                    continue
                for layer in (1, 32):
                    b.track(net, a, e, width=wid, layer=layer)
    bd = b.board()
    outline = (Pt2D(0, 0), Pt2D(BOARD_W, 0), Pt2D(BOARD_W, BOARD_H), Pt2D(0, BOARD_H))
    bd.extract = dataclasses.replace(bd.extract, board_outline=outline)
    return bd


def part_setup(theta_jb: float = THETA_JB, body_size: bool = True) -> dict:
    """U1's setup; *body_size*: its body entered as the package's 28 mm (off:
    the pads' outline, 32.2 mm, as before FYTA had a body size)."""
    return {"power_w": POWER_W, "theta_jc": THETA_JC, "theta_jb": theta_jb,
            "body_height_mm": BODY_H_MM, "standoff_mm": STANDOFF_MM,
            **({"body_size_mm": [BODY_MM, BODY_MM]} if body_size else {})}


def still_air_region() -> dict:
    """Table 4.23's free-air domain round the vertical board (board frame:
    x across, y up, z out of the part's side)."""
    return {"clear_mm": {"left": 57.5, "right": 57.5, "front": 0.0, "back": 84.0,
                         "above": 62.0, "below": 61.4},
            "faces": {"left": "opening", "right": "opening", "front": "wall",
                      "back": "opening", "above": "opening", "below": "opening"}}


def tunnel_region() -> dict:
    """The wind tunnel's test section round the board (the air in from the
    left, out at the right; walls elsewhere)."""
    across = 0.5 * (125.0 - 1.6)
    return {"clear_mm": {"left": 57.5, "right": 100.0, "front": 6.0,
                         "back": 128.0 - BOARD_H - 6.0, "above": across, "below": across},
            "faces": {"left": "inlet", "right": "opening", "front": "wall", "back": "wall",
                      "above": "wall", "below": "wall"}}


def settings(speed_m_s: float, model: str, *, fine_mm: float = 2.0,
             turbulence: str = "laminar", emissivity: float | None = None):
    """*emissivity*: the board's faces' (None: FYTA's default, 0.9, a
    soldermask's; the test board's tracks may be bare copper)."""
    from fyta.settings import ThermalSettings
    common = {"ambient_c": AMBIENT_C, "orientation": "vertical", "radiation": True,
              **({} if emissivity is None else {"emissivity": emissivity}),
              "air_model": model, "air_fine_mm": fine_mm, "air_max_mm": 8.0,
              "air_turbulence": turbulence}
    if speed_m_s <= 0:
        return ThermalSettings.from_dict({**common, "h_mode": "natural",
                                          "air_region": still_air_region()})
    return ThermalSettings.from_dict({**common, "h_mode": "forced", "air_input": "speed",
                                      "air_speed_m_s": speed_m_s, "flow_angle_deg": 0.0,
                                      "air_region": tunnel_region()})
