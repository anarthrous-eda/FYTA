"""A naturally vented multi-board module, measured: C. Beckermann, T. F.
Smith and B. Pospichal, "Use of a two-dimensional simulation model in the
thermal analysis of a multi-board electronic module", J. Electronic
Packaging 116, 126 - 133, 1994 (experiments: Thornton 1987, Rockwell).

**The module** (Table 1, Section 3, Fig. 1 - 2): eight vertical boards 6.35
mm apart in an aluminium chassis open at the top and bottom (a chimney),
each 127 mm deep (normal to the paper's 2D plane), 254 mm tall and 2.21 mm
thick, ten-layer polyimide with two 2 oz (71 um) copper planes; on each,
forty carbon resistors (9.40 mm long, 3.886 mm across) lying in eight rows
up the board, five across its depth, the rows 19.87 mm apart (edge to
edge, 19.87 mm from the board's bottom edge to the first). The boards stand
6.35 mm inside the chassis at the bottom and top; the rear cover touches
their back edges, the front cover is 6.35 mm from their front edges; in the
experiments used here (Table 3) the front and back covers were insulated.
Ambient 24 C; emittances 0.8 (parts, boards).

**Measured** (Table 3): each board's mean rise (over the nine thermocouples
up its middle, between the rows, averaged over the eight boards) at four
powers: 67.2, 43.8, 27.4, 13.1 K. The paper gives the powers as its 2D
model's heat generation per volume of a 1.473 mm "component"; per resistor
that is ``q x 1.473 mm x 9.40 mm x 127 mm / 5``: 0.330, 0.180, 0.090, 0.030 W
(13.2, 7.2, 3.6, 1.2 W a board). Thermocouples to +-1.5 K.

**FYTA's model: one board from the middle of the stack.** FYTA solves one
board in its air region; the air region's face over the parts is *Next
board (a stack)*, an identical board 6.35 mm away whose back face is this
board's own (and the heat it gives the channel is taken off this board's
back face), so one board stands for the middle boards (the paper: the
middle four run nearly alike, the outer ones cooler through the side
walls). The comparison is therefore against the eight-board mean, which the
outer boards pull down: FYTA's middle board should read somewhat above it.
The front and rear covers are insulated walls, the chassis's top and
bottom open. Assumed (not in the paper): the planes are whole and carry
the resistors' two leads (one to each), through-hole pads 7.7 mm either
side of each resistor's middle; the resistors' resistances, junction (the
carbon) to body 2 K/W and to the board through its leads 15 K/W (two 0.8
mm copper leads about 4.5 mm long); the laminate FYTA's FR-4 (glass-
reinforced polyimide is close; FYTA's polyimide is a flex film's); the six
other copper layers left out; a resistor's body 0.3 mm off the board.
"""
from __future__ import annotations

import dataclasses

from fyta.importers.altium.extract import Pt2D, RawPad, RawPcbComponent, RawStackupLayer
from tests.design_builder import DesignBuilder

DEPTH_MM, HEIGHT_MM, THICK_MM = 127.0, 254.0, 2.21
GAP_MM = 6.35                      # between boards, and the recesses and front cover
ROW_GAP_MM, RES_L, RES_D = 19.87, 9.40, 3.886
COLS_X = [12.7, 38.1, 63.5, 88.9, 114.3]
ROWS = 8
PAD_OFF_MM = 7.7
AMBIENT_C = 24.0
EMISSIVITY = 0.8
THETA_JC, THETA_JB = 2.0, 15.0
STANDOFF_MM = 0.3

#: Table 3 (front and back insulated): per resistor W -> the boards' mean
#: rise K (measured; the paper's calibrated 2D model in brackets in the doc).
MEASURED = {0.330: 67.2, 0.180: 43.8, 0.090: 27.4, 0.030: 13.1}
PAPER_MODEL = {0.330: 67.0, 0.180: 42.6, 0.090: 26.6, 0.030: 13.0}

TOP, IN1, IN2, BOTTOM = 1, 39, 40, 32


def stackup() -> tuple[RawStackupLayer, ...]:
    def lay(lid, name, cu, gap, nxt, plane=None):
        return RawStackupLayer(layer_id=lid, name=name, copper_thickness_mm=cu,
                               dielectric_thickness_mm=gap, next_layer_id=nxt,
                               is_plane=plane is not None, plane_net_name=plane,
                               mech_enabled=True, dielectric_dk=4.2)
    # 2.21 mm: two 71 um planes inside, thin outer copper for the pads
    return (lay(TOP, "Top", 0.035, 0.6, IN1), lay(IN1, "Plane1", 0.071, 0.858, IN2, "PWR"),
            lay(IN2, "Plane2", 0.071, 0.6, BOTTOM, "GND"), lay(BOTTOM, "Bottom", 0.035, 0.0, 0))


def row_y(k: int) -> float:
    """The middle of row *k* (0: the bottom row), mm up the board."""
    return ROW_GAP_MM + RES_L / 2 + k * (ROW_GAP_MM + RES_L)


def thermocouple_y() -> list[float]:
    """The nine thermocouples up the board's middle, one in each gap
    between the rows (and below the first, above the last)."""
    return [ROW_GAP_MM / 2 + k * (ROW_GAP_MM + RES_L) for k in range(ROWS + 1)]


def board():
    b = DesignBuilder(stackup=stackup())
    n = 0
    for k in range(ROWS):
        for x in COLS_X:
            ci = len(b.components)
            des = f"R{n + 1}"
            n += 1
            b.components.append(RawPcbComponent(designator=des, center=Pt2D(x, row_y(k)),
                                                rotation_deg=0.0, layer_name="TOP",
                                                footprint="AXIAL-0.6", parameters={}))
            for pin, (dy, net) in enumerate(((-PAD_OFF_MM, "PWR"), (PAD_OFF_MM, "GND"))):
                b.pads.append(RawPad(center=Pt2D(x, row_y(k) + dy), width_mm=1.8,
                                     height_mm=1.8, hole_mm=0.9, shape=1, rotation_deg=0.0,
                                     layer_id=74, net_index=b.net(net), designator=str(pin + 1),
                                     component_index=ci, is_through_hole=True, is_smt=False,
                                     is_plated=True))
    b.pour("PWR", 0.0, 0.0, DEPTH_MM, HEIGHT_MM, layer=IN1)
    b.pour("GND", 0.0, 0.0, DEPTH_MM, HEIGHT_MM, layer=IN2)
    bd = b.board()
    outline = (Pt2D(0, 0), Pt2D(DEPTH_MM, 0), Pt2D(DEPTH_MM, HEIGHT_MM), Pt2D(0, HEIGHT_MM))
    bd.extract = dataclasses.replace(bd.extract, board_outline=outline)
    return bd


def part_setups(power_w: float) -> dict[str, dict]:
    return {f"R{i + 1}": {"power_w": power_w, "theta_jc": THETA_JC, "theta_jb": THETA_JB,
                          "body_height_mm": RES_D, "standoff_mm": STANDOFF_MM,
                          "body_size_mm": [RES_D, RES_L]} for i in range(ROWS * len(COLS_X))}


def region() -> dict:
    """The middle board's air: its channel over the parts (the next board
    6.35 mm away), the chassis's open top and bottom 6.35 mm beyond the
    board, the insulated front cover 6.35 mm from its front edge, the rear
    cover against its back edge (x: the board's depth; y: up)."""
    return {"clear_mm": {"left": GAP_MM, "right": 0.0, "front": GAP_MM, "back": GAP_MM,
                         "above": GAP_MM, "below": 0.0},
            "faces": {"left": "insulated", "right": "insulated", "front": "opening",
                      "back": "opening", "above": "next_board", "below": "insulated"}}


def settings(*, fine_mm: float = 0.5, max_mm: float = 4.0):
    from fyta.settings import ThermalSettings
    return ThermalSettings.from_dict({
        "ambient_c": AMBIENT_C, "orientation": "vertical", "radiation": True,
        "emissivity": EMISSIVITY, "h_mode": "natural", "air_model": "solved",
        "air_fine_mm": fine_mm, "air_max_mm": max_mm, "air_region": region()})
